"""KNIGHT Polish extension for Krita.

Properly-registered Python plugin (Extension subclass, installed via
``scripts/krita_refine.py install-plugin``).  At startup it checks for a job
file named by the ``KNIGHT_KRITA_JOB`` environment variable; when present it
executes the job (build layered document, masks, selections, exports, save
.kra) and quits, which makes Krita usable headless without opening artwork
files as documents.  Without the env var it only registers a menu action.

Job schema (JSON):
{
  "result_path": "...",
  "document": {"name": "...", "width": 2048, "height": 2048},
  "groups": [{"name": "HAIR", "visible": true}],
  "layers": [
    {"name": "...", "png": "C:/.../tex.png", "x": 0, "y": 0,
     "group": "HAIR" (optional), "visible": true}
  ],
  "masks": [
    {"layer": "<layer name>", "name": "alpha mask",
     "png": "C:/.../alpha.png"  (grayscale, alpha channel used)}
  ],
  "selection": {"png": ".../alpha.png", "x": 0, "y": 0}   (optional),
  "exports": [
    {"node": "<layer-or-group name>" | "__root__", "path": "...png",
     "visible_only": "NAME" (optional: hide others during this export)}
  ],
  "save_kra": "C:/.../doc.kra"   (optional)
}
"""
from __future__ import annotations

import json
import os
import traceback

try:
    from krita import Extension, Krita
except Exception:  # pragma: no cover - importable only inside Krita
    Extension = object
    Krita = None

try:
    from PyQt6.QtCore import QTimer
    from PyQt6.QtGui import QImage
    from PyQt6.QtWidgets import QApplication
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QTimer
    from PyQt5.QtGui import QImage
    from PyQt5.QtWidgets import QApplication


def _marker(stage: str):
    path = os.environ.get("KNIGHT_KRITA_MARKER", "") or os.path.join(
        os.environ.get("TEMP", ""), "knight_polish_marker.txt")
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{stage}\n")
    except Exception:
        pass


def _qimage_bytes(qimage):
    """ARGB32 byte copy of a QImage (the format setPixelData consumes)."""
    img = qimage.convertToFormat(QImage.Format.Format_ARGB32)
    ptr = img.bits()
    ptr.setsize(img.sizeInBytes())
    return QByteArray(ptr.asstring())


try:
    from PyQt6.QtCore import QByteArray
except Exception:  # pragma: no cover
    from PyQt5.QtCore import QByteArray


def _load_png_argb(path):
    img = QImage(path)
    if img.isNull():
        raise ValueError(f"cannot load image: {path}")
    return img.convertToFormat(QImage.Format.Format_ARGB32)


def _node_image(node, doc, full_canvas=False):
    """Export a node's projection as QImage (batch_exporter pattern)."""
    doc.refreshProjection()
    x, y, w, h = 0, 0, doc.width(), doc.height()
    if not full_canvas:
        try:
            r = node.bounds()
            rx, ry, rw, rh = r.getRect()
            if rw > 0 and rh > 0 and rx >= 0 and ry >= 0:
                x, y, w, h = int(rx), int(ry), int(rw), int(rh)
        except Exception:
            pass
    data = node.projectionPixelData(int(x), int(y), int(w), int(h)).data()
    return QImage(data, int(w), int(h), QImage.Format.Format_ARGB32)


class KnightPolishExtension(Extension):
    def __init__(self, parent):
        super().__init__(parent)
        self._job_path = os.environ.get("KNIGHT_KRITA_JOB", "")

    def setup(self):
        self.setObjectName("knight_polish")
        _marker("setup")
        if self._job_path and os.path.isfile(self._job_path):
            QTimer.singleShot(300, self._run_job_file)
        # harmless in interactive sessions: no-op action keeps the menu entry
        try:
            action = self.createAction("knight_polish_unused", "KNIGHT Polish (headless job plugin)", "Tools")
            action.setVisible(False)
        except Exception:
            pass

    # ------------------------------------------------------------- job run
    def _run_job_file(self):
        _marker("job-start")
        result = {"ok": False, "steps": [], "job": self._job_path}
        try:
            with open(self._job_path, encoding="utf-8") as f:
                job = json.load(f)
            result["result_path"] = job.get("result_path", "")
            result.update(self._execute(job, result["steps"]))
            result["ok"] = True
        except Exception as exc:  # noqa: BLE001 - reported, not hidden
            result["error"] = repr(exc)
            result["traceback"] = traceback.format_exc()
        finally:
            _marker("job-end")
            out = result.get("result_path", "")
            if out:
                try:
                    with open(out, "w", encoding="utf-8") as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)
                except Exception:
                    pass
            QTimer.singleShot(200, QApplication.quit)

    def _execute(self, job, steps):
        def log(msg):
            steps.append(msg)
            _marker(f"step: {msg}")

        app = Krita.instance()
        if job.get("introspect"):
            doc0 = app.createDocument(64, 64, "introspect", "RGBA", "U8", "", 120.0)
            lyr = doc0.createNode("t", "paintlayer")
            return {
                "node_methods": sorted(a for a in dir(lyr) if not a.startswith("_")),
                "doc_methods": sorted(a for a in dir(doc0) if not a.startswith("_")),
                "krita_methods": sorted(a for a in dir(app) if not a.startswith("_")),
            }
        docspec = job["document"]
        doc = app.createDocument(int(docspec["width"]), int(docspec["height"]),
                                 docspec.get("name", "knight_polish"),
                                 "RGBA", "U8", "", 120.0)
        root = doc.rootNode()
        steps.append("document created")
        groups = {}
        for g in job.get("groups", []):
            node = doc.createNode(g["name"], "grouplayer")
            root.addChildNode(node, None)
            node.setVisible(bool(g.get("visible", True)))
            groups[g["name"]] = node
            steps.append(f"group {g['name']}")
        layers = {}
        for spec in job.get("layers", []):
            node = doc.createNode(spec["name"], "paintlayer")
            parent = groups.get(spec.get("group", ""), root)
            parent.addChildNode(node, None)
            img = _load_png_argb(spec["png"])
            node.setPixelData(_qimage_bytes(img), int(spec.get("x", 0)),
                              int(spec.get("y", 0)), img.width(), img.height())
            node.setVisible(bool(spec.get("visible", True)))
            layers[spec["name"]] = node
            steps.append(f"layer {spec['name']} ({img.width()}x{img.height()} "
                         f"@ {spec.get('x', 0)},{spec.get('y', 0)})")
        _marker("step: layers done")
        for mspec in job.get("masks", []):
            _marker(f"step: mask {mspec['name']} start")
            layer = layers[mspec["layer"]]
            img = _load_png_argb(mspec["png"])
            method = self._add_transparency_mask(doc, layer, mspec["name"], img,
                                                 int(mspec.get("x", 0)), int(mspec.get("y", 0)))
            steps.append(f"mask on {mspec['layer']}: {method}")
        if job.get("selection"):
            sel_spec = job["selection"]
            done = False
            # preferred: editable selection-mask node fed with the alpha PNG
            # (Selection.select(QImage) does not exist in this binding;
            # introspected signature is rect-only select(x,y,w,h,value))
            try:
                target = layers.get(sel_spec.get("layer", "")) or doc.activeNode()
                doc.setActiveNode(target)
                smask = doc.createSelectionMask(sel_spec.get("name", "knight_selection"))
                gray = _load_png_argb(sel_spec["png"]).convertToFormat(
                    QImage.Format.Format_Grayscale8)
                ptr = gray.bits()
                ptr.setsize(gray.sizeInBytes())
                smask.setPixelData(QByteArray(ptr.asstring()),
                                   int(sel_spec.get("x", 0)), int(sel_spec.get("y", 0)),
                                   gray.width(), gray.height())
                steps.append("selection mask created")
                done = True
            except Exception as exc:  # noqa: BLE001
                steps.append(f"selection mask skipped: {exc!r}")
            if not done:
                try:
                    from krita import Selection
                    img = _load_png_argb(sel_spec["png"])
                    sel = Selection()
                    sel.select(int(sel_spec.get("x", 0)), int(sel_spec.get("y", 0)),
                               img.width(), img.height(), 255)
                    doc.setSelection(sel)
                    steps.append("rect selection set")
                except Exception as exc:  # noqa: BLE001
                    steps.append(f"selection skipped: {exc!r}")
        _marker("step: masks done")
        doc.refreshProjection()
        _marker("step: refreshed")
        for espec in job.get("exports", []):
            self._export_node(doc, groups, layers, espec, steps)
        _marker("step: exports done")
        if job.get("save_kra"):
            doc.setFileName(job["save_kra"])
            _marker("step: save start")
            doc.save()
            _marker("step: save done")
            steps.append(f"saved {job['save_kra']}")
        doc.refreshProjection()
        return {"result_path": job.get("result_path", ""),
                "layers": sorted(layers),
                "groups": sorted(groups)}

    def _add_transparency_mask(self, doc, layer, name, img, x=0, y=0):
        """Create a transparency mask from an alpha PNG (API variants tried)."""
        errors = []
        # variant 1: createNode with the layer as parent context
        # Krita masks are single-channel: feed Grayscale8 bytes of the alpha
        # PNG (an ARGB payload here corrupts the mask and hangs doc.save()).
        gray = img.convertToFormat(QImage.Format.Format_Grayscale8)
        ptr = gray.bits()
        ptr.setsize(gray.sizeInBytes())
        gray_bytes = QByteArray(ptr.asstring())
        # Document.createTransparencyMask is the dedicated API (introspected
        # on Krita 5.3.5); argument order probed across variants.
        attempts = [
            lambda: (doc.setActiveNode(layer), doc.createTransparencyMask(name))[1],
            lambda: doc.createTransparencyMask(name),
        ]
        for i, attempt in enumerate(attempts):
            try:
                mask = attempt()
                if mask is None:
                    errors.append(f"variant{i}: returned None")
                    continue
                try:
                    mask.setName(name)
                except Exception:
                    pass
                if not os.environ.get("KNIGHT_KRITA_MASK_NOPPIXELS"):
                    mask.setPixelData(gray_bytes, x, y, img.width(), img.height())
                return f"createTransparencyMask variant{i}+gray8setPixelData"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"variant{i}: {exc!r}")
        raise RuntimeError("no transparency-mask API worked: " + "; ".join(errors))

    def _export_node(self, doc, groups, layers, espec, steps):
        target_name = espec.get("node", "__root__")
        node = doc.rootNode() if target_name == "__root__" else (
            layers.get(target_name) or groups.get(target_name))
        if node is None:
            raise ValueError(f"export node not found: {target_name}")
        only = espec.get("visible_only")
        hidden = []
        if only:
            for pool in (layers, groups):
                for n, nd in pool.items():
                    if n != only and nd.visible():
                        nd.setVisible(False)
                        hidden.append(nd)
            node.setVisible(True)
        try:
            img = _node_image(node, doc, full_canvas=bool(espec.get("full_canvas")))
            if not img.save(espec["path"]):
                raise RuntimeError(f"QImage.save failed: {espec['path']}")
            steps.append(f"export {target_name} -> {espec['path']}")
        finally:
            for nd in hidden:
                nd.setVisible(True)
