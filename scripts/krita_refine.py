"""Krita-integrated artwork refinement for KNIGHT Anime Studio.

Two halves, deliberately separated:

* **Plugin (Krita side)** — ``scripts/krita_plugin/knight_polish/`` is a
  properly registered pykrita extension.  Installed into Krita's user
  ``pykrita`` resource dir (see :func:`install_plugin`), it executes JSON
  jobs at startup when ``KNIGHT_KRITA_JOB`` points at a job file: builds
  layered documents (groups, paint layers from PNGs at canvas offsets),
  transparency masks, selections, per-node/composite PNG exports and .kra
  saves, then quits.  Krita is launched with *no file arguments* — artwork
  .py files must never be handed to Krita as documents (the 2026-12-21
  probe mistake this design replaces).
* **Cleanup (host side)** — deterministic numpy/OpenCV preparation that
  Krita consumes: foreign-pixel purge (e.g. skin-coloured pixels inside a
  hair layer), edge decontamination (alpha-edge RGB rebuilt from opaque
  interior paint, removing neighbour-colour bleed), 1-px anti-aliased alpha
  without interior feathering, and hair-lock separation by eroded-mask
  connected components with nearest-seed assignment.

Usage:
  python scripts/krita_refine.py --probe
  python scripts/krita_refine.py --install-plugin
  python scripts/krita_refine.py --run-job job.json
  python scripts/krita_refine.py --refine-layer tex.png --out outdir [--split-locks]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
PLUGIN_SRC = SCRIPTS / "krita_plugin"
PLUGIN_ID = "knight_polish"
sys.path.insert(0, str(SCRIPTS))


# ------------------------------------------------------------------ discovery
def find_krita() -> Path | None:
    env = os.environ.get("KRITA_EXE", "")
    cands = [Path(env)] if env else []
    cands += [
        Path(r"C:\Program Files\Krita (x64)\bin\krita.com"),
        Path(r"C:\Program Files\Krita (x64)\bin\krita.exe"),
        Path(r"C:\Program Files\Krita\bin\krita.com"),
        Path(r"C:\Program Files\Krita\bin\krita.exe"),
    ]
    for c in cands:
        if c and c.exists():
            return c
    return None


def krita_version(exe: Path) -> str:
    try:
        r = subprocess.run([str(exe), "--version"], capture_output=True,
                           text=True, timeout=30)
        return (r.stdout or r.stderr or "").strip().splitlines()[0]
    except Exception as exc:  # noqa: BLE001
        return f"<unavailable: {exc}>"


def plugin_dir(dest_root: Path | None = None) -> Path:
    root = dest_root or (Path(os.environ.get("APPDATA", "")) / "krita" / "pykrita")
    return Path(root)


def _kritarc_path() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "kritarc"


def enable_plugin_in_kritarc(enable: bool = True) -> dict:
    """Set [python] enable_knight_polish=true (Krita's plugin_importer mechanism).

    Without this key Krita silently does not load the extension.  The config
    is backed up first; Krita must not be running (it rewrites kritarc on exit).
    """
    rc = _kritarc_path()
    key = f"enable_{PLUGIN_ID}"
    value = "true" if enable else "false"
    if not rc.exists():
        return {"kritarc": str(rc), "exists": False}
    text = rc.read_text(encoding="utf-8", errors="ignore")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = rc.with_name(f"kritarc.pre_knight_polish_{stamp}")
    shutil.copy2(rc, bak)
    lines = text.splitlines()
    in_python, done = False, False
    out = []
    for line in lines:
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if in_python and not done:
                out.append(f"{key}={value}")
                done = True
            in_python = s.lower() == "[python]"
            out.append(line)
            continue
        if in_python and s.startswith(f"{key}="):
            out.append(f"{key}={value}")
            done = True
            continue
        out.append(line)
    if not done:
        if not in_python:
            out.append("[python]")
        out.append(f"{key}={value}")
    rc.write_text("\n".join(out) + "\n", encoding="utf-8")
    return {"kritarc": str(rc), "backup": str(bak), "enabled": enable}


def install_plugin(dest_root: Path | None = None, enable: bool = True) -> dict:
    """Install the knight_polish extension into Krita's user pykrita dir."""
    dest = plugin_dir(dest_root)
    dest.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    installed = []
    src_pkg = PLUGIN_SRC / PLUGIN_ID
    dst_pkg = dest / PLUGIN_ID
    if dst_pkg.exists():
        shutil.copytree(dst_pkg, dest / f"{PLUGIN_ID}.bak_{stamp}")
    shutil.copytree(src_pkg, dst_pkg, dirs_exist_ok=True)
    installed.append(str(dst_pkg))
    desktop_src = PLUGIN_SRC / f"kritapykrita_{PLUGIN_ID}.desktop"
    desktop_dst = dest / desktop_src.name
    if desktop_dst.exists():
        shutil.copy2(desktop_dst, dest / f"{desktop_src.name}.bak_{stamp}")
    shutil.copy2(desktop_src, desktop_dst)
    installed.append(str(desktop_dst))
    info = {"plugin_dir": str(dest), "installed": installed, "id": PLUGIN_ID}
    if enable and dest_root is None:
        info["kritarc"] = enable_plugin_in_kritarc(True)
    return info


def probe_krita() -> dict:
    exe = find_krita()
    dest = plugin_dir() / PLUGIN_ID
    return {"found": exe is not None, "exe": str(exe) if exe else "",
            "version": krita_version(exe) if exe else "",
            "plugin_installed": dest.exists(),
            "plugin_dir": str(dest),
            "launch_mode": "krita.com --nosplash (no file args); job via "
                           "KNIGHT_KRITA_JOB env var to registered plugin"}


# ------------------------------------------------------------------ job runner
def run_krita_job(job: dict, job_path: Path, timeout: int = 180) -> dict:
    """Execute a job with the installed plugin; returns the result dict."""
    exe = find_krita()
    if exe is None:
        return {"ok": False, "error": "krita not found"}
    if not (plugin_dir() / PLUGIN_ID).exists():
        install_plugin()
    else:
        enable_plugin_in_kritarc(True)  # ensure the loader actually loads it
    job_path = Path(job_path)
    job_path.parent.mkdir(parents=True, exist_ok=True)
    result_path = job_path.with_suffix(".result.json")
    job = dict(job)
    job["result_path"] = str(result_path)
    job_path.write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
    if result_path.exists():
        result_path.unlink()
    env = dict(os.environ)
    env["KNIGHT_KRITA_JOB"] = str(job_path)
    proc = subprocess.Popen([str(exe), "--nosplash"], env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + timeout
    try:
        # krita.com is a launcher: the real Krita process can outlive it, so
        # key completion off the result file, not the launcher's exit code.
        last_exit = None
        while time.time() < deadline:
            if result_path.exists():
                time.sleep(0.5)  # let the plugin finish writing
                break
            if proc.poll() is not None:
                if last_exit is None:
                    last_exit = time.time()
                elif time.time() - last_exit > 15:
                    break  # launcher gone and no result for 15s: plugin never ran
            time.sleep(1.0)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
    if result_path.exists():
        # written with ensure_ascii=False utf-8 by the plugin
        return json.loads(result_path.read_text(encoding="utf-8"))
    return {"ok": False, "error": "no result file (plugin did not run?)",
            "job": str(job_path),
            "hint": "is the plugin installed and enabled in Krita's Python plugin loader?"}


# ------------------------------------------------------------------ cleanup ops
def _warmth(rgba: np.ndarray) -> np.ndarray:
    return rgba[..., 0].astype(np.int16) - rgba[..., 2].astype(np.int16)


def purge_foreign(rgba: np.ndarray, warmth_thresh: int = 12,
                  min_alpha: int = 30, interior_only: bool = True,
                  protect_mask: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Remove pixels whose colour belongs to a neighbouring warm component.

    For silver hair (R-B ~ 0-6) skin pixels (R-B ~ 15-23) *inside* the layer
    alpha are foreign contamination from decomposition.  Edge pixels are
    excluded by default: strand-edge shading and hairline transparency are
    legitimately warm-ish, and purging them eats the silhouette (measured
    on Claymore front hair, 2026-12-21).  ``protect_mask`` (e.g. a face
    ellipse for layers that legitimately contain skin) is always honoured.
    """
    out = rgba.copy()
    foreign = (rgba[..., 3] > min_alpha) & (_warmth(rgba) > warmth_thresh)
    if interior_only:
        interior = cv2.erode((rgba[..., 3] > 200).astype(np.uint8),
                             np.ones((3, 3), np.uint8)).astype(bool)
        foreign &= interior
    if protect_mask is not None:
        foreign &= ~protect_mask
    out[foreign] = 0
    return out, {"foreign_px": int(foreign.sum()),
                 "foreign_frac": round(float(foreign.sum() / max(1, (rgba[..., 3] > 20).sum())), 4)}


def edge_decontaminate(rgba: np.ndarray, sigma: float = 2.0) -> tuple[np.ndarray, dict]:
    """Rebuild RGB on semi-transparent edge pixels from opaque interior paint.

    Decomposition edges carry bleed from adjacent components (skin tint on
    hair edges, background colour in strand edges).  Edge RGB is replaced by
    the alpha-weighted neighbourhood average of nearby opaque pixels;
    alpha itself is untouched.
    """
    out = rgba.copy()
    a = rgba[..., 3].astype(np.float32) / 255.0
    # only genuinely semi-transparent edge pixels, and only where enough
    # solid interior neighbours support the fill (den>0.25); otherwise the
    # original paint (often fine strand detail) is kept verbatim
    edge = (rgba[..., 3] > 0) & (rgba[..., 3] < 200)
    if not edge.any():
        return out, {"edge_px": 0, "changed_px": 0}
    solid = (a > 0.98).astype(np.float32)
    num = cv2.GaussianBlur(rgba[..., :3].astype(np.float32) * solid[..., None],
                           (0, 0), sigma)
    den = cv2.GaussianBlur(solid, (0, 0), sigma)
    fill = num / np.maximum(den[..., None], 1e-3)
    edge &= den > 0.25
    before = out[..., :3].astype(np.float32)
    out[..., :3] = np.where(edge[..., None], np.clip(fill, 0, 255).astype(np.uint8),
                            out[..., :3])
    changed = int((np.abs(out[..., :3].astype(np.float32) - before).max(axis=2) > 2).sum())
    return out, {"edge_px": int(edge.sum()), "changed_px": changed}


def aa_alpha(rgba: np.ndarray, sigma: float = 0.8) -> tuple[np.ndarray, dict]:
    """Anti-alias the alpha edge over ~1px without feathering the interior.

    Only pixels in the edge band (0<alpha<255 or immediately adjacent) take
    the blurred alpha; fully opaque interior and empty exterior are kept.
    """
    out = rgba.copy()
    a = rgba[..., 3].astype(np.float32)
    # only existing semi-transparent pixels: dilating into alpha==0 creates
    # isolated semi-transparent islands (measured speckle artifact)
    band = (a > 0) & (a < 255)
    blurred = cv2.GaussianBlur(a, (0, 0), sigma)
    new_a = np.where(band, blurred, a)
    out[..., 3] = np.clip(np.round(new_a), 0, 255).astype(np.uint8)
    return out, {"band_px": int(band.sum()),
                 "alpha_changed_px": int((out[..., 3] != rgba[..., 3]).sum())}


def split_locks(rgba: np.ndarray, min_area: int = 400, erode_px: int = 2):
    """Separate a hair layer into lock components (eroded-seed CC + assign).

    Seeds are connected components of the eroded alpha mask (bridges between
    touching locks break); every alpha pixel is then assigned to its nearest
    seed.  Returns ({name: RGBA}, report) with locks sorted by area.
    """
    alpha = rgba[..., 3]
    mask = alpha > 128
    if mask.sum() < min_area:
        return {}, {"locks": 0, "reason": "mask below min_area"}
    kernel = np.ones((erode_px * 2 + 1,) * 2, np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(eroded.astype(np.uint8), 8)
    seeds = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not seeds:
        return {}, {"locks": 0, "reason": "no seed above min_area after erosion"}
    from polish_core import nearest_indices
    seed_mask = eroded & np.isin(lbl, seeds)
    iy, ix = nearest_indices(seed_mask, mask)
    nearest_lbl = np.zeros(mask.shape, np.int32)
    ys, xs = np.where(mask)
    nearest_lbl[ys, xs] = lbl[iy, ix]
    locks, report = {}, []
    order = sorted(seeds, key=lambda i: -int(stats[i, cv2.CC_STAT_AREA]))
    for rank, s in enumerate(order, 1):
        m = mask & (nearest_lbl == s)
        tex = np.where(m[..., None], rgba, 0).astype(np.uint8)
        name = f"lock_{rank:02d}"
        locks[name] = tex
        ys, xs = np.where(m)
        report.append({"name": name, "pixels": int(m.sum()),
                       "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
    return locks, {"locks": len(report), "items": report}


def refine_layer(rgba: np.ndarray, warmth_thresh: int = 12,
                 split: bool = False, min_lock_area: int = 400,
                 aa: bool = False, protect_mask: np.ndarray | None = None,
                 lock_erode_px: int = 2) -> tuple[np.ndarray, dict]:
    """Host-side cleanup: purge foreign (interior) -> decontaminate edges.

    Alpha AA is opt-in: on wisp-heavy hair (large semi-transparent strand
    areas) blurred alpha raises garbage-RGB pixels into white speckles
    (measured on Claymore front hair 2026-12-21, gate rejected).  Enable it
    only for hard-edged components whose edges are genuinely aliased.
    """
    report: dict = {}
    out, rep = purge_foreign(rgba, warmth_thresh=warmth_thresh,
                             protect_mask=protect_mask)
    report["purge"] = rep
    out, rep = edge_decontaminate(out)
    report["decontaminate"] = rep
    if aa:
        out, rep = aa_alpha(out)
        report["aa_alpha"] = rep
    locks = None
    if split:
        locks, rep = split_locks(out, min_area=min_lock_area, erode_px=lock_erode_px)
        report["split_locks"] = rep
    return out, {"report": report, "locks": locks}


HAIR_NAME_HINTS = ("前髪", "後頭部", "後髪", "横髪")
FACE_NAME = "輪郭ベース"
FACIAL_PARTS = ("瞳孔R", "瞳孔L", "ハイライト1R", "ハイライト1L",
                "閉じ目R", "閉じ目L", "顎裏")


def build_validation_job(cid: str, out_dir: Path) -> dict:
    """Build a Krita inspection job for any character (no hardcoded coords).

    Layers are discovered from the bundle by semantic name patterns; boxes
    come from the bundle itself.  Groups: HAIR_ORIGINAL (all hair layers),
    FACE_CONTEXT (face + semantic facial parts when present).  Exports the
    composite and each hair layer; saves a .kra for manual correction.
    """
    from component_reconstruct import bundle_layers
    from k2d_bundle import read_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    layers = bundle_layers(model, payload)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs, exports = [], []
    def add(L, tag, group):
        png = out_dir / f"{tag}.png"
        Image.fromarray(L["tex"]).save(png)
        specs.append({"name": tag, "png": str(png), "x": int(L["x"]),
                      "y": int(L["y"]), "group": group, "visible": True})
    for L in layers:
        if any(h in L["name"] for h in HAIR_NAME_HINTS):
            tag = f"hair_{L['idx']:02d}"
            add(L, tag, "HAIR_ORIGINAL")
            exports.append({"node": tag, "path": str(out_dir / f"export_{tag}.png")})
    for L in layers:
        if L["name"] == FACE_NAME or L["name"] in FACIAL_PARTS:
            add(L, f"face_{L['idx']:02d}", "FACE_CONTEXT")
    exports.insert(0, {"node": "__root__", "path": str(out_dir / "composite.png"),
                       "full_canvas": True})
    return {
        "document": {"name": f"{cid}_polish_validation", "width": int(W), "height": int(H)},
        "groups": [{"name": "HAIR_ORIGINAL", "visible": True},
                   {"name": "FACE_CONTEXT", "visible": True}],
        "layers": specs,
        "exports": exports,
        "save_kra": str(out_dir / f"{cid}_polish_validation.kra"),
    }


# ------------------------------------------------------------------ CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--install-plugin", action="store_true")
    ap.add_argument("--run-job", default="", help="job JSON path")
    ap.add_argument("--refine-layer", default="", help="source component PNG")
    ap.add_argument("--out", default="", help="output dir for refined PNGs")
    ap.add_argument("--split-locks", action="store_true")
    ap.add_argument("--warmth-thresh", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.probe:
        info = probe_krita()
        print(json.dumps(info, indent=2, ensure_ascii=False) if a.json else
              f"krita: {info['version']} @ {info['exe']} plugin_installed={info['plugin_installed']}")
        return 0 if info["found"] else 1
    if a.install_plugin:
        info = install_plugin()
        print(json.dumps(info, indent=2) if a.json else f"installed -> {info['plugin_dir']}")
        return 0
    if a.run_job:
        job = json.loads(Path(a.run_job).read_text(encoding="utf-8"))
        result = run_krita_job(job, Path(a.run_job))
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("ok") else 2
    if a.refine_layer:
        rgba = np.asarray(Image.open(a.refine_layer).convert("RGBA"))
        refined, info = refine_layer(rgba, warmth_thresh=a.warmth_thresh,
                                     split=a.split_locks)
        outdir = Path(a.out or (str(Path(a.refine_layer).parent) + "_refined"))
        outdir.mkdir(parents=True, exist_ok=True)
        base = Path(a.refine_layer).stem
        Image.fromarray(refined).save(outdir / f"{base}_refined.png")
        if info["locks"]:
            lockdir = outdir / "locks"
            lockdir.mkdir(exist_ok=True)
            for name, tex in info["locks"].items():
                Image.fromarray(tex).save(lockdir / f"{name}.png")
        (outdir / "report.json").write_text(
            json.dumps(info["report"], indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(info["report"], indent=2, ensure_ascii=False) if a.json else
              f"[krita-refine] {base}: {info['report']} -> {outdir}")
        return 0
    ap.error("pass --probe, --install-plugin, --run-job or --refine-layer")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
