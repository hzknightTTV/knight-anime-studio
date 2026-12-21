"""Visual production sheets and an interactive review workspace per character.

Every character gets a self-contained review package under
outputs/studio/<id>/sheets/:

  index.html            interactive workspace (open in any browser):
                        zoom/pan, layer isolation, source overlay, side-by-side,
                        motion playback, component table with selected/rejected
                        candidates and a regenerate command per component.
  data.json             the manifest powering the workspace
  layers.json + layers/ bundle textures in canvas space (layer isolation)
  sheets/master.png     source | reconstruction | final render
  sheets/components.png every decomposed component, labelled, transparent bg
  sheets/facial.png     face/head/eyes/mouth/brows close-ups
  sheets/hair.png       hair layers + hidden-region reconstruction
  sheets/defects.png    source-vs-render diff, missing/extra regions, audit defects
  sheets/rig.png        bundle layer boxes, pivots, deform groups, limits
  sheets/performance.png run times, VRAM, phases (from metrics.json)
  sheets/motion_*.png   storyboards captured from the LIVE stage (browser)

The workspace never hides defects: audit defects, floor failures and
contaminated components are listed on the first panel, red-marked.

Usage:
  python scripts/production_sheets.py --id knight_operator_v6
  python scripts/production_sheets.py --id knight_operator_v6 --motion-dir <frames>
  python scripts/production_sheets.py --all
"""
import argparse
import base64
import hashlib
import html
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402
from render_k2d import render_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"


# ---------------------------------------------------------------- helpers
def load_rgba(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGBA")).copy()


def fit(im: Image.Image, w: int, h: int, upscale: bool = False, max_up: int = 8) -> Image.Image:
    im = im.convert("RGBA")
    if upscale and im.width < w and im.height < h and im.width > 0 and im.height > 0:
        k = min(max_up, w / im.width, h / im.height)
        if k > 1.05:
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))),
                           Image.Resampling.LANCZOS)
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    return im


_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\YuGothR.ttc"),
    Path(r"C:\Windows\Fonts\meiryo.ttc"),
    Path(r"C:\Windows\Fonts\msgothic.ttc"),
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
]


def label_font(size: int = 14):
    """A font that can render the Japanese layer names (PIL's default cannot)."""
    for p in _FONT_CANDIDATES:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap(text: str, font, max_width: int) -> list[str]:
    words = str(text).split(" ")
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if font.getlength(trial) <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    # hard-break very long single tokens (paths)
    out = []
    for ln in lines:
        while font.getlength(ln) > max_width and len(ln) > 4:
            cut = max(4, int(len(ln) * max_width / max(1, font.getlength(ln))))
            out.append(ln[:cut])
            ln = ln[cut:]
        out.append(ln)
    return out[:3]


def tile_sheet(entries, cols=4, tile=300, label_h=40, bg=(24, 24, 28, 255)):
    """entries: [(label, PIL image[, meta])] -> labelled contact sheet.

    Labels use a CJK-capable font and wrap; ``meta`` may carry
    ``{"hidden": True}`` to mark layers that are not part of the final
    appearance (internal atlases) with a dimmed image and a badge.
    """
    if not entries:
        return None
    norm = []
    for e in entries:
        label, im = e[0], e[1]
        meta = e[2] if len(e) > 2 else {}
        norm.append((label, im, meta))
    rows = (len(norm) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * (tile + 8) + 8, rows * (tile + label_h + 8) + 8), bg)
    draw = ImageDraw.Draw(sheet)
    font = label_font(14)
    badge_font = label_font(11)
    for i, (label, im, meta) in enumerate(norm):
        im = fit(im, tile, tile, upscale=bool(meta.get("upscale")), max_up=int(meta.get("max_up", 8)))
        cell_x = 8 + (i % cols) * (tile + 8)
        cell_y = 8 + (i // cols) * (tile + label_h + 8)
        x = cell_x + (tile - im.width) // 2
        y = cell_y + (tile - im.height) // 2
        checker = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
        cd = ImageDraw.Draw(checker)
        for yy in range(0, tile, 16):
            for xx in range(0, tile, 16):
                if (xx // 16 + yy // 16) % 2 == 0:
                    cd.rectangle([xx, yy, xx + 15, yy + 15], fill=(36, 36, 40, 255))
        sheet.alpha_composite(checker, (cell_x, cell_y))
        if meta.get("hidden"):
            im = im.copy()
            px = np.asarray(im).astype(np.float32)
            px[..., 3] *= 0.35
            im = Image.fromarray(px.astype(np.uint8))
        sheet.alpha_composite(im, (x, y))
        if meta.get("hidden"):
            draw.rectangle([cell_x, cell_y, cell_x + tile - 1, cell_y + tile - 1],
                           outline=(120, 90, 90, 255))
            draw.text((cell_x + 6, cell_y + 6), "HIDDEN / INTERNAL", font=badge_font,
                      fill=(255, 120, 120, 255))
        ty = cell_y + tile + 4
        for ln in _wrap(label, font, tile):
            draw.text((cell_x + 4, ty), ln, font=font, fill=(225, 225, 232, 255))
            ty += 16
    return sheet


def save(im: Image.Image | None, path: Path) -> str | None:
    if im is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)
    return str(path)


def png_b64(im: Image.Image, max_side: int = 1400) -> str:
    im = im.convert("RGBA")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


REGIONS = [("face", 0.0, 0.22), ("torso", 0.22, 0.55), ("legs", 0.55, 1.0)]


def display_version(cid: str) -> str | None:
    """Canonical display version (V1..V5) for an internal character id."""
    try:
        import naming_registry as nr
        r = nr.resolve(cid)
        if r and str(r.get("artworkVersion", "")).startswith("v"):
            return r["artworkVersion"].upper()
    except Exception:
        pass
    try:
        doc = json.loads((LAB / "reports" / "visual-baselines.json").read_text(encoding="utf-8"))
        vm = doc.get("version_map") or {}
        return next((k for k, v in vm.items() if v == cid and not k.endswith("note")), None)
    except (OSError, ValueError):
        return None


def region_metrics(src: np.ndarray, rend: np.ndarray) -> dict:
    W, H = rend.shape[1], rend.shape[0]
    s = np.asarray(Image.fromarray(src).resize((W, H), Image.Resampling.LANCZOS),
                   dtype=np.float32)
    r = rend.astype(np.float32)
    sa, ra = s[..., 3] > 20, r[..., 3] > 20
    iou = float((sa & ra).sum() / max(1, (sa | ra).sum()))
    ys, _ = np.where(sa | ra)
    y0, y1 = (int(ys.min()), int(ys.max())) if len(ys) else (0, H - 1)
    ch = max(1, y1 - y0)
    regions = {}
    for name, f0, f1 in REGIONS:
        ry0, ry1 = int(y0 + ch * f0), int(y0 + ch * f1)
        sm, rm = sa[ry0:ry1], ra[ry0:ry1]
        cov = float((rm & sm).sum() / max(1, int(sm.sum())))
        both = sm & rm
        mae = float(np.abs(s[ry0:ry1, :, :3][both] - r[ry0:ry1, :, :3][both]).mean()) \
            if both.sum() else 255.0
        regions[name] = {"coverage": round(cov, 4), "mae": round(mae, 2)}
    return {"iou": round(iou, 4), "regions": regions}


# ---------------------------------------------------------------- collection
def collect(cid: str) -> dict:
    char = OUT / cid
    sheets = char / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    mp = STUDIO / cid / "character.json"
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    demo = manifest.get("source") == "forge-demo"
    doc = {"id": cid, "display": display_version(cid),
           "when": time.strftime("%Y-%m-%d %H:%M:%S"),
           "source": manifest.get("source") or "studio",
           "demo": demo,
           "inferred": manifest.get("inferred") or [],
           "unavailable": manifest.get("unavailable") or [],
           "manifest": {k: manifest.get(k) for k in
                        ("title", "art", "prep", "decompose", "rig", "stage")},
           "history": (manifest.get("history") or [])[-12:],
           "sheets": {}, "layers": [], "components": {}, "audit": None,
           "metrics": None, "performance": None, "motion": []}
    rgba = char / "rgba.png"
    if not rgba.exists():
        doc["error"] = "no rgba.png"
        return doc
    src = load_rgba(rgba)
    k2d_path = Path((manifest.get("rig") or {}).get("k2d") or char / f"{cid}.k2d")
    doc["active_bundle"] = str(k2d_path)
    doc["bundle_sha"] = (manifest.get("rig") or {}).get("sha256")
    canvas = None
    model = None
    payload = None
    if k2d_path.exists():
        raw, jl, model = read_bundle(k2d_path)
        payload = raw[8 + jl:]
        _rest_hide = {"閉じ目R", "閉じ目L", "口P2L_0", "口P2L_1", "口P2L_2", "口P2L_3"}
        canvas, _, _ = render_bundle(k2d_path, hide_names=_rest_hide)
    W, H = (model.get("size") if model else [src.shape[1], src.shape[0]]) or [src.shape[1], src.shape[0]]

    # ---- layers in canvas space (layer isolation)
    layers_entries = []
    layer_dir = sheets / "layers"
    if model:
        for i, L in enumerate(model["layers"]):
            try:
                tex = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
            except Exception:
                continue
            full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            full.paste(tex, (int(L["x"]), int(L["y"])))
            fp = layer_dir / f"{i:02d}.png"
            fp.parent.mkdir(parents=True, exist_ok=True)
            full.save(fp)
            layers_entries.append({"idx": i, "name": L.get("name"), "path": L.get("path"),
                                   "box": [L["x"], L["y"], L["w"], L["h"]],
                                   "hidden": bool(L.get("hidden")),
                                   "file": f"layers/{i:02d}.png"})
            doc["layers"].append(layers_entries[-1])
        (sheets / "layers.json").write_text(json.dumps(layers_entries, ensure_ascii=False),
                                           encoding="utf-8")

    rend = (canvas * 255).astype(np.uint8) if canvas is not None else np.zeros_like(src)
    if model and not demo:
        doc["metrics"] = region_metrics(src, rend)

    # ---- master sheet: source | reconstruction | render
    recon = char / "full" / cid / "reconstruction.png"
    tiles = [("derived composite (inferred)" if demo else "source artwork",
              Image.fromarray(src))]
    if recon.exists():
        tiles.append(("decomposition reconstruction", Image.open(recon).convert("RGBA")))
    if canvas is not None:
        tiles.append(("rigged bundle render (rest)", Image.fromarray(rend)))
    master = tile_sheet(tiles, cols=3, tile=560)
    doc["sheets"]["master"] = save(master, sheets / "master.png")

    # ---- components contact sheet
    comp_entries = []
    for label in ("full", "head"):
        d = char / label / cid
        if not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            if p.name.endswith(("_depth.png", ".orig")) or p.name in (
                    "reconstruction.png", "src_img.png", "src_head.png"):
                continue
            comp_entries.append((f"{label}: {p.stem}", Image.open(p).convert("RGBA")))
    if demo and model and payload is not None:
        # reference bundles have no decomposed layer folders: every packed layer
        # is shown as-is (hidden/atlas layers are badged by tile_sheet)
        for L in model["layers"]:
            try:
                tex = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
            except Exception:
                continue
            comp_entries.append((f"bundle: {L.get('name')}", tex,
                                 {"hidden": bool(L.get("hidden"))}))
    doc["sheets"]["components"] = save(tile_sheet(comp_entries, cols=4, tile=280),
                                      sheets / "components.png")

    # ---- facial sheet (close-ups)
    face_tiles = []
    hx = None
    if model:
        for L in model["layers"]:
            if L.get("name") == "輪郭ベース":
                hx = (int(L["x"]) + L["w"] // 2, int(L["y"]) + L["h"] // 2)
    if hx is None:
        hx = (W // 2, H // 4)
    fb_h = next((L["h"] for L in (model or {}).get("layers", []) if L.get("name") == "輪郭ベース"), 200)
    half = max(80, int(fb_h * 1.7))
    box = (max(0, hx[0] - half), max(0, hx[1] - half), min(W, hx[0] + half), min(H, hx[1] + half))
    if canvas is not None:
        face_tiles.append(("render face", Image.fromarray(rend).crop(box)))
    face_tiles.append(("source face", Image.fromarray(src).resize((W, H)).crop(box)))
    for L in (model or {}).get("layers", []):
        if (L.get("name") in ("輪郭ベース", "頬", "鼻", "白目R", "白目L", "瞳ベースR", "瞳ベースL",
                             "瞳孔R", "瞳孔L", "ハイライト1R", "ハイライト1L",
                             "上まぶた肌R", "上まぶた肌L",
                             "上まつ毛R", "上まつ毛L", "下まつ毛R", "下まつ毛L", "閉じ目R", "閉じ目L",
                             "眉R", "眉L", "口P2L_0")
                or "P2L" in (L.get("name") or "")):
            try:
                tex = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
                label = str(L["name"])
                if "P2L" in label:
                    label += " (mouth atlas)"
                bb = tex.getbbox()
                if bb:
                    tex = tex.crop(bb)
                face_tiles.append((label, tex, {"hidden": bool(L.get("hidden")),
                                                "upscale": True, "max_up": 10}))
            except Exception:
                pass
    doc["sheets"]["facial"] = save(tile_sheet(face_tiles, cols=4, tile=300),
                                  sheets / "facial.png")

    # ---- hair sheet: hair bundle textures + hidden reconstruction
    hair_entries = []
    for L in (model or {}).get("layers", []):
        if L.get("name") in ("後頭部", "後髪右束", "後髪左束", "前髪"):
            try:
                tex = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
                hair_entries.append((f"bundle: {L['name']}", tex,
                                     {"hidden": bool(L.get("hidden"))}))
            except Exception:
                pass
    for label in ("full", "head"):
        for n in ("back hair.png", "front hair.png"):
            p = char / label / cid / n
            if p.exists():
                hair_entries.append((f"{label}: {n}", Image.open(p).convert("RGBA")))
    doc["sheets"]["hair"] = save(tile_sheet(hair_entries, cols=4, tile=320),
                                sheets / "hair.png")

    # ---- defect sheet: source vs render diff + audit
    if canvas is not None:
        diff = np.zeros((H, W, 4), np.uint8)
        s2 = np.asarray(Image.fromarray(src).resize((W, H), Image.Resampling.LANCZOS))
        sa, ra = s2[..., 3] > 20, rend[..., 3] > 20
        diff[sa & ~ra] = [255, 60, 60, 255]     # missing
        diff[ra & ~sa] = [60, 255, 120, 255]    # extra
        diff[sa & ra] = s2[sa & ra] // 3
        defects = tile_sheet([("missing=red extra=green", Image.fromarray(diff)),
                              ("source", Image.fromarray(s2)),
                              ("render", Image.fromarray(rend))], cols=3, tile=560)
        doc["sheets"]["defects"] = save(defects, sheets / "defects.png")

    # ---- bundle audit (reuse the hybrid engine's audit)
    try:
        import hybrid_engine as he
        doc["audit"] = he.audit_bundle(k2d_path, char, cid) if k2d_path.exists() else None
    except Exception as exc:
        doc["audit"] = {"defects": [f"audit unavailable: {exc}"], "checks": {}}

    # ---- rig sheet: layer boxes drawn over the source
    if model:
        rig = Image.fromarray(src).resize((W, H)).convert("RGBA")
        dr = ImageDraw.Draw(rig)
        for L in model["layers"]:
            if L.get("hidden"):
                continue
            x, y, w, h = int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])
            dr.rectangle([x, y, x + w, y + h], outline=(0, 220, 255, 160))
            dr.text((x + 2, y + 1), str(L.get("name"))[:14], fill=(255, 255, 0, 255))
        dr.line([0, int(model.get("waistY") or 0), W, int(model.get("waistY") or 0)],
                fill=(255, 0, 255, 255), width=3)
        doc["sheets"]["rig"] = save(rig, sheets / "rig.png")

    # ---- performance sheet
    perf = {"decompose_sec": ((manifest.get("decompose") or {}).get("total_sec")),
            "decompose_profile": ((manifest.get("decompose") or {}).get("profile")),
            "structure_opt": ((manifest.get("decompose") or {}).get("structure_opt")),
            "device": ((manifest.get("decompose") or {}).get("device"))}
    mp = char / "metrics.json"
    if mp.exists():
        try:
            mm = json.loads(mp.read_text(encoding="utf-8"))
            perf["phases"] = {k: {"sec": v.get("sec"),
                                  "peak_reserved_gb": v.get("peak_reserved_gb")}
                              for k, v in (mm.get("phases") or {}).items()}
            perf["resolution"] = mm.get("resolution")
            perf["steps"] = [mm.get("steps"), mm.get("head_steps")]
            doc["metrics_decompose"] = mm
        except Exception:
            pass
    doc["performance"] = perf
    perf_img = Image.new("RGBA", (900, 60 + 26 * (len(perf) + 3)), (16, 16, 20, 255))
    pd = ImageDraw.Draw(perf_img)
    pd.text((12, 10), f"performance - {cid}", fill=(240, 240, 245, 255))
    yy = 40
    for k, v in perf.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                pd.text((24, yy), f"{k}/{kk}: {vv}", fill=(190, 190, 200, 255))
                yy += 22
        else:
            pd.text((24, yy), f"{k}: {v}", fill=(190, 190, 200, 255))
            yy += 22
    doc["sheets"]["performance"] = save(perf_img, sheets / "performance.png")

    # ---- hybrid report (component selection / evolution)
    hy = sorted((char / "hybrid").glob("hybrid_report_*.json")) if (char / "hybrid").exists() else []
    if hy:
        try:
            rep = json.loads(hy[-1].read_text(encoding="utf-8"))
            doc["hybrid"] = {"report": hy[-1].name, "cache_hit": rep.get("cache_hit"),
                             "current": rep.get("current"),
                             "staged_metrics": rep.get("staged_metrics"),
                             "gate_problems": rep.get("gate_problems"),
                             "changed": rep.get("changed"),
                             "components": {k: {"winner": v.get("winner"),
                                                "as_is": v.get("as_is_score"),
                                                "winner_score": v.get("winner_score"),
                                                "contamination": v.get("contamination"),
                                                "candidates": {t: s.get("score") for t, s in
                                                               (v.get("candidates") or {}).items()}}
                                            for k, v in (rep.get("components") or {}).items()}}
        except Exception as exc:
            doc["hybrid"] = {"error": f"hybrid report unreadable: {exc}"}

    # ---- motion frames captured from the live stage (browser)
    motion_dir = char / "motion"
    if motion_dir.exists():
        for p in sorted(motion_dir.glob("*.png")):
            state = p.stem.split("_")[0]
            doc["motion"].append({"state": state, "file": str(p.relative_to(sheets)) if
                                  p.is_relative_to(sheets) else str(p),
                                  "label": p.stem})
        sheets_motion = tile_sheet(
            [(p.stem, Image.open(p)) for p in sorted(motion_dir.glob("*.png"))],
            cols=6, tile=260)
        doc["sheets"]["motion"] = save(sheets_motion, sheets / "motion.png")

    (sheets / "data.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    (sheets / "index.html").write_text(render_html(doc), encoding="utf-8")
    return doc


# ---------------------------------------------------------------- workspace
HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Anime Studio review - __ID__</title>
<style>
:root{--bg:#0e0e12;--panel:#17171e;--panel2:#1f1f28;--line:#2c2c38;--txt:#e6e6ee;--dim:#9a9aa8;--acc:#ff3d6e;--ok:#39d98a;--warn:#ffb454}
*{box-sizing:border-box}html,body{max-width:100%;overflow-x:hidden}body{margin:0;background:var(--bg);color:var(--txt);font:13px/1.45 "Segoe UI",system-ui,sans-serif}
main,section,.panel,.card,.grid,.cmp-grid,.live-grid,iframe,img{max-width:100%;min-width:0}
img{cursor:zoom-in}
#k2d-lb{display:none;position:fixed;inset:0;z-index:9999;background:rgba(8,8,12,.92);align-items:center;justify-content:center;flex-direction:column;gap:10px;padding:24px;cursor:default}
#k2d-lb.open{display:flex}
#k2d-lb img{max-width:94vw;max-height:84vh;object-fit:contain;border:1px solid var(--line);border-radius:8px;background:repeating-conic-gradient(#1f1f28 0% 25%,#14141b 0% 50%) 50%/20px 20px;cursor:default}
#k2d-lb .lb-cap{color:var(--dim);font-size:12px}
header{display:flex;align-items:center;gap:14px;padding:10px 16px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#121218;z-index:20}
h1{font-size:15px;margin:0;font-weight:600}
.badge{font-size:11px;padding:2px 8px;border-radius:99px;border:1px solid var(--line);color:var(--dim)}
.badge.bad{border-color:var(--acc);color:var(--acc)}
.badge.good{border-color:var(--ok);color:var(--ok)}
nav{display:flex;gap:4px;flex-wrap:wrap;padding:8px 16px;border-bottom:1px solid var(--line);position:sticky;top:47px;background:#121218;z-index:19}
nav button{background:var(--panel);border:1px solid var(--line);color:var(--txt);padding:5px 12px;border-radius:8px;cursor:pointer}
nav button.on{background:var(--acc);border-color:var(--acc);color:#fff}
main{padding:16px;display:grid;gap:16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px;display:none}
.panel.on{display:block}
.panel h2{font-size:13px;margin:0 0 10px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em}
.viewer{position:relative;overflow:hidden;background:#0a0a0e;border:1px solid var(--line);border-radius:10px;height:64vh;cursor:grab}
.viewer canvas{position:absolute;inset:0;width:100%;height:100%}
.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
.toolbar label{color:var(--dim);font-size:12px}
input[type=range]{accent-color:var(--acc)}
table{border-collapse:collapse;width:100%;font-size:12px}
td,th{border-bottom:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{color:var(--dim);font-weight:500}
code{background:#0a0a0e;border:1px solid var(--line);padding:1px 6px;border-radius:6px;font-size:11px}
.bad{color:var(--acc)}.good{color:var(--ok)}.warn{color:var(--warn)}
.layerlist{max-height:44vh;overflow:auto;border:1px solid var(--line);border-radius:8px}
.layerlist div{display:flex;gap:8px;padding:3px 8px;border-bottom:1px solid #222}
.layerlist div:hover{background:var(--panel2)}
.sbs{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.sbs figure{margin:0}.sbs img{width:100%;border:1px solid var(--line);border-radius:8px;background:#0a0a0e}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}
.grid figure{margin:0;background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:8px}
.grid img{width:100%;background:#0a0a0e;border-radius:6px}
figcaption{font-size:11px;color:var(--dim);margin-top:4px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.kpi{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px}
.kpi div{background:var(--panel2);border:1px solid var(--line);border-radius:10px;padding:10px}
.kpi b{display:block;font-size:20px}.kpi span{color:var(--dim);font-size:11px}
.sheetimg{width:100%;border:1px solid var(--line);border-radius:10px;background:#0a0a0e}
.playbar{display:flex;gap:8px;align-items:center;margin-top:8px}
button.chip{background:var(--panel2);border:1px solid var(--line);color:var(--txt);border-radius:8px;padding:4px 10px;cursor:pointer}
button.chip.on{background:var(--acc);border-color:var(--acc)}
/* --- review workspace upgrades --- */
#k2d-lb{overflow:hidden}
#k2d-lb .lb-stage{position:relative;width:100%;flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden}
#k2d-lb img#k2d-lb-img{transform-origin:0 0;transition:none;cursor:grab;max-width:none;max-height:none;image-rendering:auto}
#k2d-lb .lb-zoom{color:var(--dim);font-size:11px}
.viewer:fullscreen,.fullscreen-target:fullscreen{height:100vh!important;border-radius:0!important;background:#08080c!important}
.cmp-split{position:absolute;top:0;bottom:0;width:14px;margin-left:-7px;cursor:ew-resize;z-index:5}
.cmp-split::after{content:"";position:absolute;left:6px;top:0;bottom:0;width:2px;background:#ff3d6e;box-shadow:0 0 6px #ff3d6e}
.fsbtn{position:absolute;right:8px;top:8px;z-index:6;background:#17171ecc;border:1px solid var(--line);color:var(--txt);border-radius:6px;padding:2px 8px;cursor:pointer;font-size:13px}
.annot{background:var(--panel2);border:1px dashed #4a4a5a;border-radius:10px;padding:10px;margin-top:10px;display:grid;gap:8px}
.annot textarea{width:100%;min-height:54px;background:#0a0a0e;color:var(--txt);border:1px solid var(--line);border-radius:8px;padding:6px;font:12px/1.4 "Segoe UI",system-ui,sans-serif}
.annot .meta{color:var(--dim);font-size:11px;display:flex;gap:14px;flex-wrap:wrap}
.annot-row{border-bottom:1px solid var(--line);padding:8px 0;display:grid;grid-template-columns:120px 1fr;gap:10px;align-items:start}
.annot-row img{width:120px;border:1px solid var(--line);border-radius:6px;background:#0a0a0e}
@media (max-width: 900px){
  header{flex-wrap:wrap;gap:8px}
  nav{top:auto;position:static}
  .sbs,.cmp-grid,.live-grid{grid-template-columns:1fr!important}
  .grid{grid-template-columns:repeat(auto-fill,minmax(160px,1fr))}
  #panel-components > div[style*="grid-template-columns"]{grid-template-columns:1fr!important}
  iframe{height:420px!important}
  .viewer{height:52vh}
}
</style></head><body>
<header><h1>KNIGHT Anime Studio - review workspace</h1><img id="char-thumb" alt="" style="height:34px;width:34px;object-fit:cover;border-radius:8px;border:1px solid #2c2c38;background:#0a0a0e"><select id="char-switch" title="switch character" style="background:#1f1f28;color:#e6e6ee;border:1px solid #2c2c38;border-radius:8px;padding:4px 8px"><option>loading...</option></select><select id="version-switch" title="inspect a stored version" style="background:#1f1f28;color:#e6e6ee;border:1px solid #2c2c38;border-radius:8px;padding:4px 8px"><option value="">current</option></select><span class="badge">__ID____DISPLAY__</span>__STATUS__</header>
<nav id="nav"></nav>
<main id="main"></main>
<script>
const D = __DATA__;
const TABS = [["overview","Overview"],["master","Master"],["components","Components"],["facial","Facial"],["hair","Hair"],["rig","Rig"],["defects","Defects"],["hybrid","Evolution"],["polish","Polish"],["compare","Compare"],["workflow","Workflow"],["motion","Motion"],["cinematic","Cinematic"],["performance","Performance"]];
let sheetCache = {};
function esc(s){return String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));}
function img(src, cls){return src?`<img class="${cls||''}" src="${src}">`:`<div style="color:#666;padding:30px;text-align:center">no image</div>`;}
function loadSheet(p){return new Promise(res=>{ if(!p) return res(null); const i=new Image(); i.onload=()=>res(i); i.onerror=()=>res(null); i.src=p; });}

// ---------- interactive viewer (zoom / pan / overlay) ----------
function viewer(el, layers, opts={}){
  const cv=document.createElement("canvas"); el.appendChild(cv);
  const ctx=cv.getContext("2d");
  let scale=1, ox=0, oy=0, dragging=false, lx=0, ly=0, imgs=[];
  function resize(){ const r=el.getBoundingClientRect(); cv.width=r.width*devicePixelRatio; cv.height=r.height*devicePixelRatio; draw(); }
  let overlay = null; // when set: draw layers[0] over layers[1] with this alpha
  function draw(){
    ctx.setTransform(1,0,0,1,0,0); ctx.clearRect(0,0,cv.width,cv.height);
    const W=imgs[0]?imgs[0].width:1024, H=imgs[0]?imgs[0].height:1024;
    const fitS=Math.min(cv.width/W, cv.height/H)*0.96;
    ctx.setTransform(fitS*scale,0,0,fitS*scale, ox+cv.width/2-W*fitS*scale/2, oy+cv.height/2-H*fitS*scale/2);
    if (overlay!==null && imgs[1]) { ctx.drawImage(imgs[1],0,0); ctx.globalAlpha=overlay; ctx.drawImage(imgs[0],0,0); ctx.globalAlpha=1; return; }
    imgs.forEach((im)=>{ if(im) ctx.drawImage(im,0,0); });
  }
  el.addEventListener("wheel",e=>{e.preventDefault(); scale*=e.deltaY<0?1.12:0.9; scale=Math.max(0.3,Math.min(12,scale)); draw();},{passive:false});
  el.addEventListener("pointerdown",e=>{dragging=true;lx=e.clientX;ly=e.clientY;el.style.cursor="grabbing";});
  window.addEventListener("pointerup",()=>{dragging=false;el.style.cursor="grab";});
  el.addEventListener("pointermove",e=>{ if(!dragging)return; ox+=e.clientX-lx; oy+=e.clientY-ly; lx=e.clientX; ly=e.clientY; draw(); });
  (async()=>{ imgs = await Promise.all(layers.map(loadSheet)); resize(); })();
  window.addEventListener("resize",resize);
  // panels are display:none until their tab opens: size on first visibility
  if (window.ResizeObserver) new ResizeObserver(()=>{ if(el.getBoundingClientRect().width>0) resize(); }).observe(el);
  return {setLayers:async(ls)=>{ imgs=(await Promise.all(ls.map(loadSheet))).filter(Boolean); resize(); },
          setOverlay:(a)=>{ overlay=a; draw(); }};
}

// ---------- tabs ----------
const nav=document.getElementById("nav"), main=document.getElementById("main");
let current="overview";
TABS.forEach(([id,label])=>{ const b=document.createElement("button"); b.textContent=label; b.onclick=()=>show(id); b.dataset.tab=id; nav.appendChild(b); });
const onShow = {};
function show(id){
  current=id;
  document.querySelectorAll("nav button").forEach(b=>b.classList.toggle("on",b.dataset.tab===id));
  document.querySelectorAll(".panel").forEach(p=>p.classList.toggle("on",p.id==="panel-"+id));
  if(onShow[id]) onShow[id]();
}
function panel(id, html){ const d=document.createElement("section"); d.className="panel"; d.id="panel-"+id; d.innerHTML=html; main.appendChild(d); return d; }

// ---------- overview ----------
const m = D.metrics || {};
const auditDefects = (D.audit && D.audit.defects) || [];
const gate = (D.hybrid && D.hybrid.gate_problems) || [];
const p0 = panel("overview", `
  <h2>character state</h2>
  <div class="kpi">
    <div><b class="${m.iou>=0.975?'good':'bad'}">${m.iou??"-"}</b><span>silhouette IoU vs source</span></div>
    <div><b class="${(m.regions?.face?.mae??99)<=8.82?'good':'bad'}">${m.regions?.face?.mae??"-"}</b><span>face color MAE</span></div>
    <div><b>${m.regions?.legs?.coverage??"-"}</b><span>legs coverage</span></div>
    <div><b class="${auditDefects.length?'bad':'good'}">${auditDefects.length}</b><span>audit defects</span></div>
    <div><b class="${gate.length?'bad':'good'}">${gate.length}</b><span>gate problems</span></div>
  </div>
  <h2 style="margin-top:16px">defects that must not be hidden</h2>
  ${auditDefects.length||gate.length?`<ul>${[...auditDefects,...gate].map(d=>`<li class="bad">${esc(d)}</li>`).join("")}</ul>`:`<p class="good">no audit or gate defects recorded</p>`}
  <h2 style="margin-top:16px">manifest</h2>
  <table>${Object.entries(D.manifest||{}).map(([k,v])=>`<tr><th>${esc(k)}</th><td><code>${esc(JSON.stringify(v)?.slice(0,300))}</code></td></tr>`).join("")}</table>
  ${D.demo?`<h2 style="margin-top:16px">reference inspection</h2>
    <p class="warn">This workspace is derived from a Forge demo bundle for comparison. It is not a decomposition of this character.</p>
    <p><b>Inferred:</b> ${esc((D.inferred||[]).join("; ")||"-")}</p>
    <p><b>Unavailable:</b> ${esc((D.unavailable||[]).join("; ")||"-")}</p>`:""}
  <h2 style="margin-top:16px">history</h2>
  <table>${(D.history||[]).map(h=>`<tr><td>${esc(h.when)}</td><td>${esc(h.stage)}</td><td>${esc(h.note||h.sha256||h.cache||"")}</td></tr>`).join("")}</table>
`);

// ---------- master ----------
panel("master", `<h2>master sheet - source, reconstruction, final render</h2>${img(D.sheets.master,"sheetimg")}
  <h2 style="margin-top:14px">interactive - scroll to zoom, drag to pan</h2><div class="viewer" id="v-master"></div>
  <div class="toolbar"><label>source overlay <input id="ovl" type="range" min="0" max="100" value="0"></label><button class="chip" id="sbs">side by side</button></div>
  <div class="sbs" id="sbsbox" style="display:none"><figure>${img(D.src)}<figcaption>source artwork</figcaption></figure><figure>${img(D.render)}<figcaption>final render</figcaption></figure></div>`);
const vMaster = viewer(document.getElementById("v-master"), [D.src, D.render]);
document.getElementById("ovl").oninput = (e)=>{ const v=+e.target.value/100;
  if (v===0) vMaster.setOverlay(null); else vMaster.setOverlay(v); };
document.getElementById("sbs").onclick = ()=>{ const b=document.getElementById("sbsbox");
  b.style.display = b.style.display==="none" ? "block":"none"; };

// ---------- components ----------
const layers = D.layers || [];
const comp = panel("components", `<h2>every decomposed component - toggle to isolate, click to inspect</h2>
  <div style="display:grid;grid-template-columns:340px 1fr;gap:12px">
    <div><div class="toolbar"><button class="chip" id="all-on">all</button><button class="chip" id="all-off">none</button><button class="chip" id="reset">reset</button></div>
    <div class="layerlist" id="layerlist"></div></div>
    <div><div class="viewer" id="v-comp"></div>
    <p style="color:var(--dim)">Selected layer preview below. Isolated texture plus its box on the character.</p>
    <div class="grid" id="isolated"></div></div>
  </div>`);
const ll = comp.querySelector("#layerlist");
let on = new Set(layers.map(l=>l.idx));
layers.forEach(L=>{ const d=document.createElement("div");
  d.innerHTML=`<input type="checkbox" checked data-i="${L.idx}"><span style="flex:1;cursor:pointer">${esc(L.name)}</span><span style="color:#666">${esc(L.path)}</span>`;
  d.querySelector("span").onclick=()=>isolate(L);
  d.querySelector("input").onchange=e=>{ e.target.checked?on.add(L.idx):on.delete(L.idx); renderComp(); };
  ll.appendChild(d); });
function isolate(L){ const iso=comp.querySelector("#isolated");
  const isHair = /髪|hair/i.test((L.name||"") + " " + (L.path||""));
  iso.innerHTML=`<figure><img src="${L.file}"><figcaption>${esc(L.name)} - box ${L.box.join(",")}</figcaption></figure>
    <div class="toolbar">
      <button class="chip" data-act="krita">open in Krita</button>
      <button class="chip" data-act="invokeai">send to InvokeAI</button>
      ${isHair?`<button class="chip" data-act="hair">repair hair (full-hybrid)</button>`:""}
      <button class="chip" data-act="inspect">inspect hair</button>
    </div><div id="iso-state" style="color:var(--dim);font-size:11px"></div>
    <div class="annot">
      <div class="meta"><span>character <b>${esc(D.id)}</b></span><span>bundle <code>${esc(D.bundle_sha||"-")}</code></span>
        <span>version <b>${esc(document.getElementById("version-switch")?.value||"current")}</b></span>
        <span>layer <b>${esc(L.name)}</b></span><span>box <code>${esc((L.box||[]).join(","))}</code></span></div>
      <textarea id="annot-note" placeholder="describe the defect: what is wrong, where, expected appearance ..."></textarea>
      <div class="toolbar"><button class="chip" id="annot-save">save defect annotation</button>
        <button class="chip" id="annot-goto">open Defects tab</button>
        <span id="annot-state" style="color:var(--dim);font-size:11px"></span></div>
    </div>`;
  iso.querySelector("#annot-goto").onclick=()=>document.querySelector('[data-tab=defects]')?.click();
  iso.querySelector("#annot-save").onclick=async()=>{
    const st=iso.querySelector("#annot-state"); st.textContent="saving ...";
    let shot=""; try { const im=await loadSheet(L.file); if(im){ const c=document.createElement("canvas"); c.width=im.width; c.height=im.height;
      c.getContext("2d").drawImage(im,0,0); shot=c.toDataURL("image/png"); } } catch(e){}
    try {
      const r=await pfetch("/api/annotate",{id:D.id,display:D.display||"",bundle:D.bundle_sha||"",
        version:document.getElementById("version-switch")?.value||"current",kind:"defect",
        layer:L.name,box:L.box,note:iso.querySelector("#annot-note").value,screenshot:shot});
      st.textContent=`saved annotation #${r.count}${r.item.screenshot?" with screenshot":""}`;
      iso.querySelector("#annot-note").value="";
    } catch(e){ st.textContent="workspace server unavailable - start scripts/workspace_server.py --port 8801"; }
  };
  iso.querySelectorAll("button[data-act]").forEach(b=>b.onclick=async()=>{
    const st=iso.querySelector("#iso-state"); st.textContent=b.dataset.act+" ...";
    try {
      if(b.dataset.act==="krita"||b.dataset.act==="invokeai"){
        const r=await pfetch("/api/open",{id:D.id,editor:b.dataset.act,file:"sheets/"+L.file});
        st.textContent=r.ok?("opened: "+(r.file||r.image_name||"")):("failed: "+r.error);
      } else {
        const kind=b.dataset.act==="hair"?"hair":"inspect";
        const r=await pfetch("/api/regenerate",{id:D.id,kind:kind,mode:"full-hybrid",max_side:1440});
        st.textContent=r.ok?("job "+r.id+" running: "+r.log):("failed: "+r.error);
      }
    } catch(e){ st.textContent="workspace server unavailable"; }
  });
  vc.setLayers([L.file]); }
function renderComp(){ const files=layers.filter(l=>on.has(l.idx)).map(l=>l.file); vc.setLayers(files); }
const vc = viewer(comp.querySelector("#v-comp"), layers.map(l=>l.file));
comp.querySelector("#all-on").onclick=()=>{on=new Set(layers.map(l=>l.idx)); ll.querySelectorAll("input").forEach(i=>i.checked=true); renderComp();};
comp.querySelector("#all-off").onclick=()=>{on=new Set(); ll.querySelectorAll("input").forEach(i=>i.checked=false); renderComp();};
comp.querySelector("#reset").onclick=()=>{on=new Set(layers.map(l=>l.idx)); ll.querySelectorAll("input").forEach(i=>i.checked=true); renderComp();};

// ---------- simple sheet panels ----------
function celesteRefRow(sheetKey, label){
  if (D.id === "oc_celeste") return "";
  const refUrl = `/files/oc_celeste/sheets/${sheetKey}.png`;
  return `<div class="toolbar" style="justify-content:space-between;margin-bottom:8px">
    <span style="color:var(--dim);font-size:12px">Side-by-side against <b>Celeste (Forge reference)</b></span>
    <button class="chip on" onclick="document.querySelector('[data-tab=compare]')?.click()">Open full Compare vs Celeste</button>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:12px">
    <div style="border:1px solid #2c2c38;border-radius:10px;padding:8px;background:#0a0a0e">
      <div style="font-size:11px;color:#e6e6ee;margin-bottom:6px"><b>${esc(D.display || D.id)}</b> &middot; ${label}</div>
      ${img(D.sheets[sheetKey],"sheetimg")}
    </div>
    <div style="border:1px solid #ff3d6e55;border-radius:10px;padding:8px;background:#0a0a0e">
      <div style="font-size:11px;color:#ff8aa8;margin-bottom:6px"><b>Celeste (reference)</b> &middot; ${label}</div>
      <img src="${refUrl}" class="sheetimg" alt="Celeste ${label} reference">
    </div>
  </div>`;
}
function sheetPanel(id, title, key, extra=""){
  if (key === "facial" || key === "hair") {
    panel(id, `<h2>${title}</h2>${D.id === "oc_celeste" ? img(D.sheets[key],"sheetimg") : celesteRefRow(key, key)}${extra}`);
  } else {
    panel(id, `<h2>${title}</h2>${img(D.sheets[key],"sheetimg")}${extra}`);
  }
}
sheetPanel("facial","facial detail, expressions and visemes","facial",
  `<p style="color:var(--dim)">Mouth <code>P2L_*</code> entries are internal rig atlases: they are packed in
   atlas space and mapped by the mouth mesh, so a raw texture can look vertically stretched without the
   rendered mouth being stretched. <b>HIDDEN / INTERNAL</b> entries are not part of the final appearance.
   The live mouth (closed / open) was verified on the stage.</p>`);
sheetPanel("hair","hair separation, hidden-region reconstruction, textures","hair");
sheetPanel("rig","rig - layer boxes, waist split, pivots and limits","rig",
  `<p style="color:var(--dim)">cyan: bundle layer boxes and names. magenta: waistY split line. Hidden layers are skipped.</p>`);
sheetPanel("defects","defect sheet - missing regions (red), extra (green)","defects");

// ---------- persistent defect annotations (character, bundle, layer, box, screenshot) ----------
(function(){
  const host=document.createElement("div"); host.id="annot-list";
  const p=document.getElementById("panel-defects"); if(p) p.appendChild(host);
  async function renderAnnotations(){
    if(!host) return;
    host.innerHTML='<h2>defect annotations</h2><p style="color:var(--dim)">loading ...</p>';
    try {
      const d=await (await fetch(API+"/api/annotations?id="+encodeURIComponent(D.id))).json();
      const items=(d.items||[]).slice().reverse();
      host.innerHTML='<h2>defect annotations ('+items.length+')</h2>'+(items.length?items.map(it=>`
        <div class="annot-row">
          ${it.screenshot?`<img src="${API}/files/${encodeURIComponent(it.character)}/${it.screenshot}" alt="defect screenshot">`:'<div style="color:#666;font-size:11px">no screenshot</div>'}
          <div><b>${esc(it.layer||it.kind)}</b> <span class="badge">${esc(it.kind)}</span>
            <div style="color:var(--dim);font-size:11px">${esc(it.when)} · bundle <code>${esc(it.bundle||"-")}</code> · version ${esc(it.version||"")} · box <code>${esc((it.box||[]).join(","))}</code></div>
            <div style="margin-top:3px">${esc(it.note)}</div></div>
        </div>`).join(""):'<p style="color:var(--dim)">no annotations yet - open Components, select a layer, and save a defect annotation.</p>');
    } catch(e){ host.innerHTML='<h2>defect annotations</h2><p class="warn">workspace server unavailable - start scripts/workspace_server.py --port 8801</p>'; }
  }
  onShow.defects = renderAnnotations;
})();

// ---------- hybrid / evolution ----------
const hy = D.hybrid || {};
const hyRows = Object.entries(hy.components||{}).sort((a,b)=> (b[1].winner!=="as-is")-(a[1].winner!=="as-is"));
panel("hybrid", `<h2>component selection - ${esc(hy.report||"no hybrid report")}</h2>
  <div class="kpi"><div><b>${esc(hy.cache_hit?"cache hit":"fresh")}</b><span>assembly</span></div>
  <div><b>${(hy.changed||[]).length}</b><span>components changed</span></div>
  <div><b class="${(hy.gate_problems||[]).length?'bad':'good'}">${(hy.gate_problems||[]).length}</b><span>gate problems</span></div></div>
  <table><tr><th>component</th><th>selected</th><th>as-is</th><th>winner</th><th>contamination</th><th>rejected candidates</th><th>regenerate</th></tr>
  ${hyRows.map(([k,v])=>`<tr><td>${esc(k)}</td><td class="${v.winner!=="as-is"?"good":""}">${esc(v.winner)}</td><td>${esc(v.as_is)}</td><td>${esc(v.winner_score)}</td><td class="${(v.contamination||0)>0.08?"bad":""}">${esc(v.contamination??"-")}</td>
    <td>${esc(Object.entries(v.candidates||{}).filter(([t])=>t!==v.winner).map(([t,s])=>t+":"+s).join("  "))}</td>
    <td><code>python scripts/studio.py hybrid ${esc(D.id)} --stage</code></td></tr>`).join("")}</table>`);

// ---------- motion ----------
const motionByState = {};
(D.motion||[]).forEach(f=>{ (motionByState[f.state] ||= []).push(f); });
const states = Object.keys(motionByState);
let playTimer=null, playState=states[0], playIdx=0;
panel("motion", `<h2>motion storyboards - captured from the live stage</h2>
  ${states.length?`<div class="toolbar">${states.map(s=>`<button class="chip" data-s="${esc(s)}">${esc(s)}</button>`).join("")}
  <button class="chip" id="play">play / pause</button></div>
  <div style="display:grid;grid-template-columns:1fr;gap:10px"><img id="motionimg" class="sheetimg" style="max-width:70vh;justify-self:center"></div>
  <div class="grid" id="motiongrid"></div>`:`<p class="warn">No motion frames yet. Capture them from the live stage (browser) into outputs/studio/${esc(D.id)}/motion/ and rerun production_sheets.py.</p>`}`);
function showMotion(s,i){ playState=s; playIdx=i;
  const list=motionByState[s]||[]; if(!list.length)return;
  const f=list[i%list.length]; const im=document.getElementById("motionimg"); if(im) im.src=f.file;
  document.querySelectorAll("#panel-motion .chip[data-s]").forEach(b=>b.classList.toggle("on",b.dataset.s===s));
}
document.querySelectorAll("#panel-motion .chip[data-s]").forEach(b=>b.onclick=()=>showMotion(b.dataset.s,0));
const playBtn=document.getElementById("play");
if(playBtn){ playBtn.onclick=()=>{ if(playTimer){clearInterval(playTimer);playTimer=null;return;}
  playTimer=setInterval(()=>{ const list=motionByState[playState]||[]; if(!list.length)return; playIdx=(playIdx+1)%list.length; showMotion(playState,playIdx); },140); }; }
if(states.length) showMotion(states[0],0);
const mg=document.getElementById("motiongrid");
if(mg){ (D.motion||[]).forEach(f=>{ const fg=document.createElement("figure"); fg.innerHTML=`<img src="${f.file}"><figcaption>${esc(f.label)}</figcaption>`; mg.appendChild(fg); }); }

// ---------- cinematic storyboard (future production template) ----------
panel("cinematic", `<h2>cinematic storyboard - future animation production</h2>
  <p style="color:var(--dim)">Shot cards for character acting, camera, dialogue, lighting and scene composition.
  Each card is a future production unit; motion frames captured from the stage fill the "actual" image when available.</p>
  <div class="grid">
  ${[["S01","Acting: neutral -> gaze off camera","ms, 35mm, soft key","dialogue: -"],
     ["S02","Acting: turn to camera, blink","cu face, 50mm","dialogue: greet"],
     ["S03","Camera: slow push-in on face","cu -> ecu, 85mm","lighting: warm"],
     ["S04","Speech: mouth + brow emphasis","ms, 35mm","dialogue: line 1"],
     ["S05","Body: weight shift, hair follow","full, 24mm","scene: balcony"],
     ["S06","Hair: wind sweep left to right","ms, 35mm","scene: wind"]].map(([id,act,cam,dlg])=>`
    <figure><div style="height:120px;display:flex;align-items:center;justify-content:center;color:#555;border:1px dashed #333;border-radius:8px">${id}</div>
    <figcaption><b>${id}</b> ${esc(act)}<br>${esc(cam)} · ${esc(dlg)}</figcaption></figure>`).join("")}
  </div>`);

// ---------- performance ----------
const perf = D.performance || {};
panel("performance", `<h2>performance</h2>
  <table>${Object.entries(perf).map(([k,v])=>`<tr><th>${esc(k)}</th><td>${v && typeof v==="object"?`<table>${Object.entries(v).map(([a,b])=>`<tr><td>${esc(a)}</td><td>${esc(typeof b==="object"?JSON.stringify(b):b)}</td></tr>`).join("")}</table>`:esc(v)}</td></tr>`).join("")}</table>
  ${img(D.sheets.performance,"sheetimg")}`);

// ---------- polish workspace (served by scripts/workspace_server.py :8801) ----------
const API = location.protocol === "http:" ? "" : "http://127.0.0.1:8801";
// unified app: switch character / version without opening another application
let LIB = [];
function showVersionOverlay(v, cur){
  const old = document.getElementById("version-overlay"); if(old) old.remove();
  const ov = document.createElement("div");
  ov.id = "version-overlay";
  ov.style.cssText = "position:fixed;inset:0;background:#000c;z-index:80;display:flex;align-items:center;justify-content:center;padding:24px";
  const curPreview = API + "/api/version_preview?id=" + encodeURIComponent(D.id) + "&version=" + encodeURIComponent(D.id + ".k2d");
  const newPreview = API + "/api/version_preview?id=" + encodeURIComponent(D.id) + "&version=" + encodeURIComponent(v.file);
  ov.innerHTML = `<div style="background:#17171e;border:1px solid #2c2c38;border-radius:14px;padding:14px;max-width:92vw;max-height:92vh;overflow:auto">
    <div style="display:flex;gap:12px;flex-wrap:wrap">
      <figure style="margin:0"><img src="${curPreview}" style="max-height:60vh;max-width:40vw;background:#0a0a0e;border:1px solid #2c2c38;border-radius:8px"><figcaption style="color:#9a9aa8;font-size:11px">current (${esc(D.id)})</figcaption></figure>
      <figure style="margin:0"><img src="${newPreview}" style="max-height:60vh;max-width:40vw;background:#0a0a0e;border:1px solid #2c2c38;border-radius:8px"><figcaption style="color:#9a9aa8;font-size:11px">${esc(v.kind)} ${esc(v.stamp)} · sha ${esc(v.sha||"-")} · ${esc(v.mtime||"")}</figcaption></figure>
    </div>
    <div style="display:flex;gap:8px;margin-top:10px;align-items:center">
      <button class="chip" id="v-restore">restore this version</button>
      <button class="chip" id="v-close">close</button>
      <span id="v-state" style="color:#9a9aa8"></span>
    </div></div>`;
  document.body.appendChild(ov);
  document.getElementById("v-close").onclick = () => ov.remove();
  document.getElementById("v-restore").onclick = async () => {
    if(!confirm("Restore " + v.file + "? The current bundle is backed up first.")) return;
    document.getElementById("v-state").textContent = "restoring ...";
    const r = await (await fetch(API + "/api/rollback", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({id:D.id, version:v.file})})).json();
    document.getElementById("v-state").textContent = r.ok ? "restored - reloading" : ("failed: " + (r.error||""));
    if(r.ok) setTimeout(()=>location.reload(), 800);
  };
}
(async function loadLibrary(){
  const sel = document.getElementById("char-switch");
  const vsel = document.getElementById("version-switch");
  const thumb = document.getElementById("char-thumb");
  try {
    const d = await (await fetch(API + "/api/library")).json(); LIB = d.characters || [];
    sel.innerHTML = LIB.map(c=>`<option value="${esc(c.id)}" ${c.id===D.id?"selected":""}>${esc(c.display||"")} ${esc(c.title||c.id)}</option>`).join("");
    const cur = LIB.find(c=>c.id===D.id);
    if(cur){
      if(thumb && cur.thumbnail) thumb.src = API + cur.thumbnail;
      const vs = cur.versions || [];
      vsel.innerHTML = `<option value="">current (${esc(cur.current_sha||"-")})</option>` +
        vs.map(v=>`<option value="${esc(v.file)}">${esc(v.kind)} ${esc(v.stamp)} · ${esc(v.sha||"")}</option>`).join("");
      vsel.onchange = ()=>{ const v = vs.find(x=>x.file===vsel.value); if(v) showVersionOverlay(v, cur); vsel.value=""; };
    }
    sel.onchange = ()=>{ const c = LIB.find(x=>x.id===sel.value); if(!c) return;
      if(c.kind === "forge-demo" && c.stage_url) location.href = c.stage_url;
      else location.href = API + "/workspace/" + encodeURIComponent(c.id); };
  } catch(e) {
    sel.innerHTML = "<option>workspace server offline</option>";
    vsel.innerHTML = "<option>current</option>";
  }
})();
const POLISH_FILES = ["rgba.png", "full/back hair.png", "full/front hair.png",
  "full/face.png", "full/mouth.png", "full/topwear.png", "head/face.png"];
let P = null;
panel("polish", `<h2>AI-assisted polishing workspace</h2>
  <div class="toolbar"><button class="chip" id="p-refresh">refresh</button>
  <button class="chip" id="p-resync">regenerate workspace sheets</button>
  <span class="badge" id="p-state">workspace server ?</span>
  <a class="badge" href="${API}" target="_blank">server</a></div>
  <div class="kpi" id="p-kpi"></div>
  <h2 style="margin-top:14px">hair components - measured quality</h2>
  <table id="p-quality"><tr><td style="color:var(--dim)">run the workspace server to load</td></tr></table>
  <h2 style="margin-top:14px">editors and actions</h2>
  <div class="toolbar">
    <select id="p-file">${POLISH_FILES.map(f=>`<option>${f}</option>`).join("")}</select>
    <button class="chip" id="p-krita">open in Krita</button>
    <button class="chip" id="p-invoke">send to InvokeAI</button>
    <button class="chip" id="p-regen">regenerate hair (full-hybrid)</button>
    <button class="chip" id="p-approve">approve staged bundle</button>
  </div>
  <div id="p-action" style="color:var(--dim);margin:8px 0"></div>
  <h2 style="margin-top:14px">speech verification</h2><table id="p-speech"></table>
  <h2 style="margin-top:14px">version history - rollback is non-destructive</h2><table id="p-versions"></table>
  <h2 style="margin-top:14px">reproducible recipes</h2><table id="p-recipes"></table>
  <h2 style="margin-top:14px">background jobs</h2><table id="p-jobs"></table>`);
async function pfetch(path, body){
  const opt = body ? {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)} : {};
  const r = await fetch(API + path, opt);
  if(!r.ok) throw new Error("HTTP " + r.status);
  return await r.json();
}
function pAction(msg){ const el=document.getElementById("p-action"); if(el) el.textContent=msg; }
async function refreshPolish(){
  const st = document.getElementById("p-state");
  try {
    P = await pfetch("/api/status?id=" + encodeURIComponent(D.id));
    st.textContent = "workspace server connected"; st.className = "badge good";
  } catch(e) {
    st.textContent = "workspace server offline - start scripts/workspace_server.py --port 8801";
    st.className = "badge bad"; return;
  }
  const hr = P.hair_report || {};
  const bb = hr.before_bundle || {}, ab = hr.after_bundle || {};
  const idn = hr.face_identity || {};
  const sy = P.workspace_sync || {};
  const pw = hr.consistency?.pairwise_w1 || {};
  const maxW1 = Object.values(pw).length ? Math.max(...Object.values(pw)) : "-";
  document.getElementById("p-kpi").innerHTML = `
    <div><b class="${ab.iou>=0.975?'good':'bad'}">${ab.iou??"-"}</b><span>bundle IoU</span></div>
    <div><b class="${(ab.regions?.face?.mae??99)<=8.82?'good':'bad'}">${ab.regions?.face?.mae??"-"}</b><span>face band MAE (hair included)</span></div>
    <div><b class="good">${idn.mean_diff??"-"}</b><span>face identity diff (skin)</span></div>
    <div><b class="${maxW1!=="-"&&maxW1<=5?'good':'warn'}">${maxW1}</b><span>max pairwise material W1</span></div>
    <div><b class="${hr.kept?'good':'warn'}">${hr.kept?"gated":"not gated"}</b><span>promotion gate</span></div>
    <div><b class="${sy.fresh?'good':'bad'}">${sy.fresh?"in sync":"STALE"}</b><span>workspace vs bundle ${sy.current_bundle_sha??""}</span></div>
    <div><b>${hr.model??"-"}</b><span>diffusion preset</span></div>`;
  const q = hr.quality || {};
  const qrows = Object.entries(q).map(([n,v])=>`<tr><td>${esc(n)}</td>
    <td>${esc(v.before?.detail_defect)} -> <b class="good">${esc(v.after?.detail_defect)}</b></td>
    <td>${esc(v.before?.flat_frac_defect)} -> <b class="good">${esc(v.after?.flat_frac_defect)}</b></td>
    <td>${esc(v.before?.material_w1)} -> <b class="good">${esc(v.after?.material_w1)}</b></td></tr>`);
  document.getElementById("p-quality").innerHTML = qrows.length
    ? `<tr><th>component</th><th>detail</th><th>flat fraction</th><th>material W1</th></tr>` + qrows.join("")
    : `<tr><td style="color:var(--dim)">no hair polish report yet</td></tr>`;
  const sp = P.speech || {};
  document.getElementById("p-speech").innerHTML = sp.pass===undefined
    ? `<tr><td style="color:var(--dim)">no speech verification yet (python scripts/speech_verify.py --id ${esc(D.id)} --write)</td></tr>`
    : `<tr><th>pass</th><th>flags</th><th>visemes</th></tr><tr><td class="${sp.pass?'good':'bad'}">${sp.pass}</td>
       <td>${esc((sp.flags||[]).join(", ")||"none")}</td>
       <td>${esc((sp.visemes||[]).map(v=>v.viseme+":"+v.active_frames).join("  "))}</td></tr>`;
  const versions = P.versions?.versions || [];
  document.getElementById("p-versions").innerHTML = versions.length
    ? `<tr><th>when</th><th>kind</th><th>sha</th><th>file</th><th></th></tr>` + versions.map(v=>`<tr>
        <td>${esc(v.mtime)}</td><td>${esc(v.kind)}</td><td><code>${esc(v.sha)}</code></td>
        <td>${esc(v.file)}</td><td><button class="chip" data-rb="${esc(v.file)}">rollback</button></td></tr>`).join("")
    : `<tr><td style="color:var(--dim)">no versions</td></tr>`;
  document.querySelectorAll("#p-versions button[data-rb]").forEach(b=>b.onclick=async()=>{
    pAction("rolling back " + b.dataset.rb + " ...");
    const r = await pfetch("/api/rollback", {id:D.id, version:b.dataset.rb});
    pAction(r.ok ? "restored " + r.restored + " (safety backup " + r.safety_backup + ")" : "rollback failed: " + r.error);
    refreshPolish();
  });
  const recs = P.recipes || [];
  document.getElementById("p-recipes").innerHTML = recs.length
    ? `<tr><th>when</th><th>action</th><th>params</th></tr>` + recs.slice(0,10).map(r=>`<tr>
        <td>${esc(r.when)}</td><td>${esc(r.action)}</td><td><code>${esc(JSON.stringify(r.params).slice(0,160))}</code></td></tr>`).join("")
    : `<tr><td style="color:var(--dim)">no recipes yet</td></tr>`;
  const jobs_ = P.jobs || [];
  document.getElementById("p-jobs").innerHTML = jobs_.length
    ? `<tr><th>id</th><th>kind</th><th>status</th><th>log</th></tr>` + jobs_.map(j=>`<tr><td>${esc(j.id)}</td>
        <td>${esc(j.kind)}</td><td class="${j.status==='done'?'good':j.status==='failed'?'bad':''}">${esc(j.status)}</td>
        <td><code>${esc(j.log)}</code></td></tr>`).join("")
    : `<tr><td style="color:var(--dim)">no jobs</td></tr>`;
}
document.getElementById("p-refresh").onclick = refreshPolish;
document.getElementById("p-resync").onclick = async()=>{
  pAction("regenerating workspace sheets from the active bundle ...");
  const r = await pfetch("/api/regenerate", {id:D.id, kind:"sheets"});
  pAction(r.ok ? "sheets job " + r.id + " running (log " + r.log + ")" : "sheets: " + r.error);
  refreshPolish();
};
document.getElementById("p-krita").onclick = async()=>{
  pAction("opening in Krita ...");
  const r = await pfetch("/api/open", {id:D.id, editor:"krita", file:document.getElementById("p-file").value});
  pAction(r.ok ? "Krita opened " + r.file + " (pid " + r.pid + ")" : "Krita: " + r.error);
};
document.getElementById("p-invoke").onclick = async()=>{
  pAction("sending to InvokeAI ...");
  const r = await pfetch("/api/open", {id:D.id, editor:"invokeai", file:document.getElementById("p-file").value});
  pAction(r.ok ? "InvokeAI: " + r.image_name + " on board " + r.board_id : "InvokeAI: " + r.error);
};
document.getElementById("p-regen").onclick = async()=>{
  pAction("starting hair regeneration ...");
  const r = await pfetch("/api/regenerate", {id:D.id, kind:"hair", mode:"full-hybrid", max_side:1440});
  pAction(r.ok ? "job " + r.id + " running (log " + r.log + ")" : "regenerate: " + r.error);
  refreshPolish();
};
document.getElementById("p-approve").onclick = async()=>{
  const staged = (P?.versions?.versions || []).find(v=>v.kind==="staged");
  if(!staged) return pAction("no staged bundle to approve");
  pAction("approving " + staged.file + " ...");
  const r = await pfetch("/api/approve", {id:D.id, staged:staged.file});
  pAction(r.ok ? "approval job " + r.id + " started" : "approve: " + r.error);
  refreshPolish();
};
refreshPolish();

// ---------- universal character comparison ----------
const CMP_KEY = "knight.compare.pair";
panel("compare", `<h2>universal comparison - any two characters or versions</h2>
  <div class="toolbar">
    <label>A</label><select id="c-a"></select><select id="c-av"></select>
    <button class="chip" id="c-swap">swap</button>
    <label>B</label><select id="c-b"></select><select id="c-bv"></select>
    <button class="chip" id="c-run">compare</button>
    <span class="badge" id="c-state">idle</span>
  </div>
  <div class="kpi" id="c-kpi"></div>
  <h2 style="margin-top:14px">rig / model differences (recovered fields only)</h2>
  <table id="c-rig"></table>
  <h2 style="margin-top:14px">semantic component matches - click a thumbnail for the synchronized A/B viewer</h2>
  <div class="toolbar" id="c-filters">
    <button class="chip on" data-f="all">all</button>
    <button class="chip" data-f="diff">differences only</button>
    <button class="chip" data-f="hair">hair</button>
    <button class="chip" data-f="eye">eyes</button>
    <button class="chip" data-f="face">face &amp; mouth</button>
    <span style="flex:1"></span>
    <label>bg</label>
    <select id="c-bg" style="background:#1d1d26;color:#e6e6ee;border:1px solid #2c2c38;border-radius:6px;padding:3px 6px">
      <option value="#0a0a0e">dark</option>
      <option value="repeating-conic-gradient(#383a44 0% 25%, #262830 0% 50%) 50% / 14px 14px">checker</option>
      <option value="#ffffff">white</option>
      <option value="#000000">black</option>
    </select>
    <label style="display:flex;align-items:center;gap:4px;cursor:pointer"><input id="c-alpha" type="checkbox"> alpha mask</label>
  </div>
  <div id="c-matches"></div>
  <h2 style="margin-top:14px">live A/B - both characters driven with the same parameters</h2>
  <div class="toolbar">
    <label>mouth <input id="l-mouth" type="range" min="0" max="1" step="0.05" value="0"></label>
    <label>eyes <input id="l-eyes" type="range" min="0" max="1" step="0.05" value="1"></label>
    <label>yaw <input id="l-yaw" type="range" min="-30" max="30" step="1" value="0"></label>
    <label>pitch <input id="l-pitch" type="range" min="-20" max="20" step="1" value="0"></label>
    <label>brow <input id="l-brow" type="range" min="-1" max="1" step="0.1" value="0"></label>
    <button class="chip" id="l-pause">pause</button>
    <button class="chip" id="l-reset">reset</button>
    <span class="badge" id="l-state">open the Compare tab to start</span>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
    <iframe id="live-a" title="live A" style="width:100%;height:560px;border:1px solid #2c2c38;border-radius:10px;background:#0a0a0e"></iframe>
    <iframe id="live-b" title="live B" style="width:100%;height:560px;border:1px solid #2c2c38;border-radius:10px;background:#0a0a0e"></iframe>
  </div>`);
let CMP = null;
function cmpPair(){ try { return JSON.parse(localStorage.getItem(CMP_KEY)) || {}; } catch(e){ return {}; } }
function cmpSave(p){ localStorage.setItem(CMP_KEY, JSON.stringify(p)); }
function cmpCharOptions(sel, cid){
  sel.innerHTML = LIB.map(c=>`<option value="${esc(c.id)}" ${c.id===cid?"selected":""}>${esc(c.display||"")} ${esc(c.title||c.id)}</option>`).join("");
}
function cmpVersionOptions(sel, cid, value){
  if(cid === "oc_celeste"){ sel.innerHTML = `<option value="">current bundle</option>`; return; }
  const c = LIB.find(x=>x.id===cid) || {};
  const vs = c.versions || [];
  sel.innerHTML = `<option value="">current (${esc(c.current_sha||"-")})</option>` +
    vs.map(v=>`<option value="${esc(v.file)}" ${v.file===value?"selected":""}>${esc(v.kind)} ${esc(v.stamp)} · ${esc(v.sha||"")}</option>`).join("");
}
let CMP_FILTER = "all";
function cmpInit(){
  if(!LIB.length){ setTimeout(cmpInit, 300); return; }
  const qp = new URLSearchParams(location.search);
  const p = cmpPair();
  const a = qp.get("a") || D.id;
  const b = qp.get("b") || (a === "oc_celeste" ? "knight_operator_v6" : "oc_celeste");
  cmpCharOptions(document.getElementById("c-a"), a);
  cmpCharOptions(document.getElementById("c-b"), b);
  cmpVersionOptions(document.getElementById("c-av"), a, qp.get("av") || p.av || "");
  cmpVersionOptions(document.getElementById("c-bv"), b, qp.get("bv") || p.bv || "");
  document.getElementById("c-a").onchange = (e)=>{ cmpVersionOptions(document.getElementById("c-av"), e.target.value, ""); };
  document.getElementById("c-b").onchange = (e)=>{ cmpVersionOptions(document.getElementById("c-bv"), e.target.value, ""); };
  document.getElementById("c-swap").onclick = ()=>{
    const a1=document.getElementById("c-a").value, av1=document.getElementById("c-av").value;
    const b1=document.getElementById("c-b").value, bv1=document.getElementById("c-bv").value;
    document.getElementById("c-a").value=b1; cmpVersionOptions(document.getElementById("c-av"), b1, bv1);
    document.getElementById("c-b").value=a1; cmpVersionOptions(document.getElementById("c-bv"), a1, av1);
    runCompare();
  };
  document.getElementById("c-run").onclick = runCompare;
  document.querySelectorAll("#c-filters button[data-f]").forEach(btn=>{
    btn.onclick = ()=>{
      CMP_FILTER = btn.dataset.f;
      document.querySelectorAll("#c-filters button[data-f]").forEach(x=>x.classList.toggle("on", x===btn));
      renderCompare();
    };
  });
  document.getElementById("c-bg").onchange = renderCompare;
  document.getElementById("c-alpha").onchange = renderCompare;
  if(!CMP) runCompare();
}
async function runCompare(){
  const st = document.getElementById("c-state");
  const p = {a:document.getElementById("c-a").value, av:document.getElementById("c-av").value,
             b:document.getElementById("c-b").value, bv:document.getElementById("c-bv").value};
  cmpSave(p); st.textContent = "comparing ..."; st.className = "badge";
  const q = new URLSearchParams({a:p.a, b:p.b});
  if(p.av) q.set("av", p.av); if(p.bv) q.set("bv", p.bv);
  try {
    const r = await fetch(API + "/api/compare?" + q.toString());
    if(!r.ok) throw new Error("HTTP " + r.status);
    CMP = await r.json(); renderCompare();
    st.textContent = "compared"; st.className = "badge good";
  } catch(e) { st.textContent = "compare failed: " + e.message; st.className = "badge bad"; }
}
function cmpUrl(cid, version, idx, alpha){
  return API + `/api/component?id=${encodeURIComponent(cid)}&idx=${idx}` +
    `&version=${encodeURIComponent(version||"")}&alpha=${alpha?1:0}`;
}
function renderCompare(){
  if(!CMP) return;
  const A=CMP.a, B=CMP.b;
  document.getElementById("c-kpi").innerHTML = `
    <div><b>${A.summary.layers}</b><span>${esc(A.display||"")} ${esc(A.id)} layers</span></div>
    <div><b>${B.summary.layers}</b><span>${esc(B.display||"")} ${esc(B.id)} layers</span></div>
    <div><b>${CMP.counts.matched_categories}</b><span>matched semantic categories</span></div>
    <div><b><code>${esc(A.bundle_sha)}</code></b><span>A bundle</span></div>
    <div><b><code>${esc(B.bundle_sha)}</code></b><span>B bundle</span></div>`;
  const diff = CMP.summary_diff || {};
  document.getElementById("c-rig").innerHTML = Object.keys(diff).length
    ? `<tr><th>field</th><th>A</th><th>B</th></tr>` + Object.entries(diff).map(([k,v])=>
        `<tr><td>${esc(k)}</td><td><code>${esc(JSON.stringify(v.a))}</code></td><td><code>${esc(JSON.stringify(v.b))}</code></td></tr>`).join("")
    : `<tr><td class="good">no recovered model-field differences</td></tr>`;
  const bg = (document.getElementById("c-bg") || {}).value || "#0a0a0e";
  const useAlpha = !!(document.getElementById("c-alpha") || {}).checked;
  const matches = (CMP.matches||[]).filter(m=>{
    if(CMP_FILTER==="diff") return m.status!=="both";
    const key = ((m.category||"") + " " + (m.label||"")).toLowerCase();
    if(CMP_FILTER==="hair") return key.includes("hair");
    if(CMP_FILTER==="eye") return key.includes("eye") || key.includes("lash") || key.includes("pupil") || key.includes("brow") || key.includes("sclera") || key.includes("iris");
    if(CMP_FILTER==="face") return key.includes("face") || key.includes("mouth") || key.includes("jaw") || key.includes("nose") || key.includes("ear") || key.includes("chin");
    return true;
  });
  document.getElementById("c-matches").innerHTML = matches.length ? matches.map((m,mi)=>{
    const rows = m.pairs.map((p,pi)=>{
      const a=p.a, b=p.b;
      const aVer = CMP.a.version==="current"?"":CMP.a.version;
      const bVer = CMP.b.version==="current"?"":CMP.b.version;
      const uA = a ? cmpUrl(CMP.a.id, aVer, a.idx, useAlpha) : "";
      const uB = b ? cmpUrl(CMP.b.id, bVer, b.idx, useAlpha) : "";
      const cell = (e, side, url) => {
        if(!e) return `<td style="color:#666">not available</td>`;
        return `<td><figure style="margin:0"><img loading="lazy" style="width:150px;height:110px;object-fit:contain;background:${bg};border:1px solid #2c2c38;border-radius:6px;cursor:zoom-in"
          data-pa="${esc(uA||uB)}" data-pb="${esc(uB||uA)}" data-lbl="${esc(m.label + ' · ' + e.name)}"
          src="${esc(url)}"><figcaption style="font-size:10px;color:#9a9aa8">${esc(e.name)}${e.hidden?" · hidden":""}<br>${esc((e.box||[]).join(","))}</figcaption></figure></td>`;
      };
      return `<tr>${cell(a,"A",uA)}${cell(b,"B",uB)}<td style="color:#9a9aa8;font-size:11px">pair score ${p.score??"-"}${p.inferred?" · inferred pairing":""}</td></tr>`;
    }).join("");
    return `<details ${mi<6||CMP_FILTER!=="all"?"open":""} style="margin:8px 0;background:#17171e;border:1px solid #2c2c38;border-radius:10px;padding:8px">
      <summary style="cursor:pointer"><b>${esc(m.label)}</b> <span style="color:#9a9aa8">${esc(m.category)}</span>
        <span class="badge ${m.status==="both"?"good":"warn"}">${esc(m.status)}</span></summary>
      <table>${rows}</table></details>`;
  }).join("") : `<div style="color:#9a9aa8;padding:12px">no categories match filter "${esc(CMP_FILTER)}"</div>`;
  document.querySelectorAll("#c-matches img").forEach(im=>{
    im.onclick = ()=>{ openCmpViewer(im.dataset.pa, im.dataset.pb, im.dataset.lbl || "A / B", cmpFaceBox("a"), cmpFaceBox("b")); };
  });
}
function openCmpViewer(aUrl, bUrl, label, faceA, faceB){
  const old=document.getElementById("cmp-overlay"); if(old) old.remove();
  const ov=document.createElement("div"); ov.id="cmp-overlay";
  ov.style.cssText="position:fixed;inset:0;background:#000d;z-index:90;display:flex;align-items:center;justify-content:center";
  ov.innerHTML=`<div style="background:#17171e;border:1px solid #2c2c38;border-radius:14px;padding:10px;width:min(1400px,96vw);max-height:96vh;overflow:auto">
    <div class="toolbar">
      ${["side","face","overlay","diff","isolate-A","isolate-B","checker"].map(m=>`<button class="chip" data-mode="${m}">${m==="face"?"facial close-up":m==="side"?"slider A/B":m}</button>`).join("")}
      <label>zoom <input id="cmp-zoom" type="range" min="0.5" max="8" step="0.1" value="1"></label>
      <button class="chip" id="cmp-reset">reset</button>
      <button class="chip" id="cmp-fs">fullscreen</button>
      <button class="chip" id="cmp-close">close</button>
      <span style="color:#9a9aa8" id="cmp-label">${esc(label)}</span>
    </div>
    <div style="position:relative;width:100%">
      <canvas id="cmp-canvas" style="width:100%;height:70vh;background:#0a0a0e;border:1px solid #2c2c38;border-radius:10px;cursor:grab;display:block"></canvas>
      <div class="cmp-split" id="cmp-split" title="drag to move the comparison divider"></div>
    </div>
    <div style="color:#9a9aa8;font-size:11px;margin-top:6px">slider / facial close-up: drag the pink divider, wheel zooms both sides together, drag pans both sides together.</div>
  </div>`;
  document.body.appendChild(ov);
  const cv=document.getElementById("cmp-canvas"), ctx=cv.getContext("2d");
  const div=document.getElementById("cmp-split");
  const imgA=new Image(), imgB=new Image(); let n=0;
  let scale=1, ox=0, oy=0, mode="side", drag=null, split=0.5, divDrag=false;
  const ready=()=>{ if(++n>=2){ resize(); } };
  imgA.onload=ready; imgB.onload=ready; imgA.src=aUrl; imgB.src=bUrl;
  function resize(){ const r=cv.getBoundingClientRect(); cv.width=r.width; cv.height=r.height; draw(); }
  function checker(x,y,w,h){ for(let yy=0;yy<h;yy+=16) for(let xx=0;xx<w;xx+=16){ ctx.fillStyle=((xx/16+yy/16)%2<1)?'#222':'#3a3a44'; ctx.fillRect(x+xx,y+yy,16,16);} }
  function fit(ctx,img,x,y,w,h){
    if(!img.width) return;
    const f=Math.min(w/img.width,h/img.height)*0.95*scale;
    ctx.drawImage(img, x+w/2-img.width*f/2+ox, y+h/2-img.height*f/2+oy, img.width*f, img.height*f);
  }
  function sharedScale(){ return Math.min(cv.width/Math.max(1,imgA.width,imgB.width), cv.height/Math.max(1,imgA.height,imgB.height))*0.95*scale; }
  function drawShared(im, k){ if(!im.width) return; ctx.drawImage(im, cv.width/2-im.width*k/2+ox, cv.height/2-im.height*k/2+oy, im.width*k, im.height*k); }
  function drawFace(im, box, x, y, w, h, k){
    if(!im.width || !box) return;
    const fx=box[0]+box[2]/2, fy=box[1]+box[3]/2;
    ctx.drawImage(im, x+w/2-fx*k+ox, y+h/2-fy*k+oy, im.width*k, im.height*k);
  }
  function draw(){
    const W=cv.width,H=cv.height; ctx.clearRect(0,0,W,H);
    div.style.display = (mode==="side"||mode==="face") ? "block" : "none";
    div.style.left = (split*100)+"%";
    if(mode==="side"){
      const k=sharedScale();
      drawShared(imgB,k);
      ctx.save(); ctx.beginPath(); ctx.rect(0,0,W*split,H); ctx.clip(); drawShared(imgA,k); ctx.restore();
      ctx.strokeStyle="#ff3d6e"; ctx.beginPath(); ctx.moveTo(W*split,0); ctx.lineTo(W*split,H); ctx.stroke();
    } else if(mode==="face"){
      const fA=faceA||[0,0,imgA.width||1,imgA.height||1], fB=faceB||[0,0,imgB.width||1,imgB.height||1];
      const fw=Math.max(fA[2],fB[2],1), fh=Math.max(fA[3],fB[3],1);
      const k=Math.min(W/2/(fw*1.35), H/(fh*1.5))*scale;
      drawFace(imgA,fA,0,0,W/2,H,k);
      drawFace(imgB,fB,W/2,0,W/2,H,k);
      ctx.strokeStyle="#ff3d6e"; ctx.beginPath(); ctx.moveTo(W*split,0); ctx.lineTo(W*split,H); ctx.stroke();
    } else if(mode==="checker"){
      checker(0,0,W,H);
      fit(ctx,imgA,0,0,W/2,H); fit(ctx,imgB,W/2,0,W/2,H);
      ctx.strokeStyle="#444"; ctx.beginPath(); ctx.moveTo(W/2,0); ctx.lineTo(W/2,H); ctx.stroke();
    } else if(mode==="overlay"){
      fit(ctx,imgA,0,0,W,H); ctx.globalAlpha=0.5; fit(ctx,imgB,0,0,W,H); ctx.globalAlpha=1;
    } else if(mode==="isolate-A"){ fit(ctx,imgA,0,0,W,H); }
    else if(mode==="isolate-B"){ fit(ctx,imgB,0,0,W,H); }
    else if(mode==="diff"){
      const ca=document.createElement("canvas"), cb=document.createElement("canvas");
      ca.width=cb.width=W; ca.height=cb.height=H;
      const xa=ca.getContext("2d"), xb=cb.getContext("2d");
      const drawOn=(c,img)=>{ if(!img.width)return; const f=Math.min(W/img.width,H/img.height)*0.95*scale;
        c.drawImage(img, W/2-img.width*f/2+ox, H/2-img.height*f/2+oy, img.width*f, img.height*f); };
      drawOn(xa,imgA); drawOn(xb,imgB);
      const da=xa.getImageData(0,0,W,H), db=xb.getImageData(0,0,W,H), out=ctx.createImageData(W,H);
      for(let i=0;i<da.data.length;i+=4){ out.data[i]=Math.abs(da.data[i]-db.data[i])*3; out.data[i+1]=Math.abs(da.data[i+1]-db.data[i+1])*3; out.data[i+2]=Math.abs(da.data[i+2]-db.data[i+2])*3; out.data[i+3]=255; }
      ctx.putImageData(out,0,0);
    }
  }
  ov.querySelectorAll("button[data-mode]").forEach(b=>b.onclick=()=>{
    mode=b.dataset.mode;
    ov.querySelectorAll("button[data-mode]").forEach(x=>x.classList.toggle("on",x===b));
    draw();
  });
  document.getElementById("cmp-zoom").oninput=(e)=>{ scale=+e.target.value; draw(); };
  document.getElementById("cmp-reset").onclick=()=>{ scale=1; ox=oy=0; split=0.5; document.getElementById("cmp-zoom").value=1; draw(); };
  document.getElementById("cmp-close").onclick=()=>ov.remove();
  document.getElementById("cmp-fs").onclick=()=>{ const host=ov.firstElementChild; if(document.fullscreenElement) document.exitFullscreen(); else host.requestFullscreen && host.requestFullscreen(); };
  cv.addEventListener("pointerdown",e=>{ drag={x:e.clientX,y:e.clientY,ox,oy}; cv.style.cursor="grabbing"; });
  window.addEventListener("pointerup",()=>{ drag=null; divDrag=false; cv.style.cursor="grab"; }, {once:false});
  cv.addEventListener("pointermove",e=>{ if(!drag) return; ox+=e.clientX-drag.x; oy+=e.clientY-drag.y; drag={x:e.clientX,y:e.clientY,ox,oy}; draw(); });
  div.addEventListener("pointerdown",e=>{ divDrag=true; e.stopPropagation(); e.preventDefault(); });
  window.addEventListener("pointermove",e=>{ if(!divDrag) return; const r=cv.getBoundingClientRect(); split=Math.max(0.02,Math.min(0.98,(e.clientX-r.left)/r.width)); draw(); });
  cv.addEventListener("wheel",e=>{ e.preventDefault(); scale=Math.max(0.5,Math.min(8,scale*(e.deltaY<0?1.12:0.9))); document.getElementById("cmp-zoom").value=scale; draw(); }, {passive:false});
  window.addEventListener("resize",resize);
}
function cmpFaceBox(side){
  for(const m of (CMP?.matches||[])) for(const p of (m.pairs||[])){
    const e=p[side]; if(e && e.name==='輪郭ベース' && e.box) return e.box;
  }
  return null;
}
cmpInit();
let liveStarted = false, livePaused = false;
function liveParams(){
  const v = id => parseFloat(document.getElementById(id).value);
  return {mouthOpen:v("l-mouth"), eyeOpen:v("l-eyes"), angleX:v("l-yaw"),
          angleY:v("l-pitch"), brow:v("l-brow")};
}
function liveSend(extra){
  const msg = {type:"knight-sync", params:liveParams(), paused:livePaused, ...(extra||{})};
  for(const id of ["live-a","live-b"]){
    const f = document.getElementById(id);
    try { f.contentWindow.postMessage(msg, "*"); } catch(e){}
  }
  const st = document.getElementById("l-state");
  if(st) st.textContent = livePaused ? "paused - frame by frame" : "synchronized";
}
function liveInit(){
  if(!liveStarted){
    liveStarted = true;
    const p = cmpPair();
    const a = p.a || D.id, b = p.b || (a === "oc_celeste" ? "knight_operator_v6" : "oc_celeste");
    for(const [fid, cid] of [["live-a",a],["live-b",b]]){
      const f = document.getElementById(fid);
      f.src = "http://127.0.0.1:8798/stage/?char=" + encodeURIComponent(cid) + "&embed=page";
      f.onload = ()=>setTimeout(liveSend, 800);
    }
    ["l-mouth","l-eyes","l-yaw","l-pitch","l-brow"].forEach(id=>
      document.getElementById(id).oninput = ()=>liveSend());
    document.getElementById("l-pause").onclick = ()=>{
      livePaused = !livePaused;
      document.getElementById("l-pause").textContent = livePaused ? "resume" : "pause";
      liveSend();
    };
    document.getElementById("l-reset").onclick = ()=>{
      const defs = {"l-mouth":0,"l-eyes":1,"l-yaw":0,"l-pitch":0,"l-brow":0};
      Object.entries(defs).forEach(([k,v])=>{ document.getElementById(k).value = v; });
      livePaused = false;
      document.getElementById("l-pause").textContent = "pause";
      liveSend({reset:true});
    };
  }
  liveSend();
}
onShow.compare = liveInit;


// ---------- workflow inspector / editor (registry served by workspace_server) ----------
let W = null, wsel = null;
const WEXEC = {automatic:["#1f6f43","automatic"],conditional:["#8a5a12","conditional"],manual:["#1d4f77","manual"],"manual/utility":["#1d4f77","manual"],experimental:["#5b2d6e","experimental"]};
panel("workflow", `<h2>production workflow - the pipeline as code, inspectable and editable</h2>
  <p style="color:var(--dim)">Source of truth: <code>workflows/pipeline_registry.json</code>. The registry records what the code actually runs
  (automatic / conditional / manual / experimental), each stage's script, parameters, decision logic, gates and fallbacks,
  plus verified recipes and findings earlier sessions bypassed. Edits are validated before they are saved.</p>
  <div class="toolbar"><button class="chip" id="w-refresh">refresh</button>
  <button class="chip" id="w-save">save registry</button>
  <button class="chip" id="w-save-override">save character override</button>
  <span class="badge" id="w-state">workspace server ?</span></div>
  <div id="w-action" style="color:var(--dim);margin:6px 0"></div>
  <h2 style="margin-top:12px">diagram - click a stage to edit</h2>
  <div id="w-diagram" style="display:flex;gap:10px;flex-wrap:wrap;align-items:flex-start"></div>
  <h2 style="margin-top:14px">stage editor</h2>
  <div id="w-editor" style="color:var(--dim)">select a stage in the diagram</div>
  <h2 style="margin-top:14px">verified recipes available to future agents</h2>
  <table id="w-recipes"></table>
  <h2 style="margin-top:14px">executed for this character (manifest history)</h2>
  <table id="w-executed"></table>
  <h2 style="margin-top:14px">findings bypassed or misapplied</h2>
  <table id="w-bypassed"></table>
  <h2 style="margin-top:14px">per-character override (JSON) - stage order, disabled stages, technique preferences, parameter and quality overrides</h2>
  <textarea id="w-override" rows="10" style="width:100%;background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:8px;font-family:monospace"></textarea>`);
function wAction(msg){ const el=document.getElementById("w-action"); if(el) el.textContent=msg; }
function wDiagram(){
  const host=document.getElementById("w-diagram"); host.innerHTML="";
  const reg=W.registry, phases=reg.phases||[], stages=reg.stages||[];
  phases.forEach(ph=>{
    const group=stages.filter(s=>s.phase===ph); if(!group.length) return;
    const col=document.createElement("div");
    col.style.cssText="min-width:220px;max-width:280px;border:1px solid var(--line);border-radius:10px;padding:8px;background:var(--panel2)";
    col.innerHTML=`<div style="font-weight:600;margin-bottom:6px;text-transform:uppercase;font-size:11px;letter-spacing:1px;color:var(--dim)">${esc(ph)}</div>`;
    group.forEach(s=>{
      const [c,label]=WEXEC[s.execution]||["#444",s.execution];
      const b=document.createElement("div");
      b.style.cssText=`margin:5px 0;padding:6px 8px;border-radius:8px;background:${c};color:#fff;cursor:pointer;font-size:12px;border:2px solid ${wsel===s.id?"#fff":"transparent"}`;
      b.innerHTML=`<b>${esc(s.title)}</b><br><span style="opacity:.8">${esc(s.id)} - ${esc(label)}</span>`;
      b.onclick=()=>{ wsel=s.id; wDiagram(); wEditor(); };
      col.appendChild(b);
    });
    host.appendChild(col);
  });
}
function wEditor(){
  const s=(W.registry.stages||[]).find(x=>x.id===wsel); const host=document.getElementById("w-editor");
  if(!s){ host.textContent="select a stage in the diagram"; return; }
  const idx=W.registry.stages.indexOf(s);
  host.innerHTML=`<table>
    <tr><th>id</th><td><code>${esc(s.id)}</code> <button class="chip" id="w-up">move up</button> <button class="chip" id="w-down">move down</button></td></tr>
    <tr><th>title</th><td><input id="w-f-title" style="width:60%" value="${esc(s.title)}"></td></tr>
    <tr><th>execution</th><td><select id="w-f-exec">${Object.keys(WEXEC).map(k=>`<option ${k===s.execution?"selected":""}>${esc(k)}</option>`).join("")}</select></td></tr>
    <tr><th>trigger</th><td><input id="w-f-trigger" style="width:80%" value="${esc(s.trigger||"")}"></td></tr>
    <tr><th>params (JSON)</th><td><textarea id="w-f-params" rows="5" style="width:90%;font-family:monospace">${esc(JSON.stringify(s.params||{},null,1))}</textarea></td></tr>
    <tr><th>gate (JSON)</th><td><textarea id="w-f-gate" rows="4" style="width:90%;font-family:monospace">${esc(JSON.stringify(s.gate||{},null,1))}</textarea></td></tr>
    <tr><th>fallback</th><td><textarea id="w-f-fallback" rows="2" style="width:90%">${esc(s.fallback||"")}</textarea></td></tr>
    <tr><th>decision</th><td><textarea id="w-f-decision" rows="3" style="width:90%">${esc(s.decision||"")}</textarea></td></tr>
  </table>`;
  document.getElementById("w-up").onclick=()=>{ if(idx>0){ W.registry.stages.splice(idx,1); W.registry.stages.splice(idx-1,0,s); wDiagram(); wEditor(); } };
  document.getElementById("w-down").onclick=()=>{ if(idx<W.registry.stages.length-1){ W.registry.stages.splice(idx,1); W.registry.stages.splice(idx+1,0,s); wDiagram(); wEditor(); } };
  function commit(){
    s.title=document.getElementById("w-f-title").value;
    s.execution=document.getElementById("w-f-exec").value;
    s.trigger=document.getElementById("w-f-trigger").value;
    s.fallback=document.getElementById("w-f-fallback").value;
    s.decision=document.getElementById("w-f-decision").value;
    try{ s.params=JSON.parse(document.getElementById("w-f-params").value||"{}"); }catch(e){ wAction("params is not valid JSON - not saved"); throw e; }
    try{ s.gate=JSON.parse(document.getElementById("w-f-gate").value||"{}"); }catch(e){ wAction("gate is not valid JSON - not saved"); throw e; }
  }
  const save=()=>{ try{ commit(); wDiagram(); wAction("edited locally - press 'save registry' to persist"); }catch(e){} };
  ["w-f-title","w-f-exec","w-f-trigger","w-f-fallback","w-f-decision","w-f-params","w-f-gate"].forEach(id=>document.getElementById(id).onchange=save);
}
async function refreshWorkflow(){
  const st=document.getElementById("w-state");
  try{ W=await pfetch("/api/workflow?id="+encodeURIComponent(D.id)); st.textContent="registry v"+(W.registry?.version||"?"); st.className="badge good"; }
  catch(e){ st.textContent="workspace server offline - start scripts/workspace_server.py --port 8801"; st.className="badge bad"; return; }
  if(W.problems&&W.problems.length) wAction("registry problems: "+W.problems.join("; "));
  wDiagram(); wEditor();
  document.getElementById("w-recipes").innerHTML=`<tr><th>id</th><th>component</th><th>params</th><th>measured</th><th>status</th></tr>`+
    (W.registry.recipes||[]).map(r=>`<tr><td><code>${esc(r.id)}</code></td><td>${esc(r.component)}</td><td><code>${esc(JSON.stringify(r.params))}</code></td><td><code>${esc(JSON.stringify(r.measured))}</code></td><td class="${r.status==="verified"?"good":"warn"}">${esc(r.status)}</td></tr>`).join("");
  document.getElementById("w-executed").innerHTML=`<tr><th>when</th><th>stage</th><th>detail</th></tr>`+
    (W.executed||[]).map(h=>`<tr><td>${esc(h.when)}</td><td>${esc(h.stage)}</td><td><code>${esc(JSON.stringify(h.detail).slice(0,220))}</code></td></tr>`).join("");
  document.getElementById("w-bypassed").innerHTML=`<tr><th>finding</th><th>evidence</th><th>impact</th></tr>`+
    (W.registry.bypassed_findings||[]).map(b=>`<tr><td>${esc(b.finding)}</td><td><code>${esc(b.evidence)}</code></td><td>${esc(b.impact)}</td></tr>`).join("");
  document.getElementById("w-override").value=JSON.stringify(W.override??{disabled_stages:[],order:[],technique_preferences:{},params:{},quality:{}},null,1);
}
document.getElementById("w-refresh").onclick=refreshWorkflow;
document.getElementById("w-save").onclick=async()=>{
  wAction("saving registry ...");
  const r=await pfetch("/api/workflow/save",{registry:W.registry});
  wAction(r.ok?`saved ${r.file} (backup ${r.backup}; rendered ${r.rendered})`:"save failed: "+(r.error||"")+" "+(r.problems||[]).join("; "));
  if(r.ok) refreshWorkflow();
};
document.getElementById("w-save-override").onclick=async()=>{
  let ov; try{ ov=JSON.parse(document.getElementById("w-override").value||"{}"); }catch(e){ return wAction("override is not valid JSON"); }
  const r=await pfetch("/api/workflow/override",{id:D.id,override:ov});
  wAction(r.ok?"override saved to "+r.file:"override failed: "+(r.error||""));
};
refreshWorkflow();

const _initTab = new URLSearchParams(location.search).get("tab");
show(_initTab && TABS.some(t=>t[0]===_initTab) ? _initTab : "overview");

// Fullscreen inspection for every interactive viewer
document.querySelectorAll(".viewer").forEach(v=>{
  const b=document.createElement("button"); b.className="fsbtn"; b.textContent="⛶"; b.title="fullscreen inspection";
  b.onclick=(e)=>{ e.stopPropagation(); if(document.fullscreenElement) document.exitFullscreen(); else if(v.requestFullscreen) v.requestFullscreen(); };
  v.appendChild(b);
});

// Global click-to-enlarge image lightbox: wheel zoom, drag pan, Esc to close.
(function(){
  const lb = document.createElement("div");
  lb.id = "k2d-lb";
  lb.innerHTML = '<div class="lb-stage"><img id="k2d-lb-img" alt=""></div><div class="lb-cap" id="k2d-lb-cap"></div>';
  document.body.appendChild(lb);
  const li = document.getElementById("k2d-lb-img"), lc = document.getElementById("k2d-lb-cap");
  let z = 1, ox = 0, oy = 0, drag = null;
  const apply = () => { li.style.transform = `translate(${ox}px,${oy}px) scale(${z})`; };
  const reset = () => { z = 1; ox = oy = 0; apply(); };
  document.addEventListener("click", (e) => {
    const img = e.target && e.target.closest ? e.target.closest("img") : null;
    if (!img || img.id === "k2d-lb-img" || img.closest("#k2d-lb")) return;
    if (img.closest("#c-matches") || img.dataset.nozoom) return;  // has its own viewer
    if (!img.src) return;
    e.preventDefault();
    li.src = img.src;
    reset();
    lc.textContent = (img.alt || img.title || img.src.split("/").pop()) + "  ·  wheel = zoom · drag = pan · Esc closes";
    lb.classList.add("open");
  });
  lb.addEventListener("click", (e) => { if (e.target === lb || e.target.classList.contains("lb-stage")) lb.classList.remove("open"); });
  lb.addEventListener("wheel", (e) => {
    if (!lb.classList.contains("open")) return;
    e.preventDefault();
    const k = e.deltaY < 0 ? 1.15 : 0.87;
    const r = li.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    z = Math.max(0.2, Math.min(16, z * k));
    ox -= mx * (k - 1); oy -= my * (k - 1);
    apply();
  }, { passive: false });
  li.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, ox, oy }; li.style.cursor = "grabbing"; e.stopPropagation(); });
  window.addEventListener("pointermove", (e) => { if (!drag) return; ox = drag.ox + (e.clientX - drag.x); oy = drag.oy + (e.clientY - drag.y); apply(); });
  window.addEventListener("pointerup", () => { drag = null; li.style.cursor = "grab"; });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") lb.classList.remove("open"); });
})();
</script></body></html>"""


def render_html(doc: dict) -> str:
    """Build the workspace; images are embedded as base64 so it works from disk."""
    char = OUT / doc["id"]
    dyn = {"id": doc["id"], "layers": [], "motion": []}
    status_bits = []
    if doc.get("demo"):
        status_bits.append('<span class="badge warn">REFERENCE / DEMO &middot; derived from Forge bundle</span>')
    elif doc.get("metrics"):
        status_bits.append(f'<span class="badge">IoU {doc["metrics"]["iou"]}</span>')
        mae = doc["metrics"]["regions"]["face"]["mae"]
        status_bits.append(f'<span class="badge {"bad" if mae > 8.82 else "good"}">face MAE {mae}</span>')
    nd = len((doc.get("audit") or {}).get("defects") or [])
    if nd:
        status_bits.append(f'<span class="badge bad">{nd} audit defects</span>')
    status = "".join(status_bits)

    # sheets are referenced by relative path (same folder) - simpler and smaller
    sheets = {k: Path(v).name for k, v in (doc.get("sheets") or {}).items() if v}
    src_render = {}
    char_sheets = char / "sheets"
    # source & render as embedded images for the master viewer
    rgba = char / "rgba.png"
    if rgba.exists():
        src_render["src"] = png_b64(Image.open(rgba).convert("RGBA"))
    k2d = Path((doc.get("manifest", {}).get("rig") or {}).get("k2d") or char / f"{doc['id']}.k2d")
    if k2d.exists():
        _rest_hide = {"閉じ目R", "閉じ目L", "口P2L_0", "口P2L_1", "口P2L_2", "口P2L_3"}
        canvas, model, _ = render_bundle(k2d, hide_names=_rest_hide)
        src_render["render"] = png_b64(Image.fromarray((canvas * 255).astype(np.uint8)))
    for L in doc.get("layers") or []:
        fp = char_sheets / L["file"]
        if fp.exists():
            dyn["layers"].append({**L, "file": png_b64(Image.open(fp), max_side=900)})
    for f in doc.get("motion") or []:
        fp = char_sheets / f["file"]
        if fp.exists():
            dyn["motion"].append({**f, "file": png_b64(Image.open(fp), max_side=700)})
    dyn["sheets"] = {k: str(char_sheets / v) for k, v in sheets.items()}
    for k in list(dyn["sheets"]):
        p = char_sheets / sheets[k]
        if p.exists():
            dyn["sheets"][k] = png_b64(Image.open(p))
    dyn.update(src_render)
    dyn["display"] = doc.get("display")
    dyn["bundle_sha"] = doc.get("bundle_sha")
    dyn["active_bundle"] = doc.get("active_bundle")
    dyn["metrics"] = doc.get("metrics")
    dyn["manifest"] = doc.get("manifest")
    dyn["history"] = doc.get("history")
    dyn["audit"] = doc.get("audit")
    dyn["hybrid"] = doc.get("hybrid")
    dyn["performance"] = doc.get("performance")
    data = json.dumps(dyn, ensure_ascii=False).replace("</", "<\\/")
    return (HTML.replace("__ID__", html.escape(doc["id"]))
            .replace("__DISPLAY__", f" · {html.escape(doc['display'])}" if doc.get("display") else "")
            .replace("__STATUS__", status).replace("__DATA__", data))


# ---------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ids = a.id or ([p.parent.name for p in sorted(STUDIO.glob("*/character.json"))] if a.all else [])
    if not ids:
        ap.error("pass --id <id> (repeatable) or --all")
    summary = {}
    for cid in ids:
        if not (OUT / cid / "rgba.png").exists():
            print(f"[sheets] {cid}: no artwork yet, skipped")
            continue
        doc = collect(cid)
        if doc.get("error"):
            print(f"[sheets] {cid}: {doc['error']}")
            continue
        summary[cid] = {"sheets": {k: Path(v).name for k, v in (doc.get("sheets") or {}).items() if v},
                        "metrics": doc.get("metrics"),
                        "audit_defects": len((doc.get("audit") or {}).get("defects") or [])}
        print(f"[sheets] {cid}: workspace -> {OUT / cid / 'sheets' / 'index.html'}")
        m = doc.get("metrics") or {}
        if m:
            print(f"         iou={m['iou']} face(mae={m['regions']['face']['mae']}) "
                  f"audit_defects={summary[cid]['audit_defects']}")
    if a.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
