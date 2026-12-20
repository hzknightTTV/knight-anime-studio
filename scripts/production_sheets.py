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
from PIL import Image, ImageDraw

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


def fit(im: Image.Image, w: int, h: int) -> Image.Image:
    im = im.convert("RGBA")
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    return im


def tile_sheet(entries, cols=4, tile=300, label_h=22, bg=(24, 24, 28, 255)):
    """entries: [(label, PIL image)] -> labelled contact sheet."""
    if not entries:
        return None
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * (tile + 8) + 8, rows * (tile + label_h + 8) + 8), bg)
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(entries):
        im = fit(im, tile, tile)
        x = 8 + (i % cols) * (tile + 8) + (tile - im.width) // 2
        y = 8 + (i // cols) * (tile + label_h + 8) + (tile - im.height) // 2
        checker = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
        cd = ImageDraw.Draw(checker)
        for yy in range(0, tile, 16):
            for xx in range(0, tile, 16):
                if (xx // 16 + yy // 16) % 2 == 0:
                    cd.rectangle([xx, yy, xx + 15, yy + 15], fill=(36, 36, 40, 255))
        sheet.alpha_composite(checker, (8 + (i % cols) * (tile + 8),
                                        8 + (i // cols) * (tile + label_h + 8)))
        sheet.alpha_composite(im, (x, y))
        draw.text((8 + (i % cols) * (tile + 8) + 4,
                   8 + (i // cols) * (tile + label_h + 8) + tile + 4),
                  label[:52], fill=(225, 225, 232, 255))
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
    doc = {"id": cid, "when": time.strftime("%Y-%m-%d %H:%M:%S"),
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
    canvas = None
    model = None
    payload = None
    if k2d_path.exists():
        raw, jl, model = read_bundle(k2d_path)
        payload = raw[8 + jl:]
        canvas, _, _ = render_bundle(k2d_path)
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
    if model:
        doc["metrics"] = region_metrics(src, rend)

    # ---- master sheet: source | reconstruction | render
    recon = char / "full" / cid / "reconstruction.png"
    tiles = [("source artwork", Image.fromarray(src))]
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
    doc["sheets"]["components"] = save(tile_sheet(comp_entries, cols=5, tile=240),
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
    box = (max(0, hx[0] - 220), max(0, hx[1] - 220), min(W, hx[0] + 220), min(H, hx[1] + 220))
    if canvas is not None:
        face_tiles.append(("render face", Image.fromarray(rend).crop(box)))
    face_tiles.append(("source face", Image.fromarray(src).resize((W, H)).crop(box)))
    for L in (model or {}).get("layers", []):
        if L.get("name") in ("輪郭ベース", "頬", "鼻", "白目R", "白目L", "瞳ベースR", "瞳ベースL",
                             "上まつ毛R", "上まつ毛L", "下まつ毛R", "下まつ毛L", "眉R", "眉L", "口P2L_0"):
            try:
                tex = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
                face_tiles.append((L["name"], tex))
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
                hair_entries.append((f"bundle: {L['name']}", tex))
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
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--txt);font:13px/1.45 "Segoe UI",system-ui,sans-serif}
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
</style></head><body>
<header><h1>KNIGHT Anime Studio - review workspace</h1><span class="badge">__ID__</span>__STATUS__</header>
<nav id="nav"></nav>
<main id="main"></main>
<script>
const D = __DATA__;
const TABS = [["overview","Overview"],["master","Master"],["components","Components"],["facial","Facial"],["hair","Hair"],["rig","Rig"],["defects","Defects"],["hybrid","Evolution"],["motion","Motion"],["cinematic","Cinematic"],["performance","Performance"]];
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
function show(id){
  current=id;
  document.querySelectorAll("nav button").forEach(b=>b.classList.toggle("on",b.dataset.tab===id));
  document.querySelectorAll(".panel").forEach(p=>p.classList.toggle("on",p.id==="panel-"+id));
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
  iso.innerHTML=`<figure><img src="${L.file}"><figcaption>${esc(L.name)} - box ${L.box.join(",")}</figcaption></figure>`;
  vc.setLayers([L.file]); }
function renderComp(){ const files=layers.filter(l=>on.has(l.idx)).map(l=>l.file); vc.setLayers(files); }
const vc = viewer(comp.querySelector("#v-comp"), layers.map(l=>l.file));
comp.querySelector("#all-on").onclick=()=>{on=new Set(layers.map(l=>l.idx)); ll.querySelectorAll("input").forEach(i=>i.checked=true); renderComp();};
comp.querySelector("#all-off").onclick=()=>{on=new Set(); ll.querySelectorAll("input").forEach(i=>i.checked=false); renderComp();};
comp.querySelector("#reset").onclick=()=>{on=new Set(layers.map(l=>l.idx)); ll.querySelectorAll("input").forEach(i=>i.checked=true); renderComp();};

// ---------- simple sheet panels ----------
function sheetPanel(id, title, key, extra=""){
  panel(id, `<h2>${title}</h2>${img(D.sheets[key],"sheetimg")}${extra}`);
}
sheetPanel("facial","facial detail, expressions and visemes","facial");
sheetPanel("hair","hair separation, hidden-region reconstruction, textures","hair");
sheetPanel("rig","rig - layer boxes, waist split, pivots and limits","rig",
  `<p style="color:var(--dim)">cyan: bundle layer boxes and names. magenta: waistY split line. Hidden layers are skipped.</p>`);
sheetPanel("defects","defect sheet - missing regions (red), extra (green)","defects");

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

show("overview");
</script></body></html>"""


def render_html(doc: dict) -> str:
    """Build the workspace; images are embedded as base64 so it works from disk."""
    char = OUT / doc["id"]
    dyn = {"id": doc["id"], "layers": [], "motion": []}
    status_bits = []
    if doc.get("metrics"):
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
        canvas, model, _ = render_bundle(k2d)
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
    dyn["metrics"] = doc.get("metrics")
    dyn["manifest"] = doc.get("manifest")
    dyn["history"] = doc.get("history")
    dyn["audit"] = doc.get("audit")
    dyn["hybrid"] = doc.get("hybrid")
    dyn["performance"] = doc.get("performance")
    data = json.dumps(dyn, ensure_ascii=False).replace("</", "<\\/")
    return (HTML.replace("__ID__", html.escape(doc["id"]))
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
