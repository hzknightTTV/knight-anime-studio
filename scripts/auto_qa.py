"""Automated visual QA, defect correction and quality-based regeneration routing.

One command inspects a character's decomposed layers and rigged composite,
classifies every defect into an actionable category (owning stage + severity),
repairs the safe ones in a disposable copy (or in place with --apply), and
routes quality-driven regeneration through the model registry.

Pipeline
--------
1. inspect   - visual_qa's existing checks are imported and run as-is (their
               thresholds live in visual_qa.THRESH and are never duplicated),
               plus auto_qa's own pixel metrics on every layer and on the
               composited / rigged image: sharpness, contrast, alpha coverage,
               drift vs the source art, border slivers, out-of-silhouette spill.
2. classify  - DEFECT_CLASSES maps each finding to
               (severity, owning stage, auto-fix action, routing category):
               halo_soft_fringe, sliver_pixels, out_of_silhouette_spill,
               source_color_drift, composite_drift, mouth_cavity_out_of_lips,
               empty_layer, low_sharpness, face_geometry.
3. correct   - only the safe repair defects: scripts/repair_layers.py and then
               scripts/clip_layers_to_source.py, run in a COPY of the character
               dir under a QA workspace unless --apply is given. A before/after
               report JSON + contact sheet is written next to that copy.
4. route     - per defect category, rank providers with
               image_router.score() (or image_router.ranked() with --probe)
               from studio/router_config.json, rank models by their category
               strength, and emit the exact image_router.py generate command.
               --execute runs it through the existing provider path, and only
               when that provider is actually available.

Usage:
  python scripts/auto_qa.py --id knight_operator_v4 --dry-run
  python scripts/auto_qa.py --id knight_operator_v4              # repair in a copy
  python scripts/auto_qa.py --id knight_operator_v4 --apply      # repair in place
  python scripts/auto_qa.py --id knight_operator_v4 --execute    # regenerate defects

QA_TMP (default: <system temp>/auto_qa) holds the disposable copies.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import evolve          # noqa: E402  image metrics + cumulative degradation guard
import image_router    # noqa: E402  provider scoring/ranking + generation path
import visual_qa       # noqa: E402  deterministic checks + THRESH

OUT = LAB / "outputs" / "studio"
ROUTER_CONFIG = LAB / "studio" / "router_config.json"
QA_TMP = Path(os.environ.get("AUTO_QA_TMP") or (Path(tempfile.gettempdir()) / "auto_qa"))
SKIP_FILES = {"reconstruction.png", "src_img.png", "src_head.png"}
SKIP_SUFFIXES = ("_depth.png", ".orig")
# layer names whose absence/emptiness actually blocks the rig
CORE_LAYERS = {"face.png", "head.png", "mouth.png", "eyewhite.png", "irides.png",
               "eyelash.png", "eyebrow.png", "nose.png", "neck.png",
               "back hair.png", "front hair.png"}

# auto_qa-only metric thresholds. Face/composite gates stay in visual_qa.THRESH.
EXTRA = {
    "sharpness_min": 8.0,       # same scale as evolve.image_qa's min_sharp default
    "layer_mae": 12.0,         # layer vs source color drift on shared visible px
    "composite_raw_mae": 15.0,  # raw layer-stack MAE (V3 measured 5.45)
    "spill_px": 200,           # alpha outside the dilated source silhouette
    "min_shared_px": 256,      # ignore color drift on tiny features (AA noise)
    "min_opaque_for_sharpness": 400,
    "empty_max_alpha": 64,     # no opaque px and alpha max below this = empty layer
}

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}

# class -> severity, owning stage, auto-fix action, router strength category
DEFECT_CLASSES = {
    "halo_soft_fringe":        {"severity": "medium",   "stage": "repair",     "fix": "clip",        "route": "anime"},
    "sliver_pixels":           {"severity": "medium",   "stage": "repair",     "fix": "clip",        "route": "anime"},
    "out_of_silhouette_spill": {"severity": "high",     "stage": "repair",     "fix": "clip",        "route": "character_concept"},
    "source_color_drift":      {"severity": "medium",   "stage": "repair",     "fix": "repair+clip", "route": "anime"},
    "composite_drift":         {"severity": "high",     "stage": "repair",     "fix": "repair+clip", "route": "anime"},
    "mouth_cavity_out_of_lips": {"severity": "critical", "stage": "open-mouth", "fix": None,          "route": "anime"},
    "empty_layer":             {"severity": "high",     "stage": "regenerate", "fix": None,          "route": "character_concept"},
    "low_sharpness":           {"severity": "medium",   "stage": "regenerate", "fix": None,          "route": "anime"},
    "face_geometry":           {"severity": "high",     "stage": "rig",        "fix": None,          "route": "anime"},
    # render-level checks (scripts/render_qa.py): what the stage actually draws
    "missing_body_region":     {"severity": "critical", "stage": "regenerate", "fix": None,          "route": "character_concept"},
    "disconnected_limb":       {"severity": "critical", "stage": "rig",        "fix": None,          "route": "anime"},
    "misplaced_feature":       {"severity": "high",     "stage": "rig",        "fix": None,          "route": "anime"},
    "proportion_mismatch":     {"severity": "high",     "stage": "rig",        "fix": None,          "route": "character_concept"},
    "layer_misalignment":      {"severity": "high",     "stage": "rig",        "fix": None,          "route": "anime"},
}

# visual_qa failure text -> defect class (cavity before mouth: its message says "mouth")
FAIL_RULES = (
    ("touching the canvas border", "sliver_pixels"),
    ("bright halo", "halo_soft_fringe"),
    ("cavity", "mouth_cavity_out_of_lips"),
    ("composite MAE", "composite_drift"),
    ("composite SSIM", "composite_drift"),
    ("missing face/mouth", "face_geometry"),
    ("mouth", "face_geometry"),
    ("nose", "face_geometry"),
    ("eye", "face_geometry"),
)

DEFECT_HINTS = {
    "face_geometry": "detailed symmetrical anime face, eyes above a centered small mouth, clean lineart",
    "mouth_cavity_out_of_lips": "small closed mouth, lips only, no oversized dark mouth cavity",
    "low_sharpness": "sharp crisp lineart, high detail, no blur",
    "halo_soft_fringe": "clean solid silhouette, no white fringe or glow around edges",
    "sliver_pixels": "clean solid silhouette, no stray pixels at the canvas edge",
    "out_of_silhouette_spill": "clean solid silhouette, nothing outside the character outline",
    "empty_layer": "complete character, every visible part present, no missing layers",
    "source_color_drift": "faithful colors matching the reference artwork",
    "composite_drift": "faithful colors matching the reference artwork",
}
NEG_EXTRA = {
    "face_geometry": "bad anatomy, asymmetric eyes, misplaced mouth, extra mouth",
    "mouth_cavity_out_of_lips": "oversized mouth, open mouth, bad lips",
    "low_sharpness": "blurry, lowres, soft focus",
    "halo_soft_fringe": "halo, white fringe, glow, soft edge",
    "sliver_pixels": "stray pixels, cropped",
    "out_of_silhouette_spill": "spill, extra limbs, disconnected parts",
    "empty_layer": "missing parts, incomplete character",
    "source_color_drift": "washed out, wrong colors",
    "composite_drift": "washed out, wrong colors",
}


# ---------------------------------------------------------------- defects
def make_defect(cls: str, detail: str, layer: str = "", severity: str | None = None,
                stage: str | None = None, region: str = "") -> dict:
    meta = DEFECT_CLASSES[cls]
    return {"class": cls, "detail": detail, "layer": layer, "region": region,
            "severity": severity or meta["severity"],
            "stage": stage or meta["stage"],
            "route_category": meta["route"],
            "auto_fixable": meta["fix"] is not None,
            "fix": meta["fix"]}


def defect_from_failure(text: str) -> dict:
    """Map one visual_qa failure string onto a defect class (never dropped)."""
    m = re.match(r"^(.+?\.png):", text)
    layer = m.group(1) if m else ""
    for needle, cls in FAIL_RULES:
        if needle in text:
            return make_defect(cls, text, layer=layer)
    return make_defect("face_geometry", text, layer=layer)


def correction_actions(defects: list[dict]) -> list[str]:
    """Safe repair actions, in the documented order (recolor, then clip/dehalo)."""
    fixes = {d.get("fix") for d in defects if d.get("auto_fixable")}
    actions = []
    if any(f and "repair" in f for f in fixes):
        actions.append("repair")
    if any(f and "clip" in f for f in fixes):
        actions.append("clip")
    return actions


# ---------------------------------------------------------------- pixel helpers
def color_layers(d: Path) -> list[Path]:
    if not d.exists():
        return []
    return [p for p in sorted(d.glob("*.png"))
            if p.name not in SKIP_FILES and not p.name.endswith(SKIP_SUFFIXES)]


def flat_rgb(a: np.ndarray) -> np.ndarray:
    """RGB flattened over white, matching visual_qa's composite comparison."""
    rgb = a[:, :, :3].astype(np.float32)
    al = a[:, :, 3:4].astype(np.float32) / 255.0
    return rgb * al + (1.0 - al) * 255.0


def source_for_layer(source: np.ndarray, crop: list | None, size: tuple) -> np.ndarray:
    src = source
    if crop:
        x0, y0, x1, y1 = [int(v) for v in crop]
        src = src[y0:y1, x0:x1]
    if src.shape[:2] != tuple(size):
        src = cv2.resize(src, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return src


def _masked_sharpness(gray: np.ndarray, mask: np.ndarray) -> float:
    m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if m.sum() < 10:
        m = mask
    if m.sum() < 10:
        return 0.0
    lap = cv2.Laplacian(np.where(mask, gray, 0).astype(np.uint8), cv2.CV_64F)
    return float(lap[m].var())


def rgba_stats(a: np.ndarray) -> dict:
    al = a[:, :, 3]
    vis = al > 8
    gray = a[:, :, :3].astype(np.float32).mean(axis=2)
    return {"alpha_max": int(al.max()),
            "coverage": round(float(vis.mean()), 4),
            "opaque_px": int((al > 180).sum()),
            "sharpness": round(_masked_sharpness(gray, vis), 2),
            "contrast": round(float(gray[vis].std()), 2) if vis.any() else 0.0}


def border_px(alpha: np.ndarray) -> int:
    a = alpha
    return int(((a[:2, :] > 8).sum() + (a[-2:, :] > 8).sum()
                + (a[:, :2] > 8).sum() + (a[:, -2:] > 8).sum()))


def spill_px(layer_alpha: np.ndarray, source_alpha: np.ndarray, band: int = 6) -> int:
    if source_alpha.shape != layer_alpha.shape:
        source_alpha = cv2.resize(source_alpha, (layer_alpha.shape[1], layer_alpha.shape[0]),
                                  interpolation=cv2.INTER_AREA)
    k = band * 2 + 1
    allowed = cv2.dilate((source_alpha > 20).astype(np.uint8), np.ones((k, k), np.uint8))
    return int(((layer_alpha > 8) & (allowed == 0)).sum())


def drift_mae(a: np.ndarray, src: np.ndarray) -> float | None:
    m = (a[:, :, 3] > 180) & (src[:, :, 3] > 180)
    if m.sum() < 50:
        return None
    return round(float(np.abs(flat_rgb(a)[m] - flat_rgb(src)[m]).mean()), 2)


def alpha_over(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    d = dst.astype(np.float32) / 255.0
    s = src.astype(np.float32) / 255.0
    if s.shape != d.shape:
        s = cv2.resize(s, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)
    sa, da = s[..., 3:4], d[..., 3:4]
    oa = sa + da * (1 - sa)
    w = np.where(oa > 1e-6, sa / np.maximum(oa, 1e-6), 0.0)
    out = np.zeros_like(d)
    out[..., :3] = s[..., :3] * w + d[..., :3] * (1 - w)
    out[..., 3:4] = oa
    return (np.clip(out, 0.0, 1.0) * 255).astype(np.uint8)


def composite_layers(d: Path) -> np.ndarray | None:
    comp = None
    for p in color_layers(d):
        im = np.array(Image.open(p).convert("RGBA")).astype(np.float32)
        if comp is None:
            comp = np.zeros_like(im)
        if im.shape != comp.shape:
            im = cv2.resize(im, (comp.shape[1], comp.shape[0]), interpolation=cv2.INTER_AREA)
        sa, da = im[..., 3:4] / 255.0, comp[..., 3:4] / 255.0
        oa = sa + da * (1 - sa)
        w = np.where(oa > 1e-6, sa / np.maximum(oa, 1e-6), 0.0)
        comp[..., :3] = im[..., :3] * w + comp[..., :3] * (1 - w)
        comp[..., 3:4] = oa * 255
    return comp.astype(np.uint8) if comp is not None else None


def _ssim(a_gray: np.ndarray, b_gray: np.ndarray):
    try:
        from skimage.metrics import structural_similarity as ssim
        return round(float(ssim(a_gray, b_gray, data_range=255)), 4)
    except ImportError:
        return None


def composite_metrics(comp: np.ndarray, src: np.ndarray) -> dict:
    m = rgba_stats(comp)
    vis = src[:, :, 3] > 25
    if not vis.any():
        return m
    fa, fb = flat_rgb(comp), flat_rgb(src)
    m["source_mae"] = round(float(np.abs(fa[vis] - fb[vis]).mean()), 2)
    # visual_qa's source-preserving comparison isolates alpha mismatch
    faithful = comp.copy()
    faithful[vis] = src[vis]
    m["faithful_mae"] = round(float(np.abs(flat_rgb(faithful)[vis] - fb[vis]).mean()), 2)
    m["alpha_gap"] = round(float(np.abs(comp[:, :, 3].astype(np.float32) - src[:, :, 3])[vis].mean()), 2)
    ga = cv2.cvtColor(fa.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(fb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    s = _ssim(ga, gb)
    if s is not None:
        m["ssim"] = s
    elif ga.std() and gb.std():
        m["corr"] = round(float(np.corrcoef(ga.ravel(), gb.ravel())[0, 1]), 4)
    return m


def layer_metrics(p: Path, source: np.ndarray, crop: list | None) -> dict:
    a = np.array(Image.open(p).convert("RGBA"))
    m = rgba_stats(a)
    src = source_for_layer(source, crop, a.shape[:2])
    m["border_px"] = border_px(a[:, :, 3])
    m["spill_px"] = spill_px(a[:, :, 3], src[:, :, 3])
    m["source_mae"] = drift_mae(a, src)
    m["shared_px"] = int(((a[:, :, 3] > 180) & (src[:, :, 3] > 180)).sum())
    return m


def diff_bbox(a: np.ndarray, b: np.ndarray, thresh: int = 16) -> list | None:
    diff = (np.abs(a[:, :, :3].astype(np.int16) - b[:, :, :3].astype(np.int16)).max(axis=2) > thresh)
    diff &= (a[:, :, 3] > 8) | (b[:, :, 3] > 8)
    ys, xs = np.where(diff)
    if not len(ys):
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _outside(box: list | None, outer: list, pad: int) -> bool:
    if box is None:
        return False
    return (box[0] < outer[0] - pad or box[1] < outer[1] - pad
            or box[2] > outer[2] + pad or box[3] > outer[3] + pad)


# ---------------------------------------------------------------- inspection
def inspect_character(char_dir: Path) -> dict:
    """Run every check on one character dir; return defects, notes and metrics."""
    cid = char_dir.name
    head, full = char_dir / "head" / cid, char_dir / "full" / cid
    source = visual_qa.load_rgba(char_dir / "rgba.png")
    defects: list[dict] = []
    notes: list[dict] = []
    metrics: dict = {"char": cid, "layers": {"full": {}, "head": {}}, "checks": {}}
    if source is None:
        defects.append(make_defect("empty_layer", "source rgba.png missing",
                                   layer="rgba.png", severity="critical"))
        return {"char": cid, "verdict": "block", "defects": defects, "notes": notes, "metrics": metrics}

    crop = None
    meta = head / "head_crop_meta.json"
    if meta.exists():
        crop = [int(v) for v in json.loads(meta.read_text())["box"]]

    # ---- visual_qa checks: same functions, thresholds stay in visual_qa.THRESH
    checks = (
        ("facial_geometry", lambda f: visual_qa.check_facial_geometry(head, {}, f)),
        ("mouth_cavity", lambda f: visual_qa.check_mouth_cavity(char_dir, head, {}, f)),
        ("alpha_hygiene", lambda f: visual_qa.check_alpha_hygiene(full, {}, f, char_dir / "rgba.png")),
        ("composite_fidelity", lambda f: visual_qa.check_composite(char_dir, full, {}, f)),
    )
    for name, call in checks:
        fails: list[str] = []
        try:
            metrics["checks"][name] = call(fails)
        except Exception as e:  # e.g. skimage missing - fall back below, never crash
            notes.append({"check": name, "skipped": f"{type(e).__name__}: {e}"})
        for text in fails:
            defects.append(defect_from_failure(text))

    # ---- per-layer pixel metrics
    for label, d, crop_box in (("full", full, None), ("head", head, crop)):
        for p in color_layers(d):
            lm = layer_metrics(p, source, crop_box)
            metrics["layers"][label][p.name] = lm
            where = f"{label}/{p.name}"
            if lm["opaque_px"] == 0 and lm["alpha_max"] <= EXTRA["empty_max_alpha"]:
                sev = "high" if p.name in CORE_LAYERS else "low"
                defects.append(make_defect("empty_layer",
                                           f"{where}: no opaque pixels (alpha max {lm['alpha_max']})",
                                           layer=where, severity=sev))
                continue
            if lm["border_px"] > visual_qa.THRESH["sliver_px"] and label == "full":
                # head layers are a 2x face CROP: touching the crop edge is expected
                defects.append(make_defect("sliver_pixels",
                                           f"{where}: {lm['border_px']}px touching the canvas border",
                                           layer=where))
            if lm["spill_px"] > EXTRA["spill_px"]:
                sev = "high" if lm["spill_px"] > 4 * EXTRA["spill_px"] else "medium"
                defects.append(make_defect("out_of_silhouette_spill",
                                           f"{where}: {lm['spill_px']}px outside the source silhouette",
                                           layer=where, severity=sev))
            if (lm["source_mae"] is not None and lm["shared_px"] >= EXTRA["min_shared_px"]
                    and lm["source_mae"] > EXTRA["layer_mae"]):
                defects.append(make_defect("source_color_drift",
                                           f"{where}: MAE {lm['source_mae']} vs source on "
                                           f"{lm['shared_px']} shared px", layer=where))

    # ---- composite + rigged composite metrics
    comp = composite_layers(full)
    if comp is not None:
        cm = composite_metrics(comp, source)
        metrics["composite"] = cm
        if cm.get("faithful_mae", 0) > visual_qa.THRESH["composite_mae"]:
            defects.append(make_defect("composite_drift", f"composite MAE {cm['faithful_mae']} > "
                                       f"{visual_qa.THRESH['composite_mae']}", region="composite"))
        if cm.get("ssim") is not None and cm["ssim"] < visual_qa.THRESH["composite_ssim"]:
            defects.append(make_defect("composite_drift", f"composite SSIM {cm['ssim']} < "
                                       f"{visual_qa.THRESH['composite_ssim']}", region="composite"))
        if cm.get("source_mae", 0) > EXTRA["composite_raw_mae"]:
            defects.append(make_defect("composite_drift",
                                       f"raw layer-stack MAE {cm['source_mae']} vs source",
                                       region="composite", severity="medium"))
        if cm["coverage"] > 0 and cm.get("alpha_gap", 0) > 25:
            defects.append(make_defect("composite_drift",
                                       f"alpha gap {cm['alpha_gap']} vs source", region="composite"))
        if cm["sharpness"] < EXTRA["sharpness_min"]:
            defects.append(make_defect("low_sharpness",
                                       f"composite sharpness {cm['sharpness']} < {EXTRA['sharpness_min']}",
                                       region="composite"))

    hcomp = composite_layers(head)
    if hcomp is not None:
        src_head = source_for_layer(source, crop, hcomp.shape[:2])
        metrics["composite_head"] = composite_metrics(hcomp, src_head)

    om = visual_qa.load_rgba(char_dir / "open_mouth.png")
    if om is not None:
        om_stats = rgba_stats(om)
        om_stats["border_px"] = border_px(om[:, :, 3])
        om_stats["spill_px"] = spill_px(om[:, :, 3], source[:, :, 3])
        metrics["open_mouth"] = om_stats
        if om_stats["opaque_px"] == 0:
            defects.append(make_defect("mouth_cavity_out_of_lips", "open_mouth.png is empty",
                                       layer="open_mouth.png"))
        elif om_stats["spill_px"] > EXTRA["spill_px"]:
            defects.append(make_defect("mouth_cavity_out_of_lips",
                                       f"open_mouth.png paints {om_stats['spill_px']}px outside "
                                       "the source silhouette", layer="open_mouth.png"))
        if comp is not None:
            rig = alpha_over(comp, om)
            rm = composite_metrics(rig, source)
            metrics["rigged_composite"] = rm
            if rm["sharpness"] < EXTRA["sharpness_min"]:
                defects.append(make_defect("low_sharpness",
                                           f"rigged composite sharpness {rm['sharpness']} < "
                                           f"{EXTRA['sharpness_min']}", region="rigged_composite"))
            mouth_p = full / "mouth.png"
            mb = None
            if mouth_p.exists():
                mb = visual_qa.clean_bbox(np.array(Image.open(mouth_p).convert("RGBA"))[:, :, 3])
            # open_mouth.png is an edit of the SOURCE art: diffing it against the
            # layer composite would just measure composite-vs-source everywhere
            box = diff_bbox(om, source)
            if mb and _outside(box, mb, max(mb[2] - mb[0], mb[3] - mb[1]) * 2):
                defects.append(make_defect("mouth_cavity_out_of_lips",
                                           f"open-mouth paint at {box} is far outside the lips {mb}",
                                           layer="open_mouth.png"))

    # ---- render-level QA: composite the .k2d and compare it with the source
    k2d = find_k2d(cid)
    if k2d is None:
        notes.append({"check": "render_qa", "skipped": "no rigged .k2d in the manifest"})
    else:
        rq = run_render_qa(k2d, char_dir / "rgba.png", QA_TMP / cid / "render_qa")
        metrics["render_qa"] = {k: rq.get(k) for k in
                                ("silhouette_iou", "profile_corr", "region_coverage",
                                 "detached", "pass", "failures", "error")}
        if rq.get("error"):
            notes.append({"check": "render_qa", "error": rq["error"]})
        for f in rq.get("failures") or []:
            cls = next((c for token, c in RENDER_FAIL_CLASSES if token in f), "layer_misalignment")
            defects.append(make_defect(cls, f, region="render"))

    verdict = ("block" if any(d["severity"] in ("high", "critical") for d in defects)
               else "warn" if defects else "pass")
    return {"char": cid, "verdict": verdict, "defects": defects, "notes": notes, "metrics": metrics}


RENDER_FAIL_CLASSES = (
    ("missing body region", "missing_body_region"),
    ("silhouette IoU", "missing_body_region"),
    ("disconnected", "disconnected_limb"),
    ("facial feature", "misplaced_feature"),
    ("profile", "proportion_mismatch"),
    ("layers outside", "layer_misalignment"),
)


def find_k2d(cid: str) -> Path | None:
    man = LAB / "studio" / cid / "character.json"
    try:
        k = json.loads(man.read_text(encoding="utf-8")).get("rig", {}).get("k2d", "")
    except (OSError, json.JSONDecodeError):
        return None
    return Path(k) if k and Path(k).exists() else None


def run_render_qa(k2d: Path, source: Path, out_dir: Path, timeout: int = 600) -> dict:
    """Render the bundle and validate it against the source (scripts/render_qa.py)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = out_dir / "render_qa.json"
    cmd = [sys.executable, str(SCRIPTS / "render_qa.py"), "--id", k2d.stem,
           "--k2d", str(k2d), "--source", str(source),
           "--json-out", str(rep), "--sheet", str(out_dir / "render_qa_sheet.png")]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"pass": None, "failures": [], "error": f"timeout after {timeout}s"}
    try:
        return json.loads(rep.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"pass": None, "failures": [], "error": (r.stderr or "").strip()[-400:]}


# ---------------------------------------------------------------- workspace
def stage_workspace(char_dir: Path, dest_root: Path | None = None) -> Path:
    """Copy the inputs the repair stages touch into a disposable QA workspace."""
    cid = char_dir.name
    root = dest_root or (QA_TMP / f"{cid}_{time.strftime('%Y%m%d_%H%M%S')}")
    ws = root / cid
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True, exist_ok=True)
    for name in ("rgba.png", "open_mouth.png"):
        src = char_dir / name
        if src.exists():
            shutil.copy2(src, ws / name)
    for sub in ("full", "head"):
        s = char_dir / sub / cid
        if not s.exists():
            continue
        t = ws / sub / cid
        t.mkdir(parents=True, exist_ok=True)
        for p in color_layers(s):
            shutil.copy2(p, t / p.name)
        meta = s / "head_crop_meta.json"
        if meta.exists():
            shutil.copy2(meta, t / "head_crop_meta.json")
    return ws


def run_corrections(ws: Path, actions: list[str], timeout: int = 3600) -> list[dict]:
    """Invoke the existing repair stages against the workspace character dir."""
    cid = ws.name
    runs = []
    for action in actions:
        script = {"repair": "repair_layers.py", "clip": "clip_layers_to_source.py"}[action]
        cmd = [sys.executable, str(SCRIPTS / script),
               "--source", str(ws / "rgba.png"),
               "--full", str(ws / "full" / cid),
               "--head", str(ws / "head" / cid)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            tail = (r.stdout or "").strip().splitlines()[-8:]
            if r.returncode:
                tail += (r.stderr or "").strip().splitlines()[-4:]
            runs.append({"action": action, "cmd": cmd, "returncode": r.returncode, "tail": tail})
        except subprocess.TimeoutExpired:
            runs.append({"action": action, "cmd": cmd, "returncode": -1,
                         "tail": [f"timeout after {timeout}s"]})
    return runs


# ---------------------------------------------------------------- routing
def load_router_config(path: Path | None = None) -> dict:
    return json.loads(Path(path or ROUTER_CONFIG).read_text(encoding="utf-8"))


def provider_entries(cfg: dict) -> dict:
    """Config-only provider entries shaped like image_router.provider_status().

    No network and no ComfyUI probe: a provider is 'available' unless it is
    disabled or a credential it declares is missing from the environment.
    """
    entries = {}
    for pid, p in cfg.get("providers", {}).items():
        missing = [e for e in p.get("env", []) if not os.environ.get(e)]
        entries[pid] = {
            "id": pid, "kind": p.get("kind", ""), "enabled": p.get("enabled", True),
            "quality": p.get("quality", 0.0), "latency_sec": p.get("latency_sec", 3600),
            "capabilities": p.get("capabilities", []), "quota": p.get("quota", {}),
            "success_rate": None, "missing_env": missing,
            "status": ("disabled" if not p.get("enabled", True)
                       else "credentials_missing" if missing else "available"),
        }
    return entries


def provider_ranking(cfg: dict, category: str, probe: bool = False,
                     state: dict | None = None) -> list[dict]:
    """Providers ranked for txt2img with image_router.score() (ranked() when probing)."""
    want = ["txt2img"]
    if probe:
        rows = image_router.ranked(want, cfg, state or image_router.load_state(), category)
    else:
        rows = []
        for pid, entry in provider_entries(cfg).items():
            s = image_router.score(entry, cfg, want, category)
            if s is not None:
                rows.append((s, pid, entry))
        rows.sort(key=lambda r: -r[0])
    return [{"score": s, "provider": pid, "status": e["status"], "quality": e["quality"],
             "latency_sec": e["latency_sec"]} for s, pid, e in rows]


def model_ranking(cfg: dict, category: str, providers: set | None = None) -> list[dict]:
    rows = []
    for mid, m in cfg.get("models", {}).items():
        pid = m.get("provider", "")
        if providers is not None and pid not in providers:
            continue
        rows.append({"model": mid, "provider": pid,
                     "strength": m.get("strengths", {}).get(category, 0.0),
                     "quality": m.get("quality", 0.0)})
    rows.sort(key=lambda r: (-r["strength"], -r["quality"]))
    return rows


def _one_line(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace('"', "")).strip()


def regen_prompt(char_id: str, base_prompt: str, base_negative: str,
                 classes: list[str]) -> tuple[str, str]:
    base = base_prompt.strip() or \
        f"{char_id.replace('_', ' ')}, anime character, full body, transparent background"
    prompt = ", ".join([base] + [DEFECT_HINTS[c] for c in classes if DEFECT_HINTS.get(c)])
    negatives = [base_negative.strip() or image_router.NEG_DEFAULT]
    negatives += [NEG_EXTRA[c] for c in classes if NEG_EXTRA.get(c)]
    return _one_line(prompt), _one_line(", ".join(negatives))


def route_defects(defects: list[dict], cfg: dict, char_id: str, out_dir: Path,
                  base_prompt: str = "", base_negative: str = "", width: int = 832,
                  height: int = 1216, seed: int = 42, probe: bool = False,
                  state: dict | None = None, min_severity: str = "medium") -> list[dict]:
    """Quality-driven regeneration plan per defect category (never invents providers)."""
    groups: dict = {}
    for d in defects:
        if SEVERITY_ORDER[d["severity"]] < SEVERITY_ORDER[min_severity]:
            continue
        g = groups.setdefault(d["route_category"], {"classes": [], "severity": "low", "layers": []})
        if d["class"] not in g["classes"]:
            g["classes"].append(d["class"])
        if SEVERITY_ORDER[d["severity"]] > SEVERITY_ORDER[g["severity"]]:
            g["severity"] = d["severity"]
        if d.get("layer") and d["layer"] not in g["layers"]:
            g["layers"].append(d["layer"])
    plans = []
    for cat, g in sorted(groups.items(), key=lambda kv: -SEVERITY_ORDER[kv[1]["severity"]]):
        rows = provider_ranking(cfg, cat, probe=probe, state=state)
        plan = {"category": cat, "defect_classes": g["classes"], "layers": g["layers"],
                "severity": g["severity"], "provider_status_source": "live" if probe else "config",
                "provider": None, "model": None, "command": None}
        if not rows:
            plan["note"] = "no free provider satisfies txt2img"
            plans.append(plan)
            continue
        best = rows[0]
        models = model_ranking(cfg, cat, {r["provider"] for r in rows[:3]})
        model = models[0]["model"] if models else ""
        prompt, negative = regen_prompt(char_id, base_prompt, base_negative, g["classes"])
        out = out_dir / f"{cat}_{time.strftime('%Y%m%d_%H%M%S')}.png"
        plan.update(provider=best["provider"], provider_score=best["score"], model=model,
                    prompt=prompt, negative=negative, out=str(out),
                    provider_ranking=rows[:5], model_ranking=models[:5])
        plan["command"] = (
            f'python scripts/image_router.py generate --provider {best["provider"]}'
            + (f' --model {model}' if model else "")
            + f' --category {cat} --prompt "{prompt}" --negative "{negative}"'
            + f' --width {width} --height {height} --seed {seed} --out "{out}"')
        plans.append(plan)
    return plans


def execute_plan(plan: dict, cfg: dict, width: int, height: int, seed: int,
                 steps: int, cfg_scale: float, denoise: float) -> dict:
    """Run one routed plan through image_router's existing provider path."""
    pid = plan.get("provider")
    if not pid:
        return {"ok": False, "reason": "no provider for this category"}
    entry = image_router.provider_status(pid, cfg, image_router.load_state())
    if entry["status"] != "available":
        return {"ok": False, "provider": pid, "reason": f"provider not available ({entry['status']})"}
    out = Path(plan["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    ns = argparse.Namespace(prompt=plan["prompt"], negative=plan["negative"],
                            width=width, height=height, seed=seed, steps=steps,
                            cfg=cfg_scale, pose="", reference="", denoise=denoise,
                            hires_steps=16, max_wait=900, model=plan.get("model") or "")
    r = image_router.generate_on(pid, cfg, ns, out)
    return {k: r.get(k) for k in ("ok", "provider", "sec", "out", "model", "tail")}


# ---------------------------------------------------------------- contact sheet
def sheet_entries(char_dir: Path, defects: list[dict], prefix: str,
                  max_items: int = 10) -> list:
    cid = char_dir.name
    entries = []
    src = char_dir / "rgba.png"
    if src.exists():
        entries.append((f"{prefix}: source", Image.open(src).convert("RGBA")))
    comp = composite_layers(char_dir / "full" / cid)
    if comp is not None:
        entries.append((f"{prefix}: composite", Image.fromarray(comp)))
    seen = set()
    for d in defects:
        layer = d.get("layer", "")
        if "/" not in layer or layer in seen:
            continue
        seen.add(layer)
        label, name = layer.split("/", 1)
        p = char_dir / label / cid / name
        if p.exists() and len(entries) < max_items:
            entries.append((f"{prefix}: {layer}", Image.open(p).convert("RGBA")))
    return entries


def build_contact_sheet(entries: list, out: Path, tile: int = 220, cols: int = 4) -> None:
    if not entries:
        return
    rows = (len(entries) + cols - 1) // cols
    bar = 22
    sheet = Image.new("RGB", (cols * (tile + 8) + 8, rows * (tile + bar + 8) + 8), (12, 12, 16))
    draw = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(entries):
        im = im.convert("RGBA")
        im.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        x = 8 + (i % cols) * (tile + 8) + (tile - im.width) // 2
        y = 8 + (i // cols) * (tile + bar + 8)
        draw.rectangle([x - 2, y - 2, x + im.width + 1, y + im.height + 1], fill=(30, 30, 36))
        sheet.paste(im, (x, y), im)
        draw.text((8 + (i % cols) * (tile + 8), y + im.height + 4), label[:38],
                  fill=(210, 210, 220))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


# ---------------------------------------------------------------- summary
def summarize(result: dict) -> None:
    b = result["before"]
    counts: dict = {}
    sev: dict = {}
    stages: dict = {}
    for d in b["defects"]:
        counts[d["class"]] = counts.get(d["class"], 0) + 1
        sev[d["severity"]] = sev.get(d["severity"], 0) + 1
        stages[d["stage"]] = stages.get(d["stage"], 0) + 1
    print(f"[auto_qa] {result['id']}  mode={result['mode']}  verdict={b['verdict']}")
    print(f"  defects: {len(b['defects'])}  " + "  ".join(f"{k}={v}" for k, v in sorted(sev.items())))
    if counts:
        print("  classes: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if stages:
        print("  stages:  " + "  ".join(f"{k}={v}" for k, v in sorted(stages.items())))
    for note in b["notes"]:
        print(f"  note: {note['check']} skipped ({note.get('skipped') or note.get('error')})")
    for plan in result.get("routing", []):
        if plan.get("provider"):
            print(f"  route {plan['category']} ({plan['severity']}) -> "
                  f"{plan['provider']}/{plan['model']} score={plan.get('provider_score')}")
            print(f"        {plan['command']}")
        else:
            print(f"  route {plan['category']} ({plan['severity']}) -> none ({plan.get('note')})")
    for c in result.get("corrections", []):
        print(f"  fix {c['action']}: rc={c['returncode']} {c['tail'][-1] if c['tail'] else ''}")
    if result.get("after"):
        print(f"  after: verdict={result['after']['verdict']} defects={len(result['after']['defects'])}")
    if result.get("corrections_guard"):
        g = result["corrections_guard"]
        print(f"  guard: degraded={g['degraded']} {g['reasons']}")
    if result.get("report_path"):
        print(f"  report: {result['report_path']}")
    if result.get("sheet_path"):
        print(f"  sheet:  {result['sheet_path']}")


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True, help="character id under outputs/studio")
    ap.add_argument("--studio-out", default=str(OUT))
    ap.add_argument("--router-config", default=str(ROUTER_CONFIG))
    ap.add_argument("--dry-run", action="store_true", help="inspect + route only, write nothing")
    ap.add_argument("--apply", action="store_true", help="repair in place instead of a QA copy")
    ap.add_argument("--execute", action="store_true",
                    help="run the routed regeneration through image_router")
    ap.add_argument("--probe", action="store_true",
                    help="live provider status for routing (network / ComfyUI probes)")
    ap.add_argument("--workspace", default="", help="workspace root for the correction copy")
    ap.add_argument("--out-dir", default="", help="report + contact sheet directory")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--denoise", type=float, default=0.5)
    ap.add_argument("--json", action="store_true", help="print the full report")
    args = ap.parse_args(argv)

    char_dir = Path(args.studio_out) / args.id
    if not char_dir.exists():
        print(f"[auto_qa] missing character dir {char_dir}")
        return 2
    cfg = load_router_config(Path(args.router_config))
    manifest = {}
    mp = LAB / "studio" / args.id / "character.json"
    if mp.exists():
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    mode = "dry-run" if args.dry_run else ("apply" if args.apply else "copy")
    result = {"schema": "knight_auto_qa/1", "id": args.id,
              "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": mode,
              "char_dir": str(char_dir), "before": inspect_character(char_dir)}
    regen_dir = (Path(args.out_dir) / "regen") if args.out_dir else (QA_TMP / "regen" / args.id)
    result["routing"] = route_defects(
        result["before"]["defects"], cfg, args.id, regen_dir,
        base_prompt=manifest.get("prompt", ""),
        base_negative=manifest.get("negative_prompt", ""),
        width=args.width, height=args.height, seed=args.seed, probe=args.probe)

    if not args.dry_run:
        actions = correction_actions(result["before"]["defects"])
        result["corrections"] = []
        if actions:
            entries_before = sheet_entries(char_dir, result["before"]["defects"], "before")
            ws_root = (Path(args.workspace) if args.workspace
                       else QA_TMP / f"{args.id}_{time.strftime('%Y%m%d_%H%M%S')}")
            target = char_dir if args.apply else stage_workspace(char_dir, ws_root)
            result["workspace"] = str(target)
            result["corrections"] = run_corrections(target, actions)
            result["after"] = inspect_character(target)
            before_c = result["before"]["metrics"].get("composite", {})
            after_c = result["after"]["metrics"].get("composite", {})
            # drift_same is disabled on purpose: a repair is not an evolution step
            degraded, reasons = evolve.is_degraded(
                after_c, before_c, {"sharpness_drop": 0.15, "contrast_drop": 0.25,
                                    "drift_same": 1.0001})
            result["corrections_guard"] = {
                "degraded": degraded, "reasons": reasons,
                "coverage": [before_c.get("coverage"), after_c.get("coverage")],
                "source_mae": [before_c.get("source_mae"), after_c.get("source_mae")],
            }
            rdir = Path(args.out_dir) if args.out_dir else (target / "qa_report")
            rdir.mkdir(parents=True, exist_ok=True)
            entries = entries_before + sheet_entries(target, result["after"]["defects"], "after")
            result["sheet_path"] = str(rdir / "auto_qa_sheet.png")
            build_contact_sheet(entries, Path(result["sheet_path"]))
            result["report_path"] = str(rdir / "auto_qa_report.json")
            Path(result["report_path"]).write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.execute:
        for plan in result["routing"]:
            if plan.get("provider"):
                plan["execute"] = execute_plan(plan, cfg, args.width, args.height,
                                               args.seed, args.steps, args.cfg, args.denoise)

    summarize(result)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["before"]["verdict"] == "block" else 0


if __name__ == "__main__":
    sys.exit(main())
