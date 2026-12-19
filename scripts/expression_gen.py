"""Richer expression set for a decomposed character, adapted from PachiPakuGen.

PachiPakuGen (github.com/kazuya-bros/PachiPakuGen, MIT) is a SpriTalk material
maker: it does not hallucinate expressions itself, it fixes a 7-material target
set (eyes-closed + mouth closed/a/i/u/e/o), composites externally generated
parts back onto the source through an inferred edit mask, and interpolates the
blink / mouth frames with Practical-RIFE. This script adapts those ideas to our
head-layer pipeline and stays fully local and model-free except for the
optional RIFE pass:

  eyes:   half | closed           two-eye lids (one lid per eyewhite component)
  mouth:  open (mask-composited)   the open-mouth guide blended by mask, no seam
          a i u e o               vowel openings warped from the open mouth
  brows:  smile | angry | surprised  small on-model brow/mouth compositions
  rife:   eyes_blink_25/50/75, mouth_open_50   (optional, needs --rife-model)

Everything is written as transparent PNGs with the same layout as
expression_sheet.py (<out>/<name>.png) plus <out>/manifest.json recording how
each variant was made.

Usage:
  python scripts/expression_gen.py --layers outputs/studio/<id>/head/<id> \
      --open-mouth outputs/studio/<id>/open_mouth.png \
      --out outputs/studio/<id>/expressions_gen \
      [--rife-model path/to/rife.onnx] [--scale 2.0]

The RIFE model is src-tauri/models/rife.onnx in the PachiPakuGen repo (21 MB,
Practical-RIFE v4.9.2 exported to dynamic ONNX). It runs on CPU through
onnxruntime in a few tenths of a second per face crop; without it the RIFE
variants are skipped and everything else still runs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expression_sheet as es  # noqa: E402  (shared layer loading / lid painting)

MIN_EYE_AREA = 64
MANIFEST_SCHEMA = "knight_anime_studio/expressions-gen/1"


# --------------------------------------------------------------------------
# two-eye lids: expression_sheet paints the lid of the LARGEST eyewhite
# component only, so half/closed leave the other eye untouched. Paint one lid
# per component, restricted to that eye's region.
# --------------------------------------------------------------------------
def eye_boxes(eyewhite: np.ndarray) -> list[tuple[int, int, int, int]]:
    import cv2
    a = eyewhite[:, :, 3].copy()
    a[:6, :] = 0; a[-6:, :] = 0; a[:, :6] = 0; a[:, -6:] = 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats((a > 8).astype(np.uint8), 8)
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n)
             if stats[i, cv2.CC_STAT_AREA] >= MIN_EYE_AREA]
    return sorted(boxes)


def eye_variant(face: np.ndarray, eye_stack: list, frac: float, keep_stack: bool = True) -> Image.Image:
    """Per-eye lid, adapted from expression_sheet.lid_variant.

    Changes: one lid per eyewhite component (the original only paints the
    largest), skin is sampled from the cheek band (sampling beside the eye rows
    picked up eyeliner and painted a dark bar), the lash is a tapered curve
    along the lid line instead of the squashed eyelash band, and a fully
    closed lid can drop the residual iris sliver.
    """
    ew, ir, el = (list(eye_stack) + [None, None, None])[:3]
    h, w = face.shape[:2]
    im = Image.fromarray(face)
    for (bx, by, bw, bh) in eye_boxes(ew):
        x0, y0, x1, y1 = bx, by, bx + bw - 1, by + bh - 1
        px, py = max(2, bw // 8), max(2, bh // 3)
        rx0, ry0 = max(0, x0 - px), max(0, y0 - py)
        rx1, ry1 = min(w - 1, x1 + px), min(h - 1, y1 + py)
        t = 1.0 - max(0.0, min(1.0, frac))
        xs = np.arange(rx0, rx1 + 1)
        u = (xs - (rx0 + rx1) / 2.0) / max(1.0, (rx1 - rx0) / 2.0)
        lid_y = (ry0 + t * (ry1 - ry0) * (1.0 - 0.16 * u * u)).astype(np.int32)

        # 1. skin above the lid line: one cheek colour, slightly shaded toward
        # the lid line (the eye rows beside the eye are eyeliner, not skin)
        cur = np.array(im)
        fa = cur[:, :, 3]
        band_y0, band_y1 = min(h - 1, ry1 + 2), min(h, ry1 + 2 + max(6, bh))
        cols = np.arange(rx0, rx1 + 1)
        vals = cur[band_y0:band_y1, cols][fa[band_y0:band_y1, cols] > 200][:, :3]
        skin = np.median(vals, axis=0) if len(vals) else np.array([235, 205, 190])
        patch = np.zeros((h, w, 4), np.uint8)
        for xx in range(rx0, rx1 + 1):
            ly = int(lid_y[xx - rx0])
            # feather the patch sides and top so it never cuts the painted lash
            side = min(xx - rx0, rx1 - xx) / max(1.0, (rx1 - rx0) * 0.12)
            for yy in range(ry0, min(ly + 1, h)):
                top = min(1.0, (yy - ry0) / max(1.0, bh * 0.25))
                shade = 1.0 - 0.10 * max(0.0, 1.0 - (ly - yy) / max(1.0, bh * 0.8))
                a = 255 if yy < ly - 1 else int(255 * (1.0 - (yy - (ly - 1)) / 3.0))
                patch[yy, xx, :3] = np.clip(skin * shade, 0, 255).astype(np.uint8)
                patch[yy, xx, 3] = int(max(0, a) * min(1.0, side) * top)
        im = Image.alpha_composite(im, Image.fromarray(patch))

        # 2. keep the eye stack only below the lid line
        stack = np.zeros((h, w, 4), np.uint8)
        for layer in (ew, ir):
            if layer is not None:
                stack = np.array(Image.alpha_composite(Image.fromarray(stack), Image.fromarray(layer)))
        yy = np.arange(h)[:, None]
        below = np.zeros((h, w), bool)
        if keep_stack:
            below[:, rx0:rx1 + 1] = yy >= lid_y[None, :]
        stack[~below] = 0
        im = Image.alpha_composite(im, Image.fromarray(stack))

        # 3. tapered lash on the lid line
        if el is not None:
            reg = el[ry0:ry1 + 1, rx0:rx1 + 1]
            sel = reg[:, :, 3] > 200
            color = (tuple(int(v) for v in np.median(reg[:, :, :3][sel], axis=0))
                     if sel.any() else (40, 20, 24))
            m = np.zeros((h, w), np.float32)
            n = rx1 - rx0 + 1
            for i in range(n):
                uu = (i - (n - 1) / 2) / max(1.0, (n - 1) / 2)
                k = max(1.2, bh * 0.12 * (1.0 - abs(uu) ** 1.6))
                y = float(lid_y[i])
                for yy2 in range(max(0, int(y - k)), min(h, int(y + k) + 2)):
                    dd = abs(yy2 - y)
                    m[yy2, rx0 + i] = max(m[yy2, rx0 + i], max(
                        0.0, 1.0 - (dd / (k / 2 + 0.5)) ** 2) * (1.0 - 0.45 * abs(uu) ** 2))
            lash = np.zeros((h, w, 4), np.uint8)
            lash[:, :, :3] = color
            lash[:, :, 3] = (np.clip(m, 0, 1) * 230).astype(np.uint8)
            im = Image.alpha_composite(im, Image.fromarray(lash))
    return im


# --------------------------------------------------------------------------
# mask-composited open mouth: port of PachiPakuGen codex_expression_job.py
# (infer_edit_mask / match_candidate_to_source_boundary / composite_inside_mask)
# --------------------------------------------------------------------------
def infer_edit_mask(source: np.ndarray, candidate: np.ndarray, anchor,
                    percentile: int = 78, dilate: int = 5) -> np.ndarray:
    import cv2
    s = source[:, :, :3].astype(np.int16)
    c = candidate[:, :, :3].astype(np.int16)
    diff = np.max(np.abs(s - c), axis=2).astype(np.uint8)
    h, w = diff.shape
    roi = np.zeros((h, w), np.uint8)
    roi[:, :] = 255  # inputs are already cropped around the mouth
    values = diff[roi > 0]
    thr = max(14, int(np.percentile(values, percentile))) if values.size else 18
    mask = np.where((diff >= thr) & (roi > 0), 255, 0).astype(np.uint8)
    mask = cv2.medianBlur(mask, 3)
    mask = keep_nearby_components(mask, anchor, max_components=3)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, k, iterations=dilate)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return cv2.GaussianBlur(mask, (9, 9), 0)


def keep_nearby_components(mask: np.ndarray, anchor, max_components: int) -> np.ndarray:
    import cv2
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask
    ax, ay = anchor
    area_min = max(12, mask.shape[0] * mask.shape[1] // 50000)
    comps = []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < area_min:
            continue
        cx, cy = centroids[label]
        comps.append((((cx - ax) ** 2 + (cy - ay) ** 2) ** 0.5, -stats[label, cv2.CC_STAT_AREA], label))
    if not comps:
        return mask
    comps.sort()
    keep = {label for _, _, label in comps[:max_components]}
    return np.where(np.isin(labels, list(keep)), 255, 0).astype(np.uint8)


def match_boundary(source: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> np.ndarray:
    import cv2
    hard = (mask > 16).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    outer = cv2.dilate(hard, k, iterations=2)
    inner = cv2.erode(hard, k, iterations=1)
    ring = (outer > 0) & (inner == 0)
    if ring.sum() < 20:
        return candidate
    s = source[:, :, :3].astype(np.int16)
    c = candidate[:, :, :3].astype(np.int16)
    delta = np.median(s[ring] - c[ring], axis=0)
    if not np.all(np.isfinite(delta)):
        return candidate
    out = candidate.copy().astype(np.int16)
    out[:, :, :3] = np.clip(out[:, :, :3] + delta * 0.55, 0, 255)
    return out.astype(np.uint8)


def composite_inside(source: np.ndarray, candidate: np.ndarray, mask: np.ndarray) -> np.ndarray:
    a = (mask.astype(np.float32) / 255.0)[:, :, None]
    out = source.astype(np.float32)
    out[:, :, :3] = source[:, :, :3] * (1 - a) + candidate[:, :, :3].astype(np.float32) * a
    out[:, :, 3] = source[:, :, 3]
    return np.clip(out, 0, 255).astype(np.uint8)


def mouth_anchor(candidate: np.ndarray) -> tuple[float, float]:
    """Centroid of the dark painted cavity, else the crop centre."""
    dark = candidate[:, :, :3].mean(axis=2) < 100
    if candidate.shape[2] == 4:
        dark &= candidate[:, :, 3] > 32
    ys, xs = np.where(dark)
    if len(xs) == 0:
        return candidate.shape[1] / 2.0, candidate.shape[0] / 2.0
    return float(xs.mean()), float(ys.mean())


# --------------------------------------------------------------------------
# vowel openings: warp the painted cavity inside the lips
# --------------------------------------------------------------------------
def mouth_interior(open_crop: np.ndarray, neutral_crop: np.ndarray) -> np.ndarray:
    import cv2
    diff = np.max(np.abs(open_crop[:, :, :3].astype(int) - neutral_crop[:, :, :3].astype(int)), axis=2)
    dark = open_crop[:, :, :3].mean(axis=2) < 110
    seed = ((diff > 25) & dark).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    seed = cv2.dilate(seed, k, iterations=2)
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, k, iterations=3)
    cnts, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(seed)
    if cnts:
        cv2.drawContours(mask, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return mask


def warp_opening(open_crop: np.ndarray, interior: np.ndarray, fx: float, fy: float,
                 lip_w: int) -> np.ndarray:
    """Replace the cavity with a version scaled by (fx, fy) around its centre."""
    import cv2
    x, y, w, h = cv2.boundingRect(interior)
    if w < 2 or h < 2:
        return open_crop
    fx = min(fx, max(1.0, lip_w * 0.95 / w))  # never wider than the lips
    nw, nh = max(3, int(round(w * fx))), max(3, int(round(h * fy)))
    nw, nh = min(nw, open_crop.shape[1]), min(nh, open_crop.shape[0])
    patch = open_crop[y:y + h, x:x + w].copy()
    pa = interior[y:y + h, x:x + w]
    patch_r = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    a_r = cv2.resize(pa, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    a_r = cv2.GaussianBlur(a_r, (5, 5), 0)

    out = open_crop.copy()
    # leftover cavity that the smaller opening no longer covers: inpaint from
    # the surrounding lips instead of restoring the closed-mouth line
    warped = np.zeros_like(interior)
    px, py = int(round(x + w / 2 - nw / 2)), int(round(y + h / 2 - nh / 2))
    px = min(max(0, px), open_crop.shape[1] - nw)
    py = min(max(0, py), open_crop.shape[0] - nh)
    warped[py:py + nh, px:px + nw] = a_r
    leftover = (interior > 0) & (warped < 8)
    if leftover.any():
        out = cv2.inpaint(out[:, :, :3], leftover.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        out = np.dstack([out, open_crop[:, :, 3]])
    alpha = (a_r.astype(np.float32) / 255.0)[:, :, None]
    region = out[py:py + nh, px:px + nw]
    out[py:py + nh, px:px + nw, :3] = (patch_r[:, :, :3] * alpha + region[:, :, :3] * (1 - alpha)).astype(np.uint8)
    return out


# --------------------------------------------------------------------------
# optional RIFE in-betweens (PachiPakuGen's bundled rife.onnx, CPU)
# --------------------------------------------------------------------------
def rife_session(model_path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])


def rife_interpolate(sess, img0: Image.Image, img1: Image.Image, t: float) -> Image.Image:
    a0 = np.array(img0.convert("RGBA"))
    a1 = np.array(img1.convert("RGBA"))
    if a0.shape != a1.shape:
        raise ValueError("rife endpoints differ in size")
    h, w = a0.shape[:2]
    alpha = np.maximum(a0[:, :, 3], a1[:, :, 3])
    ys, xs = np.where(alpha > 8)
    if len(ys) == 0:
        return img0
    pad = 16
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + 1 + pad)
    ch, cw = y1 - y0, x1 - x0
    ph = ((ch - 1) // 64 + 1) * 64
    pw = ((cw - 1) // 64 + 1) * 64
    t0 = np.zeros((1, 3, ph, pw), np.float32)
    t1 = np.zeros_like(t0)
    t0[0, :, :ch, :cw] = a0[y0:y1, x0:x1, :3].transpose(2, 0, 1).astype(np.float32) / 255.0
    t1[0, :, :ch, :cw] = a1[y0:y1, x0:x1, :3].transpose(2, 0, 1).astype(np.float32) / 255.0
    out = sess.run(["output"], {
        "img0": t0, "img1": t1, "timestep": np.array([t], np.float32),
    })[0]
    rgb = (np.clip(out[0, :, :ch, :cw], 0, 1).transpose(1, 2, 0) * 255).astype(np.uint8)
    res = a0.copy()
    res[y0:y1, x0:x1, :3] = rgb
    res[:, :, 3] = ((1 - t) * a0[:, :, 3].astype(np.float32) + t * a1[:, :, 3].astype(np.float32)).astype(np.uint8)
    return Image.fromarray(res)


# --------------------------------------------------------------------------
def contact_sheet(variants: dict, out: Path, scale: float) -> None:
    tiles = []
    for name, im in variants.items():
        im.save(out / f"{name}.png")
        big = im.resize((int(im.width * scale), int(im.height * scale)), Image.Resampling.LANCZOS)
        tile = Image.new("RGBA", (big.width, big.height + 22), (14, 14, 18, 255))
        tile.alpha_composite(big, (0, 22))
        ImageDraw.Draw(tile).text((6, 4), name, fill=(230, 230, 230, 255))
        tiles.append(tile)
    sheet = Image.new("RGBA", (sum(t.width for t in tiles) + 6 * (len(tiles) - 1), tiles[0].height),
                      (8, 8, 10, 255))
    x = 0
    for t in tiles:
        sheet.alpha_composite(t, (x, 0))
        x += t.width + 6
    sheet.convert("RGB").save(out / "expression_sheet_gen.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, help="head layer dir")
    ap.add_argument("--open-mouth", default="", help="open_mouth.png guide")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--rife-model", default="", help="path to rife.onnx (optional)")
    ap.add_argument("--id", default="", help="character id for the manifest")
    args = ap.parse_args()

    d = Path(args.layers)
    parts = {n: es.load(d, n) for n in es.FACE_PARTS}
    if parts.get("head") is not None:
        parts["face"] = parts["head"]
    if parts["face"] is None:
        raise SystemExit("[expr-gen] no face layer in", d)

    entries: dict[str, dict] = {}

    def add(name: str, im: Image.Image, method: str, **extra) -> None:
        variants[name] = im
        entries[name] = {"name": name, "file": f"{name}.png", "method": method, **extra}

    variants: dict[str, Image.Image] = {}
    eye_stack = [parts["eyewhite"], parts["irides"], parts["eyelash"]]
    base = es.over(es.over(Image.fromarray(parts["face"]), parts["eyebrow"]), parts["mouth"])
    opened = base.copy()
    for layer in eye_stack:
        opened = es.over(opened, layer)
    add("eyes_open", opened, "eye stack over face (expression_sheet parity)")
    # eye_variant paints lids but not brows/mouth extras: composite them once
    for name, frac in (("eyes_half", 0.55), ("eyes_closed", 0.14)):
        im = eye_variant(parts["face"], eye_stack, frac, keep_stack=(name != "eyes_closed"))
        im = es.over(im, parts["eyebrow"])
        im = es.over(im, parts["mouth"])
        add(name, im, "two-eye lid, one lid per eyewhite component",
            frac=frac, eye_boxes=eye_boxes(parts["eyewhite"]))

    # ---- open mouth: mask-composited instead of a rectangular paste --------
    meta_p = d / "head_crop_meta.json"
    crop_meta = json.loads(meta_p.read_text())["box"] if meta_p.exists() else None
    om = Path(args.open_mouth) if args.open_mouth else None
    neutral = variants["eyes_open"]
    mouth_open = None
    if om and om.exists() and parts["mouth"] is not None:
        res = es.mouth_crop_from_open(Image.open(om).convert("RGBA"), parts["mouth"], crop_meta)
        if res:
            crop, box = res
            x, y = box
            cw, chh = crop.size
            neutral_crop = np.array(neutral.crop((x, y, min(neutral.width, x + cw), min(neutral.height, y + chh))))
            cand = np.array(crop)[:neutral_crop.shape[0], :neutral_crop.shape[1]]
            src = neutral_crop.copy()
            mask = infer_edit_mask(src, cand, mouth_anchor(cand))
            adjusted = match_boundary(src, cand, mask)
            blended = composite_inside(src, adjusted, mask)
            im = neutral.copy()
            im.paste(Image.fromarray(blended), (x, y))
            mouth_open = im
            add("mouth_open", im, "mask-composited open-mouth guide (PachiPakuGen composite)",
                source="open_mouth.png", box=list(box),
                mask_px=int((mask > 16).sum()))

    # ---- vowel openings a/i/u/e/o ------------------------------------------
    if mouth_open is not None:
        open_crop = np.array(mouth_open.crop((x, y, x + neutral_crop.shape[1], y + neutral_crop.shape[0])))
        interior = mouth_interior(open_crop, neutral_crop)
        lip_w = int(np.where(parts["mouth"][:, :, 3] > 8)[1].max() - np.where(parts["mouth"][:, :, 3] > 8)[1].min()) \
            if parts["mouth"] is not None else open_crop.shape[1]
        for vowel, (fx, fy) in {"a": (1.0, 1.05), "i": (1.15, 0.45),
                               "u": (0.6, 0.5), "e": (1.05, 0.75), "o": (0.9, 1.0)}.items():
            if vowel == "a":
                add("mouth_a", mouth_open, "vowel opening: open-mouth guide as painted (a)")
                continue
            vcrop = warp_opening(open_crop, interior, fx, fy, lip_w)
            im = neutral.copy()
            im.paste(Image.fromarray(vcrop), (x, y))
            add(f"mouth_{vowel}", im, "vowel opening warped from the painted cavity",
                scale=[fx, fy])

        # ---- brow compositions ---------------------------------------------
        eb = parts["eyebrow"]
        if eb is not None:
            import cv2
            boxes = eye_boxes(eb)
            cx_face = (np.where(parts["face"][:, :, 3] > 8)[1].min()
                       + np.where(parts["face"][:, :, 3] > 8)[1].max()) / 2.0
            for name, dy, dx_in, eyebrow_frac, mouth_im in (
                    ("surprised", -10, 0, 0.0, variants.get("mouth_o", mouth_open)),
                    ("angry", 8, 6, 0.45, neutral)):
                brows = np.zeros_like(eb)
                for (bx, by, bw, bh) in boxes:
                    sign = -1 if bx + bw / 2 < cx_face else 1
                    M = np.float32([[1, 0, sign * -dx_in], [0, 1, dy]])
                    region = eb[by:by + bh, bx:bx + bw]
                    moved = cv2.warpAffine(region, M, (bw, bh), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                    brows[by:by + bh, bx:bx + bw] = np.maximum(brows[by:by + bh, bx:bx + bw], moved)
                im = eye_variant(parts["face"], eye_stack, eyebrow_frac) if eyebrow_frac else variants["eyes_open"].copy()
                im = es.over(im, brows)
                im = es.over(im, np.array(mouth_im.resize((mouth_im.width, mouth_im.height))))
                add(name, im, "brow composition (translate only, on-model art)", brow_dy=dy)

    # ---- optional RIFE in-betweens -----------------------------------------
    rife_notes = {"used": False}
    if args.rife_model:
        model = Path(args.rife_model)
        if not model.exists():
            rife_notes = {"used": False, "reason": f"missing {model}"}
        else:
            t0 = time.time()
            sess = rife_session(model)
            for t in (0.25, 0.5, 0.75):
                add(f"eyes_blink_{int(t * 100)}", rife_interpolate(sess, variants["eyes_open"], variants["eyes_closed"], t),
                    "RIFE v4.9.2 in-between (PachiPakuGen rife.onnx, CPU)", t=t)
            add("mouth_open_50", rife_interpolate(sess, variants["eyes_open"], variants["mouth_a"], 0.5),
                "RIFE v4.9.2 in-between (PachiPakuGen rife.onnx, CPU)", t=0.5)
            rife_notes = {"used": True, "model": str(model), "cpu_sec": round(time.time() - t0, 2),
                          "provider": "CPUExecutionProvider"}
    else:
        rife_notes = {"used": False, "reason": "no --rife-model given"}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    contact_sheet(variants, out, args.scale)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "character": args.id or d.name,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "adapted_from": "kazuya-bros/PachiPakuGen (MIT)",
        "inputs": {"layers": str(d), "open_mouth": str(om) if om else None,
                   "head_crop_meta": crop_meta},
        "rife": rife_notes,
        "entries": list(entries.values()),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[expr-gen] {len(variants)} variants -> {out} (sheet: expression_sheet_gen.png)")


if __name__ == "__main__":
    main()
