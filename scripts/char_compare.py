"""Automated side-by-side quality comparator for 2D anime characters.

Every image is aligned by its character silhouette: the alpha channel is used
when the image has one, otherwise near-white pixels are treated as background,
and for opaque images with a real scene background a best-effort border flood
fill estimates the character.  Each panel is scaled so the character height
matches the source and centered on a common canvas.

The contact sheet is  source | render(s) | reference  plus a zoomed face row.

Metrics (printed, and written to JSON with --json-out):
    silhouette IoU   source mask vs each render mask on the common canvas
    face MAE / SSIM  grayscale MAE and SSIM inside the face crop
    sharpness        variance of Laplacian inside each panel silhouette

Usage:
    python scripts/char_compare.py --source rgba.png --render rest.png \
        [--render2 angry.png ...] [--reference other.png] --out sheet.png \
        [--crop x0 y0 x1 y1] [--json-out metrics.json]

--crop is four fractions relative to the source character bbox on the aligned
canvas (default 0.25 0.0 0.75 0.22, the head region).  Exit code 1 on missing
or unreadable inputs.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MIN_ALPHA = 8          # alpha above this counts as character
WHITE_LEVEL = 245      # all channels >= this counts as white background
MAX_TARGET_H = 1024    # cap for the common character height
DEFAULT_CROP = [0.25, 0.0, 0.75, 0.22]
PAD_FRAC = 0.06        # canvas margin around the character, of target height
FACE_TILE_H = 300
GAP = 8
HEAD_H = 34
FACE_LABEL_H = 18


# ---------------------------------------------------------------- masks/bbox

def bbox_of(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def fill_holes(m):
    h, w = m.shape
    padded = np.pad(m.astype(np.uint8), 1)
    flood = padded.copy()
    fmask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, fmask, (0, 0), 1)
    return (padded | (1 - flood))[1:-1, 1:-1].astype(np.uint8)


def clean_mask(mask, min_frac=0.01):
    """Drop specks: keep components at least 1% of the largest one."""
    m = (mask > 0).astype(np.uint8)
    if not m.any():
        return m
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    biggest = int(stats[1:, cv2.CC_STAT_AREA].max())
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= max(18, min_frac * biggest):
            out[lbl == i] = 1
    return out


def _border_flood_fg(lab, tol=10):
    """Foreground = everything a border-seeded flood fill cannot reach."""
    h, w = lab.shape[:2]
    im = lab.copy()
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    mask = np.zeros((h + 2, w + 2), np.uint8)
    lo = up = (tol, tol, tol)
    step = max(2, min(h, w) // 128)
    seeds = ([(x, 0) for x in range(0, w, step)] + [(x, h - 1) for x in range(0, w, step)]
             + [(0, y) for y in range(0, h, step)] + [(w - 1, y) for y in range(0, h, step)])
    for sx, sy in seeds:
        if mask[sy + 1, sx + 1] == 0:
            cv2.floodFill(im, mask, (sx, sy), 0, lo, up, flags)
    return (mask[1:-1, 1:-1] == 0).astype(np.uint8)


def scene_foreground(rgb):
    """Best-effort character mask for opaque images with a non-white background."""
    h, w = rgb.shape[:2]
    s = min(1.0, 512.0 / max(h, w))
    small = rgb
    if s < 1.0:
        small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))),
                           interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    fg = _border_flood_fg(lab, tol=10)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
    if n <= 1:
        return np.ones((h, w), np.uint8), "border flood fill found nothing; using full frame"
    fg = (lbl == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    fg = fill_holes(fg)
    bb = bbox_of(fg)
    if (bb is None or (bb[2] - bb[0] + 1) < 0.05 * sw or (bb[3] - bb[1] + 1) < 0.15 * sh
            or (bb[2] - bb[0] + 1) > 0.999 * sw or (bb[3] - bb[1] + 1) > 0.999 * sh):
        return np.ones((h, w), np.uint8), "scene segmentation implausible; using full frame"
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST), "border flood fill (opaque scene)"


def foreground_mask(rgba, has_alpha):
    """Character mask + info dict. Alpha > near-white > best-effort scene."""
    rgb, a = rgba[..., :3], rgba[..., 3]
    if has_alpha and int(a.min()) < 250 and int((a > MIN_ALPHA).sum()) > 0:
        return clean_mask((a > MIN_ALPHA).astype(np.uint8)), {"bg_mode": "alpha"}
    m = clean_mask((rgb.min(axis=2) < WHITE_LEVEL).astype(np.uint8))
    bb = bbox_of(m)
    if bb is None:
        raise ValueError("no character pixels found (image is empty or fully white)")
    h, w = m.shape
    covered = (bb[2] - bb[0] + 1) * (bb[3] - bb[1] + 1)
    if covered >= 0.95 * h * w:
        m, note = scene_foreground(rgb)
        return m, {"bg_mode": "auto-bg", "bg_note": note}
    return m, {"bg_mode": "white-bg"}


# ------------------------------------------------------------------- images

def load_rgba(path):
    try:
        im = Image.open(path)
        im.load()
    except OSError as e:
        raise ValueError(f"cannot read image {path}: {e}")
    has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
    return np.asarray(im.convert("RGBA")).copy(), has_alpha


def composite_clipped(canvas, img, ox, oy):
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(canvas.width, ox + img.width), min(canvas.height, oy + img.height)
    if x1 <= x0 or y1 <= y0:
        return
    crop = img.crop((x0 - ox, y0 - oy, x1 - ox, y1 - oy))
    region = canvas.crop((x0, y0, x1, y1))
    canvas.paste(Image.alpha_composite(region, crop), (x0, y0))


def align_panel(rgba, mask, target_h, canvas_w, canvas_h, pad_y):
    bb = bbox_of(mask)
    bh = bb[3] - bb[1] + 1
    s = target_h / float(bh)
    h, w = rgba.shape[:2]
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    img = Image.fromarray(rgba).resize((nw, nh), Image.Resampling.LANCZOS)
    msk = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    # keep only the silhouette region: it fits the canvas by construction, so a
    # scene capture cannot overflow (the room around the character is dropped)
    cx0 = max(0, int(np.floor(bb[0] * s)))
    cy0 = max(0, int(np.floor(bb[1] * s)))
    cx1 = min(nw, int(np.ceil((bb[2] + 1) * s)))
    cy1 = min(nh, int(np.ceil((bb[3] + 1) * s)))
    img = img.crop((cx0, cy0, cx1, cy1))
    msk = msk[cy0:cy1, cx0:cx1]
    ox = int(round((canvas_w - img.width) / 2.0))
    oy = int(round(pad_y + (target_h - img.height) / 2.0))
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    composite_clipped(canvas, img, ox, oy)
    mask_img = Image.new("L", (canvas_w, canvas_h), 0)
    mask_img.paste(Image.fromarray((msk * 255).astype(np.uint8)), (ox, oy))
    return np.asarray(canvas), (np.asarray(mask_img) > 0).astype(np.uint8), s


def flatten(rgba):
    im = Image.fromarray(rgba, "RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(bg, im).convert("RGB"))


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


# ------------------------------------------------------------------ metrics

def iou(a, b):
    inter = int(np.logical_and(a > 0, b > 0).sum())
    union = int(np.logical_or(a > 0, b > 0).sum())
    return inter / float(union) if union else 0.0


def ssim_gray(a, b):
    h, w = a.shape
    win = min(7, h if h % 2 else h - 1, w if w % 2 else w - 1)
    if win < 3:
        return None
    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b, data_range=255, win_size=win))
    except ImportError:
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        k = (win, win)
        mu_a = cv2.blur(a, k)
        mu_b = cv2.blur(b, k)
        va = cv2.blur(a * a, k) - mu_a ** 2
        vb = cv2.blur(b * b, k) - mu_b ** 2
        cab = cv2.blur(a * b, k) - mu_a * mu_b
        smap = ((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / \
               ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
        return float(smap.mean())


def face_metrics(panel_a, panel_b, box):
    x0, y0, x1, y1 = box
    ga = gray(panel_a)[y0:y1, x0:x1].astype(np.float64)
    gb = gray(panel_b)[y0:y1, x0:x1].astype(np.float64)
    if ga.size == 0:
        return None, None
    mae = float(np.abs(ga - gb).mean())
    return mae, ssim_gray(ga, gb)


def sharpness(panel_rgb, mask):
    lap = cv2.Laplacian(gray(panel_rgb), cv2.CV_64F)
    sel = mask > 0
    if int(sel.sum()) >= 100:
        return float(lap[sel].var())
    return float(lap.var())


# -------------------------------------------------------------------- sheet

def font(size):
    for name in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def face_tile(panel_rgb, box, max_w, max_h):
    x0, y0, x1, y1 = box
    crop = Image.fromarray(panel_rgb[y0:y1, x0:x1])
    s = min(max_w / crop.width, max_h / crop.height)
    return crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))),
                       Image.Resampling.LANCZOS)


def build_sheet(columns, canvas_w, canvas_h, face_box, out_path):
    n = len(columns)
    sheet_w = GAP + n * (canvas_w + GAP)
    sheet_h = GAP + HEAD_H + canvas_h + GAP + FACE_LABEL_H + FACE_TILE_H + GAP
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 16, 20))
    d = ImageDraw.Draw(sheet)
    f1, f2 = font(14), font(12)
    for i, col in enumerate(columns):
        x = GAP + i * (canvas_w + GAP)
        d.text((x + 2, GAP + 2), col["title"], font=f1, fill=(235, 235, 240))
        d.text((x + 2, GAP + 18), col["sub"], font=f2, fill=(170, 190, 210))
        sheet.paste(Image.fromarray(col["panel"]), (x, GAP + HEAD_H))
        fy = GAP + HEAD_H + canvas_h + GAP
        d.text((x + 2, fy + 2), "face zoom  crop [{}] of source bbox".format(
            ", ".join(f"{v:g}" for v in col["crop"])), font=f2, fill=(200, 200, 210))
        tile = col["face"]
        sheet.paste(tile, (x + (canvas_w - tile.width) // 2, fy + FACE_LABEL_H))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return sheet.size


# --------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Side-by-side character quality comparator.")
    ap.add_argument("--source", required=True, help="source character image (RGBA matte or art)")
    ap.add_argument("--render", required=True, help="stage render of the character")
    ap.add_argument("--render2", nargs="+", action="append", default=[],
                    help="extra render(s) to compare (repeatable)")
    ap.add_argument("--reference", default="", help="other character render/art for context")
    ap.add_argument("--out", required=True, help="contact sheet path")
    ap.add_argument("--crop", nargs=4, type=float, default=None, metavar=("X0", "Y0", "X1", "Y1"),
                    help="face crop as fractions of the source character bbox")
    ap.add_argument("--json-out", default="", help="write metrics JSON here")
    args = ap.parse_args()

    crop = args.crop if args.crop is not None else DEFAULT_CROP
    if not (0 <= crop[0] < crop[2] <= 1 and 0 <= crop[1] < crop[3] <= 1):
        print(f"[char_compare] ERROR: --crop must satisfy 0<=x0<x1<=1 and 0<=y0<y1<=1, got {crop}",
              file=sys.stderr)
        return 1

    entries = [("source", Path(args.source)),
               ("render", Path(args.render))]
    entries += [("render2", Path(p)) for group in args.render2 for p in group]
    if args.reference:
        entries.append(("reference", Path(args.reference)))

    missing = [p for _, p in entries if not p.exists()]
    if missing:
        for p in missing:
            print(f"[char_compare] ERROR: missing input: {p}", file=sys.stderr)
        return 1

    try:
        loaded = []
        for role, path in entries:
            rgba, has_alpha = load_rgba(path)
            mask, info = foreground_mask(rgba, has_alpha)
            bb = bbox_of(mask)
            if bb is None:
                raise ValueError(f"no character silhouette found in {path}")
            loaded.append({"role": role, "path": path, "rgba": rgba, "mask": mask,
                           "bbox": bb, "info": info})
    except ValueError as e:
        print(f"[char_compare] ERROR: {e}", file=sys.stderr)
        return 1

    src = loaded[0]
    target_h = min(src["bbox"][3] - src["bbox"][1] + 1, MAX_TARGET_H)
    pad_y = int(round(PAD_FRAC * target_h))
    pad_x = pad_y * 2
    canvas_h = target_h + 2 * pad_y
    content_w = max((e["bbox"][2] - e["bbox"][0] + 1) * target_h / (e["bbox"][3] - e["bbox"][1] + 1)
                    for e in loaded)
    canvas_w = int(round(content_w)) + 2 * pad_x

    for e in loaded:
        e["aligned"], e["mask_c"], e["scale"] = align_panel(
            e["rgba"], e["mask"], target_h, canvas_w, canvas_h, pad_y)
        e["panel"] = flatten(e["aligned"])
        e["bbox_canvas"] = bbox_of(e["mask_c"])
        e["sharpness"] = sharpness(e["panel"], e["mask_c"])

    sb = src["bbox_canvas"]
    sw, sh = sb[2] - sb[0] + 1, sb[3] - sb[1] + 1
    face_box = [max(0, int(round(sb[0] + crop[0] * sw))), max(0, int(round(sb[1] + crop[1] * sh))),
                min(canvas_w, int(round(sb[0] + crop[2] * sw))),
                min(canvas_h, int(round(sb[1] + crop[3] * sh)))]
    if face_box[2] <= face_box[0] or face_box[3] <= face_box[1]:
        print(f"[char_compare] ERROR: face crop is empty: {face_box}", file=sys.stderr)
        return 1

    for e in loaded:
        if e["role"] in ("render", "render2"):
            e["iou"] = iou(src["mask_c"], e["mask_c"])
            e["face_mae"], e["face_ssim"] = face_metrics(src["panel"], e["panel"], face_box)

    columns = []
    for e in loaded:
        name = e["path"].name
        title = f"{e['role']}  {name}"
        if e["role"] in ("render", "render2"):
            ssim_s = "n/a" if e["face_ssim"] is None else f"{e['face_ssim']:.3f}"
            sub = (f"IoU {e['iou']:.3f} | face MAE {e['face_mae']:.2f} | "
                   f"SSIM {ssim_s} | sharp {e['sharpness']:.1f} | {e['info']['bg_mode']}")
        else:
            sub = f"sharp {e['sharpness']:.1f} | {e['info']['bg_mode']}"
        if e["info"]["bg_mode"] == "auto-bg":
            sub += " (approx)"
        columns.append({"title": title, "sub": sub, "panel": e["panel"],
                        "face": face_tile(e["panel"], face_box, canvas_w - 8, FACE_TILE_H),
                        "crop": crop})
    sheet_size = build_sheet(columns, canvas_w, canvas_h, face_box, Path(args.out))

    report = {
        "source": str(src["path"]),
        "canvas": [canvas_w, canvas_h],
        "target_character_height": target_h,
        "crop_frac": crop,
        "crop_box_canvas": face_box,
        "panels": [],
    }
    for e in loaded:
        rec = {"role": e["role"], "path": str(e["path"]), "bg_mode": e["info"]["bg_mode"],
               "char_bbox_canvas": e["bbox_canvas"], "scale": round(e["scale"], 4),
               "sharpness": round(e["sharpness"], 2)}
        if "bg_note" in e["info"]:
            rec["bg_note"] = e["info"]["bg_note"]
        if "iou" in e:
            rec.update({"iou": round(e["iou"], 4), "face_mae": round(e["face_mae"], 3),
                        "face_ssim": None if e["face_ssim"] is None else round(e["face_ssim"], 4)})
        report["panels"].append(rec)

    print(f"[char_compare] canvas {canvas_w}x{canvas_h} (target character height {target_h}px)")
    for e in loaded:
        bb = e["bbox"]
        line = (f"[char_compare] {e['role']:<9} {str(e['path'])}  bg={e['info']['bg_mode']}  "
                f"char {bb[2] - bb[0] + 1}x{bb[3] - bb[1] + 1}  scale {e['scale']:.3f}  "
                f"sharpness {e['sharpness']:.1f}")
        print(line)
        if "bg_note" in e["info"]:
            print(f"[char_compare]           note: {e['info']['bg_note']}")
        if "iou" in e:
            ssim_s = "n/a" if e["face_ssim"] is None else f"{e['face_ssim']:.3f}"
            print(f"[char_compare]           vs source: IoU {e['iou']:.3f}  face MAE {e['face_mae']:.2f}"
                  f"  face SSIM {ssim_s}")
    print(f"[char_compare] sheet -> {args.out} ({sheet_size[0]}x{sheet_size[1]})")

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[char_compare] json  -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
