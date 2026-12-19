"""Build consistent alternate expressions from decomposed head layers.

Derives eyelid and mouth variants from the character's own decomposed layers so
every expression stays on-model (same art, same palette) instead of being
hallucinated:

  eyes:  open (neutral) | half | closed   (squashed inside the eyewhite bbox)
  mouth: closed (neutral) | open (painted cavity guide) | smile (widened)

Outputs individual transparent PNGs plus a labeled contact sheet for review.

Usage:
  python scripts/expression_sheet.py --layers outputs/studio/<id>/head/<id> \
      --open-mouth outputs/studio/<id>/open_mouth.png --out outputs/studio/<id>/expressions
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FACE_PARTS = ["face", "head", "eyewhite", "irides", "eyelash", "eyebrow", "mouth"]


def load(d: Path, name: str) -> np.ndarray | None:
    p = d / f"{name}.png"
    if not p.exists():
        return None
    return np.array(Image.open(p).convert("RGBA"))


def bbox(a: np.ndarray, thresh: int = 8):
    ys, xs = np.where(a > thresh)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def clean_bbox(a: np.ndarray, thresh: int = 8, margin: int = 6, min_area: int = 18):
    """Bbox of the largest clean component: border slivers and specks ignored."""
    import cv2
    m = (a > thresh).astype(np.uint8)
    m[:margin, :] = 0; m[-margin:, :] = 0; m[:, :margin] = 0; m[:, -margin:] = 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best, best_area = None, min_area
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= best_area:
            best, best_area = i, area
    if best is None:
        return None
    x, y, w, h = stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP], \
        stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT]
    return int(x), int(y), int(x + w - 1), int(y + h - 1)


def over(base: Image.Image, layer: np.ndarray | None) -> Image.Image:
    if layer is None:
        return base
    im = Image.fromarray(layer)
    if im.size != base.size:
        im = im.resize(base.size, Image.Resampling.LANCZOS)
    base.alpha_composite(im)
    return base


def eye_region(ew: np.ndarray | None, el: np.ndarray | None):
    """Union bbox of eyewhite + eyelash, padded - the only zone lids may touch."""
    boxes = [b for b in (clean_bbox(ew[:, :, 3]) if ew is not None else None,
                        clean_bbox(el[:, :, 3]) if el is not None else None) if b]
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    w, h = x1 - x0, y1 - y0
    return (max(0, x0 - w // 10), max(0, y0 - h // 10),
            x1 + w // 10, y1 + h // 10)


def lid_variant(face: np.ndarray, eye_layers: list, frac: float, extras: list = ()) -> Image.Image:
    """Close the lid to `frac` of the eye height.

    Paints a feathered lid over the eye opening, clipped to the painted eye
    width, keeping the eye stack only BELOW the lid line and redrawing a thin
    lash line on it - so half/closed read as a natural blinking eye instead of a
    flat skin patch. Skin is sampled per row from beside the eye so the lid
    follows the face shading.
    """
    ew = eye_layers[0] if eye_layers else None
    if ew is None:
        return Image.fromarray(face)
    eb = clean_bbox(ew[:, :, 3])
    if eb is None:
        return Image.fromarray(face)
    H, W = face.shape[:2]
    x0, y0, x1, y1 = eb
    w, h = x1 - x0 + 1, y1 - y0 + 1
    px, py = max(2, w // 8), max(2, h // 3)
    rx0, ry0 = max(0, x0 - px), max(0, y0 - py)
    rx1, ry1 = min(W - 1, x1 + px), min(H - 1, y1 + py)
    base = Image.fromarray(face.copy())

    # lid line per column: top of the eye at frac=1, bottom at frac=0, bowed
    t = 1.0 - max(0.0, min(1.0, frac))
    xs = np.arange(rx0, rx1 + 1)
    u = (xs - (rx0 + rx1) / 2.0) / max(1.0, (rx1 - rx0) / 2.0)
    lid_y = (ry0 + t * (ry1 - ry0) * (1.0 - 0.16 * u * u)).astype(np.int32)

    # skin per row: median of opaque face pixels just outside the eye box
    skin_row = {}
    fa = face[:, :, 3]
    for y in range(ry0, ry1 + 1):
        cols = np.concatenate([np.arange(max(0, rx0 - 3 * w), rx0), np.arange(min(W, rx1 + 1), min(W, rx1 + 1 + 3 * w))])
        vals = face[y, cols][fa[y, cols] > 200][:, :3] if len(cols) else np.zeros((0, 3))
        skin_row[y] = (np.median(vals, axis=0).astype(np.uint8) if len(vals)
                       else np.array([235, 205, 190], np.uint8))

    # 1. paint the lid above the lid line (2px feather at the boundary)
    patch = np.zeros((H, W, 4), np.uint8)
    for i, x in enumerate(range(rx0, rx1 + 1)):
        ly = int(lid_y[i])
        for y in range(ry0, min(ly + 1, H)):
            a = 255 if y < ly - 1 else int(255 * (1.0 - (y - (ly - 1)) / 3.0))
            patch[y, x, :3] = skin_row[y]
            patch[y, x, 3] = max(0, a)
    base.alpha_composite(Image.fromarray(patch))

    # 2. keep the eye stack only below the lid line
    stack = np.zeros((H, W, 4), np.uint8)
    for layer in eye_layers:
        if layer is None:
            continue
        im = layer if layer.shape[:2] == (H, W) else np.array(
            Image.fromarray(layer).resize((W, H), Image.Resampling.LANCZOS))
        tmp = Image.fromarray(stack)
        tmp.alpha_composite(Image.fromarray(im))
        stack = np.array(tmp)
    yy = np.arange(H)[:, None]
    below = yy >= lid_y[None, :]
    below[:, :rx0] = False
    below[:, rx1 + 1:] = False
    stack[~below] = 0
    base.alpha_composite(Image.fromarray(stack))

    # 3. thin lash line sitting on the lid boundary
    el = next((l for l in reversed(eye_layers) if l is not None), None)
    if el is not None:
        elb = clean_bbox(el[:, :, 3]) or eb
        lx0, lx1 = max(rx0, elb[0]), min(rx1, elb[2])
        if lx1 > lx0:
            lash = el[elb[1]:elb[3] + 1, lx0:lx1 + 1]
            if lash.size:
                lh = max(2, int(h * 0.16))
                sq = Image.fromarray(lash).resize((lx1 - lx0 + 1, lh), Image.Resampling.LANCZOS)
                line = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                for i, x in enumerate(range(lx0, lx1 + 1)):
                    y = int(lid_y[min(len(lid_y) - 1, x - rx0)])
                    line.alpha_composite(sq.crop((i, 0, i + 1, lh)), (x, max(0, y - lh // 2)))
                base.alpha_composite(line)
    for extra in extras:
        if extra is not None:
            base = over(base, extra)
    return base


def mouth_crop_from_open(open_im: Image.Image, mouth: np.ndarray, crop_meta: list | None = None):
    """Crop the open-mouth guide to the (padded) mouth bbox - never the whole image.

    The guide is FULL-canvas; head-dir layers are the face crop resized to the
    decomposition square. Without head_crop_meta the head-space mouth bbox would
    be cropped straight out of the full image and land on armor/collar pixels
    (visible defect in the v4 sheet), so map through the recorded crop box.
    """
    mb = clean_bbox(mouth[:, :, 3])
    if mb is None:
        return None
    x0, y0, x1, y1 = mb
    w, h = x1 - x0 + 1, y1 - y0 + 1
    pad_x, pad_y = int(w * 1.2), int(h * 2.0)
    hbox = (max(0, x0 - pad_x), max(0, y0 - pad_y),
           min(mouth.shape[1], x1 + pad_x), min(mouth.shape[0], y1 + pad_y))
    if not crop_meta:
        if open_im.size != (mouth.shape[1], mouth.shape[0]):
            open_im = open_im.resize((mouth.shape[1], mouth.shape[0]), Image.Resampling.LANCZOS)
        return open_im.crop(hbox), hbox
    # head crop box is in ORIGINAL image coordinates; head layers are the crop
    # resized to a square. Map head-space -> full-space, crop, map the result back.
    bx0, by0, bx1, by1 = [float(v) for v in crop_meta[:4]]
    lw, lh = mouth.shape[1], mouth.shape[0]
    sx, sy = (bx1 - bx0) / max(1, lw), (by1 - by0) / max(1, lh)
    fx0, fy0 = int(round(bx0 + hbox[0] * sx)), int(round(by0 + hbox[1] * sy))
    fx1, fy1 = int(round(bx0 + hbox[2] * sx)), int(round(by0 + hbox[3] * sy))
    fx0, fy0 = max(0, fx0), max(0, fy0)
    fx1, fy1 = min(open_im.width, fx1), min(open_im.height, fy1)
    if fx1 - fx0 < 2 or fy1 - fy0 < 2:
        return None
    crop = open_im.crop((fx0, fy0, fx1, fy1))
    crop = crop.resize((max(1, int(round((fx1 - fx0) / sx))), max(1, int(round((fy1 - fy0) / sy)))),
                       Image.Resampling.LANCZOS)
    paste = (int(round((fx0 - bx0) / sx)), int(round((fy0 - by0) / sy)))
    return crop, paste


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True, help="head layer dir")
    ap.add_argument("--open-mouth", default="", help="open_mouth.png guide")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=2.0, help="upscale for the sheet")
    args = ap.parse_args()

    d = Path(args.layers)
    parts = {n: load(d, n) for n in FACE_PARTS}
    if parts.get("head") is not None:  # See-through names the painted face head.png
        parts["face"] = parts["head"]
    if parts["face"] is None:
        raise SystemExit("[expr] no face layer in", d)

    eye_stack = [parts["eyewhite"], parts["irides"], parts["eyelash"]]
    variants = {}
    base = over(over(Image.fromarray(parts["face"]), parts["eyebrow"]), parts["mouth"])
    variants["eyes_open"] = over(over(over(base.copy(), parts["eyewhite"]), parts["irides"]), parts["eyelash"])
    variants["eyes_half"] = lid_variant(parts["face"], eye_stack, 0.55,
                                        extras=[parts["eyebrow"], parts["mouth"]])
    variants["eyes_closed"] = lid_variant(parts["face"], eye_stack, 0.14,
                                          extras=[parts["eyebrow"], parts["mouth"]])
    if parts["mouth"] is not None:
        v = variants["eyes_open"].copy()
        m = Image.fromarray(parts["mouth"])
        w = max(2, int(m.width * 1.35))
        variants["mouth_smile"] = over(v, np.array(m.resize((w, m.height), Image.Resampling.LANCZOS)))
    om = Path(args.open_mouth) if args.open_mouth else None
    meta_p = d / "head_crop_meta.json"
    crop_meta = json.loads(meta_p.read_text())["box"] if meta_p.exists() else None
    if om and om.exists() and parts["mouth"] is not None:
        res = mouth_crop_from_open(Image.open(om).convert("RGBA"), parts["mouth"], crop_meta)
        if res:
            crop, box = res
            v = variants["eyes_open"].copy()
            v.alpha_composite(crop, (box[0], box[1]))
            variants["mouth_open"] = v

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name, im in variants.items():
        im.save(out / f"{name}.png")
        big = im.resize((int(im.width * args.scale), int(im.height * args.scale)),
                        Image.Resampling.LANCZOS)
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
    sheet.convert("RGB").save(out / "expression_sheet.png")
    print(f"[expr] {len(variants)} variants -> {out} (sheet: expression_sheet.png)")


if __name__ == "__main__":
    main()
