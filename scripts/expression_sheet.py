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
    """Close the lid to `frac` of the eye height: repaint the lid zone with skin
    sampled around the eye, then paste the squashed lash line at the bottom."""
    ew = next((l for l in eye_layers if l is not None), None)
    el = eye_layers[-1] if eye_layers else None
    reg = eye_region(ew, el)
    if reg is None:
        return Image.fromarray(face)
    x0, y0, x1, y1 = reg
    x1 = min(x1, face.shape[1] - 1); y1 = min(y1, face.shape[0] - 1)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    base = Image.fromarray(face.copy())
    # skin sample: opaque face pixels in a ring around the eye region
    ring = face[max(0, y0 - h):y1 + h, max(0, x0 - w):x1 + w]
    solid = ring[ring[:, :, 3] > 200][:, :3]
    skin = np.median(solid, axis=0).astype(np.uint8) if len(solid) else np.array([235, 205, 190], np.uint8)
    # repaint the lid zone: top (1-frac) of the eye region for half/closed lids
    lid_h = int(round(h * (1.0 - frac)))
    if lid_h > 0:
        patch = np.zeros((lid_h, w, 4), np.uint8)
        patch[:, :, :3] = skin
        patch[:, :, 3] = 255
        yy = np.arange(lid_h)[:, None]
        frac_y = yy / max(1, lid_h)
        patch[:, :, 3] = np.clip(255 * np.minimum(1.0, (frac_y + 0.25) * 1.6), 0, 255).astype(np.uint8)
        base.alpha_composite(Image.fromarray(patch), (x0, y0))
    crop = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for layer in eye_layers:
        if layer is not None:
            crop.alpha_composite(Image.fromarray(layer).resize(
                (face.shape[1], face.shape[0]), Image.Resampling.LANCZOS).crop((x0, y0, x1 + 1, y1 + 1)))
    nh = max(1, int(h * frac))
    crop = crop.resize((w, nh), Image.Resampling.LANCZOS)
    base.alpha_composite(crop, (x0, y0 + h - nh))  # lash line sits at the bottom of the eye
    for extra in extras:
        if extra is not None:
            base = over(base, extra)
    return base


def mouth_crop_from_open(open_im: Image.Image, mouth: np.ndarray) -> Image.Image | None:
    """Crop the open-mouth guide to the (padded) mouth bbox - never the whole image."""
    mb = clean_bbox(mouth[:, :, 3])
    if mb is None:
        return None
    x0, y0, x1, y1 = mb
    w, h = x1 - x0, y1 - y0
    pad_x, pad_y = int(w * 1.2), int(h * 2.0)
    box = (max(0, x0 - pad_x), max(0, y0 - pad_y),
           min(open_im.width, x1 + pad_x), min(open_im.height, y1 + pad_y))
    if open_im.size != (mouth.shape[1], mouth.shape[0]):
        open_im = open_im.resize((mouth.shape[1], mouth.shape[0]), Image.Resampling.LANCZOS)
    return open_im.crop(box), box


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
    if om and om.exists() and parts["mouth"] is not None:
        res = mouth_crop_from_open(Image.open(om).convert("RGBA"), parts["mouth"])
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
