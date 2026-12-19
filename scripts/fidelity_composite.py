"""Source-preserving reconstruction composite + native-res fidelity crops.

The see-through harness's `reconstruction.png` is a composite of the low-res
FULL-dir layers only - it looks degraded at the face because the head is tiny in
a full-body 1024 image. This tool builds the composite the right way:

  visible pixels (source alpha > thresh)  -> EXACT original pixels
  hidden pixels (source alpha == 0)       -> composited layer stack (generated)

and reports objective fidelity (MAE / SSIM on the character region) plus
side-by-side crops of the face and hair at native resolution, so each stage can
be judged honestly.

Usage:
  python scripts/fidelity_composite.py --source outputs/studio/<id>/rgba.png \
    --layers outputs/studio/<id>/full/<id> --out outputs/studio/<id>/compare/fidelity.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity as ssim

ORDER = ["back hair", "tail", "wings", "objects", "bottomwear", "legwear", "footwear",
         "topwear", "neckwear", "handwear", "neck", "face", "nose", "mouth", "eyewhite",
         "irides", "eyelash", "eyebrow", "ears", "earwear", "eyewear", "headwear",
         "front hair"]


def alpha_composite(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """Straight-alpha 'src over dst' on float RGBA in [0,1]."""
    sa = src[..., 3:4]
    da = dst[..., 3:4]
    oa = sa + da * (1 - sa)
    rgb = (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(oa, 1e-6)
    out = np.concatenate([rgb, oa], axis=-1)
    return np.clip(out, 0, 1)


def load_layers(d: Path, size) -> np.ndarray:
    comp = np.zeros((size[1], size[0], 4), np.float32)
    for name in ORDER:
        p = d / f"{name}.png"
        if not p.exists():
            continue
        im = Image.open(p).convert("RGBA")
        if im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        comp = alpha_composite(comp, np.asarray(im).astype(np.float32) / 255.0)
    return comp


def metrics(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> dict:
    """MAE and SSIM over a boolean character region (RGB, white background)."""
    def flatten(x):
        rgb, a = x[..., :3], x[..., 3:4]
        return (rgb * a + (1 - a)) * 255.0
    fa, fb = flatten(a), flatten(b)
    m = region
    mae = float(np.abs(fa[m] - fb[m]).mean()) if m.any() else 0.0
    ga = fa.mean(axis=2).astype(np.float64)
    gb = fb.mean(axis=2).astype(np.float64)
    s = float(ssim(ga, gb, data_range=255))
    return {"mae": round(mae, 2), "ssim": round(s, 4), "region_px": int(m.sum())}


def crop_panel(name: str, crops: list, height: int) -> Image.Image:
    ims = []
    for label, im in crops:
        im = im.convert("RGBA")
        w = max(1, int(im.width * height / im.height))
        im = im.resize((w, height), Image.Resampling.LANCZOS)
        c = Image.new("RGBA", (w, height + 24), (14, 14, 18, 255))
        c.alpha_composite(im, (0, 24))
        ImageDraw.Draw(c).text((6, 4), label, fill=(230, 230, 230, 255))
        ims.append(c)
    sheet = Image.new("RGBA", (sum(i.width for i in ims) + 8 * (len(ims) - 1), height + 24), (8, 8, 10, 255))
    x = 0
    for i in ims:
        sheet.alpha_composite(i, (x, 0))
        x += i.width + 8
    return sheet


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha-thresh", type=int, default=24)
    ap.add_argument("--crop", type=float, nargs=4, default=None,
                    help="face/hair region x0 y0 x1 y1 as fractions")
    args = ap.parse_args()

    src = np.asarray(Image.open(args.source).convert("RGBA")).astype(np.float32) / 255.0
    H, W = src.shape[:2]
    stack = load_layers(Path(args.layers), (W, H))

    vis = src[..., 3] > (args.alpha_thresh / 255.0)
    faithful = stack.copy()
    faithful[vis] = src[vis]

    fdir = Path(args.layers) / "reconstruction.png"
    raw_rec = (np.asarray(Image.open(fdir).convert("RGBA")).astype(np.float32) / 255.0
               if fdir.exists() else stack)

    m_faithful = metrics(faithful, src, vis)
    m_raw = metrics(raw_rec, src, vis)
    m_stack = metrics(stack, src, vis)
    print("[fidelity] source-preserving composite:", json.dumps(m_faithful))
    print("[fidelity] harness reconstruction  :", json.dumps(m_raw))
    print("[fidelity] layer stack only        :", json.dumps(m_stack))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet = crop_panel("full", [
        ("source", Image.fromarray((src * 255).astype(np.uint8))),
        ("harness reconstruction", Image.fromarray((raw_rec * 255).astype(np.uint8))),
        ("source-preserving composite", Image.fromarray((faithful * 255).astype(np.uint8))),
    ], height=900)
    sheet.convert("RGB").save(out)
    print(f"[fidelity] sheet -> {out}")

    if args.crop:
        x0, y0, x1, y1 = [int(round(v * (W if i % 2 == 0 else H))) for i, v in enumerate(args.crop)]
        box = (x0, y0, x1, y1)
        crop_sheet = crop_panel("crop", [
            ("source", Image.fromarray((src * 255).astype(np.uint8)).crop(box)),
            ("harness reconstruction", Image.fromarray((raw_rec * 255).astype(np.uint8)).crop(box)),
            ("source-preserving composite", Image.fromarray((faithful * 255).astype(np.uint8)).crop(box)),
        ], height=520)
        cp = out.with_name(out.stem + "_crop.png")
        crop_sheet.convert("RGB").save(cp)
        print(f"[fidelity] crop sheet -> {cp}")


if __name__ == "__main__":
    main()
