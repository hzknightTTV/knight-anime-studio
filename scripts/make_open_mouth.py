"""Synthesize an open-mouth guide image (Forge --open-mouth) fully locally.

Forge's See-through assembly needs an in-place edit of the character art with
the mouth genuinely open: it detects the dark oral cavity in that image and
derives the painted mouth mesh from it. Hosted guide generation (gen-guides)
needs GEMINI_API_KEY, which this lab excludes, so we paint the cavity ourselves
from the decomposed mouth layer and preserve the surrounding face untouched
(Forge measures the skin ring and rejects large deviations).

Usage:
  python scripts/make_open_mouth.py --art outputs/studio/<id>/rgba.png \
    --layers outputs/studio/<id>/full/<id> --out outputs/studio/<id>/open_mouth.png
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def clean_alpha(a: np.ndarray, margin: int = 6, min_area: int = 18) -> np.ndarray:
    """Drop border artifacts and tiny specks that pollute layer bounding boxes."""
    a = a.copy()
    a[:margin, :] = 0; a[-margin:, :] = 0; a[:, :margin] = 0; a[:, -margin:] = 0
    m = (a > 24).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lbl == i] = 1
    return a * keep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True, help="original RGBA illustration")
    ap.add_argument("--layers", required=True, help="see-through layer dir (mouth.png)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--open-scale", type=float, default=1.0,
                    help="vertical opening scale (1.0 = default)")
    ap.add_argument("--cavity-scale", type=float, default=1.0,
                    help="cavity radius scale inside the lips (1.0 = default; raise when "
                         "Forge's cavity detector rejects a tiny anime mouth)")
    args = ap.parse_args()

    art = np.asarray(Image.open(args.art).convert("RGBA")).copy()
    H, W = art.shape[:2]
    mouth = np.asarray(Image.open(Path(args.layers) / "mouth.png").convert("RGBA"))
    if mouth.shape[:2] != (H, W):
        mouth = cv2.resize(mouth, (W, H), interpolation=cv2.INTER_AREA)
    alpha = clean_alpha(mouth[:, :, 3])

    # Anchor to the face layer: a mouth must live inside the face region and be
    # small relative to it. Rough decompositions can mislabel big regions as
    # "mouth", so implausible masks fall back to a geometric mouth estimate.
    face_p = Path(args.layers) / "face.png"
    if face_p.exists():
        face = np.asarray(Image.open(face_p).convert("RGBA"))
        if face.shape[:2] != (H, W):
            face = cv2.resize(face, (W, H), interpolation=cv2.INTER_AREA)
        fys, fxs = np.where(clean_alpha(face[:, :, 3]) > 24)
        if len(fxs):
            fx0, fx1, fy0, fy1 = fxs.min(), fxs.max(), fys.min(), fys.max()
            fw, fh = fx1 - fx0, fy1 - fy0
            keep = np.zeros_like(alpha)
            keep[max(0, fy0):fy1, max(0, fx0):fx1] = 1
            alpha = alpha * keep
            if alpha.max() > 0:
                ys, xs = np.where(alpha > 24)
                if (xs.max() - xs.min()) > 0.7 * fw or (ys.max() - ys.min()) > 0.5 * fh:
                    alpha[:] = 0  # implausible -> geometric fallback
            if alpha.max() == 0:
                mw_est, mh_est = max(10, int(fw * 0.30)), max(8, int(fh * 0.12))
                cx_est, cy_est = int((fx0 + fx1) / 2), int(fy0 + fh * 0.72)
                alpha[cy_est - mh_est:cy_est + mh_est, cx_est - mw_est:cx_est + mw_est] = 255
    ys, xs = np.where(alpha > 24)
    if len(xs) == 0:
        raise SystemExit("[open-mouth] mouth layer is empty")
    mx0, mx1 = int(xs.min()), int(xs.max())
    my0, my1 = int(ys.min()), int(ys.max())
    mcx, mcy = (mx0 + mx1) // 2, (my0 + my1) // 2
    # an anime mouth can be tiny; the painted cavity must stay INSIDE the lips:
    # a cavity wider/taller than the mouth makes Forge's mouth mesh oversized and
    # the stage morph pinches vertically (verified via visual_qa cavity checks),
    # yet Forge rejects detected cavities under 80px - so fill the lip box.
    mw = max(mx1 - mx0, 2)
    mh = max(my1 - my0, 2)
    rx = max(6, int(round(mw * 0.47 * args.cavity_scale)))
    ry = max(4, int(round(mh * 0.42 * args.cavity_scale)))
    cx, cy = mcx, int(round(mcy + mh * 0.05))

    out = art.copy()

    # --- 1. shift the lower lip down so the mouth physically opens ----------
    # displacement grows toward the lower lip and fades over ~2 mouth heights
    dy_max = max(4.0, mh * 0.75) * args.open_scale
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    # weight: 0 above the mouth center, 1 at the lower lip, fading below
    wgt = np.clip((yy - mcy) / max(1.0, mh), 0.0, 1.0)
    wgt = wgt * np.exp(-((yy - (my1 + mh * 0.35)) / (mh * 1.4)) ** 2)
    # fade horizontally at the mouth corners
    wgt = wgt * np.exp(-((xx - mcx) / (mw * 0.85)) ** 4)
    map_y = (yy - wgt * dy_max).astype(np.float32)  # sample from above -> content moves down
    map_x = np.broadcast_to(xx, (H, W)).astype(np.float32)
    warped = cv2.remap(out, map_x, np.broadcast_to(map_y, (H, W)), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT)
    # only apply the warp inside a band around the mouth
    band = (yy > mcy - mh * 0.4) & (yy < my1 + mh * 1.6)
    band = band & (((xx - mcx) / (mw * 1.1)) ** 2 < 1.0)
    out[band] = warped[band]

    # --- 2. paint the oral cavity -------------------------------------------
    # rx/ry/cx/cy come from the lip bbox above (never larger than the mouth)
    cav = np.zeros((H, W, 4), np.uint8)
    # interior: vertical gradient dark maroon -> warm dark
    for y in range(cy - ry, cy + ry + 1):
        if y < 0 or y >= H:
            continue
        t = (y - (cy - ry)) / max(1.0, 2 * ry)
        for x in range(cx - rx, cx + rx + 1):
            if x < 0 or x >= W:
                continue
            e = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if e > 1.0:
                continue
            edge = min(1.0, max(0.0, (1.0 - e) * 4.5))
            r = int(24 + 24 * t)
            g = int(9 + 9 * t)
            b = int(12 + 10 * t)
            cav[y, x] = (r, g, b, int(255 * edge))
    # tongue (kept small so the dark cavity stays detectable)
    tx, ty = max(2, int(rx * 0.5)), max(2, int(ry * 0.35))
    tcx, tcy = cx, int(cy + ry * 0.5)
    cv2.ellipse(cav, (tcx, tcy), (tx, ty), 0, 0, 360, (128, 52, 58, 230), -1)
    cv2.ellipse(cav, (tcx, tcy - ty // 2), (tx, max(2, ty // 2)), 0, 0, 360, (95, 34, 40, 200), -1)
    # upper teeth hint
    cv2.ellipse(cav, (cx, cy - ry + max(2, ry // 4)), (int(rx * 0.7), max(2, ry // 5)), 0, 0, 360,
                (225, 220, 214, 210), -1)
    a = cav[:, :, 3:4].astype(np.float32) / 255.0
    out[:, :, :3] = (cav[:, :, :3].astype(np.float32) * a
                    + out[:, :, :3].astype(np.float32) * (1 - a)).astype(np.uint8)

    # --- 3. redraw the upper lip on top so the mouth still reads as lips ------
    upper = mouth.copy()
    if upper.shape[:2] != (H, W):
        upper = cv2.resize(upper, (W, H), interpolation=cv2.INTER_AREA)
    upper[:, :, 3] = np.minimum(upper[:, :, 3], alpha)       # only where the mouth really is
    upper[int(mcy) - mh: int(mcy + mh * 0.15), :, 3] = 0   # keep only the upper-lip band
    ua = upper[:, :, 3:4].astype(np.float32) / 255.0
    out[:, :, :3] = (upper[:, :, :3].astype(np.float32) * ua
                    + out[:, :, :3].astype(np.float32) * (1 - ua)).astype(np.uint8)

    # --- 4. guarantee a dark core: Forge's detector rejects cavities under 80px
    # after the lip/tongue overlays, so repaint a small dark ellipse last.
    core = np.zeros((H, W, 4), np.uint8)
    c_rx, c_ry = max(4, int(rx * 0.8)), max(3, int(ry * 0.7))
    cv2.ellipse(core, (cx, cy), (c_rx, c_ry), 0, 0, 360, (34, 14, 16, 255), -1)
    ca = core[:, :, 3:4].astype(np.float32) / 255.0
    out[:, :, :3] = (core[:, :, :3].astype(np.float32) * ca
                    + out[:, :, :3].astype(np.float32) * (1 - ca)).astype(np.uint8)
    region = out[max(0, my0 - mh):my1 + mh, max(0, mx0 - mw):mx1 + mw, :3]
    dark_px = int((region.astype(np.float32).mean(axis=2) < 90).sum())
    print(f"[open-mouth] dark cavity px in mouth region: {dark_px} (Forge needs >= 80)")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(outp)
    print(f"[open-mouth] saved {outp} mouth=({mx0},{my0},{mx1},{my1}) cavity=({cx},{cy},{rx},{ry})")


if __name__ == "__main__":
    main()
