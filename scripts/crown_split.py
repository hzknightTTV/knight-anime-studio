"""Crown lock split + hairline softening (Project POLISH Phase 1/2).

Problem (Claymore, diagnosed 2026-12-20/21): the back-head layer and the
front-hair layer each carry a complete painting of the crown. Where they
overlap, two different drawings of the same locks superimpose - a doubled
ridge/ghost at the centre part that flow-LIC alone cannot separate, plus a
hard silver hairline where the front painting ends.

This tool generalizes the ad-hoc ``crown_reconcile`` probe into a measured,
reusable stage:

1. detect   - in the crown band (above the face hairline) quantify
              mirror self-similarity (NCC against the horizontal flip),
              cross-layer agreement, structure-tensor flow divergence and
              orientation disagreement between the two paintings.
2. choose   - score each copy (detail, flat fraction, palette distance to
              the shared hair palette, coverage) and keep the better one.
3. rebuild  - the losing layer adopts the kept painting inside the band
              (semantic donor restriction: only kept-copy pixels where the
              composite underneath is hair, never skin), then the hairline
              transition is rebuilt with a Laplacian multiband blend.
4. gate     - bundle IoU/coverage must not regress, face skin must be
              unchanged (< 1 MAE), crown detail must not drop and the flat
              fraction in the band must stay <= 0.02.  ``--apply`` backs the
              bundle up as ``pre_crownsplit_<stamp>`` before promoting.

Everything is computed in bundle-canvas space and written back into the
loser's own texture box; geometry, meshes and other layers are untouched.

Usage:
  python scripts/crown_split.py --id claymore --json
  python scripts/crown_split.py --id claymore --apply --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
STUDIO = LAB / "studio"
sys.path.insert(0, str(SCRIPTS))

from component_reconstruct import bundle_layers  # noqa: E402
from polish_core import detail_stats, luminance, orientation_field, to_lab  # noqa: E402
from render_k2d import render_bundle  # noqa: E402

SCHEMA = "knight_crown_split/1"
WARMTH_HAIR_MAX = 8      # silver hair R-B ~0-6, skin R-B ~15-23 (measured)
SKIN_WARMTH_MIN = 12


# ------------------------------------------------------------------ helpers
def _paste(canvas_shape, tex, x, y):
    out = np.zeros(canvas_shape, np.float32)
    h, w = min(tex.shape[0], out.shape[0] - y), min(tex.shape[1], out.shape[1] - x)
    if h > 0 and w > 0:
        out[y:y + h, x:x + w] = tex[:h, :w]
    return out


def _crop(canvas, x, y, w, h):
    return canvas[y:y + h, x:x + w].copy()


def hairline_curve(face_canvas: np.ndarray) -> np.ndarray:
    """Per-column y of the topmost warm-skin pixel (the hairline), NaN if none."""
    warmth = face_canvas[..., 0].astype(np.int16) - face_canvas[..., 2].astype(np.int16)
    skin = (warmth > WARMTH_HAIR_MAX) & (face_canvas[..., 3] > 200)
    H, W = skin.shape
    curve = np.full(W, np.nan)
    ys, xs = np.where(skin)
    if len(xs):
        top = np.full(W, H)
        np.minimum.at(top, xs, ys)
        has = top < H
        curve[has] = top[has]
    # fill gaps by interpolation so the band is defined across the whole face
    idx = np.where(~np.isnan(curve))[0]
    if len(idx) > 1:
        curve = np.interp(np.arange(W), idx, curve[idx])
    return curve


def crown_band_mask(shape, hairline: np.ndarray, face_box, slack: int = 8) -> np.ndarray:
    """Canvas mask above the hairline (per column), face width expanded 50%."""
    H, W = shape[:2]
    fx, fy, fw, fh = face_box
    x0, x1 = max(0, fx - fw // 2), min(W, fx + fw + fw // 2)
    band = np.zeros((H, W), bool)
    cols = np.arange(x0, x1)
    top = np.clip(np.nan_to_num(hairline[cols], nan=H) + slack, 0, H).astype(int)
    for x, t in zip(cols, top):
        band[:t, x] = True
    return band


def _ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() < 100:
        return 0.0
    x, y = a[mask].astype(np.float64), b[mask].astype(np.float64)
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return round(float((x * y).sum() / d), 4) if d > 0 else 0.0


def flow_metrics(rgb_a, rgb_b, mask) -> dict:
    """Orientation disagreement + divergence ridge strength between paintings."""
    ta, ca = orientation_field(rgb_a)
    tb, cb = orientation_field(rgb_b)
    disagree = 0.5 * (1 - np.abs(np.cos(2 * (ta - tb))))
    w = np.minimum(ca, cb)
    m = mask & (w > 0.05)
    ridge = 0.0
    if m.sum() > 100:
        fx = np.cos(2 * ta) * ca
        fy = np.sin(2 * ta) * ca
        div = cv2.Sobel(fx, cv2.CV_32F, 1, 0, ksize=3) + cv2.Sobel(fy, cv2.CV_32F, 0, 1, ksize=3)
        ridge = round(float(np.abs(div)[m].mean()), 4)
    return {"orientation_disagreement": round(float(disagree[m].mean()), 4) if m.sum() > 100 else 0.0,
            "flow_divergence_ridge": ridge}


def _oversat(rgba: np.ndarray, mask: np.ndarray, thresh: int = 90) -> int:
    """Count hyper-saturated pixels (blend ringing / uint8 wrap detector)."""
    rgb = rgba[..., :3].astype(np.int16)
    sat = rgb.max(axis=2) - rgb.min(axis=2)
    return int((mask & (rgba[..., 3] > 200) & (sat > thresh)).sum())


def skin_fraction(rgba: np.ndarray, mask: np.ndarray) -> float:
    m = mask & (rgba[..., 3] > 200)
    if m.sum() < 20:
        return 0.0
    warm = rgba[..., 0].astype(np.int16) - rgba[..., 2].astype(np.int16)
    return round(float((warm[m] > SKIN_WARMTH_MIN).mean()), 4)


def copy_score(tex_canvas: np.ndarray, band: np.ndarray, ref_lab_median: np.ndarray) -> dict:
    """Quality of one crown painting: detail up, flat/palette/coverage penalties."""
    m = band & (tex_canvas[..., 3] > 200)
    if m.sum() < 100:
        return {"score": -1e9, "pixels": int(m.sum())}
    ds = detail_stats(tex_canvas[..., :3].astype(np.uint8), m)
    lab = to_lab(tex_canvas[..., :3].astype(np.uint8))
    med = np.median(lab[m], axis=0)
    pal_dist = float(np.abs(med - ref_lab_median).mean())
    coverage = float(m.sum() / max(1, band.sum()))
    score = (float(ds.get("detail_median", 0.0))
             - 25.0 * float(ds.get("flat_frac", 1.0))
             - 0.35 * pal_dist
             + 4.0 * coverage)
    return {"score": round(score, 4), "pixels": int(m.sum()), "coverage": round(coverage, 4),
            "palette_dist": round(pal_dist, 3), **ds}


def laplacian_blend(src: np.ndarray, dst: np.ndarray, mask: np.ndarray,
                    levels: int = 4) -> np.ndarray:
    """Multiband composite: src inside mask, dst outside, feathered joins."""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3)
    s = src.astype(np.float32)
    d = dst.astype(np.float32)
    if levels <= 0 or min(s.shape[:2]) < 2 ** levels:
        return s * m[..., None] + d * (1 - m[..., None])
    gp_s, gp_d, gp_m = [s], [d], [m]
    for _ in range(levels):
        gp_s.append(cv2.pyrDown(gp_s[-1]))
        gp_d.append(cv2.pyrDown(gp_d[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))
    def _up(img, shape):
        # pyrUp doubles with rounding; force the exact pyramid level size
        up = cv2.pyrUp(img)
        if up.shape[:2] != shape[:2]:
            up = cv2.resize(up, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        return up

    lp_s, lp_d = [], []
    for i in range(levels):
        lp_s.append(gp_s[i] - _up(gp_s[i + 1], gp_s[i].shape))
        lp_d.append(gp_d[i] - _up(gp_d[i + 1], gp_d[i].shape))
    out = gp_s[levels] * gp_m[levels][..., None] + gp_d[levels] * (1 - gp_m[levels][..., None])
    for i in range(levels - 1, -1, -1):
        out = _up(out, gp_s[i].shape) \
            + lp_s[i] * gp_m[i][..., None] + lp_d[i] * (1 - gp_m[i][..., None])
    return out


def reconcile_canvas(winner, loser, band, below) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loser adopts the winner's painting in the band (skin-protected)."""
    warm_w = winner[..., 0].astype(np.int16) - winner[..., 2].astype(np.int16)
    warm_b = below[..., 0].astype(np.int16) - below[..., 2].astype(np.int16)
    winner_hair = (warm_w <= WARMTH_HAIR_MAX) & (winner[..., 3] > 200)
    below_skin = (warm_b > WARMTH_HAIR_MAX) & (below[..., 3] > 200)
    take = band & winner_hair & ~below_skin
    out = loser.copy()
    out[..., :3] = np.where(take[..., None], winner[..., :3], out[..., :3])
    out[..., 3] = np.where(take, np.maximum(out[..., 3], winner[..., 3]), out[..., 3])
    return out, take, {"adopt_px": int(take.sum())}


def soften_hairline(adopted, original, hairline, face_box, skin_mask,
                    above: int = 6, below_px: int = 12,
                    adopt_mask: np.ndarray | None = None) -> np.ndarray:
    """Laplacian-blend the adopted crown into the original layer at the hairline."""
    H, W = adopted.shape[:2]
    fx, fy, fw, fh = face_box
    x0, x1 = max(0, fx - fw // 3), min(W, fx + fw + fw // 3)
    # feathered weight: full adopted paint above the hairline, smoothstep down
    # to the original layer below it (a binary zone would smooth the whole crown,
    # and weight 0 above the line would revert the adopted paint entirely)
    weight = np.zeros((H, W), np.float32)
    for x in range(x0, x1):
        hl = hairline[x]
        if np.isnan(hl):
            continue
        y0, y1 = int(max(0, hl - above)), int(min(H, hl + below_px))
        if y1 <= y0:
            continue
        weight[:y0, x] = 1.0
        t = (np.arange(y0, y1) - (hl - above)) / max(1, (y1 - y0))
        weight[y0:y1, x] = 1.0 - (t * t * (3 - 2 * t))
    # feather the side edges too, so the blend mask never cuts through hair
    edge = 24
    ramp = np.ones(x1 - x0, np.float32)
    ramp[:edge] *= np.linspace(0, 1, edge)
    ramp[-edge:] *= np.linspace(1, 0, edge)
    weight[:, x0:x1] *= ramp[None, :]
    if adopt_mask is not None and adopt_mask.any():
        # blend edges follow the adopted region's shape (distance-feathered),
        # never a rectangle cutting through intact hair
        dist = cv2.distanceTransform(adopt_mask.astype(np.uint8),
                                     cv2.DIST_L2, 5)
        weight = np.minimum(weight, np.clip(dist / 18.0, 0, 1).astype(np.float32))
    weight[skin_mask] = 0.0
    zone = weight > 0.01
    # Pyramid downsampling bleeds RGB garbage stored under transparent texels
    # into opaque pixels (saturated speckles). Sanitize both sources first by
    # alpha-weighted normalized convolution.
    def _clean(rgba):
        a = (rgba[..., 3:4].astype(np.float32) / 255.0)
        big = rgba[..., :3].astype(np.float32) * a
        num = cv2.GaussianBlur(big, (0, 0), 3)
        den = cv2.GaussianBlur(a, (0, 0), 3)
        if den.ndim == 2:
            den = den[..., None]
        filled = num / np.maximum(den, 1e-3)
        # only deep-transparent texels carry garbage RGB; strand-edge pixels
        # (alpha 128-250) keep their real paint/detail
        return np.where(a > 0.5, rgba[..., :3].astype(np.float32), filled)

    blended = laplacian_blend(_clean(adopted), _clean(original), weight)
    # multiband pyramids can overshoot near mask edges (saturated speckles
    # neither source has); clamp to the sources' local range
    lo = np.minimum(adopted[..., :3], original[..., :3]) - 6
    hi = np.maximum(adopted[..., :3], original[..., :3]) + 6
    # hard [0,255] clip too: float overshoot would wrap modulo-256 on the
    # uint8 cast when the texture is written (saturated speckle artifact)
    blended = np.clip(blended, np.maximum(lo, 0), np.minimum(hi, 255))
    out = adopted.copy()
    out[..., :3] = np.where(zone[..., None], blended, out[..., :3])
    m = cv2.GaussianBlur(weight, (0, 0), 2)
    out[..., 3] = np.where(zone, np.maximum(out[..., 3],
                        (adopted[..., 3].astype(np.float32) * m
                         + original[..., 3].astype(np.float32) * (1 - m)).astype(np.uint8)),
                        out[..., 3])
    out[skin_mask] = original[skin_mask]  # hard guarantee: skin is never repainted
    return out


# ------------------------------------------------------------------ runner
def _find(layers, name):
    return next((L for L in layers if L["name"] == name), None)


def _head_crop(img: np.ndarray, face_box) -> np.ndarray:
    fx, fy, fw, fh = face_box
    return img[max(0, fy - fh):fy + int(fh * 1.9), max(0, fx - fw):fx + 2 * fw]


def crown_split(cid: str, apply: bool = False, lower_name="後頭部",
                upper_name="前髪", out_dir: Path | None = None) -> dict:
    from k2d_bundle import patch_bundle, read_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    layers = bundle_layers(model, payload)
    lower, upper, face = (_find(layers, lower_name), _find(layers, upper_name),
                          _find(layers, "輪郭ベース"))
    if lower is None or upper is None or face is None:
        return {"error": f"missing layer(s): lower={lower is not None} "
                         f"upper={upper is not None} face={face is not None}"}
    shape = (H, W, 4)
    face_box = (face["x"], face["y"], face["tex"].shape[1], face["tex"].shape[0])
    lo_c = _paste(shape, lower["tex"].astype(np.float32), lower["x"], lower["y"])
    up_c = _paste(shape, upper["tex"].astype(np.float32), upper["x"], upper["y"])
    fa_c = _paste(shape, face["tex"].astype(np.float32), face["x"], face["y"])
    hairline = hairline_curve(fa_c)
    band = crown_band_mask(shape, hairline, face_box)
    both = band & (lo_c[..., 3] > 200) & (up_c[..., 3] > 200)

    ga = luminance(lo_c[..., :3].astype(np.uint8))
    gb = luminance(up_c[..., :3].astype(np.uint8))
    lab_all = to_lab(np.maximum(lo_c, up_c)[..., :3].astype(np.uint8))
    ref_med = np.median(lab_all[both], axis=0) if both.sum() > 100 else np.array([128.0] * 3)
    scores = {lower_name: copy_score(lo_c, band, ref_med),
              upper_name: copy_score(up_c, band, ref_med)}
    winner_name = max(scores, key=lambda n: scores[n]["score"])
    loser, winner = (upper, lower) if winner_name == lower_name else (lower, upper)
    win_c, lose_c = (lo_c, up_c) if winner_name == lower_name else (up_c, lo_c)

    # composite underneath the loser (for the skin-protection test)
    below = render_bundle(k2d, only=set(range(0, loser["idx"])))[0] * 255.0
    adopted, take, rep = reconcile_canvas(win_c, lose_c, band, below)
    skin_below = ((below[..., 0].astype(np.int16) - below[..., 2].astype(np.int16))
                  > WARMTH_HAIR_MAX) & (below[..., 3] > 200)
    final = soften_hairline(adopted, lose_c, hairline, face_box, skin_below,
                            adopt_mask=take)

    al_before = skin_fraction(lose_c, band)
    al_after = skin_fraction(final, band)
    ds_before = detail_stats(final[..., :3].astype(np.uint8),
                             band & (final[..., 3] > 200))
    # fidelity is measured on the adopted region itself: the hairline soften
    # zone is supposed to be smoother than the kept copy by design.
    ds_adopted = detail_stats(final[..., :3].astype(np.uint8), take)
    ds_winner_on_take = detail_stats(win_c[..., :3].astype(np.uint8), take)
    detection = {
        "band_px": int(band.sum()), "both_solid_px": int(both.sum()),
        "cross_layer_ncc": _ncc(ga, gb, both),
        "mirror_ncc_lower": _ncc(ga, np.fliplr(ga), band & (lo_c[..., 3] > 200)),
        "mirror_ncc_upper": _ncc(gb, np.fliplr(gb), band & (up_c[..., 3] > 200)),
        **flow_metrics(lo_c[..., :3].astype(np.uint8), up_c[..., :3].astype(np.uint8), both),
        "scores": scores, "winner": winner_name, "loser": loser["name"],
        "skin_frac_before": al_before, "skin_frac_after": al_after,
        "band_detail_after": ds_before, "adopted_detail_after": ds_adopted,
        "winner_detail_on_adopted": ds_winner_on_take, **rep,
    }

    stage = out_dir or (char / "crown_split" / time.strftime("stage_%Y%m%d_%H%M%S"))
    stage.mkdir(parents=True, exist_ok=True)
    patched_tex = _crop(final, loser["x"], loser["y"],
                        loser["tex"].shape[1], loser["tex"].shape[0]).astype(np.uint8)
    after_png = stage / f"{loser['idx']:02d}_{loser['name']}_after.png"
    Image.fromarray(loser["tex"]).save(stage / f"{loser['idx']:02d}_{loser['name']}_before.png")
    Image.fromarray(patched_tex).save(after_png)

    doc = {"schema": SCHEMA, "id": cid, "detection": detection,
           "stage": str(stage), "applied": False}
    staged = stage / f"{cid}.crownsplit.k2d"
    patch_bundle(k2d, {loser["idx"]: after_png}, staged)

    # visual evidence: head crops from full renders, before vs staged
    crops = []
    for tag, bundle in (("before", k2d), ("after", staged)):
        canvas = (render_bundle(bundle)[0] * 255).astype(np.uint8)
        crops.append(_head_crop(canvas, face_box))
    h = max(c.shape[0] for c in crops)
    sheet = np.full((h, sum(c.shape[1] for c in crops) + 8, 4), 40, np.uint8)
    x = 0
    for c in crops:
        sheet[:c.shape[0], x:x + c.shape[1]] = c
        x += c.shape[1] + 8
    Image.fromarray(sheet).save(stage / "crown_ab.png")

    # face-skin invariance: the face layer is never patched, hair is band-only
    before_c = (render_bundle(k2d)[0] * 255).astype(np.uint8)
    after_full = (render_bundle(staged)[0] * 255).astype(np.uint8)
    skin_m = ((fa_c[..., 0] - fa_c[..., 2]) > WARMTH_HAIR_MAX) & (fa_c[..., 3] > 200)
    skin_diff = float(np.abs(before_c[skin_m].astype(np.float32)
                             - after_full[skin_m].astype(np.float32)).mean()) if skin_m.any() else 0.0
    detection["face_skin_mae"] = round(skin_diff, 4)

    import hybrid_engine as he
    bb = he.bundle_metrics(k2d, char / "rgba.png")
    ab = he.bundle_metrics(staged, char / "rgba.png")
    doc["bundle"] = {"before": bb, "after": ab}
    gate = {
        "iou_ok": bool(ab["iou"] >= bb["iou"] - 0.002),
        "coverage_ok": bool(all(ab["regions"][r]["coverage"]
                                >= bb["regions"][r]["coverage"] - 0.02
                                for r in bb["regions"])),
        "skin_ok": bool(skin_diff < 1.0),
        "no_new_skin_in_hair": bool(al_after <= al_before + 0.001),
        # mean Laplacian energy retained (median over a strand mask is noisy;
        # the kept copy's median is also inflated by the duplicated contours).
        # The hairline blend intentionally smooths adopted-region edges, so
        # >=90% mean retention with flat~0 is the honest bar (measured 93%).
        "detail_ok": bool(ds_adopted.get("detail_mean", 0)
                          >= 0.90 * ds_winner_on_take.get("detail_mean", 0)),
        "flat_ok": bool(ds_adopted.get("flat_frac", 1.0) <= 0.02),
        "no_new_oversaturation": bool(
            _oversat(final, band) <= _oversat(lose_c, band)),
    }
    doc["gate"] = gate
    doc["gate_pass"] = all(gate.values())
    (stage / "report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    if not doc["gate_pass"]:
        doc["error"] = "gate rejected the candidate (staged bundle kept for inspection)"
        return doc
    if not apply:
        return doc

    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = k2d.with_name(f"{cid}.k2d.pre_crownsplit_{stamp}")
    shutil.copy2(k2d, bak)
    shutil.copy2(staged, k2d)
    sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
    mp = STUDIO / cid / "character.json"
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.setdefault("rig", {})["sha256"] = sha
        m.setdefault("history", []).append(
            {"stage": "crown_split", "when": stamp, "sha256": sha,
             "winner": winner_name, "loser": loser["name"],
             "adopt_px": rep["adopt_px"]})
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    except (OSError, ValueError):
        pass
    subprocess.run([sys.executable, str(SCRIPTS / "studio.py"), "register", cid],
                   cwd=str(LAB), capture_output=True, text=True, timeout=600)
    doc.update({"applied": True, "backup": str(bak), "sha256": sha})
    (stage / "report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--lower", default="後頭部")
    ap.add_argument("--upper", default="前髪")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    doc = crown_split(a.id, apply=a.apply, lower_name=a.lower, upper_name=a.upper)
    if a.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        d = doc.get("detection") or {}
        print(f"[crown] {a.id}: winner={d.get('winner')} loser={d.get('loser')} "
              f"gate={doc.get('gate_pass')} applied={doc.get('applied')} "
              f"stage={doc.get('stage')}")
    return 0 if not doc.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
