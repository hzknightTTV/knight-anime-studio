"""Replace broken/hollow/face-contaminated 後頭部 layers with clean faceless back hair.

* Lilith & Claymore already have gorgeous, complete, faceless `head/<cid>/back hair.png`
  decompositions. We fit each into the exact bundle canvas bbox of `後頭部`.
* Vesper's `head/vesper/back hair.png` is cropped/face-contaminated, so we strip
  her baked face/eyes/choker/clip out of `後頭部` and reconstruct the interior
  strictly as split-side directional hair (left=platinum, right=jet black, zero
  cross-side color bleed).

Every output is staged strictly through `promotion_guard.stage_candidate(...)` so
active bundles are never overwritten without approval.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import patch_bundle, read_bundle  # noqa: E402
import promotion_guard as pg  # noqa: E402

OUT = LAB / "outputs" / "studio"


def _find_layer(model: dict, name: str) -> tuple[int, dict] | tuple[None, None]:
    for i, L in enumerate(model["layers"]):
        if L.get("name") == name:
            return i, L
    return None, None


def _fit_rgba_to_box(src_rgba: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    """Crop src RGBA to its main hair component bbox (ignoring stray specks) and fit cleanly."""
    mask = (src_rgba[..., 3] > 20).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return np.zeros((box_h, box_w, 4), np.uint8)
    # Keep all components with at least 1% of the largest component's area
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_thr = max(50, int(areas.max() * 0.01))
    keep = np.zeros_like(mask, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= keep_thr:
            keep |= lbl == i
    ys, xs = np.where(keep)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = src_rgba[y0:y1, x0:x1]
    return cv2.resize(crop, (box_w, box_h), interpolation=cv2.INTER_LANCZOS4)


def _rebuild_vesper_split_back_hair(tex: np.ndarray, seed: int = 42) -> np.ndarray:
    """Remove baked face/eyes/choker/clip from Vesper's 後頭部 keeping split colors.

    Preserves the intact outer hair silhouette and fills the inner face/choker
    region with vertical directional strands sampled strictly from the left
    (platinum) and right (jet black) outer hair halves.
    """
    h, w = tex.shape[:2]
    rng = np.random.default_rng(seed)
    out = tex.copy()

    # Build a clean face-core ellipse mask covering baked eyes, cheeks, chin, clip, choker
    cx = int(w * 0.50)
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (cx, int(h * 0.48)), (int(w * 0.36), int(h * 0.38)), 0, 0, 360, 255, -1)
    # Feather the transition smoothly so outer wisps blend seamlessly
    alpha_blend = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 8.0)

    # Sample side-specific palettes from the intact outer borders (left=platinum, right=black)
    left_border = tex[:, : max(1, int(w * 0.14))]
    right_border = tex[:, min(w - 1, int(w * 0.86)) :]
    left_pts = left_border[left_border[..., 3] > 180][:, :3]
    right_pts = right_border[right_border[..., 3] > 180][:, :3]
    l_med = np.median(left_pts, axis=0) if len(left_pts) else np.array([215.0, 215.0, 218.0])
    r_med = np.median(right_pts, axis=0) if len(right_pts) else np.array([24.0, 24.0, 28.0])

    # Generate subtle vertical directional strand variation (no cross-side bleeding!)
    noise = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)
    strands = cv2.GaussianBlur(noise, (3, 31), 0.7)
    strands = strands / max(float(strands.std()), 1e-5)

    split_x = int(w * 0.46)
    synth_rgb = np.zeros((h, w, 3), np.float32)
    # Left platinum half
    for c in range(3):
        synth_rgb[:, :split_x, c] = l_med[c] + strands[:, :split_x] * 22.0
    # Right jet-black half
    for c in range(3):
        synth_rgb[:, split_x:, c] = r_med[c] + strands[:, split_x:] * 14.0
    # Soft 5px seam along the natural split part
    synth_rgb = cv2.GaussianBlur(synth_rgb, (5, 1), 1.2)
    synth_rgb = np.clip(synth_rgb, 0, 255)

    # Composite synthesized faceless hair over the baked face region; keep full alpha solid inside
    a_m = alpha_blend[..., None]
    out_rgb = tex[..., :3].astype(np.float32) * (1.0 - a_m) + synth_rgb * a_m
    out_a = np.maximum(tex[..., 3].astype(np.float32), alpha_blend * 255.0)
    out[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(out_a, 0, 255).astype(np.uint8)
    return out


def rebuild_character(cid: str) -> dict:
    char_dir = OUT / cid
    k2d = char_dir / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl :]
    idx, L = _find_layer(model, "後頭部")
    if idx is None or L is None:
        return {"cid": cid, "error": "no 後頭部 layer"}

    bw, bh = int(L["w"]), int(L["h"])
    stage_dir = char_dir / "candidates" / "clean_back_hair"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_png = stage_dir / f"{cid}_clean_back_hair.png"

    head_back = char_dir / "head" / cid / "back hair.png"
    if cid in ("lilith", "claymore") and head_back.exists():
        src = np.asarray(Image.open(head_back).convert("RGBA"))
        clean = _fit_rgba_to_box(src, bw, bh)
        method = "head_back_hair_swap"
    else:
        cur = np.asarray(
            Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
        )
        clean = _rebuild_vesper_split_back_hair(cur)
        method = "split_side_faceless_rebuild"

    Image.fromarray(clean, "RGBA").save(out_png)
    tmp_k2d = stage_dir / f"{cid}.tmp.k2d"
    patch_bundle(k2d, {idx: out_png}, tmp_k2d)
    meta = pg.stage_candidate(
        cid,
        "clean_back_hair",
        tmp_k2d,
        metadata={"method": method, "layer": "後頭部", "png": str(out_png)},
    )
    if tmp_k2d.exists():
        tmp_k2d.unlink()
    return {"cid": cid, "method": method, "sha10": meta["sha10"], "png": str(out_png)}


def main() -> int:
    for cid in ("vesper", "lilith", "claymore"):
        print(rebuild_character(cid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
