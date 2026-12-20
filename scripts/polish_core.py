"""Shared image-polishing primitives for KNIGHT Anime Studio.

These are the reusable building blocks behind ``hair_polish.py`` and
``component_polish.py``: colour-space statistics, defect masks, structure
tensor orientation, vectorised strand tracing and the material metrics used
to decide whether a polished candidate is actually better.

Everything works on float32 RGB(A) arrays with 0..255 colour values, the same
convention as the rest of the lab (PIL for IO, OpenCV for image math).
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage


# ---------------------------------------------------------------- IO / colour
def load_rgba(path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGBA")).copy()


def save_rgba(arr: np.ndarray, path) -> None:
    from PIL import Image

    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8/float (0..255) -> OpenCV Lab float32 (L 0..255, a/b 0..255)."""
    arr = np.clip(rgb, 0, 255).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)


def from_lab(lab: np.ndarray) -> np.ndarray:
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out.astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8),
                        cv2.COLOR_RGB2GRAY).astype(np.float32)


def robust_stats(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median and MAD-derived robust standard deviation per column."""
    if len(samples) == 0:
        return np.zeros(samples.shape[1]), np.ones(samples.shape[1])
    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0) * 1.4826
    return med, np.maximum(mad, 1.0)


def lab_distance(lab: np.ndarray, med: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Robust Mahalanobis-ish distance to a colour manifold (per pixel)."""
    return np.sqrt((((lab - med) / np.maximum(scale, 1.0)) ** 2).sum(axis=-1))


# ---------------------------------------------------------------- masks
def clean_mask(mask: np.ndarray, min_area: int = 200, open_k: int = 3,
               close_k: int = 9) -> np.ndarray:
    """Binary mask denoised by morphology and connected-component area."""
    m = (mask.astype(np.uint8)) * 255
    if open_k > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((open_k, open_k), np.uint8))
    if close_k > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep > 0


def nearest_indices(valid: np.ndarray, target: np.ndarray):
    """Indices of the nearest valid pixel for every target pixel (EDT)."""
    if not target.any():
        return np.zeros((0,), np.int32), np.zeros((0,), np.int32)
    _, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    ys, xs = np.where(target)
    return iy[ys, xs].astype(np.int32), ix[ys, xs].astype(np.int32)


# ---------------------------------------------------------------- structure
def orientation_field(rgb: np.ndarray, blur: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Strand direction (radians) and coherence from the structure tensor.

    The dominant *gradient* direction is perpendicular to a strand, so the
    strand direction is that angle plus 90 degrees.
    """
    g = luminance(rgb)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    k = (blur, blur)
    jxx = cv2.GaussianBlur(gx * gx, k, 0)
    jyy = cv2.GaussianBlur(gy * gy, k, 0)
    jxy = cv2.GaussianBlur(gx * gy, k, 0)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    denom = np.maximum(jxx + jyy, 1e-6)
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / denom
    return theta.astype(np.float32), coherence.astype(np.float32)


def smooth_orientation(theta: np.ndarray, weight: np.ndarray, sigma: float = 5.0
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Blur an orientation field as a vector field (double-angle average)."""
    w = np.maximum(weight, 1e-3)
    c = cv2.GaussianBlur(np.cos(2 * theta) * w, (0, 0), sigma)
    s = cv2.GaussianBlur(np.sin(2 * theta) * w, (0, 0), sigma)
    ww = cv2.GaussianBlur(w, (0, 0), sigma)
    ang = 0.5 * np.arctan2(s, c)
    return ang.astype(np.float32), np.clip(np.sqrt(c * c + s * s) / np.maximum(ww, 1e-3), 0, 1)


def propagate_field(values: np.ndarray, valid: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Nearest-neighbour propagation of a scalar/vector field into a target."""
    out = values.copy()
    iy, ix = nearest_indices(valid, target)
    ys, xs = np.where(target)
    out[ys, xs] = values[iy, ix]
    return out


def propagate_orientation(theta: np.ndarray, coherence: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orientation propagated from coherent neighbours, double-angle averaged."""
    valid = (coherence > 0.05) & ~target
    if not valid.any():
        return theta.copy()
    c = np.cos(2 * theta)
    s = np.sin(2 * theta)
    w = coherence
    c_f = propagate_field(c * w, valid, target)
    s_f = propagate_field(s * w, valid, target)
    w_f = propagate_field(w, valid, target)
    out = theta.copy()
    ys, xs = np.where(target)
    out[ys, xs] = (0.5 * np.arctan2(s_f[ys, xs], c_f[ys, xs])).astype(np.float32)
    return out


# ---------------------------------------------------------------- tracing
def trace_field(values: np.ndarray, valid: np.ndarray, target: np.ndarray,
                dx: np.ndarray, dy: np.ndarray, max_steps: int = 160,
                falloff: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """March along per-pixel directions until a valid donor is hit.

    Fully vectorised: one ``cv2.remap`` per step for each direction sign.
    Returns (sampled value, weight, steps).  Weight decays with distance
    (``falloff`` per pixel) so nearer donors win; pixels with no donor in
    range get weight 0.
    """
    h, w = target.shape
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32),
                                np.arange(h, dtype=np.float32))
    out = np.zeros((h, w), np.float32)
    wgt = np.zeros((h, w), np.float32)
    steps = np.full((h, w), float(max_steps), np.float32)
    todo = target & ~valid
    if not todo.any() or not valid.any():
        return out, wgt, steps
    for t in range(1, max_steps + 1):
        if not todo.any():
            break
        for sign, bias in ((1.0, 0.0), (-1.0, 0.5)):
            mx = (grid_x + sign * dx * t).astype(np.float32)
            my = (grid_y + sign * dy * t).astype(np.float32)
            v = cv2.remap(values.astype(np.float32), mx, my,
                          interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            ok = cv2.remap(valid.astype(np.float32), mx, my,
                          interpolation=cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
            hit = todo & ok
            if hit.any():
                weight = np.exp(-falloff * (t + bias))
                out[hit] = v[hit]
                wgt[hit] = weight
                steps[hit] = t + bias
                todo = todo & ~hit
    return out, wgt, steps


# ---------------------------------------------------------------- metrics
def histogram_distance(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    """Symmetric 1D Wasserstein distance between two sample distributions.

    Values are normalised per channel by the joint range so the result is
    comparable across channels; lower is closer.
    """
    if len(a) < 8 or len(b) < 8:
        return 255.0
    a = np.asarray(a, np.float32).reshape(-1)
    b = np.asarray(b, np.float32).reshape(-1)
    lo = min(float(a.min()), float(b.min()))
    hi = max(float(a.max()), float(b.max()))
    if hi <= lo:
        return 0.0
    ra = np.histogram(a, bins=bins, range=(lo, hi), density=False)[0].astype(np.float64)
    rb = np.histogram(b, bins=bins, range=(lo, hi), density=False)[0].astype(np.float64)
    ca = np.cumsum(ra) / max(1.0, ra.sum())
    cb = np.cumsum(rb) / max(1.0, rb.sum())
    centers = np.linspace(lo, hi, bins, endpoint=False) + (hi - lo) / (2 * bins)
    return float(np.abs(ca - cb).sum() * (hi - lo) / bins)


def material_metrics(lab: np.ndarray, mask: np.ndarray, ref_lab: np.ndarray) -> dict:
    """Compare a polished hair/component region with the reference palette."""
    if mask.sum() < 20 or len(ref_lab) < 20:
        return {"pixels": int(mask.sum())}
    cur = lab[mask]
    out = {"pixels": int(mask.sum())}
    for i, ch in enumerate(("L", "a", "b")):
        out[f"w1_{ch}"] = round(histogram_distance(cur[:, i], ref_lab[:, i]), 3)
        out[f"mean_{ch}"] = round(float(cur[:, i].mean()), 2)
        out[f"ref_mean_{ch}"] = round(float(ref_lab[:, i].mean()), 2)
    out["w1_sum"] = round(out["w1_L"] + out["w1_a"] + out["w1_b"], 3)
    return out


def detail_map(rgb: np.ndarray, k: int = 9) -> np.ndarray:
    """Local mean absolute Laplacian (texture energy)."""
    lap = np.abs(cv2.Laplacian(luminance(rgb), cv2.CV_32F))
    return cv2.blur(lap, (k, k))


def detail_stats(rgb: np.ndarray, mask: np.ndarray) -> dict:
    if mask.sum() < 20:
        return {"pixels": int(mask.sum())}
    d = detail_map(rgb)[mask]
    return {"pixels": int(mask.sum()), "detail_mean": round(float(d.mean()), 3),
            "detail_median": round(float(np.median(d)), 3),
            "flat_frac": round(float((d < 1.2).mean()), 3)}


def seam_score(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float:
    """Gradient discontinuity across the repair boundary (lower is better).

    Compares the mean colour step across the mask border in the repaired image
    against the step inside the untouched neighbourhood.
    """
    if mask.sum() < 20:
        return 0.0
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT,
                           np.ones((7, 7), np.uint8)).astype(bool)
    if edge.sum() < 10:
        return 0.0
    lab_a = to_lab(after)
    gx = cv2.Sobel(lab_a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab_a, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ref = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~mask
    if ref.sum() < 10:
        return round(float(mag[edge].mean()), 3)
    return round(float(mag[edge].mean() - mag[ref].mean()), 3)


def alpha_edge_quality(alpha: np.ndarray, mask: np.ndarray) -> dict:
    """Softness/coverage of strand edges inside a repair region."""
    a = alpha[mask] if mask.any() else alpha.ravel()
    if a.size < 20:
        return {"pixels": int(a.size)}
    return {"pixels": int(a.size),
            "median": round(float(np.median(a)), 1),
            "partial_frac": round(float(((a > 20) & (a < 230)).mean()), 3),
            "transparent_frac": round(float((a <= 20).mean()), 3)}
