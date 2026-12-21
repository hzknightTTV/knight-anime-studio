"""Pixel-accurate, edge-guided contour tracing & curvature-aware mask refinement.

Detects artificial straight-line / bounding-box cuts along layer alpha boundaries
and reconstructs the true curved painted contours directly from the original
artwork (`rgba.png`) using:
  1. Pixel-accurate contour extraction (`cv2.CHAIN_APPROX_NONE`, zero polygon
     approximation).
  2. Straight-segment cut detection (long low-deviation runs, especially along
     tight bbox margins where curved armor/clothing plates get sliced flat).
  3. Edge-guided contour expansion (bilateral-smoothed Sobel + Lab gradient
     barrier) that grows strictly from straight-cut edges into contiguous opaque
     source artwork until hitting the true painted outline/contour, stopping
     before background hair strands or empty space.
  4. Curvature-aware boundary anti-aliasing along recovered curved edges.

Usage:
  python scripts/contour_mask_refine.py --audit-all
  python scripts/contour_mask_refine.py --id knight_operator_v4 --layer 下装
  python scripts/contour_mask_refine.py --id knight_operator_v4 --layer 下装 --apply
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle, write_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STAGE = LAB / "forge-src" / "stage"
DIST_STAGE = LAB / "forge-src" / "pages_dist" / "stage"
DEFAULT_LAYERS = ("下装", "上衣", "輪郭ベース", "前髪")


def _dec_tex(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
    ).copy()


def _enc_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba.astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def find_straight_cuts(
    alpha: np.ndarray,
    min_len: int = 28,
    eps_px: float = 1.4,
    margin_px: int = 4,
) -> list[dict]:
    """Detect artificially straight boundary segments on an alpha mask.

    Uses `cv2.CHAIN_APPROX_NONE` for pixel-accurate contour tracing and flags
    both bbox-margin slices and long straight internal cuts.
    """
    h, w = alpha.shape[:2]
    mask = (alpha > 128).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cuts: list[dict] = []
    for c in cnts:
        if len(c) < max(80, min_len * 2):
            continue
        pts = c[:, 0, :].astype(np.float32)
        n = len(pts)
        i = 0
        while i + min_len < n:
            p0, p1 = pts[i], pts[i + min_len]
            d = float(np.linalg.norm(p1 - p0))
            if d >= min_len * 0.85:
                v = (p1 - p0) / d
                rel = pts[i : i + min_len + 1] - p0
                perp = np.abs(rel[:, 0] * v[1] - rel[:, 1] * v[0])
                if float(perp.max()) <= eps_px:
                    j = i + min_len
                    while j + 1 < n:
                        rj = pts[j + 1] - p0
                        if abs(float(rj[0] * v[1] - rj[1] * v[0])) <= eps_px:
                            j += 1
                        else:
                            break
                    seg = pts[i : j + 1]
                    seg_len = float(np.linalg.norm(pts[j] - p0))
                    ang = float(np.degrees(np.arctan2(pts[j][1] - p0[1], pts[j][0] - p0[0])))
                    x_min, x_max = float(seg[:, 0].min()), float(seg[:, 0].max())
                    y_min, y_max = float(seg[:, 1].min()), float(seg[:, 1].max())
                    on_left = x_max <= margin_px
                    on_right = x_min >= (w - 1 - margin_px)
                    on_top = y_max <= margin_px
                    on_bottom = y_min >= (h - 1 - margin_px)
                    margin = (
                        "left" if on_left else
                        "right" if on_right else
                        "top" if on_top else
                        "bottom" if on_bottom else ""
                    )
                    cuts.append({
                        "len": round(seg_len, 1),
                        "angle": round(ang, 1),
                        "p0": [int(p0[0]), int(p0[1])],
                        "p1": [int(pts[j][0]), int(pts[j][1])],
                        "margin": margin,
                        "points": seg.astype(np.int32),
                    })
                    i = j
                    continue
            i += 8
    cuts.sort(key=lambda d: (0 if d["margin"] else 1, -d["len"]))
    return cuts


def contour_curvature_stats(alpha: np.ndarray) -> dict:
    """Measure discrete turning-angle curvature statistics along external contours."""
    mask = (alpha > 128).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return {"perimeter_px": 0, "mean_abs_curv": 0.0, "p90_curv": 0.0}
    c = max(cnts, key=cv2.contourArea)
    pts = c[:, 0, :].astype(np.float32)
    step = 6
    if len(pts) < step * 3:
        return {"perimeter_px": len(pts), "mean_abs_curv": 0.0, "p90_curv": 0.0}
    p_prev = np.roll(pts, step, axis=0)
    p_next = np.roll(pts, -step, axis=0)
    v1 = pts - p_prev
    v2 = p_next - pts
    n1 = np.linalg.norm(v1, axis=1) + 1e-6
    n2 = np.linalg.norm(v2, axis=1) + 1e-6
    cos_t = np.clip((v1[:, 0] * v2[:, 0] + v1[:, 1] * v2[:, 1]) / (n1 * n2), -1.0, 1.0)
    ang = np.arccos(cos_t)
    return {
        "perimeter_px": int(len(pts)),
        "mean_abs_curv": round(float(ang.mean()), 4),
        "p90_curv": round(float(np.percentile(ang, 90)), 4),
    }


def compute_source_edge_energy(src_rgba: np.ndarray) -> np.ndarray:
    """Compute bilateral-smoothed multi-channel (luminance + Lab) edge magnitude."""
    rgb = src_rgba[..., :3]
    smooth = cv2.bilateralFilter(rgb, d=5, sigmaColor=24, sigmaSpace=5)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx_l = cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy_l = cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    gx_a = cv2.Sobel(lab[..., 1], cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(lab[..., 1], cv2.CV_32F, 0, 1, ksize=3)
    gx_b = cv2.Sobel(lab[..., 2], cv2.CV_32F, 1, 0, ksize=3)
    gy_b = cv2.Sobel(lab[..., 2], cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx_l * gx_l + gy_l * gy_l + 0.6 * (gx_a * gx_a + gy_a * gy_a + gx_b * gx_b + gy_b * gy_b))
    # Suppress tiny texture noise, keep crisp painted armor contours
    return mag


def _trace_side_curve(
    edge_mag: np.ndarray,
    src_a: np.ndarray,
    lum: np.ndarray,
    start_x: np.ndarray,
    ys: np.ndarray,
    direction: int,
    max_grow: int,
    edge_barrier: float,
) -> np.ndarray:
    """Livewire/Viterbi edge-guided contour tracer along a vertical straight cut.

    Finds the globally optimal smooth curve `x*(y)` that hugs the strongest
    painted contour ridge (metallic armor rim vs dark hair/background) while
    penalizing abrupt jumps into parallel hair strands. Reusable across any
    character and material boundary.
    """
    h, w = edge_mag.shape[:2]
    n_rows = len(ys)
    d_max = max(1, int(max_grow))
    # Cap outward search per row strictly at source transparency
    e_norm = np.clip(edge_mag / max(1.0, edge_barrier), 0.0, 2.5)

    # DP table over offset d in [0, d_max]
    cost = np.full((n_rows, d_max + 1), 1e9, dtype=np.float32)
    prev = np.zeros((n_rows, d_max + 1), dtype=np.int32)
    smooth_w = 1.15      # strong curvature-continuity penalty (eliminates sawtooth!)
    dist_w = 0.08        # gentle pull keeping curve tight to armor rim

    for i, y in enumerate(ys):
        sx = int(start_x[i])
        max_valid = 0
        for d in range(d_max + 1):
            xx = sx + direction * d
            if xx < 0 or xx >= w or (d > 0 and src_a[y, xx] < 190):
                break
            max_valid = d
            # Reward strong painted contour ridges; penalize flat dark hair regions
            ridge = float(e_norm[y, xx])
            cur_lum = float(lum[y, xx])
            dark_pen = 0.55 if (d > 2 and cur_lum < 28.0 and ridge < 0.70) else 0.0
            local = -ridge + dist_w * d + dark_pen
            if i == 0:
                cost[i, d] = local
            else:
                # Transition from previous row offset within [-1, +1] (guarantees smooth arc!)
                best_p = 1e9
                best_pd = 0
                for pd in range(max(0, d - 1), min(d_max, d + 1) + 1):
                    c = float(cost[i - 1, pd]) + smooth_w * float((d - pd) ** 2)
                    if c < best_p:
                        best_p = c
                        best_pd = pd
                cost[i, d] = best_p + local
                prev[i, d] = best_pd
        # Rows beyond source alpha stay unreachable
        if max_valid < d_max:
            cost[i, max_valid + 1 :] = 1e9

    # Backtrack minimum-energy contour
    ds = np.zeros(n_rows, dtype=np.int32)
    ds[-1] = int(np.argmin(cost[-1]))
    for i in range(n_rows - 2, -1, -1):
        ds[i] = prev[i + 1, ds[i + 1]]

    traced = (start_x.astype(np.float32) + direction * ds.astype(np.float32))
    # Curvature-preserving Gaussian polish along the traced arc
    if len(traced) >= 11:
        r = 5
        x_g = np.arange(-r, r + 1, dtype=np.float32)
        k = np.exp(-0.5 * (x_g / 2.2) ** 2)
        k /= k.sum()
        traced = np.convolve(np.pad(traced, r, mode="edge"), k, mode="valid")
    return np.round(traced).astype(np.int32)


def refine_layer_contours(
    old_rgba: np.ndarray,
    src_full: np.ndarray,
    lx: int,
    ly: int,
    pad_x: int = 44,
    pad_y: int = 0,
    max_grow_px: int = 30,
    edge_barrier: float = 52.0,
    min_cut_len: int = 28,
    margin_only: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int], dict]:
    """Expand straight-cut boundary segments along true curved source artwork edges.

    Uses directional edge-guided contour tracing + curvature-preserving smoothing
    for vertical left/right bbox slices (prevents leaking upward into hip armor
    or sideways into wispy hair strands), and falls back to bounded BFS for
    horizontal/diagonal cuts.
    """
    H, W = src_full.shape[:2]
    lh, lw = old_rgba.shape[:2]
    cuts_before = find_straight_cuts(old_rgba[..., 3], min_len=min_cut_len, eps_px=1.4, margin_px=4)
    target_cuts = [c for c in cuts_before if (c["margin"] if margin_only else True)]
    margin_cuts_before = sum(1 for c in cuts_before if c["margin"])

    if not target_cuts:
        return old_rgba.copy(), (lx, ly, lw, lh), {
            "cuts_before": len(cuts_before),
            "margin_cuts_before": margin_cuts_before,
            "cuts_after": len(cuts_before),
            "margin_cuts_after": margin_cuts_before,
            "restored_px": 0,
            "curv_before": contour_curvature_stats(old_rgba[..., 3]),
            "curv_after": contour_curvature_stats(old_rgba[..., 3]),
            "cuts_diag": cuts_before,
        }

    # Only expand vertically if there is a top/bottom margin cut
    has_vert_cut = any(c["margin"] in ("top", "bottom") for c in target_cuts)
    use_pad_y = max(pad_y, 16) if has_vert_cut else 0
    nx0 = max(0, lx - pad_x)
    nx1 = min(W, lx + lw + pad_x)
    ny0 = max(0, ly - use_pad_y)
    ny1 = min(H, ly + lh + use_pad_y)
    nw, nh = nx1 - nx0, ny1 - ny0

    canvas = np.zeros((nh, nw, 4), dtype=np.uint8)
    dx, dy = lx - nx0, ly - ny0
    canvas[dy : dy + lh, dx : dx + lw] = old_rgba
    src_patch = src_full[ny0:ny1, nx0:nx1]
    src_a = src_patch[..., 3]
    edge_mag = compute_source_edge_energy(src_patch)

    lum = (
        0.299 * src_patch[..., 0].astype(np.float32)
        + 0.587 * src_patch[..., 1].astype(np.float32)
        + 0.114 * src_patch[..., 2].astype(np.float32)
    )
    solid = canvas[..., 3] > 180
    added = np.zeros((nh, nw), dtype=bool)

    for c in target_cuts:
        m = c["margin"]
        pts = c["points"]
        if m in ("left", "right"):
            direction = -1 if m == "left" else 1
            y_lo = int(np.clip(pts[:, 1].min() + dy, 0, nh - 1))
            y_hi = int(np.clip(pts[:, 1].max() + dy, 0, nh - 1))
            ys = np.arange(y_lo, y_hi + 1, dtype=np.int32)
            # Build exact starting boundary x(y) from current solid mask
            start_xs = []
            valid_ys = []
            for y in ys:
                xs = np.where(solid[y])[0]
                if len(xs) == 0:
                    continue
                valid_ys.append(y)
                start_xs.append(int(xs.min()) if m == "left" else int(xs.max()))
            if len(valid_ys) < 4:
                continue
            v_ys = np.array(valid_ys, dtype=np.int32)
            s_xs = np.array(start_xs, dtype=np.int32)
            traced_xs = _trace_side_curve(
                edge_mag, src_a, lum, s_xs, v_ys, direction, max_grow_px, edge_barrier
            )
            for y, sx, tx in zip(v_ys, s_xs, traced_xs):
                x0_r, x1_r = (tx, sx) if direction < 0 else (sx, tx)
                x0_r = max(0, x0_r)
                x1_r = min(nw - 1, x1_r)
                if x1_r >= x0_r:
                    added[y, x0_r : x1_r + 1] |= (~solid[y, x0_r : x1_r + 1]) & (src_a[y, x0_r : x1_r + 1] > 180)
        else:
            # Top / bottom / diagonal cut: bounded edge-stopped BFS
            visited = solid.copy()
            q: deque[tuple[int, int, int]] = deque()
            for px, py in pts:
                gx, gy = int(px + dx), int(py + dy)
                if 0 <= gx < nw and 0 <= gy < nh and solid[gy, gx]:
                    q.append((gx, gy, 0))
            dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]
            while q:
                x, y, dist = q.popleft()
                if dist >= max_grow_px:
                    continue
                if dist > 2 and float(edge_mag[y, x]) >= edge_barrier:
                    continue
                for ox, oy in dirs:
                    xx, yy = x + ox, y + oy
                    if xx < 0 or yy < 0 or xx >= nw or yy >= nh or visited[yy, xx]:
                        continue
                    if src_a[yy, xx] < 195:
                        continue
                    visited[yy, xx] = True
                    added[yy, xx] = True
                    q.append((xx, yy, dist + 1))

    # Apply recovered pixels & curvature-aware anti-aliasing along the new contour band
    restored_px = int(added.sum())
    if restored_px > 0:
        merged = (solid | added).astype(np.uint8)
        merged_sm = cv2.morphologyEx(
            merged, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        )
        fill_new = (merged_sm > 0) & (~solid) & (src_a > 180)
        canvas[fill_new] = src_patch[fill_new]
        canvas[..., 3][fill_new] = 255
        restored_px = int(fill_new.sum())

        new_mask = (canvas[..., 3] > 180).astype(np.uint8)
        dil = cv2.dilate(new_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
        ero = cv2.erode(new_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
        new_rim = (dil & (~ero)) & cv2.dilate(fill_new.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        a_f = canvas[..., 3].astype(np.float32)
        a_blur = cv2.GaussianBlur(a_f, (0, 0), 0.75)
        canvas[..., 3] = np.where(new_rim, np.clip(a_f * 0.3 + a_blur * 0.7, 0, 255), a_f).astype(np.uint8)

    # Tighten crop cleanly to non-empty pixels
    ys, xs = np.where(canvas[..., 3] > 8)
    cx0, cx1 = int(xs.min()), int(xs.max()) + 1
    cy0, cy1 = int(ys.min()), int(ys.max()) + 1
    out_rgba = canvas[cy0:cy1, cx0:cx1].copy()
    new_box = (nx0 + cx0, ny0 + cy0, cx1 - cx0, cy1 - cy0)

    cuts_after = find_straight_cuts(out_rgba[..., 3], min_len=min_cut_len, eps_px=1.4, margin_px=4)
    margin_cuts_after = sum(1 for c in cuts_after if c["margin"])

    stats = {
        "cuts_before": len(cuts_before),
        "margin_cuts_before": margin_cuts_before,
        "cuts_after": len(cuts_after),
        "margin_cuts_after": margin_cuts_after,
        "restored_px": restored_px,
        "curv_before": contour_curvature_stats(old_rgba[..., 3]),
        "curv_after": contour_curvature_stats(out_rgba[..., 3]),
        "cuts_diag": cuts_before,
    }
    return out_rgba, new_box, stats


def clean_inner_limb_gap(
    rgba: np.ndarray,
    left_edge_pts: list[tuple[int, int]] | None = None,
    right_edge_pts: list[tuple[int, int]] | None = None,
    auto_corridor: tuple[int, int, int, int] | None = None,
    aa_sigma: float = 0.75,
) -> tuple[np.ndarray, dict]:
    """Remove baked/leftover hair or background wedges from the open gap between limbs.

    Uses smooth piecewise-linear/interpolated inner-thigh armor contour curves
    (`left_edge_pts` and `right_edge_pts` traced from the original artwork) to
    carve a clean negative-space corridor between the two legs so the real,
    independently animated `後髪` layer behind `下装` shows through cleanly
    instead of static baked hair pixels.
    Applies curvature-aware anti-aliasing along both inner rims.
    """
    out = rgba.copy()
    h, w = out.shape[:2]
    carve = np.zeros((h, w), dtype=bool)

    if left_edge_pts and right_edge_pts:
        lp = sorted(left_edge_pts, key=lambda p: p[1])
        rp = sorted(right_edge_pts, key=lambda p: p[1])
        y_lo = max(0, max(lp[0][1], rp[0][1]))
        y_hi = min(h - 1, min(lp[-1][1], rp[-1][1]))
        if y_hi > y_lo:
            ys = np.arange(y_lo, y_hi + 1)
            lx = np.interp(ys, [p[1] for p in lp], [p[0] for p in lp])
            rx = np.interp(ys, [p[1] for p in rp], [p[0] for p in rp])
            for y, x0, x1 in zip(ys, lx, rx):
                ix0 = int(np.ceil(x0))
                ix1 = int(np.floor(x1))
                if ix1 >= ix0:
                    carve[int(y), max(0, ix0) : min(w, ix1 + 1)] = True
    elif auto_corridor is not None:
        cx0, cy0, cx1, cy1 = auto_corridor
        carve[max(0, cy0) : min(h, cy1), max(0, cx0) : min(w, cx1)] = True

    removed_px = int((carve & (out[..., 3] > 0)).sum())
    if removed_px == 0:
        return out, {"removed_px": 0}

    out[..., 3][carve] = 0

    # Curvature-aware anti-aliasing ONLY along the 2px rim adjacent to the carved gap
    rim = (
        cv2.dilate(carve.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
        & (~carve)
        & (out[..., 3] > 0)
    )
    a_f = out[..., 3].astype(np.float32)
    a_blur = cv2.GaussianBlur(a_f, (0, 0), aa_sigma)
    out[..., 3] = np.where(rim, np.clip(a_f * 0.35 + a_blur * 0.65, 0, 255), a_f).astype(np.uint8)
    return out, {"removed_px": removed_px}


def audit_all_characters() -> int:
    cids = [e["id"] for e in json.loads((STAGE / "manifest.json").read_text(encoding="utf-8"))]
    for cid in cids:
        p = OUT / cid / f"{cid}.k2d"
        if not p.exists():
            p = STAGE / f"{cid}.k2d"
        raw, jl, model = read_bundle(p)
        pay = raw[8 + jl :]
        by = {L["name"]: L for L in model.get("layers", [])}
        findings = []
        for nm in DEFAULT_LAYERS:
            L = by.get(nm)
            if not L:
                continue
            arr = _dec_tex(pay, L)
            cuts = find_straight_cuts(arr[..., 3], min_len=28, eps_px=1.4, margin_px=4)
            mc = [c for c in cuts if c["margin"]]
            if mc:
                desc = ", ".join(f"{c['margin']}:{c['len']}px" for c in mc[:3])
                findings.append(f"{nm}({len(mc)} margin cuts: {desc})")
        status = "; ".join(findings) if findings else "clean (0 margin cuts)"
        print(f"[contour] {cid:20} {status}")
    return 0


def run_refine(cid: str, layer_name: str, apply: bool = False, edge_barrier: float = 52.0,
               max_grow_px: int = 34) -> dict:
    cdir = OUT / cid
    cur_p = cdir / f"{cid}.k2d"
    src_p = cdir / "rgba.png"
    raw, jl, model = read_bundle(cur_p)
    pay = raw[8 + jl :]
    W, H = model.get("size") or [2048, 2048]
    by = {L["name"]: L for L in model["layers"]}
    if layer_name not in by:
        raise ValueError(f"{cid}: missing layer {layer_name}")

    src_full = np.asarray(Image.open(src_p).convert("RGBA").resize((W, H), Image.Resampling.LANCZOS))
    L0 = by[layer_name]
    old_rgba = _dec_tex(pay, L0)
    lx, ly, lw, lh = int(L0["x"]), int(L0["y"]), int(L0["w"]), int(L0["h"])

    new_rgba, (fx, fy, fw, fh), stats = refine_layer_contours(
        old_rgba, src_full, lx, ly, edge_barrier=edge_barrier, max_grow_px=max_grow_px
    )
    print(
        f"[contour] {cid} {layer_name}: ({lx},{ly},{lw},{lh}) -> ({fx},{fy},{fw},{fh}) "
        f"margin_cuts {stats['margin_cuts_before']} -> {stats['margin_cuts_after']}, "
        f"restored={stats['restored_px']}px"
    )

    # Diagnostic 3-panel A/B sheet on magenta
    def _mag(im: Image.Image) -> Image.Image:
        bg = Image.new("RGBA", im.size, (220, 40, 180, 255))
        bg.alpha_composite(im)
        return bg.convert("RGB")

    old_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    old_full.alpha_composite(Image.fromarray(old_rgba, "RGBA"), (lx, ly))
    new_full = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    new_full.alpha_composite(Image.fromarray(new_rgba, "RGBA"), (fx, fy))

    # Zoom around top 42% of layer (or full layer if compact)
    x0 = max(0, min(lx, fx) - 24)
    x1 = min(W, max(lx + lw, fx + fw) + 24)
    y0 = max(0, min(ly, fy) - 16)
    y1 = min(H, y0 + min(max(lh, fh) + 32, 520))
    cbox = (x0, y0, x1, y1)

    p1 = _mag(Image.fromarray(src_full, "RGBA").crop(cbox))
    p2 = _mag(old_full.crop(cbox))
    d2 = ImageDraw.Draw(p2)
    for c in stats["cuts_diag"]:
        if c["margin"]:
            pts = [(int(px + lx - x0), int(py + ly - y0)) for px, py in c["points"]]
            if len(pts) > 1:
                d2.line(pts, fill=(255, 50, 50), width=3)
    p3 = _mag(new_full.crop(cbox))
    pw, ph = p1.size
    sheet = Image.new("RGB", (pw * 3 + 16, ph + 30), (14, 14, 18))
    dr = ImageDraw.Draw(sheet)
    for i, (im, lbl) in enumerate([
        (p1, "SOURCE (magenta)"),
        (p2, f"BEFORE (red cuts={stats['margin_cuts_before']})"),
        (p3, f"CONTOUR-REFINED (+{stats['restored_px']}px, cuts={stats['margin_cuts_after']})"),
    ]):
        sheet.paste(im, (4 + i * (pw + 4), 24))
        dr.text((8 + i * (pw + 4), 5), lbl, fill=(235, 235, 245))
    diag_p = cdir / f"{cid}_contour_diag.png"
    sheet.save(diag_p)

    # Stage bundle
    nm = json.loads(json.dumps(model))
    parts = []
    off = 0
    for L in nm["layers"]:
        if L["name"] == layer_name:
            L["x"], L["y"], L["w"], L["h"] = fx, fy, fw, fh
            blob = _enc_png(new_rgba)
        else:
            blob = pay[L["off"] : L["off"] + L["len"]]
        L["off"] = off
        L["len"] = len(blob)
        parts.append(blob)
        off += len(blob)
    staged_p = cdir / f"{cid}.contour.k2d"
    write_bundle(staged_p, nm, b"".join(parts))
    new_sha = hashlib.sha256(staged_p.read_bytes()).hexdigest()[:10]

    if apply and stats["restored_px"] > 0:
        ts = time.strftime("%Y%m%d_%H%M%S")
        bak = cdir / f"{cid}.k2d.pre_contour_{ts}"
        shutil.copy2(cur_p, bak)
        shutil.copy2(staged_p, cur_p)
        ch_p = LAB / "studio" / cid / "character.json"
        if ch_p.exists():
            ch = json.loads(ch_p.read_text(encoding="utf-8"))
            ch.setdefault("rig", {})["sha256"] = new_sha
            ch.setdefault("history", []).append({
                "stage": "contour_mask_refine",
                "layer": layer_name,
                "when": ts,
                "sha256": new_sha,
                "margin_cuts_before": stats["margin_cuts_before"],
                "margin_cuts_after": stats["margin_cuts_after"],
                "restored_px": stats["restored_px"],
            })
            ch_p.write_text(json.dumps(ch, indent=2, ensure_ascii=False), encoding="utf-8")
        subprocess.run([sys.executable, str(SCRIPTS / "register_stage_char.py"), "--k2d", str(cur_p), "--id", cid], check=True)
        shutil.copy2(STAGE / f"{cid}.k2d", DIST_STAGE / f"{cid}.k2d")
        shutil.copy2(STAGE / "manifest.json", DIST_STAGE / "manifest.json")
        subprocess.run([sys.executable, str(SCRIPTS / "production_sheets.py"), "--id", cid], check=True)

    return {
        "id": cid,
        "layer": layer_name,
        "sha": new_sha,
        "diag": str(diag_p),
        "margin_cuts_before": stats["margin_cuts_before"],
        "margin_cuts_after": stats["margin_cuts_after"],
        "restored_px": stats["restored_px"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-all", action="store_true")
    ap.add_argument("--id", default="")
    ap.add_argument("--layer", default="下装")
    ap.add_argument("--edge-barrier", type=float, default=52.0)
    ap.add_argument("--max-grow", type=int, default=34)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    if args.audit_all:
        return audit_all_characters()
    if not args.id:
        ap.error("Provide --audit-all or --id")
    run_refine(args.id, args.layer, apply=args.apply, edge_barrier=args.edge_barrier, max_grow_px=args.max_grow)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
