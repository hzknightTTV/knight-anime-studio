"""Unit tests for contour_mask_refine.py (Livewire/Viterbi edge-guided contours)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from contour_mask_refine import (  # noqa: E402
    clean_inner_limb_gap,
    contour_curvature_stats,
    find_straight_cuts,
    refine_layer_contours,
)


def test_detects_straight_bbox_margin_cut():
    alpha = np.zeros((160, 120), dtype=np.uint8)
    alpha[20:140, 0:90] = 255  # clipped flat along left margin x=0 (120px long)
    cuts = find_straight_cuts(alpha, min_len=28, eps_px=1.4, margin_px=4)
    left_cuts = [c for c in cuts if c["margin"] == "left"]
    assert len(left_cuts) >= 1
    assert left_cuts[0]["len"] >= 90


def test_circle_has_zero_long_straight_margin_cuts():
    alpha = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(alpha, (100, 100), 65, 255, -1)
    cuts = find_straight_cuts(alpha, min_len=36, eps_px=1.2, margin_px=4)
    assert [c for c in cuts if c["margin"]] == []
    st = contour_curvature_stats(alpha)
    assert st["perimeter_px"] > 250
    assert st["mean_abs_curv"] > 0.01


def test_livewire_recovers_clipped_curved_armor_and_stops_at_edge():
    H, W = 220, 220
    # Draw a bright curved armor oval on a dark background (strong painted contour)
    src = np.zeros((H, W, 4), dtype=np.uint8)
    src[..., :3] = (12, 12, 18)  # dark background
    src[..., 3] = 255
    cv2.ellipse(src, (115, 110), (52, 80), 0, 0, 360, (190, 195, 210, 255), -1)

    # Simulate a vertical straight cut slicing off the left curved edge at x=85
    lx, ly = 85, 30
    lw, lh = 90, 160
    old = src[ly : ly + lh, lx : lx + lw].copy()
    # Keep only interior of oval inside clipped box
    old_a = (old[..., 0] > 100).astype(np.uint8) * 255
    old[..., 3] = old_a

    new_rgba, (fx, fy, fw, fh), stats = refine_layer_contours(
        old, src, lx, ly, pad_x=40, max_grow_px=28, edge_barrier=40.0
    )
    assert stats["margin_cuts_before"] >= 1
    assert stats["restored_px"] > 100
    assert fx < lx  # expanded leftward to recover the curved armor silhouette


def test_clean_inner_limb_gap_removes_baked_center_wedge_only():
    rgba = np.zeros((160, 120, 4), dtype=np.uint8)
    # Two leg pillars + dark hair wedge filling the center gap
    rgba[20:150, 20:52] = (140, 145, 160, 255)   # left armored thigh
    rgba[20:150, 68:100] = (140, 145, 160, 255)  # right armored thigh
    rgba[20:110, 52:68] = (20, 20, 28, 255)      # baked hair wedge inside gap

    cleaned, st = clean_inner_limb_gap(
        rgba,
        left_edge_pts=[(52, 20), (52, 115)],
        right_edge_pts=[(68, 20), (68, 115)],
    )
    assert st["removed_px"] > 1200
    assert int(cleaned[60, 60, 3]) == 0          # center gap opened cleanly
    assert int(cleaned[60, 35, 3]) == 255        # left armor preserved
    assert int(cleaned[60, 85, 3]) == 255        # right armor preserved
