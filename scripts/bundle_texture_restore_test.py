"""Tests for mask-guided high-resolution texture restore."""
import numpy as np

from bundle_texture_restore import bbox_affine, restore_texture, warp_rgba


def test_bbox_affine_maps_corners_and_preserves_aspect():
    M = bbox_affine([0, 0, 100, 200], [50, 10, 250, 410])
    pts = np.array([[[0, 0], [100, 200]]], np.float32)
    out = np.array([[[50, 10], [250, 410]]], np.float32)
    got = np.array([[(M @ np.array([p[0], p[1], 1.0]))[:2] for p in pts[0]]])
    assert np.allclose(got, out, atol=1e-4)


def test_warp_rgba_keeps_alpha_and_has_no_colored_fringe():
    src = np.zeros((10, 10, 4), np.uint8)
    src[2:8, 2:8] = [200, 100, 50, 255]
    M = np.array([[2.0, 0, 4], [0, 2.0, 4]], np.float32)
    out = warp_rgba(src, M, (40, 40))
    assert out.shape == (40, 40, 4)
    assert out[..., 3].max() > 200
    # fully transparent output pixels stay transparent black, not coloured
    assert out[0, 0, 3] == 0
    assert out[0, 0, :3].max() == 0


def test_restore_texture_uses_mask_and_reports_measured_gain():
    tex = np.zeros((20, 20, 4), np.uint8)
    tex[5:15, 5:15] = [120, 120, 120, 255]
    aligned = np.zeros((40, 40, 4), np.uint8)
    yy, xx = np.mgrid[0:40, 0:40]
    stripe = ((xx + yy) % 4 < 2) * 120 + 60
    aligned[..., :3] = np.stack([stripe, stripe // 2 + 40, 200 - stripe // 2], -1)
    aligned[..., 3] = 255
    out, rep = restore_texture(tex, aligned, 3, 3)
    assert rep["mask_px"] == 100
    assert rep["detail_gain"] > 1.0
    assert rep["ssim_vs_master"] > 0.5
    assert np.array_equal(out[..., 3], tex[..., 3])  # alpha untouched
    assert not np.array_equal(out[5:15, 5:15, :3], tex[5:15, 5:15, :3])
    assert np.array_equal(out[0, 0], tex[0, 0])  # outside mask untouched
