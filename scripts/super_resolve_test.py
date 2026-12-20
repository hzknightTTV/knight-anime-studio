"""Tests for tiled alpha-preserving super-resolution (no GPU, no network)."""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import super_resolve as sr  # noqa: E402


def make_tex(size=160):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rgb = np.stack([40 + 30 * np.sin(xx / 4), 30 + 20 * np.cos(yy / 6),
                    60 + 15 * np.sin((xx + yy) / 5)], -1)
    rgb += rng.normal(0, 3, rgb.shape)
    alpha = np.full((size, size), 255)
    alpha[:4] = alpha[-4:] = 0
    return np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8)


def test_tile_starts_cover_everything():
    for length, tile, overlap in ((200, 64, 8), (1024, 256, 32), (37, 64, 8), (5000, 1024, 64)):
        starts = sr._tile_starts(length, tile, overlap)
        assert starts[0] == 0
        assert starts[-1] + tile >= length
        assert all(b - a <= tile - overlap for a, b in zip(starts, starts[1:]))


def test_tiled_apply_is_exact_for_linear_upscaler():
    img = make_tex(96)[..., :3]
    def double(t):
        return cv2.resize(t, (t.shape[1] * 2, t.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
    whole = double(img)
    tiled = sr.tiled_apply(img, double, 2, tile=40, overlap=8)
    assert tiled.shape == whole.shape
    assert np.abs(tiled.astype(float) - whole.astype(float)).mean() < 1.5


def test_tiled_apply_has_no_hard_seam():
    img = make_tex(120)[..., :3]
    def quad(t):
        return cv2.resize(t, (t.shape[1] * 4, t.shape[0] * 4), interpolation=cv2.INTER_CUBIC)
    out = sr.tiled_apply(img, quad, 4, tile=64, overlap=16)
    # no tile-boundary cliff: compare column gradients at seam candidates
    g = np.abs(np.diff(out.astype(float), axis=1)).mean(axis=(0, 2))
    assert g.max() < 6 * np.median(g) + 1e-6


def test_super_resolve_preserves_alpha_and_size_without_model():
    tex = make_tex(128)
    out, rep = sr.super_resolve(tex, model=None, scale=2, keep_size=True, tile=64, overlap=8, backend="classical")
    assert out.shape == tex.shape
    a0, a1 = tex[..., 3] > 20, out[..., 3] > 20
    iou = (a0 & a1).sum() / (a0 | a1).sum()
    assert iou > 0.98
    assert rep["model"] == "classical-edge-aware"
    assert rep["genuine"] is False
    assert rep["detail_gain"] >= 1.0


def test_super_resolve_can_keep_larger_size():
    tex = make_tex(64)
    out, rep = sr.super_resolve(tex, model=None, scale=2, keep_size=False, tile=64, overlap=8, backend="classical")
    assert out.shape[:2] == (128, 128)
    assert rep["output_size"] == [128, 128]

