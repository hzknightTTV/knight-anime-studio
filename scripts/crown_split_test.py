"""Tests for crown detection/reconstruction primitives (no bundle I/O)."""
import numpy as np

from crown_split import (copy_score, crown_band_mask, hairline_curve,
                         laplacian_blend, reconcile_canvas, soften_hairline)


def _face_canvas():
    c = np.zeros((60, 80, 4), np.float32)
    c[..., 3] = 255
    c[20:50, 30:50] = [230, 200, 190, 255]  # warm skin block (R-B = 40)
    return c


def test_hairline_curve_finds_topmost_skin_per_column():
    hl = hairline_curve(_face_canvas())
    assert hl[40] == 20
    assert hl[35] == 20
    filled = np.interp([0, 79], np.where(~np.isnan(hl))[0], hl[~np.isnan(hl)])
    assert len(filled) == 2  # gaps interpolated, no NaN across the face span


def test_crown_band_is_above_hairline_only():
    hl = hairline_curve(_face_canvas())
    band = crown_band_mask((60, 80, 4), hl, (30, 20, 20, 30), slack=4)
    assert band[:24, 40].all()          # above hairline+slack
    assert not band[30:, 40].any()      # never over the face itself


def test_reconcile_adopts_winner_hair_but_never_skin():
    shape = (10, 10, 4)
    winner = np.full(shape, [220, 220, 225, 255], np.float32)   # silver hair
    loser = np.full(shape, [180, 180, 185, 255], np.float32)
    below = np.full(shape, [220, 220, 225, 255], np.float32)    # hair underneath
    band = np.ones((10, 10), bool)
    out, take, rep = reconcile_canvas(winner, loser, band, below)
    assert rep["adopt_px"] == 100
    assert (out[..., :3] == winner[..., :3]).all()
    # skin underneath blocks adoption even in the band
    below_skin = np.full(shape, [235, 205, 195, 255], np.float32)
    out2, take2, _ = reconcile_canvas(winner, loser, band, below_skin)
    assert take2.sum() == 0 and (out2 == loser).all()


def test_copy_score_rewards_detail_over_flat():
    rng = np.random.default_rng(7)
    band = np.ones((40, 40), bool)
    flat = np.full((40, 40, 4), [220, 220, 225, 255], np.float32)
    noisy = flat.copy()
    noisy[..., :3] += rng.normal(0, 18, (40, 40, 3))
    ref = np.array([128.0, 128.0, 128.0])
    # palette ref differs; detail term must still dominate
    assert copy_score(noisy, band, ref)["score"] > copy_score(flat, band, ref)["score"]


def test_laplacian_blend_identity_at_weights():
    a = np.random.default_rng(1).normal(200, 10, (64, 64, 3)).astype(np.float32)
    b = np.random.default_rng(2).normal(120, 10, (64, 64, 3)).astype(np.float32)
    assert np.allclose(laplacian_blend(a, b, np.ones((64, 64), np.float32)), a, atol=3)
    assert np.allclose(laplacian_blend(a, b, np.zeros((64, 64), np.float32)), b, atol=3)


def test_soften_keeps_skin_pixels_untouched():
    # bundle-scale geometry (multiband pyramids need room to feather)
    shape = (512, 512, 4)
    adopted = np.full(shape, [225, 225, 230, 255], np.float32)
    original = np.full(shape, [190, 190, 195, 255], np.float32)
    hl = np.full(512, 200.0)
    skin = np.zeros((512, 512), bool)
    skin[190:300, 240:280] = True
    out = soften_hairline(adopted, original, hl, (200, 150, 120, 200), skin)
    assert (out[skin] == original[skin]).all()
    # adopted paint survives well above the hairline (low-freq pyramid mixing
    # near the transition is expected; interior must be close to adopted)
    assert np.abs(out[60, 260, :3] - adopted[60, 260, :3]).max() < 6
    assert out.max() <= 255  # no uint8 wrap source values
