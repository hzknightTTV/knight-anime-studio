"""Tests for semantic facial layer derivation (no bundle I/O)."""
import numpy as np

from facial_layers import (_closed_curve, canvas_origin, closed_lid, split_iris,
                           under_jaw)


def _iris():
    t = np.zeros((24, 28, 4), np.uint8)
    yy, xx = np.mgrid[0:24, 0:28]
    disk = ((xx - 14) / 9) ** 2 + ((yy - 12) / 10) ** 2 <= 1
    t[disk] = [140, 120, 130, 255]
    t[disk & (((xx - 14) ** 2 + (yy - 12) ** 2) < 9)] = [25, 18, 22, 255]
    t[10:12, 10:12] = [240, 230, 235, 255]
    return t


def test_split_iris_lifts_pupil_and_highlight_and_patches_base():
    t = _iris()
    base, pup, hl, rep = split_iris(t)
    assert rep["pupil_px"] > 0 and rep["highlight_px"] > 0
    assert np.array_equal(base[..., 3], t[..., 3])
    assert (base[..., :3] != t[..., :3]).any()
    assert pup[..., 3].sum() > 0 and hl[..., 3].sum() > 0
    # the dark pupil is no longer the darkest thing in the patched base
    assert base[..., :3][pup[..., 3] > 0].mean() > t[..., :3][pup[..., 3] > 0].mean()


def test_closed_lid_uses_existing_skin_and_lash_colours():
    eye = np.zeros((16, 29, 4), np.uint8)
    eye[4:13, 3:26] = [245, 235, 235, 255]
    lid = np.zeros((25, 26, 4), np.uint8)
    lid[5:20, 4:22] = [210, 175, 165, 255]
    lash = np.zeros((21, 10, 4), np.uint8)
    lash[5:15, 3:8] = [45, 30, 34, 255]
    out, rep = closed_lid(eye, lid, lash)
    assert out.shape[2] == 4 and rep["alpha_px"] > 0 and rep["lash_px"] > 0
    assert rep["skin_rgb"][0] > 150 and rep["lash_rgb"][0] < 100


def test_under_jaw_is_a_soft_crescent():
    face = np.zeros((100, 80, 4), np.uint8)
    face[10:80, 20:60] = [220, 190, 180, 255]
    neck = np.zeros((100, 80, 4), np.uint8)
    neck[75:100, 25:55] = [190, 150, 145, 255]
    out, rep = under_jaw(face, neck)
    a = out[..., 3]
    assert rep["alpha_px"] > 20
    assert a[0, 0] == 0 and a.max() < 255  # soft, not a hard slab


def test_canvas_origin_adds_layer_offset_to_local_origin():
    # regression: 顎裏 was placed at the raw face-local origin (canvas corner)
    face = np.zeros((100, 80, 4), np.uint8)
    face[10:80, 20:60] = [220, 190, 180, 255]
    neck = np.zeros((100, 80, 4), np.uint8)
    neck[75:100, 25:55] = [190, 150, 145, 255]
    _, rep = under_jaw(face, neck)
    assert canvas_origin((934, 80), rep["origin"]) == (934 + rep["origin"][0],
                                                       80 + rep["origin"][1])
    assert canvas_origin((934, 80), rep["origin"]) != tuple(rep["origin"])


def test_closed_curve_samples_lash_line_for_every_curve_point():
    eye = np.zeros((16, 29, 4), np.uint8)
    eye[4:13, 3:26] = [245, 235, 235, 255]
    curve = {"xa": 100, "xb": 120, "U": [10.0] * 5}
    C = _closed_curve(curve, eye, lid_x=98, lid_y=20)
    assert C is not None and len(C) == 5
    assert C[0] == 10.0  # outside the aperture: keep the original upper-lid sample
    assert 20 < C[2] < 50  # centre: painted closed lash line
