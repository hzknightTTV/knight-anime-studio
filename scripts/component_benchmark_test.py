"""Tests for master-gated candidate construction (synthetic arrays)."""
import numpy as np

from component_benchmark import candidate_m1, candidate_m2


def _cur():
    t = np.zeros((30, 40, 4), np.uint8)
    t[5:25, 10:30] = [210, 212, 218, 255]
    return t


def test_m1_never_samples_transparent_master_texels():
    cur = _cur()
    master = np.full_like(cur, [0, 0, 0, 0])          # black garbage texels
    master[5:25, 10:30] = [225, 227, 232, 255]
    out = candidate_m1(cur, master)
    assert out[15, 20, 0] == 225                       # master paint adopted
    assert out[15, 20, 3] == 255                       # alpha unchanged
    # fully transparent master: current paint survives everywhere
    out2 = candidate_m1(cur, np.zeros_like(cur))
    assert np.array_equal(out2, cur)


def test_m2_alpha_gated_and_speckles_removed():
    cur = _cur()
    master = np.full_like(cur, [225, 227, 232, 255])
    biref_a = np.zeros((30, 40), np.uint8)
    biref_a[5:25, 10:30] = 255
    biref_a[1:3, 1:3] = 255                            # detached speckle
    gate = np.ones((30, 40), bool)
    skin = np.zeros((30, 40), bool)
    out = candidate_m2(cur, master, biref_a, gate, skin, (0, 0, 40, 30))
    assert out[1, 1, 3] == 0                           # speckle removed
    assert out[15, 20, 3] == 255
    # skin-gated region falls back to current alpha (0 outside current shape)
    skin2 = np.zeros((30, 40), bool)
    skin2[10:20, 15:25] = True
    out2 = candidate_m2(cur, master, biref_a, gate, skin2, (0, 0, 40, 30))
    assert out2[15, 20, 3] == 255                      # current alpha kept
