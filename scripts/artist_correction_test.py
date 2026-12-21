"""Tests for visually-directed correction ops (synthetic textures)."""
import numpy as np

from artist_correction import (apply_spec, fill_holes_in_polygon,
                               remove_components, remove_polygon,
                               remove_warm_in_polygon)


def _hair():
    t = np.zeros((60, 80, 4), np.uint8)
    t[5:55, 10:70] = [220, 222, 228, 255]
    return t


def test_remove_components_drops_detached_fragment_keeps_main():
    t = _hair()
    t[0:3, 30:38] = [200, 200, 200, 255]   # detached fragment above the mass
    out, rep = remove_components(t, max_area=120)
    assert rep["removed"] == 1 and rep["removed_px"] == 24
    assert out[1, 34, 3] == 0 and out[30, 40, 3] == 255


def test_remove_polygon_zero_only_inside():
    t = _hair()
    out, rep = remove_polygon(t, [[30, 20], [40, 20], [40, 30], [30, 30]], fill="zero")
    assert out[25, 35, 3] == 0
    assert out[25, 29, 3] == 255 and out[10, 35, 3] == 255
    assert rep["px"] == 121  # fillPoly includes the boundary (11x11)


def test_remove_polygon_donor_keeps_opaque():
    t = _hair()
    t[25:30, 32:38] = [235, 205, 195, 255]  # skin-coloured patch to reconstruct
    out, rep = remove_polygon(t, [[30, 20], [42, 20], [42, 34], [30, 34]], fill="donor")
    assert out[27, 35, 3] == 255                     # still hair (opaque)
    assert out[27, 35, 0] < 235                      # no longer skin-coloured
    assert out[10, 35, 0] == 220                     # outside untouched


def test_fill_holes_only_inside_polygon():
    t = _hair()
    t[25:35, 30:45] = 0                               # enclosed hole
    t[25:30, 60:65] = 0                                # hole outside polygon
    out, rep = fill_holes_in_polygon(t, [[25, 20], [50, 20], [50, 40], [25, 40]])
    assert rep["hole_px"] == 150
    assert out[30, 37, 3] == 255                       # filled
    assert out[27, 62, 3] == 0                         # outside untouched


def test_remove_warm_only_inside_polygon():
    t = _hair()
    t[25:30, 32:38] = [235, 205, 195, 255]
    t[10:14, 32:38] = [235, 205, 195, 255]
    out, rep = remove_warm_in_polygon(t, [[30, 20], [42, 20], [42, 34], [30, 34]], 10)
    assert out[27, 35, 3] == 0                         # warm inside removed
    assert out[12, 35, 3] == 255                       # warm outside kept
    assert rep["removed_px"] == 30


def test_apply_spec_runs_in_order():
    t = _hair()
    spec = {"layer": "synthetic", "ops": [
        {"op": "remove_components", "max_area": 50},
        {"op": "remove_polygon", "polygon": [[30, 20], [40, 20], [40, 30], [30, 30]], "fill": "zero"},
    ]}
    out, rep = apply_spec(t, spec)
    assert [o["op"] for o in rep["ops"]] == ["remove_components", "remove_polygon"]
    assert out[25, 35, 3] == 0
