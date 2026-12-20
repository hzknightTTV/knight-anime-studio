"""Tests for mesh-aware mouth-interior reconstruction (no GPU)."""
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import mouth_interior as mi  # noqa: E402


def quad_mesh(size=(64, 64)):
    w, h = size
    uv = np.array([[0.1, 0.1], [0.6, 0.1], [0.1, 0.6], [0.6, 0.6]], np.float32)
    rest = np.array([[0.0, 0.0], [20.0, 0.0], [0.0, 6.0], [20.0, 6.0]], np.float32)
    idx = np.array([0, 1, 2, 1, 3, 2], np.uint16)
    return uv, rest, idx


def test_uv_rest_map_inverts_geometry():
    uv, rest, idx = quad_mesh()
    m = mi.uv_rest_map(uv, rest, idx, (64, 64))
    cov = m["mask"]
    assert cov.sum() > 500
    assert 0.0 <= np.nanmin(m["rx"]) <= 1.0
    assert 19.0 <= np.nanmax(m["rx"]) <= 20.0
    assert 0.0 <= np.nanmin(m["ry"]) <= 1.0
    assert 5.0 <= np.nanmax(m["ry"]) <= 6.0
    # inside the uv quad, outside it is NaN
    assert not np.isnan(m["rx"][20, 20])
    assert np.isnan(m["rx"][0, 0])


def test_paint_changes_only_sampled_texels():
    uv, rest, idx = quad_mesh()
    m = mi.uv_rest_map(uv, rest, idx, (64, 64))
    tex = np.full((64, 64, 4), 30, np.uint8)
    tex[..., 3] = 255
    out = mi.paint_interior(tex, m)
    cov = m["mask"]
    assert np.array_equal(out[~cov], tex[~cov])
    assert not np.array_equal(out[cov], tex[cov])
    # an anatomical interior has more chroma and detail than a flat blob
    met = mi._mesh_metrics(tex, out, cov)
    assert met["chroma_after"] > met["chroma_before"]
    assert met["detail_after"] > met["detail_before"]


def test_paint_noop_without_coverage():
    tex = np.full((16, 16, 4), 20, np.uint8)
    m = {"mask": np.zeros((16, 16), bool), "rx": np.full((16, 16), np.nan),
         "ry": np.full((16, 16), np.nan)}
    out = mi.paint_interior(tex, m)
    assert np.array_equal(out, tex)


def test_style_override():
    uv, rest, idx = quad_mesh()
    m = mi.uv_rest_map(uv, rest, idx, (64, 64))
    tex = np.full((64, 64, 4), 30, np.uint8)
    tex[..., 3] = 255
    a = mi.paint_interior(tex, m)
    b = mi.paint_interior(tex, m, {"teeth_band": 0.8, "tongue": (255, 0, 0)})
    assert not np.array_equal(a, b)
