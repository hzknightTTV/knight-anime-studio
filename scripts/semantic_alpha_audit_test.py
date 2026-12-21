"""Unit tests for semantic_alpha_audit.py and alpha-integrity detectors."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from semantic_alpha_audit import audit_layer_alpha  # noqa: E402


def _canvas(h: int = 120, w: int = 120) -> np.ndarray:
    return np.zeros((h, w, 4), dtype=np.uint8)


def test_clean_solid_rect_has_zero_issues():
    img = _canvas()
    img[20:100, 30:90] = (180, 180, 200, 255)
    st = audit_layer_alpha(img)
    assert st["comb_rows"] == 0
    assert st["stray_px"] == 0
    assert st["enclosed_cracks_px"] == 0
    assert st["semi_frac"] == 0.0


def test_detects_comb_scanline_spike():
    img = _canvas()
    img[20:100, 40:80] = (120, 120, 140, 255)  # 40px wide body
    img[55, 10:110] = (120, 120, 140, 255)     # 100px wide spike (+60px)
    st = audit_layer_alpha(img)
    assert st["comb_rows"] >= 1


def test_detects_enclosed_hairline_crack():
    img = _canvas()
    img[20:100, 30:90] = (120, 120, 140, 255)
    img[50:53, 40:80, 3] = 0  # 3px horizontal crack inside solid region
    st = audit_layer_alpha(img)
    assert st["enclosed_cracks_px"] >= 80


def test_detects_detached_stray_fragments():
    img = _canvas()
    img[20:90, 30:80] = (120, 120, 140, 255)
    img[5:10, 5:10] = (200, 200, 200, 255)    # 25px stray island (<60px)
    img[105:110, 105:110] = (200, 200, 200, 255)  # 25px stray island (<60px)
    st = audit_layer_alpha(img)
    assert st["stray_px"] == 50


def test_ignores_empty_or_tiny_layer():
    img = _canvas()
    img[10:13, 10:13] = (255, 255, 255, 255)  # 9px total
    st = audit_layer_alpha(img)
    assert st["nz_px"] == 9
    assert st["comb_rows"] == 0
    assert st["stray_px"] == 0


def test_reports_semi_transparent_fraction():
    img = _canvas()
    img[20:60, 30:80] = (100, 100, 100, 255)  # opaque
    img[60:100, 30:80] = (100, 100, 100, 128)  # semi-transparent
    st = audit_layer_alpha(img)
    assert 0.48 <= st["semi_frac"] <= 0.52
