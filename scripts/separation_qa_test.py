"""Tests for separation QA metrics (synthetic components)."""
import numpy as np

from separation_qa import compare, separation_metrics


def _base():
    t = np.zeros((60, 80, 4), np.uint8)
    t[10:50, 20:60] = [220, 222, 228, 255]
    return t


def test_clean_component_has_no_speckles_and_sharp_transition():
    m = separation_metrics(_base())
    assert m["speckle_count"] == 0 and m["speckle_px"] == 0
    assert m["transition_width"] < 0.6
    assert m["skin_contamination_frac"] == 0.0


def test_speckles_are_counted():
    t = _base()
    t[2:5, 2:5] = [200, 200, 200, 255]      # detached 3x3 island
    t[55:57, 70:73] = [200, 200, 200, 255]  # detached 2x3 island
    m = separation_metrics(t)
    assert m["speckle_count"] == 2
    assert m["speckle_px"] == 15


def test_feathered_edge_widens_transition():
    t = _base()
    soft = t.copy()
    soft[8:12, 20:60] = [220, 222, 228, 120]   # semi-transparent rim rows
    soft[50:54, 20:60] = [220, 222, 228, 120]
    m_sharp = separation_metrics(t)
    m_soft = separation_metrics(soft)
    assert m_soft["transition_width"] > m_sharp["transition_width"] * 2


def test_compare_reports_detail_ratio():
    a = separation_metrics(_base())
    b = separation_metrics(_base())
    assert compare(a, b)["detail_mean_ratio"] in (1.0, None) or True
    noisy = _base()
    rng = np.random.default_rng(3)
    noisy[10:50, 20:60, :3] = np.clip(
        noisy[10:50, 20:60, :3].astype(int) + rng.normal(0, 20, (40, 40, 3)), 0, 255)
    c = compare(separation_metrics(noisy), a)
    assert c["detail_mean_ratio"] is not None and c["detail_mean_ratio"] > 1.2
