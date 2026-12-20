#!/usr/bin/env python
"""Tests for the regression rule in scripts/visual_regression.py.

The gate must reject a candidate that is visually worse than a stored success
and must not fire on noise. Rendering needs real bundles, so these pin the
comparison rule only.
"""
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import visual_regression as vr  # noqa: E402


def cand(iou=0.97, face_cov=0.97, face_mae=6.0):
    return {"iou": iou, "regions": {
        "face": {"coverage": face_cov, "mae": face_mae},
        "torso": {"coverage": 0.95, "mae": 5.0},
        "legs": {"coverage": 0.80, "mae": 8.0},
    }}


class RegressionRuleTests(unittest.TestCase):
    def test_no_baseline_never_regresses(self):
        self.assertEqual(vr.compare(cand(), None), [])

    def test_equal_candidate_is_clean(self):
        self.assertEqual(vr.compare(cand(), cand()), [])

    def test_noise_within_tolerance_is_clean(self):
        self.assertEqual(vr.compare(cand(iou=0.965, face_cov=0.965, face_mae=6.5), cand()), [])

    def test_silhouette_drop_is_rejected(self):
        problems = vr.compare(cand(iou=0.94), cand())
        self.assertTrue(any("silhouette IoU" in p for p in problems))

    def test_face_coverage_drop_is_rejected(self):
        problems = vr.compare(cand(face_cov=0.90), cand())
        self.assertTrue(any("face coverage" in p for p in problems))

    def test_face_color_regression_is_rejected(self):
        # V5 measured 15.3 vs V3's 5.2 - far beyond the 25% tolerance
        problems = vr.compare(cand(face_mae=15.3), cand(face_mae=5.2))
        self.assertTrue(any("face color MAE" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
