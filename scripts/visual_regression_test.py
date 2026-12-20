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

    FLOORS = {"iou_min": 0.9751, "regions": {
        "face": {"coverage_min": 0.9728, "mae_max": 8.82},
        "torso": {"coverage_min": 0.9632, "mae_max": 4.88},
        "legs": {"coverage_min": 0.9578, "mae_max": 5.27}}}

    def good(self):
        return {"iou": 0.99, "regions": {
            "face": {"coverage": 0.99, "mae": 2.0},
            "torso": {"coverage": 0.99, "mae": 2.0},
            "legs": {"coverage": 0.99, "mae": 2.0}}}

    def test_defective_baseline_never_lowers_the_bar(self):
        # V4's stored baseline (iou .8274) must not legitimize a .83 candidate:
        # against a defective baseline only the floors judge.
        defective = {"status": "defective", "iou": 0.8274, "regions": {
            "face": {"coverage": 0.9612, "mae": 6.92},
            "torso": {"coverage": 0.8976, "mae": 8.05},
            "legs": {"coverage": 0.8776, "mae": 4.18}}}
        self.assertEqual(vr.compare(self.good(), defective, floors=self.FLOORS), [])
        bad = {"iou": 0.83, "regions": defective["regions"]}
        problems = vr.compare(bad, defective, floors=self.FLOORS)
        self.assertTrue(any(p.startswith("FLOOR") for p in problems))

    def test_can_accept_refuses_floor_failure(self):
        ok, reasons = vr.can_accept(cand(face_mae=15.3), None, floors=self.FLOORS)
        self.assertFalse(ok)
        self.assertTrue(reasons)
        ok, _ = vr.can_accept(self.good(), None, floors=self.FLOORS)
        self.assertTrue(ok)
        ok, _ = vr.can_accept(cand(face_mae=15.3), None, floors=self.FLOORS, force=True)
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main()
