#!/usr/bin/env python
"""Tests for the adaptive hybrid component engine (scripts/hybrid_engine.py).

Synthetic 1024px characters pin the rescue behaviours measured on the real
rigs: empty legwear -> leg-source thigh rescue (V4), wrong-space head layers
-> cross-dir (V5), translucent features -> alpha-fix (V5), and the winner
rules that stop source-restore from churning healthy layers.
"""
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import hybrid_engine as he  # noqa: E402

TEST_ID = "_hybrid_test_char"


def rgba(shape, box, rgb, alpha=255):
    a = np.zeros((*shape, 4), np.uint8)
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1, :3] = rgb
    a[y0:y1, x0:x1, 3] = alpha
    return a


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


class LegSourceTests(unittest.TestCase):
    def test_fills_thigh_gap_between_topwear_and_footwear(self):
        # source silhouette: torso block + thigh band + shin block, one column pair
        src = rgba((256, 256), (96, 20, 160, 200), (200, 30, 30))
        top = rgba((256, 256), (96, 20, 160, 110), (10, 10, 10))[:, :, 3] > 20
        foot = rgba((256, 256), (100, 170, 156, 200), (20, 20, 20))[:, :, 3] > 20
        empty = np.zeros((256, 256, 4), np.uint8)
        out = he.leg_source_candidate(empty, src, top, foot)
        self.assertIsNotNone(out)
        filled = out[:, :, 3] > 20
        # gap band y110..170 inside leg columns is filled, torso/shin rows are not added
        self.assertGreater(filled[115:165, 104:152].mean(), 0.9)
        self.assertEqual(int(filled[:100].sum()), 0)
        self.assertEqual(int(filled[180:].sum()), 0)

    def test_no_gap_no_candidate(self):
        src = rgba((256, 256), (96, 20, 160, 200), (200, 30, 30))
        top = rgba((256, 256), (96, 20, 160, 150), (10, 10, 10))[:, :, 3] > 20
        foot = rgba((256, 256), (100, 150, 156, 200), (20, 20, 20))[:, :, 3] > 20
        empty = np.zeros((256, 256, 4), np.uint8)
        self.assertIsNone(he.leg_source_candidate(empty, src, top, foot))


class AlphaFixTests(unittest.TestCase):
    def test_translucent_feature_is_solidified(self):
        layer = rgba((64, 64), (10, 10, 50, 30), (240, 240, 240), alpha=60)
        out = he.tech_alpha_fix(layer, "eyewhite.png")
        self.assertEqual(int(np.median(out[:, :, 3][out[:, :, 3] > 24])), 255)

    def test_healthy_feature_unchanged(self):
        layer = rgba((64, 64), (10, 10, 50, 30), (240, 240, 240), alpha=220)
        out = he.tech_alpha_fix(layer, "irides.png")
        self.assertTrue(np.array_equal(out, layer))


class PickWinnerTests(unittest.TestCase):
    def entry(self, score, visible=1000, mae=5.0, solidity=220.0, coverage=0.99):
        return {"score": score, "visible_px": visible, "mae": mae,
                "solidity": solidity, "coverage": coverage, "spill_px": 0}

    def test_source_restore_cannot_churn_healthy_layer(self):
        scored = {"as-is": self.entry(0.99), "recolor": self.entry(0.995),
                  "source-restore": self.entry(1.0)}
        winner, defective = he.pick_winner(scored)
        self.assertFalse(defective)
        self.assertNotEqual(winner, "source-restore")

    def test_rescue_wins_on_empty_layer(self):
        scored = {"as-is": self.entry(0.46, visible=0, mae=None, solidity=0.0, coverage=0.0),
                  "recolor": self.entry(0.46, visible=0, mae=None, solidity=0.0, coverage=0.0),
                  "leg-source": self.entry(1.0, mae=0.0)}
        winner, defective = he.pick_winner(scored)
        self.assertTrue(defective)
        self.assertEqual(winner, "leg-source")

    def test_tiny_rescue_candidate_ignored(self):
        scored = {"as-is": self.entry(0.46, visible=0, mae=None, solidity=0.0, coverage=0.0),
                  "cross-dir": self.entry(0.99, visible=3, mae=None, solidity=24.0)}
        winner, _ = he.pick_winner(scored)
        self.assertEqual(winner, "as-is")


class BuildCandidatesIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.char = he.OUT / TEST_ID
        if self.char.exists():
            shutil.rmtree(self.char)
        (self.char / "full" / TEST_ID).mkdir(parents=True)
        (self.char / "head" / TEST_ID).mkdir(parents=True)
        # source: head block, torso, legs (one central column is fine for plumbing)
        src = np.zeros((1024, 1024, 4), np.uint8)
        src[40:220, 430:600, :3] = (235, 200, 180)      # face skin
        src[220:520, 400:630, :3] = (40, 40, 48)        # torso
        src[520:1000, 420:610, :3] = (60, 60, 70)       # legs incl. thigh band
        src[:, :, 3] = 255
        src[:40] = 0
        self.src = src
        save(src, self.char / "rgba.png")
        full = self.char / "full" / TEST_ID
        save(rgba((1024, 1024), (430, 40, 600, 220), (235, 200, 180)), full / "face.png")
        save(np.zeros((1024, 1024, 4), np.uint8), full / "legwear.png")  # V4-style empty
        save(rgba((1024, 1024), (400, 220, 630, 495), (40, 40, 48)), full / "topwear.png")
        save(rgba((1024, 1024), (420, 574, 610, 1000), (60, 60, 70)), full / "footwear.png")
        save(rgba((1024, 1024), (430, 100, 570, 115), (30, 30, 30)), full / "eyewhite.png")
        head = self.char / "head" / TEST_ID
        (head / "head_crop_meta.json").write_text('{"box": [350, 0, 700, 350]}')
        # head/face written in FULL-canvas space (V5 rebase defect)
        save(rgba((1024, 1024), (430, 40, 600, 220), (235, 200, 180)), head / "face.png")
        # translucent eyewhite in crop space (RGB matches the cropped source skin)
        save(rgba((1024, 1024), (430, 290, 600, 320), (235, 200, 180), alpha=70),
             head / "eyewhite.png")

    def tearDown(self):
        shutil.rmtree(self.char, ignore_errors=True)
        shutil.rmtree(he.STUDIO / TEST_ID, ignore_errors=True)

    def test_engine_rescues_legwear_and_head_space(self):
        report = he.build_candidates(TEST_ID, [], False, "mock")
        leg = report["full/legwear.png"]
        self.assertEqual(leg["winner"], "leg-source")
        self.assertGreater(leg["candidates"]["leg-source"]["visible_px"], 5000)
        self.assertEqual(report["head/face.png"]["winner"], "cross-dir")
        self.assertEqual(report["head/eyewhite.png"]["winner"], "alpha-fix")
        self.assertEqual(report["full/topwear.png"]["winner"], "as-is")


if __name__ == "__main__":
    unittest.main()
