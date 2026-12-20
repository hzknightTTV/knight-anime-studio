#!/usr/bin/env python
"""Tests for the layer-hygiene repairs in scripts/repair_layers.py.

Both repairs exist because a decomposition defect silently broke the rig:
a translucent face starved the mouth stage, and an eyewhite bled down to the
chest broke the eye assembly (k2d-live Law9). They must fire on the defect and
leave healthy layers byte-identical.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import repair_layers  # noqa: E402


def save(path, arr):
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


class FaceAlphaTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _face(self, alpha_inside):
        arr = np.zeros((64, 64, 4), np.uint8)
        arr[16:48, 16:48] = (220, 180, 170, 0)
        arr[16:48, 16:48, 3] = alpha_inside
        return arr

    def test_soft_face_becomes_opaque_inside_only(self):
        p = self.dir / "face.png"
        save(p, self._face(60))
        note = repair_layers.normalize_face_alpha(p)
        self.assertIn("median=60", note)
        a = np.asarray(Image.open(p))[:, :, 3]
        self.assertEqual(int(a[32, 32]), 255)
        self.assertEqual(int(a[0, 0]), 0)

    def test_solid_face_is_untouched(self):
        p = self.dir / "face.png"
        save(p, self._face(255))
        before = p.read_bytes()
        self.assertIsNone(repair_layers.normalize_face_alpha(p))
        self.assertEqual(p.read_bytes(), before)

    def test_empty_face_is_untouched(self):
        p = self.dir / "face.png"
        save(p, np.zeros((64, 64, 4), np.uint8))
        self.assertIsNone(repair_layers.normalize_face_alpha(p))


class EyeWhiteClipTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.irides = self.dir / "irides.png"
        arr = np.zeros((128, 128, 4), np.uint8)
        arr[40:52, 40:80] = (90, 110, 160, 255)  # two eye irises
        save(self.irides, arr)

    def test_bled_eyewhite_is_clipped_to_the_eye_box(self):
        p = self.dir / "eyewhite.png"
        arr = np.zeros((128, 128, 4), np.uint8)
        arr[38:54, 38:82] = (230, 230, 230, 255)   # real eye white
        arr[80:126, 10:120] = (80, 70, 80, 200)    # bleed down to the chest
        save(p, arr)
        note = repair_layers.clip_eyewhite(p, self.irides)
        self.assertIsNotNone(note)
        a = np.asarray(Image.open(p))[:, :, 3]
        self.assertGreater(int(a[46, 60]), 0)     # eye kept
        self.assertEqual(int(a[100, 60]), 0)      # bleed removed

    def test_tight_eyewhite_is_untouched(self):
        p = self.dir / "eyewhite.png"
        arr = np.zeros((128, 128, 4), np.uint8)
        arr[40:52, 40:80] = (230, 230, 230, 255)
        save(p, arr)
        before = p.read_bytes()
        self.assertIsNone(repair_layers.clip_eyewhite(p, self.irides))
        self.assertEqual(p.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
