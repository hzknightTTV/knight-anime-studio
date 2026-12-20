#!/usr/bin/env python
"""Tests for scripts/head_layers.py (head-crop space rebase).

The split head pass writes full-canvas layers; the PSD assembly reads head-dir
layers as a head-crop square. These tests pin the round-trip: rebase then the
assembly's decode (resize to the crop box, paste at its origin) must land the
content back where it started.
"""
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import head_layers  # noqa: E402

BOX = [326, 0, 360]  # x0, y0, size (the V5 head crop)


def marked(size=1024, at=(494, 129)):
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            im.putpixel((at[0] + dx, at[1] + dy), (255, 0, 0, 255))
    return im


def decode_like_assembly(im, box=BOX):
    """What decode_head_part_raw does: resize to the crop square, paste at the origin."""
    x0, y0, size = box
    small = im.resize((size, size), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    out.paste(small, (x0, y0))
    return out


def centroid(im, threshold=60):
    px = [(x, y) for y in range(im.height) for x in range(im.width) if im.getpixel((x, y))[3] > threshold]
    xs = [p[0] for p in px]
    ys = [p[1] for p in px]
    return (sum(xs) / len(xs), sum(ys) / len(ys)) if px else None


class RebaseHeadLayersTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def test_round_trip_restores_position_after_assembly_decode(self):
        src = marked(at=(494, 129))
        src.save(self.dir / "mouth.png")
        self.assertEqual(head_layers.rebase_head_layers(self.dir, BOX, ["mouth"]), 1)
        rebased = Image.open(self.dir / "mouth.png").convert("RGBA")
        # rebased content sits in crop space...
        cx, cy = centroid(rebased)
        self.assertAlmostEqual(cx, (494 - BOX[0]) * 1024 / BOX[2], delta=3)
        self.assertAlmostEqual(cy, 129 * 1024 / BOX[2], delta=3)
        # ...and the assembly decode puts it back on the full canvas
        back = centroid(decode_like_assembly(rebased))
        self.assertAlmostEqual(back[0], 494, delta=3)
        self.assertAlmostEqual(back[1], 129, delta=3)

    def test_only_named_parts_are_touched(self):
        marked().save(self.dir / "mouth.png")
        marked().save(self.dir / "face.png")
        before = (self.dir / "face.png").read_bytes()
        self.assertEqual(head_layers.rebase_head_layers(self.dir, BOX, ["mouth"]), 1)
        self.assertEqual((self.dir / "face.png").read_bytes(), before)

    def test_missing_and_non_crop_sized_files_are_skipped(self):
        Image.new("RGBA", (512, 512)).save(self.dir / "mouth.png")
        self.assertEqual(head_layers.rebase_head_layers(self.dir, BOX), 0)


if __name__ == "__main__":
    unittest.main()
