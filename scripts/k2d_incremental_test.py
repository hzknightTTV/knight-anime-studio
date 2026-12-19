#!/usr/bin/env python
"""Unit tests for incremental rebuild / surgical patch in scripts/k2d_bundle.py.

Run with the system interpreter from the repo root:

    python -m pytest scripts/k2d_incremental_test.py -q
    python -B scripts/k2d_incremental_test.py -v
"""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k2d_bundle as k2d  # noqa: E402

# A stand-in for `studio.py rig`: counts invocations and restores a known-good
# bundle, so the incremental engine can be tested without Forge or a GPU.
RIG_STUB = """\
import pathlib, shutil, sys
marker, src, dst = sys.argv[1:4]
m = pathlib.Path(marker)
n = int(m.read_text()) + 1 if m.exists() else 1
m.write_text(str(n))
shutil.copyfile(src, dst)
"""


def image(color, size=(8, 6)):
    return Image.new("RGBA", size, (*color, 255))


def webp(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "WEBP", lossless=True, quality=100, method=6)
    return buf.getvalue()


def make_bundle(path: Path, textures) -> dict:
    """Write a minimal K2D1 bundle with one embedded texture per (name, blob)."""
    model = {"name": "test_char", "size": [64, 64], "layers": [],
             "curves": {"mouth": {"xa": 1, "xb": 3, "Y": [1.0, 2.0, 3.0]}}}
    payload = b""
    for name, blob in textures:
        model["layers"].append({"name": name, "path": "p", "x": 0, "y": 0, "w": 8, "h": 6,
                                "off": len(payload), "len": len(blob), "hidden": False})
        payload += blob
    k2d.write_bundle(path, model, payload)
    return model


class IncrementalTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bundle = self.tmp / "char.k2d"
        self.record = k2d.record_path_for(self.bundle)
        self.good = self.tmp / "good.k2d"
        self.textures = [webp(image((10, 20, 30))), webp(image((40, 50, 60))), webp(image((70, 80, 90)))]
        make_bundle(self.bundle, [("a", self.textures[0]), ("b", self.textures[1]),
                                  ("c", self.textures[2])])
        shutil.copyfile(self.bundle, self.good)

        self.inputs = self.tmp / "inputs"
        (self.inputs / "full").mkdir(parents=True)
        (self.inputs / "head").mkdir()
        (self.inputs / "full" / "face.png").write_bytes(b"face-v1")
        (self.inputs / "head" / "head.png").write_bytes(b"head-v1")
        (self.inputs / "open_mouth.png").write_bytes(b"mouth-v1")
        (self.inputs / "rgba.png").write_bytes(b"rgba-v1")

        self.marker = self.tmp / "rig_marker.txt"
        stub = self.tmp / "rig_stub.py"
        stub.write_text(RIG_STUB, encoding="utf-8")
        self.rig = [sys.executable, str(stub), str(self.marker), str(self.good), str(self.bundle)]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_inc(self, rig: bool = True, force: bool = False) -> tuple:
        out = self.tmp / "report.json"
        rc = k2d.incremental(self.bundle, [self.inputs],
                            rig_cmd=self.rig if rig else None,
                            force=force, json_out=out)
        return rc, json.loads(out.read_text(encoding="utf-8"))

    def rig_calls(self) -> int:
        return int(self.marker.read_text()) if self.marker.exists() else 0

    # ------------------------------------------------------------ tests
    def test_record_path_sits_next_to_the_bundle(self) -> None:
        self.assertEqual(self.record.name, "char.k2d.build.json")

    def test_unchanged_skips_the_rig_and_prints_the_cached_sha(self) -> None:
        rc, report = self.run_inc()
        self.assertEqual(rc, 0)
        self.assertEqual(report["action"], "rebuilt")
        self.assertEqual(self.rig_calls(), 1)
        # first build over an existing k2d with identical input must warn, not hide
        self.assertTrue(report["identical_sha"])
        cached_sha = k2d.bundle_state(self.bundle)["sha256"]

        rc, report = self.run_inc()
        self.assertEqual(rc, 0)
        self.assertEqual(report["action"], "cached")
        self.assertEqual(report["cached_sha256"], cached_sha)
        self.assertEqual(self.rig_calls(), 1, "the rig must not run when nothing changed")

        rc, report = self.run_inc(force=True)
        self.assertEqual(rc, 0)
        self.assertEqual(report["action"], "rebuilt")
        self.assertEqual(self.rig_calls(), 2)

    def test_one_layer_change_patched_and_verified(self) -> None:
        before = k2d.bundle_state(self.bundle)
        replacement = self.tmp / "replacement.png"
        image((200, 100, 50)).save(replacement)

        report = k2d.patch_bundle(self.bundle, {1: replacement})
        after = k2d.bundle_state(self.bundle)

        self.assertEqual(report["patched"], [1])
        self.assertEqual(report["unchanged_verified"], 2)
        # untouched embedded textures must be byte-identical
        self.assertEqual(after["textures"][0]["sha256"], before["textures"][0]["sha256"])
        self.assertEqual(after["textures"][2]["sha256"], before["textures"][2]["sha256"])
        self.assertNotEqual(after["textures"][1]["sha256"], before["textures"][1]["sha256"])
        # the model/rig JSON is preserved except for the layer off/len fields
        self.assertEqual(after["model_core_sha256"], before["model_core_sha256"])
        raw, json_len, model = k2d.read_bundle(self.bundle)
        layer = model["layers"][1]
        payload = raw[8 + json_len:]
        decoded = Image.open(io.BytesIO(payload[layer["off"]:layer["off"] + layer["len"]])).convert("RGBA")
        self.assertEqual(decoded.tobytes(), image((200, 100, 50)).tobytes())

    def test_patch_accepts_transparent_rgb_drift(self) -> None:
        # Lossless WebP does not preserve RGB under alpha=0; the verification
        # must compare what is visible, not unrendered color values.
        replacement = self.tmp / "replacement.png"
        img = image((9, 9, 9))
        for x in range(0, 8, 2):
            img.putpixel((x, 0), (123, 45, 67, 0))
        img.save(replacement)
        report = k2d.patch_bundle(self.bundle, {1: replacement})
        self.assertEqual(report["patched"], [1])

    def test_patch_refuses_a_size_change_and_leaves_the_bundle_alone(self) -> None:
        sha = k2d.bundle_state(self.bundle)["sha256"]
        bigger = self.tmp / "bigger.png"
        image((1, 2, 3), size=(9, 6)).save(bigger)
        with self.assertRaises(k2d.BundleError):
            k2d.patch_bundle(self.bundle, {1: bigger})
        self.assertEqual(k2d.bundle_state(self.bundle)["sha256"], sha)

    def test_patch_into_a_copy_leaves_the_original_untouched(self) -> None:
        sha = k2d.bundle_state(self.bundle)["sha256"]
        out = self.tmp / "patched.k2d"
        replacement = self.tmp / "replacement.png"
        image((5, 6, 7)).save(replacement)
        k2d.patch_bundle(self.bundle, {0: replacement}, out)
        self.assertEqual(k2d.bundle_state(self.bundle)["sha256"], sha)
        self.assertTrue(out.exists())

    def test_corrupt_cache_is_rebuilt(self) -> None:
        rc, report = self.run_inc()
        self.assertEqual(report["action"], "rebuilt")
        self.assertEqual(self.rig_calls(), 1)

        # corrupt the bundle payload: it still parses, but a texture hash differs
        raw = bytearray(self.bundle.read_bytes())
        raw[-5] ^= 0xFF
        self.bundle.write_bytes(bytes(raw))
        rc, report = self.run_inc()
        self.assertEqual(rc, 0)
        self.assertEqual(report["action"], "rebuilt")
        self.assertEqual(self.rig_calls(), 2)
        self.assertIsNotNone(k2d.load_record(self.record))

        # corrupt the build record itself
        self.record.write_text("{not json", encoding="utf-8")
        rc, report = self.run_inc()
        self.assertEqual(rc, 0)
        self.assertEqual(report["action"], "rebuilt")
        self.assertEqual(self.rig_calls(), 3)

    def test_changed_subset_names_every_changed_input(self) -> None:
        rc, report = self.run_inc()
        self.assertEqual(report["action"], "rebuilt")
        (self.inputs / "head" / "head.png").write_bytes(b"head-v2")

        rc, report = self.run_inc(rig=False)
        self.assertEqual(rc, 2)
        self.assertEqual(report["action"], "rebuild-required")
        names = [item["name"] for item in report["changed"]]
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].endswith("head.png"), names)
        self.assertEqual(report["added"], [])
        self.assertEqual(report["removed"], [])
        self.assertEqual(self.rig_calls(), 1, "no rig command was given, so nothing may run")

    def test_added_and_removed_inputs_are_reported(self) -> None:
        rc, report = self.run_inc()
        (self.inputs / "head" / "head.png").unlink()
        (self.inputs / "new_layer.png").write_bytes(b"new")
        rc, report = self.run_inc(rig=False)
        self.assertEqual(rc, 2)
        self.assertEqual(len(report["removed"]), 1)
        self.assertTrue(report["removed"][0]["name"].endswith("head.png"))
        self.assertEqual(len(report["added"]), 1)
        self.assertTrue(report["added"][0]["name"].endswith("new_layer.png"))


if __name__ == "__main__":
    unittest.main()
