#!/usr/bin/env python
"""Unit tests for scripts/asset_cache.py (stdlib unittest only).

Run with the system interpreter from the repo root:

    python -B scripts/asset_cache_test.py -v
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asset_cache  # noqa: E402

KEY_A = "a" * 64
KEY_B = "b" * 64


class TempDirCase(unittest.TestCase):
    """Shared temporary-directory helpers (no test methods of its own)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "cache"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def write(self, relative: str, data: bytes) -> Path:
        path = self.tmp / "files" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def make_src(self) -> Path:
        src = self.tmp / "src"
        (src / "full").mkdir(parents=True)
        (src / "head").mkdir(parents=True)
        (src / "full" / "body.png").write_bytes(b"body-bytes")
        (src / "head" / "face.png").write_bytes(b"face-bytes")
        (src / "metrics.json").write_text('{"total_sec": 1.5}', encoding="utf-8")
        return src

    def tree(self, root: Path) -> dict[str, bytes]:
        return {
            path.relative_to(root).as_posix(): path.read_bytes()
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }


class CacheKeyTests(TempDirCase):
    def test_stable_and_order_independent(self) -> None:
        a = self.write("a.png", b"\x89PNG-a")
        b = self.write("b.json", b'{"x": 1}')
        first = asset_cache.cache_key({"a.png": a, "b.json": b}, {"profile": "balanced", "steps": 30})
        second = asset_cache.cache_key({"b.json": b, "a.png": a}, {"steps": 30, "profile": "balanced"})
        self.assertEqual(first, second)
        self.assertRegex(first, r"^[0-9a-f]{64}$")

    def test_path_independent(self) -> None:
        one = self.write("x/a.png", b"same-bytes")
        two = self.write("y/renamed.png", b"same-bytes")
        self.assertEqual(
            asset_cache.cache_key({"a.png": one}, {"p": 1}),
            asset_cache.cache_key({"a.png": two}, {"p": 1}),
        )

    def test_logical_name_matters(self) -> None:
        path = self.write("a.png", b"same-bytes")
        self.assertNotEqual(
            asset_cache.cache_key({"a.png": path}, {}),
            asset_cache.cache_key({"b.png": path}, {}),
        )

    def test_input_byte_sensitivity(self) -> None:
        path = self.write("a.png", b"one")
        before = asset_cache.cache_key({"a.png": path}, {})
        path.write_bytes(b"two")
        self.assertNotEqual(before, asset_cache.cache_key({"a.png": path}, {}))

    def test_config_sensitivity(self) -> None:
        path = self.write("a.png", b"x")
        base = asset_cache.cache_key({"a.png": path}, {"profile": "balanced", "steps": 30})
        self.assertNotEqual(base, asset_cache.cache_key({"a.png": path}, {"profile": "fast", "steps": 30}))
        self.assertNotEqual(base, asset_cache.cache_key({"a.png": path}, {"profile": "balanced", "steps": 31}))
        # nested dict key order must not matter
        self.assertEqual(
            asset_cache.cache_key({"a.png": path}, {"n": {"a": 1, "b": 2}}),
            asset_cache.cache_key({"a.png": path}, {"n": {"b": 2, "a": 1}}),
        )

    def test_schema_version_participates(self) -> None:
        path = self.write("a.png", b"x")
        before = asset_cache.cache_key({"a.png": path}, {})
        with mock.patch.object(asset_cache, "SCHEMA_VERSION", "some-other-schema"):
            self.assertNotEqual(before, asset_cache.cache_key({"a.png": path}, {}))

    def test_list_inputs_use_basename(self) -> None:
        a = self.write("a.png", b"A")
        b = self.write("b.json", b"{}")
        config = {"profile": "balanced"}
        self.assertEqual(
            asset_cache.cache_key([a, b], config),
            asset_cache.cache_key({"a.png": a, "b.json": b}, config),
        )

    def test_duplicate_logical_names_rejected(self) -> None:
        path = self.write("a.png", b"x")
        with self.assertRaises(ValueError):
            asset_cache.cache_key([path, path], {})

    def test_non_json_config_rejected(self) -> None:
        path = self.write("a.png", b"x")
        with self.assertRaises(TypeError):
            asset_cache.cache_key({"a.png": path}, {"bad": object()})

    def test_key_from_known_hashes_matches(self) -> None:
        a = self.write("a.png", b"A")
        b = self.write("b.json", b"{}")
        config = {"profile": "balanced", "steps": 30}
        hashes = {
            "a.png": asset_cache.file_sha256(a),
            "b.json": asset_cache.file_sha256(b),
        }
        self.assertEqual(
            asset_cache.cache_key({"a.png": a, "b.json": b}, config),
            asset_cache.cache_key_from_hashes(hashes, config),
        )


class StoreTests(TempDirCase):
    def test_put_get_round_trip(self) -> None:
        src = self.make_src()
        final = asset_cache.put(self.root, KEY_A, src)
        self.assertEqual(final, self.root / KEY_A[:2] / KEY_A)
        self.assertTrue((final / "manifest.json").is_file())

        manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["key"], KEY_A)
        self.assertTrue(manifest["created"])
        self.assertEqual(
            sorted(record["name"] for record in manifest["files"]),
            ["full/body.png", "head/face.png", "metrics.json"],
        )
        for record in manifest["files"]:
            data = (src / record["name"]).read_bytes()
            self.assertEqual(record["bytes"], len(data))
            self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())

        dst = self.tmp / "restored"
        self.assertTrue(asset_cache.get(self.root, KEY_A, dst))
        self.assertEqual(self.tree(src), self.tree(dst))

    def test_get_miss_returns_false(self) -> None:
        dst = self.tmp / "restored"
        self.assertFalse(asset_cache.get(self.root, KEY_B, dst))
        self.assertFalse(dst.exists())

    def test_put_refuses_to_overwrite(self) -> None:
        src = self.make_src()
        final = asset_cache.put(self.root, KEY_A, src)
        original = self.tree(final)
        (src / "metrics.json").write_text('{"total_sec": 99}', encoding="utf-8")
        with self.assertRaises(FileExistsError):
            asset_cache.put(self.root, KEY_A, src)
        self.assertEqual(self.tree(final), original)

    def test_corrupt_entry_is_quarantined(self) -> None:
        src = self.make_src()
        asset_cache.put(self.root, KEY_A, src)
        entry = self.root / KEY_A[:2] / KEY_A
        (entry / "full" / "body.png").write_bytes(b"tampered!")

        dst = self.tmp / "restored"
        self.assertFalse(asset_cache.get(self.root, KEY_A, dst))
        self.assertFalse(dst.exists())
        self.assertFalse(entry.exists())

        quarantined = list(entry.parent.glob(KEY_A + ".corrupt-*"))
        self.assertEqual(len(quarantined), 1)
        self.assertEqual((quarantined[0] / "full" / "body.png").read_bytes(), b"tampered!")

        # the quarantined entry is never served again
        self.assertFalse(asset_cache.get(self.root, KEY_A, dst))

    def test_missing_payload_file_is_quarantined(self) -> None:
        src = self.make_src()
        asset_cache.put(self.root, KEY_A, src)
        entry = self.root / KEY_A[:2] / KEY_A
        (entry / "head" / "face.png").unlink()
        self.assertFalse(asset_cache.get(self.root, KEY_A, self.tmp / "restored"))
        self.assertEqual(len(list(entry.parent.glob(KEY_A + ".corrupt-*"))), 1)

    def test_manifest_key_mismatch_is_quarantined(self) -> None:
        src = self.make_src()
        asset_cache.put(self.root, KEY_A, src)
        entry = self.root / KEY_A[:2] / KEY_A
        manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
        manifest["key"] = KEY_B
        (entry / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.assertFalse(asset_cache.get(self.root, KEY_A, self.tmp / "restored"))
        self.assertEqual(len(list(entry.parent.glob(KEY_A + ".corrupt-*"))), 1)

    def test_get_refuses_non_empty_destination(self) -> None:
        src = self.make_src()
        asset_cache.put(self.root, KEY_A, src)
        dst = self.tmp / "restored"
        dst.mkdir()
        (dst / "keep.txt").write_text("user data", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            asset_cache.get(self.root, KEY_A, dst)
        self.assertEqual((dst / "keep.txt").read_text(encoding="utf-8"), "user data")

    def test_put_is_atomic_on_failure(self) -> None:
        src = self.make_src()  # three files -> failure on the second copy
        real = asset_cache._copy_and_hash
        calls: list[Path] = []

        def flaky(source, destination, *args, **kwargs):
            calls.append(Path(source))
            if len(calls) > 1:
                Path(destination).write_bytes(b"partial")  # leave junk behind
                raise OSError("simulated copy failure")
            return real(source, destination, *args, **kwargs)

        with mock.patch.object(asset_cache, "_copy_and_hash", side_effect=flaky):
            with self.assertRaises(OSError):
                asset_cache.put(self.root, KEY_A, src)

        entry = self.root / KEY_A[:2] / KEY_A
        self.assertFalse(entry.exists())
        self.assertEqual(list(self.root.rglob(".tmp-*")), [])

    def test_put_rejects_reserved_manifest(self) -> None:
        src = self.make_src()
        (src / "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            asset_cache.put(self.root, KEY_A, src)

    def test_key_validation(self) -> None:
        src = self.make_src()
        for bad in ("", "abc", "../evil", "A" * 64, "z" * 64):
            with self.subTest(key=bad), self.assertRaises(ValueError):
                asset_cache.put(self.root, bad, src)

    def test_status_counts_entries_bytes_and_hits(self) -> None:
        src = self.make_src()
        asset_cache.put(self.root, KEY_A, src)
        self.assertTrue(asset_cache.get(self.root, KEY_A, self.tmp / "restored"))
        self.assertFalse(asset_cache.get(self.root, KEY_B, self.tmp / "missing"))

        stats = asset_cache.status(self.root)
        self.assertEqual(stats["entries"], 1)
        self.assertEqual(stats["corrupt_entries"], 0)
        expected_bytes = sum(p.stat().st_size for p in src.rglob("*") if p.is_file())
        self.assertEqual(stats["total_bytes"], expected_bytes)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)
        self.assertAlmostEqual(stats["hit_rate"], 0.5)

        # the hit log is append-only JSONL
        lines = (self.root / "hits.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual([json.loads(line)["hit"] for line in lines], [True, False])

    def test_status_counts_quarantined_entries(self) -> None:
        src = self.make_src()
        asset_cache.put(self.root, KEY_A, src)
        entry = self.root / KEY_A[:2] / KEY_A
        (entry / "full" / "body.png").write_bytes(b"tampered!")
        self.assertFalse(asset_cache.get(self.root, KEY_A, self.tmp / "restored"))
        stats = asset_cache.status(self.root)
        self.assertEqual(stats["entries"], 0)
        self.assertEqual(stats["corrupt_entries"], 1)


class CliTests(TempDirCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str]:
        out = io.StringIO()
        with redirect_stdout(out):
            code = asset_cache.main(argv)
        return code, out.getvalue()

    def test_key_cli(self) -> None:
        a = self.write("a.png", b"A")
        b = self.write("b.json", b"{}")
        code, out = self.run_cli(
            ["--root", str(self.root), "key", "--inputs", str(a), str(b),
             "--config", '{"profile": "balanced"}']
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            out.strip(),
            asset_cache.cache_key([a, b], {"profile": "balanced"}),
        )

    def test_put_get_status_cli(self) -> None:
        src = self.make_src()
        code, out = self.run_cli(
            ["--root", str(self.root), "put", "--key", KEY_A, "--src", str(src)]
        )
        self.assertEqual(code, 0)
        self.assertEqual(Path(out.strip()), self.root / KEY_A[:2] / KEY_A)

        dst = self.tmp / "restored"
        code, _ = self.run_cli(
            ["--root", str(self.root), "get", "--key", KEY_A, "--dst", str(dst)]
        )
        self.assertEqual(code, 0)
        self.assertTrue(dst.is_dir())

        code, _ = self.run_cli(
            ["--root", str(self.root), "get", "--key", KEY_B, "--dst", str(self.tmp / "nope")]
        )
        self.assertEqual(code, 1)

        code, out = self.run_cli(["--root", str(self.root), "status", "--json"])
        self.assertEqual(code, 0)
        stats = json.loads(out)
        self.assertEqual(stats["entries"], 1)
        self.assertEqual(stats["hits"], 1)
        self.assertEqual(stats["misses"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
