#!/usr/bin/env python
"""Integration tests for scripts/studio.py: GPU device policy + stage cache.

No GPU, no SSH, no Forge: the fleet probe, the stage runners and the Forge
executable are mocked. Run with the system python from the repo root:

    python -m pytest scripts/studio_integration_test.py -q
"""
import io
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import studio  # noqa: E402


def gpu(gid, total=12.0, free=12.0, util=0, name="NVIDIA GeForce RTX 2060"):
    return {"id": gid, "name": name, "vram_total_gb": total,
            "vram_free_gb": free, "util_pct": util, "source": "test",
            "reachable": True}


def node(*gpus, reachable=True, error=None):
    return {"node": "test", "reachable": reachable, "source": "test",
            "gpus": list(gpus), "error": error}


RX6700 = gpu("hzknight-gpu0", total=12.0, free=12.0, name="AMD Radeon RX 6700 XT")
RTX2060 = gpu("alonso-gpu0", total=12.0, free=12.0, name="NVIDIA GeForce RTX 2060")
RTX4060 = gpu("alonso-gpu1", total=8.0, free=7.5, name="NVIDIA GeForce RTX 4060")


class DevicePolicyTests(unittest.TestCase):
    def test_rx6700_never_auto_selected(self):
        fleet = {"hzknight": node(RX6700),
                 "alonso": node(reachable=False, error="offline")}
        decision = studio.choose_device("auto", fleet=fleet)
        self.assertIsNone(decision["device"])
        self.assertTrue(any("RX 6700" in r["policy"] for r in decision["rejected"]))

    def test_rx6700_not_used_even_when_warm_worker_is_alive(self):
        fleet = {"hzknight": node(RX6700),
                 "alonso": node(reachable=False, error="offline")}
        with mock.patch.object(studio, "worker_alive", return_value=True) as alive:
            decision = studio.choose_device("auto", fleet=fleet)
        self.assertIsNone(decision["device"])
        alive.assert_not_called()

    def test_rx6700_allowed_only_when_explicit(self):
        decision = studio.choose_device("local", fleet={})
        self.assertEqual(decision["device"], "local")

    def test_4060_rejected_for_full_decomposition(self):
        # even with an impossible free-VRAM figure, the 8 GiB total cannot host 10.4 GiB
        card = gpu("alonso-gpu0", total=8.0, free=12.0, name="NVIDIA GeForce RTX 4060")
        fleet = {"hzknight": node(reachable=False), "alonso": node(card)}
        decision = studio.choose_device("auto", fleet=fleet)
        self.assertIsNone(decision["device"])
        self.assertTrue(any("cannot host" in r["policy"] for r in decision["rejected"]))

    def test_2060_chosen_for_decomposition(self):
        fleet = {"hzknight": node(RX6700), "alonso": node(RTX2060, RTX4060)}
        decision = studio.choose_device("auto", fleet=fleet)
        self.assertEqual(decision["device"], "alonso")
        self.assertEqual(decision["gpu"]["id"], "alonso-gpu0")

    def test_no_gpu_with_room_is_not_a_local_fallback(self):
        fleet = {"hzknight": node(reachable=False),
                 "alonso": node(gpu("alonso-gpu0", total=12.0, free=6.0))}
        decision = studio.choose_device("auto", fleet=fleet)
        self.assertIsNone(decision["device"])
        self.assertIn("no reachable GPU", decision["reason"])

    def test_pick_device_exits_when_policy_vetoes_everything(self):
        fleet = {"hzknight": node(RX6700),
                 "alonso": node(reachable=False, error="offline")}
        with mock.patch.object(studio.gs, "probe_fleet", return_value=fleet), \
                self.assertRaises(SystemExit):
            studio.pick_device("auto")


class StudioCacheTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.out = self.tmp / "outputs"
        self.studio = self.tmp / "studio"
        self.cache = self.tmp / "cache"
        for attr, value in (("OUT", self.out), ("STUDIO", self.studio),
                            ("CACHE_ROOT", self.cache)):
            patcher = mock.patch.object(studio, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    # -- helpers ---------------------------------------------------------
    def make_character(self, cid="test_char"):
        d = self.out / cid
        d.mkdir(parents=True)
        (d / "rgba.png").write_bytes(b"rgba-bytes")
        manifest = self.studio / cid / "character.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            "schema": "knight_anime_studio/1", "id": cid, "title": cid,
            "art": {}, "prep": {}, "decompose": {}, "rig": {}, "stage": {},
        }), encoding="utf-8")
        return cid, d

    def manifest(self, cid):
        return json.loads((self.studio / cid / "character.json").read_text(encoding="utf-8"))

    def decompose_args(self, cid):
        return Namespace(id=cid, profile="fast", device="local", psd=False,
                         dry_run=False, verbose=False, no_cache=False)

    def fake_decompose(self, calls):
        def _fake(cid, prof, psd):
            calls.append({"cid": cid, "profile": dict(prof), "psd": psd})
            d = self.out / cid
            for sub in ("full", "head"):
                (d / sub).mkdir(parents=True, exist_ok=True)
            (d / "full" / f"layer-{len(calls)}.png").write_bytes(f"full-{len(calls)}".encode())
            (d / "head" / f"head-{len(calls)}.png").write_bytes(f"head-{len(calls)}".encode())
            (d / "metrics.json").write_text(
                json.dumps({"total_sec": 1.0, "call": len(calls)}), encoding="utf-8")
            return 0
        return _fake

    def rig_character(self, cid):
        d = self.out / cid
        full, head = d / "full", d / "head"
        full.mkdir(parents=True, exist_ok=True)
        head.mkdir(parents=True, exist_ok=True)
        (full / "face.png").write_bytes(b"face")
        (head / "head.png").write_bytes(b"head")
        (d / "open_mouth.png").write_bytes(b"mouth")
        m = self.manifest(cid)
        m["decompose"] = {"out_full": str(full), "out_head": str(head)}
        (self.studio / cid / "character.json").write_text(json.dumps(m), encoding="utf-8")
        return d

    # -- decompose -------------------------------------------------------
    def test_decompose_cache_hit_reuses_outputs_and_records_history(self):
        cid, d = self.make_character()
        calls = []
        with mock.patch.object(studio, "_decompose_local",
                               side_effect=self.fake_decompose(calls)):
            studio.cmd_decompose(self.decompose_args(cid))
            full_before = {p.name: p.read_bytes() for p in (d / "full").iterdir()}
            metrics_before = (d / "metrics.json").read_bytes()
            studio.cmd_decompose(self.decompose_args(cid))
        self.assertEqual(len(calls), 1)  # second run was served from the cache
        self.assertEqual({p.name: p.read_bytes() for p in (d / "full").iterdir()},
                         full_before)
        self.assertEqual((d / "metrics.json").read_bytes(), metrics_before)
        history = [h for h in self.manifest(cid)["history"] if h["stage"] == "decompose"]
        self.assertEqual([h["cache"] for h in history], ["miss", "hit"])
        self.assertEqual([h["device"] for h in history], ["local", "local"])

    def test_decompose_cache_miss_on_changed_input(self):
        cid, d = self.make_character()
        calls = []
        with mock.patch.object(studio, "_decompose_local",
                               side_effect=self.fake_decompose(calls)):
            studio.cmd_decompose(self.decompose_args(cid))
            (d / "rgba.png").write_bytes(b"new-art")
            studio.cmd_decompose(self.decompose_args(cid))
        self.assertEqual(len(calls), 2)

    def test_decompose_cache_miss_on_changed_profile(self):
        cid, _ = self.make_character()
        calls = []
        with mock.patch.object(studio, "_decompose_local",
                               side_effect=self.fake_decompose(calls)):
            studio.cmd_decompose(self.decompose_args(cid))
            args = self.decompose_args(cid)
            args.profile = "balanced"
            studio.cmd_decompose(args)
        self.assertEqual(len(calls), 2)

    def test_corrupt_cache_entry_recomputes_and_is_quarantined(self):
        cid, d = self.make_character()
        calls = []
        with mock.patch.object(studio, "_decompose_local",
                               side_effect=self.fake_decompose(calls)):
            studio.cmd_decompose(self.decompose_args(cid))
            key = studio.decompose_cache_key(d, "fast", False)
            entry = self.cache / key[:2] / key
            (entry / "full" / "layer-1.png").write_bytes(b"tampered")
            studio.cmd_decompose(self.decompose_args(cid))
        self.assertEqual(len(calls), 2)  # corrupt entry never returned
        self.assertTrue(list(entry.parent.glob(key + ".corrupt-*")))

    def test_decompose_dry_run_does_not_run(self):
        cid, _ = self.make_character()
        fleet = {"hzknight": node(RX6700), "alonso": node(RTX2060)}
        args = self.decompose_args(cid)
        args.device = "auto"
        args.dry_run = True
        with mock.patch.object(studio.gs, "probe_fleet", return_value=fleet), \
                mock.patch.object(studio, "_decompose_alonso",
                                  side_effect=AssertionError("must not run")):
            studio.cmd_decompose(args)
        self.assertEqual(self.manifest(cid)["decompose"], {})

    # -- rig ---------------------------------------------------------------
    def test_rig_cache_hit_and_miss(self):
        cid, d = self.make_character()
        self.rig_character(cid)
        calls = []

        def fake_run(cmd, cwd=None, env=None, timeout=None):
            cmd = [str(c) for c in cmd]
            calls.append(cmd)
            if cmd[0] == str(studio.FORGE_EXE) and len(cmd) > 1 and cmd[1] == "run":
                work = Path(cmd[cmd.index("--work-dir") + 1])
                work.mkdir(parents=True, exist_ok=True)
                (work / f"{cid}.psd").write_bytes(b"psd-run")
                (d / f"{cid}.k2d").write_bytes(b"k2d-run")
            elif cmd[0] == str(studio.FORGE_EXE) and len(cmd) > 1 and cmd[1] == "build":
                (d / f"{cid}.k2d").write_bytes(b"k2d-build")
            return 0

        args = Namespace(id=cid, no_hair_finish=False, no_cache=False)
        with mock.patch.object(studio, "run", side_effect=fake_run):
            studio.cmd_rig(args)
            first = (d / f"{cid}.k2d").read_bytes()
            studio.cmd_rig(args)
            self.assertEqual((d / f"{cid}.k2d").read_bytes(), first)
            self.assertEqual(len(calls), 2)  # forge run + fix-mouth, nothing on the hit
            (d / "open_mouth.png").write_bytes(b"new-mouth")
            studio.cmd_rig(args)
        self.assertEqual(len(calls), 4)  # rebuild after the input change
        history = [h for h in self.manifest(cid)["history"] if h["stage"] == "rig"]
        self.assertEqual([h["cache"] for h in history], ["miss", "hit", "miss"])

    def test_rig_warns_when_rebuild_reproduces_the_previous_sha(self):
        # Documented failure mode (V3/V4/V5): a "successful" rebuild ships the
        # previous bundle because a changed input never reached the assembly.
        cid, d = self.make_character()
        self.rig_character(cid)

        def fake_run(cmd, cwd=None, env=None, timeout=None):
            cmd = [str(c) for c in cmd]
            if cmd[0] == str(studio.FORGE_EXE) and len(cmd) > 1 and cmd[1] == "run":
                work = Path(cmd[cmd.index("--work-dir") + 1])
                work.mkdir(parents=True, exist_ok=True)
                (work / f"{cid}.psd").write_bytes(b"psd")
                (d / f"{cid}.k2d").write_bytes(b"same-bundle")
            return 0

        args = Namespace(id=cid, no_hair_finish=False, no_cache=False)
        with mock.patch.object(studio, "run", side_effect=fake_run):
            studio.cmd_rig(args)
            (d / "open_mouth.png").write_bytes(b"new-mouth")  # input changed -> cache miss
            studio.cmd_rig(args)
        history = [h for h in self.manifest(cid)["history"] if h["stage"] == "rig"]
        self.assertFalse(history[0].get("identical_sha"))
        self.assertTrue(history[-1].get("identical_sha"))
        self.assertTrue(self.manifest(cid)["rig"].get("identical_sha_warning"))

    # -- maintenance -------------------------------------------------------
    def test_cache_status_and_gc(self):
        src = self.tmp / "src"
        (src / "full").mkdir(parents=True)
        (src / "full" / "a.png").write_bytes(b"a")
        key = "ab" * 32
        studio.ac.put(self.cache, key, src)
        self.assertEqual(studio.ac.status(self.cache)["entries"], 1)
        self.assertEqual(studio.gc_cache(30)["entries"], 0)  # fresh entry survives
        manifest = self.cache / key[:2] / key / "manifest.json"
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        doc["created"] = "2000-01-01T00:00:00+00:00"
        manifest.write_text(json.dumps(doc), encoding="utf-8")
        removed = studio.gc_cache(30)
        self.assertEqual(removed["entries"], 1)
        self.assertEqual(removed["bytes"], 1)
        self.assertFalse((self.cache / key[:2] / key).exists())

    def test_cache_status_command(self):
        out = io.StringIO()
        with redirect_stdout(out):
            studio.cmd_cache(Namespace(status=True, gc_days=None))
        self.assertIn("cache root", out.getvalue())


class AlfonsoImportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        for attr, value in (("OUT", self.tmp / "outputs"), ("STUDIO", self.tmp / "studio")):
            patcher = mock.patch.object(studio, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_init_imports_external_art(self):
        src = self.tmp / "source.png"
        src.write_bytes(b"art-bytes")
        studio.cmd_init(Namespace(id="v5", title="V5", prompt="", art=str(src)))
        d = self.tmp / "outputs" / "v5"
        self.assertEqual((d / "art.png").read_bytes(), b"art-bytes")
        m = json.loads((self.tmp / "studio" / "v5" / "character.json").read_text(encoding="utf-8"))
        self.assertEqual(m["art"]["source"], "external-import")
        self.assertEqual(m["art"]["origin"], str(src))
        self.assertEqual(m["history"][-1]["stage"], "init")

    def test_init_without_art_leaves_art_empty(self):
        studio.cmd_init(Namespace(id="plain", title="", prompt="", art=""))
        m = json.loads((self.tmp / "studio" / "plain" / "character.json").read_text(encoding="utf-8"))
        self.assertEqual(m["art"], {})

    def test_init_missing_art_exits(self):
        with self.assertRaises(SystemExit):
            studio.cmd_init(Namespace(id="bad", title="", prompt="", art=str(self.tmp / "nope.png")))


class AlonsoDecomposeFlagTests(unittest.TestCase):
    def _script(self, **flags):
        scripts = []

        class Result:
            stdout = "REMOTE_EXIT=0"
            returncode = 0

        def fake_run(cmd, input=None, **kw):
            if cmd[:1] == ["ssh"] and input:
                scripts.append(input)
            return Result()

        with mock.patch.object(studio.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(studio, "char_dir", return_value=Path(tempfile.gettempdir())), \
                mock.patch.object(studio.shutil, "rmtree"):
            rc = studio._decompose_alonso("v5", studio.PROFILES["balanced"], True, **flags)
        self.assertEqual(rc, 0)
        return scripts[-1]

    def test_structure_opt_and_parallel_head_flags_reach_the_harness(self):
        s = self._script(structure_opt=True, parallel_head_gpu=0, head_group_offload=True,
                         head_resolution=768)
        self.assertIn("--structure-opt", s)
        self.assertIn("--parallel-head-gpu 0", s)
        self.assertIn("--head-group-offload", s)
        self.assertIn("--head-resolution 768", s)
        self.assertIn("--psd", s)

    def test_flags_absent_by_default(self):
        s = self._script()
        self.assertNotIn("--structure-opt", s)
        self.assertNotIn("--parallel-head-gpu", s)
        self.assertNotIn("--head-resolution", s)


class AlonsoWorkerTests(unittest.TestCase):
    def test_alive_ignores_non_numeric_output(self):
        with mock.patch.object(studio, "_ssh_script", return_value="Access denied\r\n"):
            self.assertFalse(studio.alonso_worker_alive())

    def test_alive_reads_last_numeric_line(self):
        with mock.patch.object(studio, "_ssh_script", return_value="noise\r\n-1\r\n"):
            self.assertFalse(studio.alonso_worker_alive())
        with mock.patch.object(studio, "_ssh_script", return_value="banner\r\n42\r\n"):
            self.assertTrue(studio.alonso_worker_alive())

    def test_start_uses_scheduled_task_and_waits_for_heartbeat(self):
        # A Start-Process child dies with the SSH session (measured), so the
        # worker must be launched through a scheduled task that outlives it.
        scripts = []

        def fake_ssh(script, timeout=120):
            scripts.append(script)
            return "STARTED"

        with mock.patch.object(studio, "alonso_worker_alive", side_effect=[False, True]), \
                mock.patch.object(studio, "_ssh_script", side_effect=fake_ssh), \
                mock.patch.object(studio.time, "sleep") as sleep:
            self.assertTrue(studio.alonso_worker_start())
        sleep.assert_called_once_with(10)
        self.assertIn("schtasks /Create", scripts[-1])
        self.assertIn("schtasks /Run", scripts[-1])
        self.assertNotIn("Start-Process", scripts[-1])

    def test_start_fails_without_heartbeat(self):
        with mock.patch.object(studio, "alonso_worker_alive", side_effect=[False, False]), \
                mock.patch.object(studio, "_ssh_script", return_value="STARTED"), \
                mock.patch.object(studio.time, "sleep"):
            self.assertFalse(studio.alonso_worker_start())


if __name__ == "__main__":
    unittest.main(verbosity=2)
