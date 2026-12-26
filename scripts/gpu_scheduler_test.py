"""Unit tests for scripts/gpu_scheduler.py - no network, no GPU, no torch.

Run with the system python:
  python -B scripts/gpu_scheduler_test.py -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import gpu_scheduler as gs  # noqa: E402


def gpu(gid, total=12.0, free=10.0, util=0, name=None, reachable=True, source="test"):
    return {"id": gid, "name": name or f"GPU {gid}", "vram_total_gb": total,
            "vram_free_gb": free, "util_pct": util, "source": source,
            "reachable": reachable}


def node(*gpus, reachable=True, error=None):
    return {"node": "test", "reachable": reachable, "source": "test",
            "gpus": list(gpus), "error": error}


def fleet(**nodes):
    return nodes


class RankTests(unittest.TestCase):
    def test_skips_gpu_without_headroom(self):
        f = fleet(hzknight=node(
            gpu("tight", free=11.4),   # 10 + 1.5 headroom does not fit
            gpu("ok", free=11.6),
        ))
        ranked = gs.rank_devices({"vram_gb": 10}, f)
        self.assertEqual([c["id"] for c in ranked], ["ok"])

    def test_offline_node_skipped(self):
        f = fleet(
            hzknight=node(gpu("local"), reachable=False, error="boom"),
            alonso=node(gpu("remote")),
        )
        ranked = gs.rank_devices({"vram_gb": 4}, f)
        self.assertEqual([c["node"] for c in ranked], ["alonso"])

    def test_unreachable_gpu_and_unknown_vram_skipped(self):
        f = fleet(hzknight=node(
            gpu("down", reachable=False),
            gpu("unknown", free=None),
            gpu("usable"),
        ))
        ranked = gs.rank_devices({"vram_gb": 4}, f)
        self.assertEqual([c["id"] for c in ranked], ["usable"])

    def test_penalizes_utilization(self):
        f = fleet(hzknight=node(
            gpu("busy", free=10.0, util=80),
            gpu("idle", free=10.0, util=10),
        ))
        ranked = gs.rank_devices({"vram_gb": 4}, f)
        self.assertEqual([c["id"] for c in ranked], ["idle", "busy"])

    def test_prefer_node_order(self):
        f = fleet(
            hzknight=node(gpu("h")),
            alonso=node(gpu("a")),
        )
        ranked = gs.rank_devices({"vram_gb": 4, "prefer": ["alonso", "hzknight"]}, f)
        self.assertEqual([c["node"] for c in ranked], ["alonso", "hzknight"])
        ranked = gs.rank_devices({"vram_gb": 4, "prefer": ["hzknight"]}, f)
        self.assertEqual([c["node"] for c in ranked], ["hzknight", "alonso"])

    def test_tie_break_by_free_vram(self):
        f = fleet(hzknight=node(
            gpu("small", free=9.0, util=0),
            gpu("large", free=11.5, util=0),
        ))
        ranked = gs.rank_devices({"vram_gb": 4}, f)
        self.assertEqual([c["id"] for c in ranked], ["large", "small"])

    def test_deterministic_across_input_order(self):
        a = gpu("a", free=10.0, util=0)
        b = gpu("b", free=10.0, util=0)
        first = gs.rank_devices({"vram_gb": 2}, {"n2": node(a), "n1": node(b)})
        second = gs.rank_devices({"vram_gb": 2}, {"n1": node(b), "n2": node(a)})
        self.assertEqual([(c["node"], c["id"]) for c in first],
                         [(c["node"], c["id"]) for c in second])
        # equal scores fall back to node name, then GPU id
        self.assertEqual([c["node"] for c in first], ["n1", "n2"])

    def test_missing_vram_means_zero(self):
        f = fleet(hzknight=node(gpu("g", free=1.6)))
        ranked = gs.rank_devices({}, f)
        self.assertEqual([c["id"] for c in ranked], ["g"])


class InteractiveTests(unittest.TestCase):
    def test_interactive_rejects_large_job(self):
        f = fleet(hzknight=node(gpu("big", free=12.0, util=0)))
        self.assertEqual(gs.rank_devices(
            {"vram_gb": 10, "interactive": True}, f), [])

    def test_interactive_allows_small_shareable_job(self):
        f = fleet(hzknight=node(gpu("g", free=6.0, util=10)))
        ranked = gs.rank_devices({"vram_gb": 2, "interactive": True}, f)
        self.assertEqual([c["id"] for c in ranked], ["g"])

    def test_interactive_prefers_idle_gpu(self):
        f = fleet(hzknight=node(
            gpu("busy", free=11.0, util=95),
            gpu("idle", free=8.0, util=0),
        ))
        ranked = gs.rank_devices({"vram_gb": 2, "interactive": True}, f)
        self.assertEqual([c["id"] for c in ranked], ["idle", "busy"])

    def test_interactive_idle_bonus_is_stronger_than_batch(self):
        f = fleet(hzknight=node(
            gpu("busy", free=11.0, util=90),
            gpu("idle", free=9.0, util=0),
        ))
        batch = gs.rank_devices({"vram_gb": 2}, f)
        interactive = gs.rank_devices({"vram_gb": 2, "interactive": True}, f)
        gap_batch = batch[0]["score"] - batch[1]["score"]
        gap_interactive = interactive[0]["score"] - interactive[1]["score"]
        self.assertGreater(gap_interactive, gap_batch)


class ParseTests(unittest.TestCase):
    def test_parse_nvidia_smi(self):
        text = ("0, NVIDIA GeForce RTX 2060, 12288, 11000, 5\n"
                "1, NVIDIA GeForce RTX 4060, 8192, 8000, [N/A]\n")
        gpus = gs.parse_nvidia_smi(text)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["id"], "alonso-gpu0")
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 2060")
        self.assertEqual(gpus[0]["vram_total_gb"], 12.0)
        self.assertEqual(gpus[0]["vram_free_gb"], 10.7)
        self.assertEqual(gpus[0]["util_pct"], 5)
        self.assertIsNone(gpus[1]["util_pct"])

    def test_parse_nvidia_smi_ignores_garbage(self):
        self.assertEqual(gs.parse_nvidia_smi("not, a, gpu, row\n\n"), [])

    def test_probe_alonso_timeout_is_offline(self):
        with mock.patch.object(gs, "_run",
                               side_effect=subprocess.TimeoutExpired("ssh", gs.SSH_TIMEOUT)):
            probe = gs.probe_node("alonso")
        self.assertFalse(probe["reachable"])
        self.assertIn("timed out", probe["error"])
        self.assertEqual(probe["gpus"], [])

    def test_probe_alonso_ssh_failure_is_offline(self):
        failed = mock.Mock(returncode=255, stdout="",
                           stderr="ssh: connect to host 100.70.231.35 port 22: Connection refused")
        with mock.patch.object(gs, "_run", return_value=failed):
            probe = gs.probe_node("alonso")
        self.assertFalse(probe["reachable"])
        self.assertIn("255", probe["error"])
        self.assertIn("Connection refused", probe["error"])

    def test_probe_alonso_success(self):
        ok = mock.Mock(returncode=0, stderr="",
                       stdout="0, NVIDIA GeForce RTX 2060, 12288, 11000, 5\n")
        with mock.patch.object(gs, "_run", return_value=ok):
            probe = gs.probe_node("alonso")
        self.assertTrue(probe["reachable"])
        self.assertEqual(probe["source"], "nvidia-smi")
        self.assertEqual(probe["gpus"][0]["vram_total_gb"], 12.0)

    def test_unknown_node_is_offline(self):
        probe = gs.probe_node("does-not-exist")
        self.assertFalse(probe["reachable"])
        self.assertIn("unknown node", probe["error"])


class LocalProbeTests(unittest.TestCase):
    STATS = {"devices": [{"name": "AMD Radeon RX 6700 XT",
                          "vram_total": 12 * 1024 ** 3,
                          "vram_free": 9 * 1024 ** 3}]}

    def test_comfyui_up_never_touches_torch(self):
        queue = {"queue_running": [1], "queue_pending": [2, 3]}
        with mock.patch.object(gs, "_probe_comfy", return_value=(self.STATS, queue)), \
                mock.patch.object(gs, "_torch_gpus",
                                  side_effect=AssertionError("torch must not run")):
            probe = gs.probe_node("hzknight")
        self.assertTrue(probe["reachable"])
        self.assertEqual(probe["source"], "comfyui")
        self.assertEqual(probe["gpus"][0]["vram_total_gb"], 12.0)
        self.assertEqual(probe["gpus"][0]["vram_free_gb"], 9.0)
        self.assertEqual(probe["gpus"][0]["util_pct"], gs.QUEUE_RUNNING)
        self.assertEqual(probe["queue"], {"running": 1, "pending": 2,
                                          "util_pct": gs.QUEUE_RUNNING})

    def test_comfyui_down_falls_back_to_torch(self):
        torch_gpu = gs._gpus_from_torch([{"index": 0, "name": "RX 6700 XT",
                                          "total": 12 * 1024 ** 3,
                                          "free": 8 * 1024 ** 3}])
        with mock.patch.object(gs, "_probe_comfy", side_effect=OSError("refused")), \
                mock.patch.object(gs, "_torch_gpus", return_value=torch_gpu), \
                mock.patch.object(gs, "_torch_gpus_via_env",
                                  side_effect=AssertionError("not needed")):
            probe = gs.probe_node("hzknight")
        self.assertTrue(probe["reachable"])
        self.assertEqual(probe["source"], "torch")
        self.assertEqual(probe["gpus"][0]["vram_free_gb"], 8.0)

    def test_comfyui_down_torch_empty_uses_env_fallback(self):
        env_gpu = gs._gpus_from_torch([{"index": 0, "name": "RX 6700 XT",
                                        "total": 12 * 1024 ** 3,
                                        "free": 7 * 1024 ** 3}])
        with mock.patch.object(gs, "_probe_comfy", side_effect=OSError("refused")), \
                mock.patch.object(gs, "_torch_gpus", return_value=[]), \
                mock.patch.object(gs, "_torch_gpus_via_env", return_value=env_gpu):
            probe = gs.probe_node("hzknight")
        self.assertEqual(probe["source"], "torch")
        self.assertEqual(probe["gpus"][0]["vram_free_gb"], 7.0)

    def test_all_local_sources_down_is_offline(self):
        with mock.patch.object(gs, "_probe_comfy", side_effect=OSError("refused")), \
                mock.patch.object(gs, "_torch_gpus", return_value=None), \
                mock.patch.object(gs, "_torch_gpus_via_env", return_value=None):
            probe = gs.probe_node("hzknight")
        self.assertFalse(probe["reachable"])
        self.assertIn("comfyui", probe["error"])
        self.assertIn("torch", probe["error"])


class FleetInventoryTests(unittest.TestCase):
    def test_probe_fleet_merges_inventory_names(self):
        inventory = {"schemaVersion": "knight-hydra-gpu-inventory-v1",
                     "nodes": {"hzknight": {"gpus": [
                         {"id": "amd-amd-radeon-rx-6700-xt", "name": "AMD Radeon RX 6700 XT",
                          "vramGB": 12.0, "present": True},
                         {"id": "virtual", "name": "Virtual Display Driver",
                          "vramGB": None, "present": False},
                     ]}}}
        probes = {
            "hzknight": node(gpu("hzknight-gpu0", name="AMD Radeon RX 6700 XT (gfx1031)",
                                 total=None, free=9.0)),
            "hzknight-cuda": node(gpu("hzknight-cuda-gpu0", name="NVIDIA GeForce RTX 2060",
                                      total=12.0, free=10.0)),
            "alonso": node(gpu("alonso-gpu0", name="NVIDIA GeForce RTX 2060", total=12.0)),
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "gpu-inventory.json"
            path.write_text(json.dumps(inventory), encoding="utf-8")
            with mock.patch.object(gs, "probe_node", side_effect=lambda n: probes[n]):
                result = gs.probe_fleet(inventory_path=path)
        local = result["hzknight"]["gpus"][0]
        self.assertEqual(local["name"], "AMD Radeon RX 6700 XT")
        self.assertEqual(local["inventory_id"], "amd-amd-radeon-rx-6700-xt")
        self.assertEqual(local["vram_total_gb"], 12.0)
        remote = result["alonso"]["gpus"][0]
        self.assertNotIn("inventory_id", remote)

    def test_probe_fleet_without_inventory(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "nope.json"
            probes = {"hzknight": node(gpu("h")), "hzknight-cuda": node(gpu("hc")), "alonso": node(gpu("a"))}
            with mock.patch.object(gs, "probe_node", side_effect=lambda n: probes[n]):
                result = gs.probe_fleet(inventory_path=missing)
        self.assertEqual(set(result), {"hzknight", "hzknight-cuda", "alonso"})
        self.assertEqual(result["hzknight"]["gpus"][0]["name"], "GPU h")

    def test_load_inventory_unreadable(self):
        self.assertEqual(gs.load_inventory(Path("does") / "not" / "exist.json"), {})


class SshExeTests(unittest.TestCase):
    def test_explicit_ssh_exe_override(self):
        with mock.patch.dict(os.environ, {"KNIGHT_SSH_EXE": r"C:\custom\ssh.exe"}):
            self.assertEqual(gs.find_ssh_exe(), r"C:\custom\ssh.exe")

    def test_find_ssh_exe_returns_a_command(self):
        with mock.patch.dict(os.environ, {"KNIGHT_SSH_EXE": ""}):
            self.assertTrue(gs.find_ssh_exe())


class LocalCudaProbeTests(unittest.TestCase):
    def test_local_cuda_probe_marks_backend_runtime_and_env(self):
        ok = mock.Mock(returncode=0, stderr="",
                       stdout="0, NVIDIA GeForce RTX 2060, 12288, 10327, 99\n")
        with mock.patch.object(gs, "_run", return_value=ok), \
                mock.patch.object(gs, "_verify_cuda_runtime",
                                  return_value={"ok": True, "torch": "2.14.1+cu126",
                                                "cuda": "12.6", "device": "NVIDIA GeForce RTX 2060"}):
            probe = gs.probe_node("hzknight-cuda")
        self.assertTrue(probe["reachable"])
        self.assertEqual(probe["backend"], "cuda")
        self.assertEqual(probe["runtime"], "cu126")
        gpu = probe["gpus"][0]
        self.assertEqual(gpu["id"], "hzknight-cuda-gpu0")
        self.assertEqual(gpu["name"], "NVIDIA GeForce RTX 2060")
        self.assertEqual(gpu["vram_free_gb"], 10.1)
        self.assertEqual(gpu["backend"], "cuda")
        self.assertTrue(gpu["runtime_verified"])
        self.assertIn("cuda126-venv", gpu["env"])

    def test_local_cuda_probe_unavailable_runtime(self):
        ok = mock.Mock(returncode=0, stderr="",
                       stdout="0, NVIDIA GeForce RTX 2060, 12288, 10327, 99\n")
        with mock.patch.object(gs, "_run", return_value=ok), \
                mock.patch.object(gs, "_verify_cuda_runtime",
                                  return_value={"ok": False, "error": "missing env"}):
            probe = gs.probe_node("hzknight-cuda")
        self.assertFalse(probe["reachable"])
        self.assertIn("CUDA runtime unavailable", probe["error"])
        self.assertFalse(probe["gpus"][0]["reachable"])

    def test_local_cuda_probe_no_nvidia(self):
        ok = mock.Mock(returncode=0, stderr="", stdout="")
        with mock.patch.object(gs, "_run", return_value=ok):
            probe = gs.probe_node("hzknight-cuda")
        self.assertFalse(probe["reachable"])
        self.assertIn("no NVIDIA GPUs", probe["error"])


class HeartbeatTests(unittest.TestCase):
    def test_write_heartbeat_is_atomic_and_overwrites(self):
        payload = {"schema": "test", "fleet": {"hzknight": {"reachable": True}}}
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "nested" / "gpu-heartbeat.json"
            gs.write_heartbeat(target, payload)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
            self.assertEqual([p.name for p in target.parent.iterdir()],
                             ["gpu-heartbeat.json"])  # no .tmp leftovers
            gs.write_heartbeat(target, {"schema": "test", "version": 2})
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["version"], 2)

    def test_build_heartbeat_summary(self):
        f = fleet(
            hzknight=node(gpu("h0", free=8.0, util=0), gpu("h1", free=4.0, util=80)),
            alonso=node(reachable=False, error="offline"),
        )
        doc = gs.build_heartbeat(f)
        self.assertEqual(doc["schema"], "knight-gpu-scheduler-heartbeat-v1")
        self.assertEqual(doc["summary"]["gpu_count"], 2)
        self.assertEqual(doc["summary"]["free_vram_gb"], 12.0)
        self.assertEqual(doc["summary"]["busy_gpus"], 1)
        self.assertEqual(doc["summary"]["reachable_nodes"], ["hzknight"])


class CliSmokeTests(unittest.TestCase):
    def test_rank_cli_with_mocked_fleet(self):
        f = fleet(hzknight=node(gpu("h", free=12.0)))
        out = []
        with mock.patch.object(gs, "probe_fleet", return_value=f), \
                mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))):
            rc = gs.main(["--rank", "--vram", "10"])
        self.assertEqual(rc, 0)
        self.assertTrue(any("hzknight" in line for line in out))

    def test_rank_requires_vram(self):
        with self.assertRaises(SystemExit), \
                mock.patch.object(gs, "probe_fleet", return_value={}):
            gs.main(["--rank"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
