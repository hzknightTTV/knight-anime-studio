"""Tests for capability discovery, GPU routing and workflow evidence."""
import json
from pathlib import Path

import gpu_router
import invocation_log
import workflow_evidence
from capability_index import load_index, preflight, search
from character_pipeline import select_recipe


# ---------------------------------------------------------------- discovery
def test_search_finds_registered_recipe_and_failure():
    hits = search("hair dreamshaper", limit=50)
    kinds = {h["kind"] for h in hits}
    assert "recipe" in kinds
    assert any(h["id"] == "hair.dreamshaper050_front" for h in hits)


def test_preflight_ok_for_registered_task_and_records_failures():
    rec = preflight("hair")
    assert rec["ok"] is True
    assert rec["recipes"] or rec["stages"]
    assert any("dreamshaper050" in f["id"] for f in rec["known_failures"])


def test_preflight_fails_for_unknown_task():
    rec = preflight("zzz_qqq_xyz")
    assert rec["ok"] is False


# ---------------------------------------------------------------- routing
def _policy(tmp_path, reachable_host="alonso_2060"):
    return {
        "hosts": {
            "alonso_2060": {"comfy": "http://127.0.0.1:8189",
                            "probe": "http://127.0.0.1:8189/system_stats",
                            "expect_device": "2060"},
            "local_6700xt": {"comfy": "http://127.0.0.1:8188",
                             "probe": "http://127.0.0.1:8188/system_stats"},
        },
        "routes": {"hair_diffusion": {"prefer": ["alonso_2060", "local_6700xt"]}},
    }


def test_route_prefers_alonso_when_verified(monkeypatch):
    pol = _policy(None)
    monkeypatch.setattr(gpu_router, "probe_host",
                        lambda spec, timeout=3.0: {"reachable": True, "device": "RTX 2060",
                                                   "matches_policy": True, "error": ""}
                        if "8189" in spec["probe"] else
                        {"reachable": True, "device": "RX 6700 XT", "matches_policy": True, "error": ""})
    r = gpu_router.resolve("hair_diffusion", policy=pol)
    assert r["host_key"] == "alonso_2060" and r["verified"]


def test_route_falls_back_when_alonso_down(monkeypatch):
    pol = _policy(None)
    monkeypatch.setattr(gpu_router, "probe_host",
                        lambda spec, timeout=3.0: {"reachable": "8188" in spec["probe"],
                                                   "device": "RX 6700 XT",
                                                   "matches_policy": "8188" in spec["probe"],
                                                   "error": ""})
    r = gpu_router.resolve("hair_diffusion", policy=pol)
    assert r["host_key"] == "local_6700xt"
    assert [t["host"] for t in r["tried"]] == ["alonso_2060", "local_6700xt"]


def test_route_rejects_wrong_device_on_named_host(monkeypatch):
    pol = _policy(None)
    monkeypatch.setattr(gpu_router, "probe_host",
                        lambda spec, timeout=3.0: {"reachable": True, "device": "RTX 4060",
                                                   "matches_policy": False,
                                                   "error": "wrong device"})
    r = gpu_router.resolve("hair_diffusion", policy=pol)
    assert not r["verified"] and r["host_key"] is None


# ---------------------------------------------------------------- recipe pick
def test_select_recipe_prefers_recipe_validated_on_routed_host():
    r = select_recipe("hair", model="dreamshaper", host_key="alonso_2060")
    assert r is not None and "alonso" in r["id"]


# ---------------------------------------------------------------- evidence
def _write_manifest(root: Path, cid: str, stages):
    d = root / cid
    d.mkdir(parents=True)
    (d / "character.json").write_text(json.dumps(
        {"rig": {}, "history": [{"stage": s} for s in stages]}), encoding="utf-8")
    return d


def test_evidence_counts_manifest_and_invocation_log(tmp_path):
    studio = tmp_path / "studio"
    out = tmp_path / "out"
    _write_manifest(studio, "char_a", ["hair_polish", "crown_split"])
    d = out / "char_a"
    d.mkdir(parents=True)
    (d / "invocations.jsonl").write_text(
        json.dumps({"stage_id": "enhance.hair_polish", "ts": "t", "host": "alonso_2060"}) + "\n",
        encoding="utf-8")
    ev = workflow_evidence.collect(out_root=out, studio_root=studio)
    assert "enhance.hair_polish" in ev["invoked"]
    assert "enhance.crown_split" in ev["invoked"]
    sources = [r["source"] for r in ev["invoked"]["enhance.hair_polish"]]
    assert "invocation_log" in sources and "manifest" in sources


def test_invocation_log_round_trip(tmp_path):
    invocation_log.record("c1", "enhance.hair_polish",
                          preset={"denoise": 0.65}, host="alonso_2060",
                          sha256="abc", out_root=tmp_path)
    rows = invocation_log.read("c1", out_root=tmp_path)
    assert len(rows) == 1
    assert rows[0]["preset"] == {"denoise": 0.65}
    assert rows[0]["host"] == "alonso_2060"
