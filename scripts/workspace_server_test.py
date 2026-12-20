"""Tests for the production workspace server (no GPU, no network)."""
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import workspace_server as ws  # noqa: E402


def make_char(tmp_path: Path):
    root = tmp_path / "outputs"
    studio = tmp_path / "studio"
    cid = "test_char"
    d = root / cid
    d.mkdir(parents=True)
    (studio / cid).mkdir(parents=True)
    (d / f"{cid}.k2d").write_bytes(b"CURRENT")
    (d / f"{cid}.k2d.pre_hairpolish_20261220_010101").write_bytes(b"OLD-HAIR")
    (d / f"{cid}.k2d.pre_hybrid_20261219_220000").write_bytes(b"OLD-HYBRID")
    (d / f"{cid}.hairpolished.k2d").write_bytes(b"STAGED")
    (studio / cid / "character.json").write_text(json.dumps({
        "id": cid, "rig": {"sha256": "current01"},
        "history": [{"stage": "hair_polish", "when": "2026-12-20", "iou": 0.99},
                    {"stage": "register", "when": "2026-12-20"}]}), encoding="utf-8")
    return root, studio, cid


def test_version_history_lists_backups(tmp_path):
    root, studio, cid = make_char(tmp_path)
    doc = ws.version_history(cid, root, studio)
    kinds = {v["kind"] for v in doc["versions"]}
    assert "backup" in kinds and "staged" in kinds
    assert doc["current"]["sha"]
    stamps = [v["stamp"] for v in doc["versions"]]
    assert "hairpolish_20261220_010101" in stamps
    assert doc["manifest_history"]


def test_rollback_restores_and_backs_up(tmp_path):
    root, studio, cid = make_char(tmp_path)
    res = ws.rollback(cid, f"{cid}.k2d.pre_hairpolish_20261220_010101",
                      root, studio, register=False)
    assert res["ok"], res
    assert (root / cid / f"{cid}.k2d").read_bytes() == b"OLD-HAIR"
    safety = root / cid / res["safety_backup"]
    assert safety.exists() and safety.read_bytes() == b"CURRENT"
    m = json.loads((studio / cid / "character.json").read_text(encoding="utf-8"))
    assert m["history"][-1]["stage"] == "rollback"
    assert m["rig"]["sha256"] == res["sha"]
    recipes = ws.recipes(cid, root)
    assert recipes and recipes[0]["action"] == "rollback"


def test_rollback_rejects_path_outside_character(tmp_path):
    root, studio, cid = make_char(tmp_path)
    outside = tmp_path / "evil.k2d"
    outside.write_bytes(b"EVIL")
    res = ws.rollback(cid, "../../evil.k2d", root, studio, register=False)
    assert not res["ok"]
    assert (root / cid / f"{cid}.k2d").read_bytes() == b"CURRENT"


def test_recipes_are_written_and_listed(tmp_path):
    root, studio, cid = make_char(tmp_path)
    p = ws._record_recipe(cid, "regenerate", {"kind": "hair"}, {"job": "j1"}, root)
    assert Path(p).exists()
    rows = ws.recipes(cid, root)
    assert rows[0]["action"] == "regenerate"
    assert rows[0]["params"]["kind"] == "hair"


def test_start_job_unknown_kind(tmp_path):
    root, studio, cid = make_char(tmp_path)
    res = ws.start_job(cid, "nonsense", {}, root)
    assert not res["ok"]


def test_start_job_approve_requires_staged(tmp_path):
    root, studio, cid = make_char(tmp_path)
    res = ws.start_job(cid, "approve", {}, root)
    assert not res["ok"]


def test_jobs_filter_by_character():
    ws.JOBS.clear()
    ws.JOBS["a"] = {"id": "a", "cid": "x", "status": "running"}
    ws.JOBS["b"] = {"id": "b", "cid": "y", "status": "done"}
    assert [j["id"] for j in ws.jobs("x")] == ["a"]
    assert len(ws.jobs()) == 2
    ws.JOBS.clear()
