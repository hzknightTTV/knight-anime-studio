"""Tests for the workflow registry: validation, rendering and workspace round-trip."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import workflow_registry as wr  # noqa: E402
import workspace_server as ws  # noqa: E402


@pytest.fixture()
def doc():
    return wr.load()


def test_registry_is_valid(doc):
    assert wr.validate(doc) == []
    ids = [s["id"] for s in doc["stages"]]
    assert len(ids) == len(set(ids)) > 10


def test_every_stage_is_in_the_diagram(doc):
    text = wr.mermaid(doc)
    for s in doc["stages"]:
        assert s["id"].replace(".", "_").replace("-", "_") in text
    assert text.startswith("flowchart TB")


def test_render_mentions_every_stage_and_section(doc):
    out = wr.render(doc)
    for s in doc["stages"]:
        assert s["id"] in out
    for heading in ("Pipeline diagram", "Verified recipes", "Executed sequences",
                    "Findings bypassed or misapplied", "Documented only"):
        assert heading in out


def test_validate_catches_duplicates_and_unknown_execution(doc):
    bad = copy.deepcopy(doc)
    bad["stages"][1]["id"] = bad["stages"][0]["id"]
    bad["stages"][2]["execution"] = "sometimes"
    problems = wr.validate(bad)
    assert any("duplicate stage id" in p for p in problems)
    assert any("unknown execution" in p for p in problems)


def test_validate_catches_undeclared_phase(doc):
    bad = copy.deepcopy(doc)
    bad["stages"][0]["phase"] = "nowhere"
    assert any("not declared" in p for p in wr.validate(bad))


def test_save_workflow_round_trip(doc, tmp_path):
    reg = tmp_path / "pipeline_registry.json"
    reg.write_text(json.dumps(doc), encoding="utf-8")
    report = tmp_path / "WORKFLOW.md"
    edited = copy.deepcopy(doc)
    edited["stages"][0]["title"] = "Edited title"
    res = ws.save_workflow(edited, registry=reg, report=report)
    assert res["ok"] and Path(res["backup"]).exists()
    assert json.loads(reg.read_text(encoding="utf-8"))["stages"][0]["title"] == "Edited title"
    assert "Edited title" in report.read_text(encoding="utf-8")


def test_save_workflow_rejects_invalid(doc, tmp_path):
    reg = tmp_path / "pipeline_registry.json"
    bad = copy.deepcopy(doc)
    bad["stages"][0]["execution"] = "sometimes"
    res = ws.save_workflow(bad, registry=reg, report=tmp_path / "x.md")
    assert res["ok"] is False and res["problems"]
    assert not reg.exists()


def test_override_round_trip(tmp_path):
    (tmp_path / "claymore").mkdir()
    ov = {"disabled_stages": ["enhance.component_polish"], "order": ["rig.forge"],
          "technique_preferences": {"hair": "dreamshaper-lightning@0.65"},
          "quality": {"require_visual_gate": True}}
    res = ws.save_workflow_override("claymore", ov, root=tmp_path)
    assert res["ok"] and Path(res["file"]).exists()
    assert json.loads(Path(res["file"]).read_text(encoding="utf-8")) == ov
    # a second save backs the first up, and an empty override removes the file
    res2 = ws.save_workflow_override("claymore", {**ov, "order": []}, root=tmp_path)
    assert res2["ok"]
    assert list((tmp_path / "claymore").glob("workflow_override.*.json"))
    res3 = ws.save_workflow_override("claymore", {}, root=tmp_path)
    assert res3["removed"] and not Path(res3["file"]).exists()


def test_workflow_doc_reads_real_character():
    if not (LAB / "studio" / "claymore" / "character.json").exists():
        pytest.skip("claymore manifest not present")
    doc = ws.workflow_doc("claymore")
    assert doc["ok"] and doc["registry"]["schema"] == wr.load()["schema"]
    stages = [h["stage"] for h in doc["executed"]]
    assert "hair_polish_selective" in stages
