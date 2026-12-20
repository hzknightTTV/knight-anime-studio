"""Tests for the naming registry and recoverable source migration."""
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import naming_registry as nr  # noqa: E402


def test_resolve_alias_and_exact_id():
    assert nr.resolve("V5")["productionId"] == "knight_operator_v6"
    assert nr.resolve("v5-flagship")["productionId"] == "knight_operator_v6"
    assert nr.resolve("v6")["productionId"] == "knight_operator_v6"
    # an exact production id always wins over an alias
    assert nr.resolve("knight_operator_v5")["productionId"] == "knight_operator_v5"
    assert nr.resolve("knight_operator_v5")["artworkVersion"] == "v4"
    assert nr.resolve("nope") is None


def test_canonical_id_and_display():
    assert nr.canonical_id("V4") == "knight_operator_v5"
    assert nr.canonical_id("claymore") == "claymore"
    assert nr.canonical_id("unknown") == "unknown"
    dm = nr.display_map()
    assert dm["knight_operator_v6"] == "KNIGHT Operator V5"
    assert dm["knight_operator_v5"] == "KNIGHT Operator V4"


def test_migrate_sources_idempotent(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "operator-v2-converted.png").write_bytes(b"ART1")
    (inputs / "v6_converted.png").write_bytes(b"ART5")
    mig = tmp_path / "migration.json"
    r1 = nr.migrate_sources(apply=True, inputs=inputs, migration=mig)
    assert (inputs / "knight_operator_art_v1.png").read_bytes() == b"ART1"
    assert (inputs / "operator-v2-converted.png").read_bytes() == b"ART1"
    assert (inputs / "knight_operator_art_v5.png").read_bytes() == b"ART5"
    assert mig.exists()
    doc = json.loads(mig.read_text(encoding="utf-8"))
    st = {r["old"]: r["status"] for r in doc["files"]}
    assert st["operator-v2-converted.png"] == "migrated"
    r2 = nr.migrate_sources(apply=True, inputs=inputs, migration=mig)
    assert r2["counts"].get("migrated", 0) == 0


def test_migrate_never_overwrites_conflict(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "operator-v2-converted.png").write_bytes(b"OLD")
    (inputs / "knight_operator_art_v1.png").write_bytes(b"DIFFERENT")
    mig = tmp_path / "migration.json"
    r = nr.migrate_sources(apply=True, inputs=inputs, migration=mig)
    row = next(x for x in r["files"] if x["old"] == "operator-v2-converted.png")
    assert row["status"] == "conflict"
    assert (inputs / "knight_operator_art_v1.png").read_bytes() == b"DIFFERENT"


def test_update_manifests_merges_without_touching_history(tmp_path):
    studio = tmp_path / "studio"
    d = studio / "knight_operator_v6"
    d.mkdir(parents=True)
    hist = [{"stage": "rig", "sha256": "abc"}]
    (d / "character.json").write_text(json.dumps({"id": "knight_operator_v6", "history": hist}),
                                     encoding="utf-8")
    rep = nr.update_manifests(apply=True, studio=studio)
    assert rep["count"] == 1
    m = json.loads((d / "character.json").read_text(encoding="utf-8"))
    assert m["history"] == hist
    assert m["naming"]["artworkVersion"] == "v5"
    assert m["naming"]["productionRevision"] == "rev6"
    assert m["displayVersion"] == "V5"
    # second run is a no-op
    assert nr.update_manifests(apply=False, studio=studio)["count"] == 0


def test_update_stage_manifest_preserves_ids_and_paths(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    rows = [{"id": "knight_operator_v6", "label": "KNIGHT Operator V5",
             "k2d": "./knight_operator_v6.k2d", "k2dHash": "8e98119b2e"}]
    (stage / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    rep = nr.update_stage_manifest(apply=True, stage=stage)
    assert rep["count"] == 1
    out = json.loads((stage / "manifest.json").read_text(encoding="utf-8"))
    assert out[0]["id"] == "knight_operator_v6"
    assert out[0]["k2d"] == "./knight_operator_v6.k2d"
    assert out[0]["artworkVersion"] == "v5"
    assert out[0]["productionRevision"] == "rev6"


def test_update_baselines_keeps_legacy_version_map(tmp_path):
    p = tmp_path / "visual-baselines.json"
    p.write_text(json.dumps({"version_map": {"V5": "knight_operator_v6"},
                             "characters": {}}), encoding="utf-8")
    rep = nr.update_baselines(apply=True, path=p)
    assert rep["changed"] is True
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["version_map"]["V5"] == "knight_operator_v6"
    assert doc["naming"]["byProductionId"]["knight_operator_v6"]["artworkVersion"] == "v5"
    assert nr.update_baselines(apply=False, path=p)["changed"] is False
