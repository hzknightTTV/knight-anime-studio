"""Tests for scripts/auto_qa.py - synthetic RGBA fixtures, no GPU, no network.

Every defect class is produced by mutating one layer of a self-consistent
character fixture (layers reconstruct the source exactly), so a detection is
unambiguous. Routing is tested against a synthetic router config.

Run:  python -m pytest scripts/auto_qa_test.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_qa  # noqa: E402

S = 192


# ---------------------------------------------------------------- fixtures
def blank() -> np.ndarray:
    return np.zeros((S, S, 4), np.uint8)


def save(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def make_character(root: Path, cid: str = "qa_char", full_layers: dict | None = None,
                   head_layers: dict | None = None) -> Path:
    """Self-consistent character: source = body + face + eyes + mouth + nose, and
    every head layer carries exactly the source pixels of its region."""
    d = root / cid
    src = blank()
    src[30:180, 70:140] = (210, 140, 110, 255)   # body
    src[10:80, 78:132] = (235, 190, 170, 255)    # face
    src[30:40, 88:100] = (250, 250, 255, 255)    # left eye
    src[30:40, 110:122] = (250, 250, 255, 255)   # right eye
    src[50:56, 98:112] = (120, 60, 60, 255)      # mouth
    src[42:48, 101:108] = (220, 170, 150, 255)   # nose
    save(d / "rgba.png", src)

    head = {}
    face = blank(); face[10:80, 78:132] = src[10:80, 78:132]
    head["face.png"] = face
    eyewhite = blank(); eyewhite[30:40, 88:100] = src[30:40, 88:100]
    eyewhite[30:40, 110:122] = src[30:40, 110:122]
    head["eyewhite.png"] = eyewhite
    mouth = blank(); mouth[50:56, 98:112] = src[50:56, 98:112]
    head["mouth.png"] = mouth
    nose = blank(); nose[42:48, 101:108] = src[42:48, 101:108]
    head["nose.png"] = nose
    head.update(head_layers or {})
    for name, arr in head.items():
        save(d / "head" / cid / name, arr)

    full = {"topwear.png": src.copy()}  # single layer == source, composite is exact
    full.update(full_layers or {})
    for name, arr in full.items():
        save(d / "full" / cid / name, arr)
    return d


def classes(d: Path) -> set:
    return {x["class"] for x in auto_qa.inspect_character(d)["defects"]}


def find(d: Path, cls: str) -> list:
    return [x for x in auto_qa.inspect_character(d)["defects"] if x["class"] == cls]


# ---------------------------------------------------------------- inspection
def test_clean_character_has_no_defects(tmp_path):
    d = make_character(tmp_path)
    rep = auto_qa.inspect_character(d)
    assert rep["defects"] == [], rep["defects"]
    assert rep["verdict"] == "pass"
    assert rep["metrics"]["composite"]["source_mae"] == 0.0


def test_halo_soft_fringe_detected(tmp_path):
    hair = blank()
    hair[130:186, 6:58] = (25, 25, 30, 255)          # dark solid mass
    for yy, xx in (([126, 130], [2, 62]), ([186, 190], [2, 62]),
                   ([126, 190], [2, 6]), ([126, 190], [58, 62])):
        hair[yy[0]:yy[1], xx[0]:xx[1]] = (250, 250, 250, 120)  # bright soft fringe
    d = make_character(tmp_path, full_layers={"back hair.png": hair})
    hits = find(d, "halo_soft_fringe")
    assert hits, classes(d)
    assert hits[0]["stage"] == "repair" and hits[0]["auto_fixable"]


def test_sliver_pixels_detected(tmp_path):
    layer = blank()
    layer[0:3, 10:80] = (100, 200, 100, 255)  # 210 px touching the canvas border
    d = make_character(tmp_path, full_layers={"neckwear.png": layer})
    assert "sliver_pixels" in classes(d)


def test_out_of_silhouette_spill_detected(tmp_path):
    blob = blank()
    blob[150:190, 150:190] = (200, 50, 50, 255)  # far outside the source figure
    d = make_character(tmp_path, full_layers={"handwear.png": blob})
    hits = find(d, "out_of_silhouette_spill")
    assert hits and hits[0]["stage"] == "repair" and hits[0]["auto_fixable"]


def test_mouth_cavity_out_of_lips_detected(tmp_path):
    d = make_character(tmp_path)
    om = blank()
    om[50:76, 100:111] = (20, 10, 10, 255)  # cavity taller than the lips and low
    save(d / "open_mouth.png", om)
    hits = find(d, "mouth_cavity_out_of_lips")
    assert hits, classes(d)
    assert hits[0]["stage"] == "open-mouth"


def test_empty_layer_detected(tmp_path):
    d = make_character(tmp_path, full_layers={"wings.png": blank()})
    hits = find(d, "empty_layer")
    assert hits and hits[0]["severity"] == "low"  # not a core layer
    d2 = make_character(tmp_path / "core", full_layers={"irides.png": blank()})
    hits2 = find(d2, "empty_layer")
    assert hits2 and hits2[0]["severity"] == "high"


def test_low_sharpness_detected(tmp_path):
    d0 = make_character(tmp_path / "base")
    src = np.array(Image.open(d0 / "rgba.png").convert("RGBA"))
    blurred = np.array(Image.fromarray(src).filter(ImageFilter.GaussianBlur(12)))
    d = make_character(tmp_path / "blur", full_layers={"topwear.png": blurred})
    hits = find(d, "low_sharpness")
    assert hits, classes(d)


def test_face_geometry_detected(tmp_path):
    nose = blank()
    nose[60:70, 101:108] = (220, 170, 150, 255)  # below the mouth
    d = make_character(tmp_path, head_layers={"nose.png": nose})
    hits = find(d, "face_geometry")
    assert hits and any("nose" in h["detail"] for h in hits)
    assert hits[0]["stage"] == "rig"


def test_missing_face_layer_is_face_geometry(tmp_path):
    d = make_character(tmp_path)
    (d / "head" / d.name / "face.png").unlink()
    assert "face_geometry" in classes(d)


@pytest.mark.parametrize("text,expected", [
    ("mouth too tall (pinched): aspect 1.2 > 0.75", "face_geometry"),
    ("cavity extends 5px below the lips (pinches the mesh)", "mouth_cavity_out_of_lips"),
    ("back hair.png: bright halo on 12.0% of soft edges", "halo_soft_fringe"),
    ("wings.png: 55px touching the canvas border", "sliver_pixels"),
    ("composite MAE 9.0 > 6.0", "composite_drift"),
    ("mouth not below eyes", "face_geometry"),
])
def test_failure_mapping(text, expected):
    d = auto_qa.defect_from_failure(text)
    assert d["class"] == expected
    if "hair" in text:
        assert d["layer"] == "back hair.png"


# ---------------------------------------------------------------- corrections
def test_correction_actions_only_safe_classes():
    ds = [auto_qa.make_defect("halo_soft_fringe", "x"),
          auto_qa.make_defect("mouth_cavity_out_of_lips", "y"),
          auto_qa.make_defect("empty_layer", "z")]
    assert auto_qa.correction_actions(ds) == ["clip"]
    ds.append(auto_qa.make_defect("source_color_drift", "w"))
    assert auto_qa.correction_actions(ds) == ["repair", "clip"]


def test_stage_workspace_copies_color_layers_only(tmp_path):
    d = make_character(tmp_path)
    toucher = d / "full" / d.name / "topwear.png"
    (d / "full" / d.name / "topwear_depth.png").write_bytes(toucher.read_bytes())
    (d / "head" / d.name / "face_depth.png").write_bytes(toucher.read_bytes())
    production = {p: p.read_bytes() for p in d.rglob("*") if p.is_file()}

    ws = auto_qa.stage_workspace(d, tmp_path / "ws")

    assert ws == tmp_path / "ws" / d.name
    assert (ws / "rgba.png").exists()
    assert (ws / "full" / d.name / "topwear.png").exists()
    assert (ws / "head" / d.name / "face.png").exists()
    assert not list(ws.rglob("*_depth.png"))
    assert {p: p.read_bytes() for p in d.rglob("*") if p.is_file()} == production


# ---------------------------------------------------------------- routing
def router_cfg() -> dict:
    return {
        "schema": "test/1",
        "policy": {"free_only": True,
                   "weights": {"quality": 0.5, "latency": 0.2, "quota": 0.15,
                                "reliability": 0.15, "strength": 0.3}},
        "providers": {
            "fast_low": {"enabled": True, "quality": 6.0, "latency_sec": 10,
                         "capabilities": ["txt2img"], "quota": {"kind": "unlimited-local"}},
            "strong_anime": {"enabled": True, "quality": 9.5, "latency_sec": 600,
                             "capabilities": ["txt2img"], "quota": {"kind": "unlimited-local"}},
            "disabled_prov": {"enabled": False, "quality": 10.0, "latency_sec": 1,
                              "capabilities": ["txt2img"], "quota": {"kind": "unlimited-local"}},
            "needs_key": {"enabled": True, "quality": 10.0, "latency_sec": 1,
                          "capabilities": ["txt2img"], "quota": {"kind": "unlimited-local"},
                          "env": ["AUTO_QA_TEST_MISSING_KEY"]},
        },
        "models": {
            "low_model": {"provider": "fast_low", "quality": 5.0, "strengths": {"anime": 3.0}},
            "anime_model": {"provider": "strong_anime", "quality": 9.0, "strengths": {"anime": 9.8}},
            "key_model": {"provider": "needs_key", "quality": 9.9, "strengths": {"anime": 10.0}},
        },
    }


def test_routing_prefers_category_strength(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTO_QA_TEST_MISSING_KEY", raising=False)
    cfg = router_cfg()
    defects = [auto_qa.make_defect("face_geometry", "nose below mouth")]
    plans = auto_qa.route_defects(defects, cfg, "qa_char", tmp_path)
    assert len(plans) == 1
    plan = plans[0]
    assert plan["category"] == "anime"
    assert plan["provider"] == "strong_anime"
    assert plan["model"] == "anime_model"
    assert plan["command"].startswith("python scripts/image_router.py generate")
    assert "--provider strong_anime" in plan["command"]
    assert "--model anime_model" in plan["command"]
    assert "--category anime" in plan["command"]
    assert '--out "' in plan["command"]


def test_routing_skips_disabled_and_missing_credentials(monkeypatch):
    monkeypatch.delenv("AUTO_QA_TEST_MISSING_KEY", raising=False)
    rows = auto_qa.provider_ranking(router_cfg(), "anime")
    names = [r["provider"] for r in rows]
    assert names[0] == "strong_anime"
    assert "disabled_prov" not in names
    assert "needs_key" not in names


def test_offline_ranking_never_probes(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("offline ranking must not probe providers")
    monkeypatch.setattr(auto_qa.image_router, "ranked", boom)
    assert auto_qa.provider_ranking(router_cfg(), "anime")[0]["provider"] == "strong_anime"


def test_model_ranking_orders_by_strength():
    rows = auto_qa.model_ranking(router_cfg(), "anime", {"fast_low", "strong_anime"})
    assert [r["model"] for r in rows] == ["anime_model", "low_model"]


def test_low_severity_defects_do_not_route(tmp_path):
    plans = auto_qa.route_defects([auto_qa.make_defect("empty_layer", "x", severity="low")],
                                  router_cfg(), "qa_char", tmp_path)
    assert plans == []


# ---------------------------------------------------------------- CLI
def test_dry_run_writes_nothing(tmp_path, capsys):
    sliver = blank()
    sliver[0:3, 10:80] = (100, 200, 100, 255)  # medium-severity sliver -> warn, not block
    d = make_character(tmp_path, full_layers={"wings.png": blank(), "neckwear.png": sliver})
    cfg_p = tmp_path / "router.json"
    cfg_p.write_text(json.dumps(router_cfg()), encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rc = auto_qa.main(["--id", d.name, "--studio-out", str(tmp_path),
                       "--router-config", str(cfg_p), "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "mode=dry-run" in out
    assert "route" in out
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
