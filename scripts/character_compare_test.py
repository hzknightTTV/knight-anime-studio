"""Tests for semantic character comparison (no GPU, no network)."""
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import character_compare as cc  # noqa: E402


def test_classify_reference_and_studio_names():
    assert cc.classify("後頭部")[0] == "hair.back"
    assert cc.classify("後髪右束")[0] == "hair.back"
    assert cc.classify("前髪")[0] == "hair.front"
    assert cc.classify("中髪")[0] == "hair.side"
    assert cc.classify("口P2L_0")[0] == "mouth.base"
    assert cc.classify("口P2L_1")[0] == "mouth.interior"
    assert cc.classify("瞳孔R")[0] == "eye.pupil"
    assert cc.classify("ハイライト1R")[0] == "eye.highlight"
    assert cc.classify("閉じ目R")[0] == "eye.closed"
    assert cc.classify("上まつ毛R")[0] == "eye.lash.upper"
    assert cc.classify("下まつ毛L")[0] == "eye.lash.lower"
    assert cc.classify("眉R")[0] == "brow"
    assert cc.classify("輪郭ベース")[0] == "face.contour"
    assert cc.classify("topwear_base")[0] == "cloth.top"
    assert cc.classify("accessory_1")[0] == "accessory"
    assert cc.classify("unknown_widget")[0] == "other"


def test_classify_uses_path_when_name_is_ambiguous():
    assert cc.classify("base", "頭/前髪")[0] == "hair.front"
    assert cc.classify("base", "頭/顔/瞳R")[0] in ("eye.iris", "eye.pupil", "other")


def _layer(name, cat, aspect=1.0, alpha=0.3, hidden=False, rgb=(100, 100, 100)):
    return {"name": name, "category": cat, "aspect": aspect, "alpha_frac": alpha,
            "hidden": hidden, "mean_rgb": list(rgb)}


def test_match_is_semantic_not_filename():
    a = {"layers": [_layer("後頭部", "hair.back", 1.2, .4),
                    _layer("瞳孔R", "eye.pupil", 1.0, .05),
                    _layer("only_a", "accessory", 1.0, .1)]}
    b = {"layers": [_layer("back hair", "hair.back", 1.1, .35),
                    _layer("Pupil_L", "eye.pupil", 1.1, .06),
                    _layer("only_b", "cloth.top", 1.0, .2)]}
    matches = {m["category"]: m for m in cc.match_components(a, b)}
    assert matches["hair.back"]["status"] == "both"
    assert matches["eye.pupil"]["status"] == "both"
    assert matches["accessory"]["status"] == "a-only"
    assert matches["cloth.top"]["status"] == "b-only"
    assert matches["hair.back"]["pairs"][0]["b"]["name"] == "back hair"


def test_pairing_uses_shape_and_coverage():
    a = {"layers": [_layer("A1", "hair.back", 3.0, .05), _layer("A2", "hair.back", 0.4, .5)]}
    b = {"layers": [_layer("B1", "hair.back", 0.42, .48), _layer("B2", "hair.back", 2.9, .06)]}
    m = next(x for x in cc.match_components(a, b) if x["category"] == "hair.back")
    pairs = {p["a"]["name"]: p["b"]["name"] for p in m["pairs"]}
    assert pairs == {"A1": "B2", "A2": "B1"}
    assert all(p["inferred"] for p in m["pairs"])


def test_pair_score_prefers_similar_layers():
    x = _layer("x", "hair.back", 1.0, .2, rgb=(10, 10, 10))
    close = _layer("c", "hair.back", 1.05, .21, rgb=(12, 10, 11))
    far = _layer("f", "hair.back", 4.0, .8, hidden=True, rgb=(240, 240, 240))
    assert cc._pair_score(x, close) < cc._pair_score(x, far)


def test_pairing_prefers_same_side():
    a = {"layers": [_layer("上まつ毛R", "eye.lash.upper", 1.0, .05),
                    _layer("上まつ毛L", "eye.lash.upper", 1.0, .05)]}
    b = {"layers": [_layer("上まつ毛L", "eye.lash.upper", 1.0, .05),
                    _layer("上まつ毛R", "eye.lash.upper", 1.0, .05)]}
    m = next(x for x in cc.match_components(a, b) if x["category"] == "eye.lash.upper")
    pairs = {p["a"]["name"]: p["b"]["name"] for p in m["pairs"]}
    assert pairs == {"上まつ毛R": "上まつ毛R", "上まつ毛L": "上まつ毛L"}


def test_model_summary_reports_recovered_fields_only():
    model = {"layers": [{"hidden": True}, {}], "paintedBlink": True, "browAmp": 15,
             "params": {"mouthForm": 0}, "curves": {"face": {}, "mouth": {}},
             "p2lMouth": {"meshes": [{}, {}]}, "physics": [{"id": "e"}],
             "hairClumps": {"前髪": {}}, "eyeTune": {"puru": 0.4}}
    s = cc.model_summary(model)
    assert s["layers"] == 2 and s["hidden_layers"] == 1
    assert s["paintedBlink"] is True and s["browAmp"] == 15
    assert s["p2lMeshes"] == 2 and s["physics"] == 1
    assert s["curves"] == ["face", "mouth"]
    assert s["faceOutlineless"] is None  # absent is reported as unavailable
