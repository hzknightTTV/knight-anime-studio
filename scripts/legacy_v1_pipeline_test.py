"""Regression tests enforcing the canonical V1-first default workflow."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import legacy_v1_pipeline as lv1  # noqa: E402


def test_registry_default_is_legacy_v1() -> None:
    doc = json.loads((LAB / "workflows" / "pipeline_registry.json").read_text(encoding="utf-8"))
    assert doc.get("default_preset") == "legacy_v1_original_dec18"
    policy = doc.get("workflow_policy") or {}
    assert policy.get("never_overwrite_v1_baseline") is True
    assert policy.get("reference_commit") == "3061ace"

    preset = next((p for p in doc.get("presets", []) if p.get("id") == "legacy_v1_original_dec18"), None)
    assert preset is not None
    assert preset.get("post_v1_enhancements") is False
    assert preset.get("params", {}).get("resolution") == 1024
    assert preset.get("params", {}).get("steps") == 18
    assert preset.get("params", {}).get("head_steps") == 14


def test_prepare_input_preserves_aspect_ratio_and_alpha(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(lv1, "OUT", tmp_path)
    src = tmp_path / "src_non_square.png"
    im = Image.new("RGBA", (300, 600), (0, 0, 0, 0))
    # Paint opaque rectangle in center
    for y in range(100, 500):
        for x in range(80, 220):
            im.putpixel((x, y), (120, 200, 180, 255))
    im.save(src)

    res = lv1.prepare_input("test_char", src)
    assert res["prep_method"] == "original_valid_alpha_pad_square_1024"
    out = Image.open(res["rgba_png"]).convert("RGBA")
    assert out.size == (1024, 1024)
    # Corners must remain transparent (padded, not stretched)
    assert out.getpixel((0, 0))[3] == 0
    assert out.getpixel((1023, 1023))[3] == 0
    # Center must remain opaque
    assert out.getpixel((512, 512))[3] == 255
    # Aspect ratio of non-transparent bbox should remain ~1:2 (not 1:1 stretched)
    bbox = out.getchannel("A").getbbox()
    assert bbox is not None
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    assert bh > bw * 2.0


def test_immutable_v1_references_match_verified_sha256() -> None:
    doc = json.loads((LAB / "workflows" / "pipeline_registry.json").read_text(encoding="utf-8"))
    refs = (doc.get("workflow_policy") or {}).get("immutable_references") or {}
    assert "knight_operator_v1" in refs
    for name, info in refs.items():
        p = LAB / info["path"]
        if p.exists():
            assert lv1.sha256_file(p) == info["sha256"], f"SHA mismatch for immutable ref {name}"
