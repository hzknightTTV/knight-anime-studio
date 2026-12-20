"""Tests for adaptive multiview SR policy, model selection and content cache."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from multiview_enhance import (cache_key, cached_upscale, choose_target_scale,
                               classical_candidate, enhance_master)


def _rgba(w=96, h=160):
    rng = np.random.default_rng(3)
    a = np.zeros((h, w, 4), np.uint8)
    a[8:h - 8, 12:w - 12] = [120, 130, 150, 255]
    a[20:70, 30:66, :3] = rng.integers(30, 220, (50, 36, 3))
    a[20:70, 30:66, 3] = 255
    a[90:130, 25:70] = [210, 180, 160, 255]
    return a


def _views_json(tmp_path: Path, height=800):
    p = tmp_path / "views.json"
    p.write_text(json.dumps({"views": {k: {"height_px": height}
                                      for k in ("front", "three_quarter", "back")}}),
                 encoding="utf-8")
    return p


def test_scale_policy_adapts_to_native_resolution():
    assert choose_target_scale([814, 839, 823])["target_scale"] == 2.0
    assert choose_target_scale([2000, 2100])["skipped"] is True
    tiny = choose_target_scale([240], max_scale=2.5)
    assert tiny["target_scale"] == 2.5 and tiny["skipped"] is False
    assert tiny["cost_factor_vs_native"] == 6.25


def test_cache_key_changes_with_source_model_and_scale():
    a = cache_key("abc", "m1", 2, 768, 64)
    assert a == cache_key("abc", "m1", 2, 768, 64)
    assert a != cache_key("abc", "m2", 2, 768, 64)
    assert a != cache_key("abc", "m1", 2.5, 768, 64)
    assert a != cache_key("abd", "m1", 2, 768, 64)


def test_cached_upscale_reuses_bytes_and_calls_runner_once(tmp_path):
    src = _rgba()
    calls = []

    def runner(t):
        calls.append(1)
        return classical_candidate(t, 4), {"fake": True}

    t1, r1 = cached_upscale(src, "fake-sr", 2.0, tmp_path, runner=runner)
    t2, r2 = cached_upscale(src, "fake-sr", 2.0, tmp_path, runner=runner)
    assert r1["cache"] == "miss" and r2["cache"] == "hit"
    assert len(calls) == 1
    assert np.array_equal(t1, t2)
    assert t1.shape[:2] == (src.shape[0] * 2, src.shape[1] * 2)
    meta = json.loads((tmp_path / f"{r1['key']}.json").read_text(encoding="utf-8"))
    assert meta["source_pixel_sha256"] and meta["output_sha256"]


def test_enhance_master_selects_identity_passing_model_and_caches(tmp_path):
    master = tmp_path / "sheet.png"
    Image.fromarray(_rgba(200, 300), "RGBA").save(master)
    views = _views_json(tmp_path)

    def runner(t):
        return classical_candidate(t, 4), {"fake": True}

    doc = enhance_master(master, views, "Test", tmp_path / "enh", tmp_path / "cache",
                         models=["fake-sr"], runner=runner)
    assert doc["result"] == "selected"
    assert doc["selected"]["model"] == "fake-sr"
    out = Path(doc["output"]["path"])
    assert out.exists() and doc["output"]["dimensions"] == [400, 600]
    # second pass is a cache hit, no runner call
    def boom(_):
        raise AssertionError("cache should have prevented this call")
    doc2 = enhance_master(master, views, "Test", tmp_path / "enh2", tmp_path / "cache",
                          models=["fake-sr"], runner=boom)
    assert doc2["candidates"]["fake-sr"]["cache"] == "hit"
    assert doc2["output"]["sha256"] == doc["output"]["sha256"]
