"""Tests for multiview_extract: content-based labels, native pixels, master bytes."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from multiview_extract import extract


def _figure(canvas: Image.Image, x: int, y: int, w: int, h: int,
            warm_face: bool, asymmetric: bool) -> None:
    d = ImageDraw.Draw(canvas)
    body = (x, y + h // 6, x + w, y + h)
    d.rounded_rectangle(body, radius=max(4, w // 8), fill=(70, 70, 82, 255))
    head = (x + w // 4, y, x + 3 * w // 4, y + h // 5)
    d.ellipse(head, fill=(190, 185, 180, 255))
    if warm_face:
        d.ellipse((x + w // 3, y + h // 24, x + 2 * w // 3, y + h // 8),
                  fill=(224, 174, 150, 255))
    if asymmetric:  # one arm out: the silhouette mirror no longer matches
        d.rectangle((x + w - 2, y + h // 3, x + w + w // 3, y + h // 2),
                    fill=(70, 70, 82, 255))
    # a detached wisp: must survive extraction, never be deleted as "noise"
    d.ellipse((x - 5, y + h // 2, x - 2, y + h // 2 + 3), fill=(220, 220, 225, 255))


def _sheet(tmp_path: Path) -> Path:
    im = Image.new("RGBA", (900, 420), (0, 0, 0, 0))
    _figure(im, 50, 30, 130, 350, warm_face=True, asymmetric=False)
    _figure(im, 360, 30, 130, 350, warm_face=True, asymmetric=True)
    _figure(im, 680, 30, 130, 350, warm_face=False, asymmetric=False)
    p = tmp_path / "sheet.png"
    im.save(p)
    return p


def test_extracts_three_views_with_content_labels_and_native_pixels(tmp_path):
    src = _sheet(tmp_path)
    out = tmp_path / "views"
    reg = extract(src, out, "Test", margin=6, overwrite=True)

    assert set(reg["views"]) == {"front", "three_quarter", "back"}
    # left-to-right source order is front, 3/4, back by construction
    assert reg["views"]["front"]["source_bbox"][0] == 50 - 0
    assert reg["views"]["three_quarter"]["source_bbox"][0] < reg["views"]["back"]["source_bbox"][0]
    assert reg["integrity"]["all_views_distinct"] is True
    assert reg["integrity"]["all_native_resolution"] is True
    assert (out / "Test Front.png").exists()
    assert (out / "Test 3-4.png").exists()
    assert (out / "Test Back.png").exists()

    master = out / "Test Master.png"
    assert master.read_bytes() == src.read_bytes()
    reg_json = json.loads((out / "views.json").read_text(encoding="utf-8"))
    assert reg_json["master_preserved"]["same_bytes_as_source"] is True

    # no resampling: the crop carries the exact source RGBA values
    source = np.array(Image.open(src).convert("RGBA"))
    for v in reg["views"].values():
        x0, y0, x1, y1 = v["crop_bbox"]
        expected = source[y0:y1, x0:x1]
        got = np.array(Image.open(v["file"]).convert("RGBA"))
        assert got.shape == expected.shape
        assert np.array_equal(got, expected)
        assert v["resampled"] is False


def test_preserves_detached_wisp_and_records_audit(tmp_path):
    src = _sheet(tmp_path)
    reg = extract(src, tmp_path / "v", "Test", margin=8, overwrite=True)
    front = reg["views"]["front"]
    assert front["small_alpha_components"] >= 1
    assert front["small_alpha_area"] >= 1
    assert front["clipped_edges"] == {"left": False, "top": False,
                                     "right": False, "bottom": False}


def test_requires_exactly_three_full_body_views(tmp_path):
    im = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    _figure(im, 30, 20, 80, 250, warm_face=True, asymmetric=False)
    p = tmp_path / "one.png"
    im.save(p)
    try:
        extract(p, tmp_path / "out", "One", overwrite=True)
    except ValueError as exc:
        assert "exactly 3" in str(exc)
    else:
        raise AssertionError("one view should be rejected")
