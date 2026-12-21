"""Unit tests for scripts/expression_guide.py (no GPU, no network)."""
import io
import json
import sys
from pathlib import Path

from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import expression_guide as eg  # noqa: E402


def test_celeste_reference_valid():
    ref = json.loads(eg.REF_JSON.read_text(encoding="utf-8"))
    assert eg.valid_guide(ref)


def test_build_guide_claymore_valid_and_proportional():
    k2d = LAB / "forge-src" / "stage" / "claymore.k2d"
    if not k2d.exists():
        return
    guide, png = eg.build_guide("claymore", k2d)
    assert eg.valid_guide(guide)
    assert guide["model"] == "claymore"
    assert guide["meta"]["eye_scale"] < 0.8
    assert guide["meta"]["face_scale"] < 0.8
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    assert im.size == (guide["cheek"]["w"], guide["cheek"]["h"])
    assert im.getchannel("A").getextrema()[1] > 20


def test_render_blush_png_soft_edges():
    png = eg.render_blush_png(160, 48, rgb=(228, 92, 118), max_alpha=72.0)
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    assert im.size == (160, 48)
    # Corner pixels must be transparent so there is never a hard rectangle border
    assert im.getpixel((0, 0))[3] == 0
    assert im.getpixel((159, 47))[3] == 0
