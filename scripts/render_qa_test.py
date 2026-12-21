"""Tests for render-space QA geometry (no bundle I/O)."""
import numpy as np

from render_qa import (layer_alignment, main_component, normalize)


def _tall_mask(h=400, w=120):
    m = np.zeros((h, w), bool)
    m[10:390, 40:80] = True
    return m


def test_normalize_preserves_aspect_instead_of_stretching_to_square():
    n = normalize(_tall_mask())
    assert n.shape == (512, 512)
    ys, xs = np.where(n)
    # tall source stays tall: height fills the canvas, width stays narrow
    assert (ys.max() - ys.min()) > 480
    assert (xs.max() - xs.min()) < 200


def test_normalize_iou_of_identical_masks_is_one():
    a = normalize(_tall_mask())
    b = normalize(_tall_mask())
    assert float((a & b).sum() / (a | b).sum()) == 1.0


def test_main_component_drops_detached_blob():
    m = _tall_mask()
    m[5:15, 5:15] = True  # detached speck far from the body
    mc = main_component(m)
    assert not mc[5:15, 5:15].any()
    assert mc[10:390, 40:80].all()


def test_layer_alignment_maps_by_bbox_affine_not_canvas_origin():
    # source 512x512 with the character in a sub-box; a "layer" whose pixels
    # sit exactly on the character must pass at any canvas scale/offset.
    src = np.zeros((512, 512, 4), np.uint8)
    src[60:460, 200:312, 3] = 255
    ren = np.zeros((2048, 2048, 4), np.uint8)
    ren[240:1840, 800:1248, 3] = 255  # same character, 2048 canvas, offset box
    import io
    from PIL import Image
    tex = np.zeros((1600, 448, 4), np.uint8)
    tex[..., 3] = 255
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, format="PNG")
    model = {"size": [2048, 2048],
             "layers": [{"name": "body", "x": 800, "y": 240, "w": 448, "h": 1600,
                         "off": 0, "len": len(buf.getvalue())}]}
    outside = layer_alignment(model, buf.getvalue(), src, ren)
    assert outside == {}
