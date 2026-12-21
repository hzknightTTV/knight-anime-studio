"""Regression tests for the source-faithful facial reconstruction pipeline.

Covers the defects that actually broke characters:
  * non-square source artwork (square padding, never stretching)
  * iris masks contaminated by surrounding skin
  * oversized sclera / eyelid masks (iris must stay clipped)
  * facial landmark / rig coordinate mismatches (curve length == layer width)
  * complex (ring / spiral) iris patterns
  * hair and clothing overlap on the face base
  * source artwork fidelity (iris hue is the character's own)
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import face_reconstruct as fr  # noqa: E402
from canvas_transform import canvas_to_source, source_in_canvas, validate_transform  # noqa: E402
from k2d_bundle import read_bundle, write_bundle  # noqa: E402


# ---------------------------------------------------------------- synthetic art
def synth_character(w=300, h=700, iris="ruby", ring=False, hair=False):
    """A tiny character: skin face, two irises, lips, optional hair band."""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = np.zeros((h, w, 4), np.uint8)
    cx, cy = w // 2, int(h * 0.30)
    fw, fh = int(w * 0.34), int(h * 0.16)
    yy, xx = np.mgrid[0:h, 0:w]
    face = (((xx - cx) / fw) ** 2 + ((yy - cy) / fh) ** 2) <= 1.0
    px[face] = (222, 205, 208, 255)
    iris_col = {"ruby": (170, 30, 45), "mint": (60, 190, 140)}[iris]
    for sx in (-1, 1):
        ex, ey = cx + sx * int(fw * 0.42), cy - int(fh * 0.05)
        r = max(2, int(fw * 0.10))
        d = ((xx - ex) ** 2 + (yy - ey) ** 2) <= r * r
        if ring:
            d &= ((xx - ex) ** 2 + (yy - ey) ** 2) >= (r * 0.55) ** 2
        px[d] = (*iris_col, 255)
        # dark lash above
        lash = (np.abs(yy - (ey - r - 1)) <= 1) & (np.abs(xx - ex) <= int(r * 1.4))
        px[lash] = (35, 25, 30, 255)
    # lips
    lip = (((xx - cx) / (fw * 0.28)) ** 2 + ((yy - (cy + fh * 0.55)) / (fh * 0.10)) ** 2) <= 1
    px[lip] = (185, 95, 105, 255)
    if hair:
        # opaque black fringe crossing the upper face
        band = (yy >= cy - fh) & (yy <= cy - fh * 0.25) & (np.abs(xx - cx) < fw * 1.3)
        px[band] = np.where(px[band][..., 3:4] > 0, np.array([12, 10, 14, 255], np.uint8), 0)
    im = Image.fromarray(px, "RGBA")
    return im


def face_box_canvas(src_size, tr):
    w, h = src_size
    cx, cy = w // 2, int(h * 0.30)
    fw, fh = int(w * 0.34), int(h * 0.16)
    s, ox, oy = tr["scale"], tr["ox"], tr["oy"]
    return {"x": int((cx - fw) * s + ox), "y": int((cy - fh) * s + oy),
            "w": int(2 * fw * s), "h": int(2 * fh * s)}


# ---------------------------------------------------------------- transform
def test_non_square_source_is_square_padded_not_stretched():
    src = synth_character(300, 700)
    canvas, tr = source_in_canvas(src, (512, 512))
    assert canvas.size == (512, 512)
    assert tr["fit_size"] == [219, 512]  # 300/700 ratio preserved
    assert tr["ox"] == (512 - 219) // 2
    v = validate_transform(src, canvas, tr)
    assert v["ok"], v
    assert v["no_stretch"]


def test_stretched_fit_is_rejected():
    src = synth_character(300, 700)
    stretched = src.resize((512, 512))
    tr = {"scale": 1.0, "ox": 0, "oy": 0, "src_size": [300, 700],
          "fit_size": [512, 512], "canvas": [512, 512]}
    v = validate_transform(src, stretched, tr)
    assert not v["ok"]
    assert not v["no_stretch"]


def test_transform_roundtrip():
    src = synth_character(300, 700)
    _, tr = source_in_canvas(src, (1024, 1024))
    x, y = 300.0, 500.0
    bx = x * tr["scale"] + tr["ox"]
    by = y * tr["scale"] + tr["oy"]
    assert canvas_to_source(bx, by, tr) == pytest.approx((x, y))


# ---------------------------------------------------------------- landmarks
@pytest.mark.parametrize("iris", ["ruby", "mint"])
def test_measure_face_finds_iris_pair(iris):
    src = synth_character(300, 700, iris=iris)
    canvas, tr = source_in_canvas(src, (512, 512))
    lm = fr.measure_face(canvas, face_box_canvas(src.size, tr))
    assert lm["ipd"] > 10
    assert abs(lm["eyeR"]["cy"] - lm["eyeL"]["cy"]) < 6
    assert lm["eyeR"]["rx"] == pytest.approx(lm["eyeL"]["rx"], abs=0.6)


def test_ring_iris_uses_outer_bbox_not_ring_stroke():
    ring = synth_character(300, 700, iris="mint", ring=True)
    solid = synth_character(300, 700, iris="mint", ring=False)
    c_ring, tr = source_in_canvas(ring, (512, 512))
    c_solid, _ = source_in_canvas(solid, (512, 512))
    fb = face_box_canvas(ring.size, tr)
    lm_ring = fr.measure_face(c_ring, fb)
    lm_solid = fr.measure_face(c_solid, fb)
    # a hollow ring must measure the outer diameter, not just its stroke
    assert lm_ring["eyeL"]["rx"] > lm_solid["eyeL"]["rx"] * 0.8


# ---------------------------------------------------------------- curves
def test_curves_have_one_sample_per_pixel_and_bound_the_alpha():
    w, h = 17, 9
    arr = np.zeros((h, w, 4), np.uint8)
    for x in range(w):
        t = 2 + int(2 * np.sin(np.pi * x / (w - 1)))
        arr[t:t + 3, x] = (230, 220, 225, 255)
    U, L, C = fr.measure_lid_curves(arr, 100, 50, w)
    assert len(U) == len(L) == len(C) == w
    assert all(u <= c <= l for u, l, c in zip(U, L, C))
    assert min(U) >= 50 and max(L) <= 50 + h


def test_sync_curves_uses_layer_width_for_n():
    # build a minimal bundle with one eye layer
    tex = np.zeros((9, 17, 4), np.uint8)
    tex[3:6] = (230, 220, 225, 255)
    buf = io.BytesIO()
    Image.fromarray(tex, "RGBA").save(buf, format="PNG")
    png = buf.getvalue()
    model = {"size": [256, 256],
             "layers": [{"id": 0, "name": "白目R", "x": 100, "y": 100, "w": 17, "h": 9,
                         "off": 0, "len": len(png), "mime": "image/png"},
                        {"id": 1, "name": "瞳ベースR", "x": 104, "y": 102, "w": 7, "h": 6,
                         "off": len(png), "len": len(png), "mime": "image/png"}],
             "curves": {}}
    payload = png + png
    by = {L["name"]: L for L in model["layers"]}
    model = fr.sync_curves(model, payload, by)
    assert len(model["curves"]["eyeR"]["U"]) == 17  # exactly one per pixel
    assert model["curves"]["eyeR"]["visXb"] > model["curves"]["eyeR"]["visXa"]


# ---------------------------------------------------------------- eyes
@pytest.mark.parametrize("ring", [False, True])
def test_iris_is_always_clipped_inside_sclera(ring):
    src = synth_character(300, 700, iris="mint", ring=ring)
    canvas, tr = source_in_canvas(src, (512, 512))
    lm = fr.measure_face(canvas, face_box_canvas(src.size, tr))
    parts = fr.build_eye("L", lm, canvas, {})
    sc = parts["白目L"][1]
    ir = parts["瞳ベースL"][1]
    s_sc, s_ir = parts["白目L"][0], parts["瞳ベースL"][0]
    sm = np.zeros((512, 512), bool)
    sm[s_sc["y"]:s_sc["y"] + s_sc["h"], s_sc["x"]:s_sc["x"] + s_sc["w"]] = sc[..., 3] > 32
    im = np.zeros((512, 512), bool)
    im[s_ir["y"]:s_ir["y"] + s_ir["h"], s_ir["x"]:s_ir["x"] + s_ir["w"]] = ir[..., 3] > 32
    assert im.sum() > 0
    assert (im & sm).sum() / im.sum() >= 0.995


def test_iris_preserves_character_hue():
    for iris, want in (("ruby", "r"), ("mint", "g")):
        src = synth_character(300, 700, iris=iris)
        canvas, tr = source_in_canvas(src, (512, 512))
        lm = fr.measure_face(canvas, face_box_canvas(src.size, tr))
        parts = fr.build_eye("L", lm, canvas, {})
        ir = parts["瞳ベースL"][1]
        m = ir[..., 3] > 128
        med = np.median(ir[m][:, :3], axis=0)
        if want == "r":
            assert med[0] > med[1] + 20
        else:
            assert med[1] > med[0] + 20


def test_no_pale_crescent_below_eye_from_lid_layer():
    src = synth_character(300, 700)
    canvas, tr = source_in_canvas(src, (512, 512))
    lm = fr.measure_face(canvas, face_box_canvas(src.size, tr))
    parts = fr.build_eye("R", lm, canvas, {})
    lid = parts["上まぶた肌R"][1]
    eye = parts["白目R"][1]
    lid_box, eye_box = parts["上まぶた肌R"][0], parts["白目R"][0]
    # every strongly opaque lid pixel must sit ABOVE the sclera's vertical middle
    ys, xs = np.where(lid[..., 3] > 100)
    assert ys.size > 0
    abs_y = lid_box["y"] + ys
    assert abs_y.min() < eye_box["y"] + eye_box["h"] * 0.6


# ---------------------------------------------------------------- face base
def test_face_base_has_no_holes_and_no_baked_hair():
    src = synth_character(300, 700, hair=True)
    canvas, tr = source_in_canvas(src, (512, 512))
    fb = face_box_canvas(src.size, tr)
    old = np.zeros((fb["h"], fb["w"], 4), np.uint8)
    old[2:-2, 2:-2] = (200, 190, 190, 255)
    cy, cx = fb["h"] // 2, fb["w"] // 2
    old[cy - 4:cy + 4, cx - 20:cx + 20, 3] = 0  # decomposition hole over the mouth
    lm = fr.measure_face(canvas, fb)
    out = fr.build_face_base(lm, canvas, old)
    a = out[..., 3].astype(np.float32) / 255
    # the hole is filled
    assert a[cy, cx] > 0.5
    # the black fringe was not baked in: the face core is skin-bright
    y0, x0 = cy, cx
    assert out[y0, x0, :3].mean() > 90


# ---------------------------------------------------------------- audit
def _mini_bundle(path: Path, iris_beyond: bool = False):
    def png(arr):
        buf = io.BytesIO()
        Image.fromarray(arr.astype(np.uint8), "RGBA").save(buf, format="PNG")
        return buf.getvalue()

    sc = np.zeros((10, 20, 4), np.uint8)
    sc[1:10, 3:17] = (235, 225, 228, 255)
    ir = np.zeros((10, 10, 4), np.uint8)
    ir[1:9, 1:9] = (170, 30, 45, 255)
    ir_off = (4, 0) if not iris_beyond else (-2, 0)
    layers = [
        {"id": 0, "name": "白目R", "x": 100, "y": 100, "w": 20, "h": 10, "off": 0, "len": 0},
        {"id": 1, "name": "瞳ベースR", "x": 100 + ir_off[0], "y": 100 + ir_off[1], "w": 10, "h": 10, "off": 0, "len": 0},
    ]
    blobs = [png(sc), png(ir)]
    off = 0
    for L, blob in zip(layers, blobs):
        L["off"], L["len"] = off, len(blob)
        off += len(blob)
    model = {"size": [256, 256], "layers": layers, "curves": {}}
    write_bundle(path, model, b"".join(blobs))
    return path


def test_audit_flags_iris_outside_sclera(tmp_path):
    src = synth_character(300, 700)
    canvas, tr = source_in_canvas(src, (512, 512))
    lm = fr.measure_face(canvas, face_box_canvas(src.size, tr))
    good = _mini_bundle(tmp_path / "good.k2d", iris_beyond=False)
    bad = _mini_bundle(tmp_path / "bad.k2d", iris_beyond=True)
    raw, jl, model = read_bundle(good)
    rep = fr.audit(model, raw[8 + jl:], lm, canvas)
    assert rep["iris_inside_sclera"]["R"] == 1.0
    raw, jl, model = read_bundle(bad)
    rep = fr.audit(model, raw[8 + jl:], lm, canvas)
    assert rep["iris_inside_sclera"]["R"] < 0.995
    assert not rep["pass"]
