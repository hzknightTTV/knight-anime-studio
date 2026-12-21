"""Regression tests for semantic hair decontamination."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import hair_semantic_cut as hc  # noqa: E402


def _ctx(size=256):
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W]
    in_face = (xx > 70) & (xx < 180) & (yy > 60) & (yy < 200)
    skin = np.zeros((H, W), bool)
    skin[100:150, 90:160] = True  # a face-sized skin patch
    feat = np.zeros((H, W), bool)
    feat[110:130, 100:150] = True  # eyes
    lip = np.zeros((H, W), bool)
    lip[170:180, 110:140] = True
    return {"face_box": (70, 60, 180, 200), "in_face": in_face, "skin": skin,
            "feat": feat, "lip": lip, "cloth": [np.array([10, 10, 12], np.float32)]}


def _hair_tex(w=120, h=160):
    t = np.zeros((h, w, 4), np.uint8)
    t[..., :3] = (40, 36, 44)
    t[..., 3] = 255
    # skin patch inside the layer (contamination)
    t[20:70, 20:90, :3] = (220, 205, 208)
    t[100:110, 40:70, :3] = (185, 95, 105)  # lips
    return t


def test_back_hair_face_and_lips_are_cut():
    L = {"name": "後髪右束", "x": 60, "y": 40}
    tex = _hair_tex()
    out, st = hc.cut_hair_layer(tex, L, _ctx(), front=False)
    assert st["cut_px"] > 100
    # the skin blob is cut where the source proves skin, the hair is untouched
    assert st["cut_px"] > 100
    assert out[5, 5, 3] == 255
    assert st["skin_frac_after"] < 0.2


def test_front_hair_is_never_cut():
    L = {"name": "前髪", "x": 60, "y": 40}
    tex = _hair_tex()
    out, st = hc.cut_hair_layer(tex, L, _ctx(), front=True)
    assert st["cut_px"] == 0
    assert np.array_equal(out, tex)


def test_clean_layer_is_left_alone():
    L = {"name": "後頭部", "x": 60, "y": 40}
    tex = np.zeros((80, 80, 4), np.uint8)
    tex[..., :3] = (30, 28, 34)
    tex[..., 3] = 255
    out, st = hc.cut_hair_layer(tex, L, _ctx(), front=False)
    assert st.get("reason") == "clean"
    assert np.array_equal(out, tex)
