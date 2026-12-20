"""Tests for universal component polishing (no GPU, no network)."""
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import component_polish as cp  # noqa: E402
import polish_core as pc  # noqa: E402


def textured_layer(size=192, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = 40 + 25 * (0.5 + 0.5 * np.sin(xx / 3.0 + np.sin(yy / 9.0)))
    rgb = np.stack([base, base * 0.8, base * 1.1], -1)
    rgb += rng.normal(0, 4, rgb.shape)
    return np.dstack([np.clip(rgb, 0, 255), np.full((size, size), 255)]).astype(np.uint8)


def test_classify():
    assert cp.classify("face.png") == "skin"
    assert cp.classify("irides.png") == "eye"
    assert cp.classify("mouth.png") == "mouth"
    assert cp.classify("topwear.png") == "cloth"
    assert cp.classify("back hair.png") == "hair"
    assert cp.classify("wings.png") == "generic"
    assert cp.classify("mystery.png") == "generic"


def test_alpha_hygiene_solidifies_translucent_face():
    img = textured_layer()
    img[..., 3] = 80
    out, info = cp._alpha_hygiene(img, "skin")
    assert info["solidified"] is True
    assert np.median(out[..., 3][out[..., 3] > 0]) == 255
    # cloth keeps its translucency (soft fabric edges are legitimate)
    out2, info2 = cp._alpha_hygiene(img, "cloth")
    assert not info2.get("solidified")


def test_alpha_hygiene_removes_dust():
    img = textured_layer()
    img[0:5, 0:5, 3] = 0
    img[2, 2, 3] = 200
    out, info = cp._alpha_hygiene(img, "cloth")
    assert out[2, 2, 3] == 0
    assert info["dust_px"] == 1


def test_decontaminate_edges_removes_white_fringe():
    img = textured_layer()
    img[:, :6, :3] = 250
    img[:, :6, 3] = 150
    out, info = cp._decontaminate_edges(img)
    assert info["edge_px"] > 0
    edge = img[..., 3] < 250
    assert out[..., :3][edge].mean() < img[..., :3][edge].mean() - 30
    assert np.array_equal(out[..., 3], img[..., 3])


def test_replace_foreign_pixels():
    img = textured_layer()
    img[80:110, 80:110, :3] = np.array([240, 210, 190], np.uint8)
    ref, _ = cp._own_reference(img, None)
    out, info = cp._replace_foreign(img, ref)
    assert info["foreign_px"] > 500
    foreign = np.zeros(img.shape[:2], bool)
    foreign[80:110, 80:110] = True
    before = pc.lab_distance(pc.to_lab(img[..., :3]), *pc.robust_stats(ref))[foreign].mean()
    after = pc.lab_distance(pc.to_lab(out[..., :3]), *pc.robust_stats(ref))[foreign].mean()
    assert after < before * 0.6


def test_detail_transfer_adds_structure():
    img = textured_layer()
    flat = np.zeros(img.shape[:2], bool)
    flat[60:150, 60:150] = True
    img[flat, :3] = 45
    out = cp._detail_transfer(img, flat, seed=2)
    before = pc.detail_stats(img[..., :3], flat)["detail_mean"]
    after = pc.detail_stats(out[..., :3], flat)["detail_mean"]
    assert after > before * 2
    # outside is untouched
    outside = ~cv2.dilate(flat.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    assert np.abs(out[..., :3].astype(float) - img[..., :3].astype(float))[outside].mean() < 1e-6


def test_polish_component_is_measured_and_deterministic():
    img = textured_layer(seed=3)
    img[70:120, 70:120, :3] = 200  # contamination
    out1, rep = cp.polish_component(img, "topwear.png")
    out2, _ = cp.polish_component(img, "topwear.png")
    assert rep["profile"] == "cloth"
    assert "before" in rep and "after" in rep
    assert rep["after"]["material_w1"] is not None
    assert np.array_equal(out1, out2)


def test_polish_component_preserves_alpha_silhouette():
    img = textured_layer(seed=4)
    out, _ = cp.polish_component(img, "face.png")
    assert np.array_equal(out[..., 3], img[..., 3])
