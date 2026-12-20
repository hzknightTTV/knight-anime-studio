"""Tests for the flow-guided hair reconstruction engine (no GPU, no network)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import hair_polish as hp  # noqa: E402
import polish_core as pc  # noqa: E402


# ---------------------------------------------------------------- fixtures
def synthetic_hair(size=256, angle=0.0, curve=0.0, strand=3.0, seed=0):
    """Dark hair with sinusoidal strands following a (curved) direction."""
    rng = np.random.default_rng(seed)
    h, w = size, size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # flow angle varies with y when curve != 0
    theta = angle + curve * (yy - h / 2) / h
    # across-flow coordinate
    across = -np.sin(theta) * (xx - w / 2) + np.cos(theta) * (yy - h / 2)
    lines = 0.5 + 0.5 * np.sin(across * 2 * np.pi / (2 * strand) + rng.normal(0, 0.3))
    base = 18 + 30 * lines ** 3
    base += 8 * (yy / h)
    rgb = np.stack([base * 0.95, base * 0.9, base * 1.0], -1)
    alpha = np.full((h, w), 255, np.uint8)
    # soft silhouette
    alpha[:6] = alpha[-6:] = 0
    alpha[:, :6] = alpha[:, -6:] = 0
    return np.dstack([np.clip(rgb, 0, 255), alpha]).astype(np.uint8)


def flat_blob(img, box=(80, 90, 180, 200)):
    out = img.copy()
    x0, y0, x1, y1 = box
    out[y0:y1, x0:x1, :3] = np.array([46, 42, 48], np.uint8)
    return out


@pytest.fixture(scope="module")
def ref():
    textures = [synthetic_hair(seed=1), synthetic_hair(angle=0.5, curve=0.8, seed=2)]
    return hp.build_reference(textures)


# ---------------------------------------------------------------- reference
def test_reference_is_bounded(ref):
    assert ref.components == 2
    assert 1.5 <= ref.strand_width <= 12
    assert 24 <= ref.lic_length <= 120
    assert ref.detail > 0
    assert len(ref.palette) == 16
    assert ref.lab_all is not None and len(ref.lab_all) > 100
    assert ref.l_range[0] < ref.l_range[1]


def test_reference_adapts_to_strand_scale():
    fine = hp.build_reference([synthetic_hair(strand=1.5, seed=3)])
    coarse = hp.build_reference([synthetic_hair(strand=6.0, seed=4)])
    assert fine.strand_width <= coarse.strand_width * 1.5
    assert fine.lic_length >= 24 and coarse.lic_length <= 120


# ---------------------------------------------------------------- flow
def test_harmonic_orientation_continues_flow():
    size = 192
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # concentric arc flow: tangent of circles around (96, 240)
    true = np.arctan2(yy - 240, xx - 96).astype(np.float32) + np.pi / 2
    coh = np.ones_like(true)
    donor = np.zeros((size, size), bool)
    donor[:, :40] = True
    target = np.zeros((size, size), bool)
    target[:, 40:150] = True
    theta, c = hp.harmonic_orientation(true, coh, donor, target)
    diff = np.abs(np.angle(np.exp(1j * (theta - true))))
    assert np.median(diff[target]) < 0.35
    # smooth: no pi flips (double-angle representation)
    assert np.max(np.abs(np.diff(theta[target].reshape(size, -1), axis=1))) < 0.6


def test_infer_flow_follows_strands():
    img = synthetic_hair(size=256, angle=0.0, curve=0.6)
    ref = hp.build_reference([img])
    donor = pc.detail_map(img[..., :3].astype(np.float32)) > 4
    target = np.zeros(img.shape[:2], bool)
    target[60:200, 60:200] = True
    flow = hp.infer_flow(img[..., :3].astype(np.float32), donor, target, ref)
    assert flow["dx"].shape == target.shape
    assert np.isfinite(flow["theta"]).all()
    assert flow["curvature"] >= 0


# ---------------------------------------------------------------- defects
def test_detect_structural_defect_covers_flat_blob(ref):
    img = flat_blob(synthetic_hair(seed=5))
    m = hp.detect_structural_defect(img, ref)
    blob = np.zeros(img.shape[:2], bool)
    blob[90:200, 80:180] = True
    assert (m & blob).sum() / blob.sum() > 0.5
    # the good textured area is not swept in wholesale
    good = np.zeros(img.shape[:2], bool)
    good[20:70, 20:70] = True
    assert (m & good).sum() / good.sum() < 0.2


def test_contamination_mask_catches_white(ref):
    img = synthetic_hair(seed=6)
    img[100:130, 100:130, :3] = 245
    m = hp.contamination_mask(img, ref)
    assert m[110:120, 110:120].mean() > 0.5


def test_full_target_is_interior():
    img = synthetic_hair(seed=7)
    ref = hp.build_reference([img])
    t = hp.reconstruction_target(img, ref, "full-hybrid")
    alpha = img[..., 3] > 20
    assert t.sum() / alpha.sum() > 0.8
    assert not t[0].any() and not t[-1].any()


# ---------------------------------------------------------------- synthesis
def test_synthesize_restores_detail(ref):
    img = flat_blob(synthetic_hair(seed=8), box=(70, 70, 190, 210))
    target = hp.detect_structural_defect(img, ref)
    donor = (img[..., 3] > 20) & (pc.detail_map(img[..., :3].astype(np.float32)) > 5)
    flow = hp.infer_flow(img[..., :3].astype(np.float32), donor, target, ref)
    out = hp.synthesize(img, target, ref, flow, seed=1)
    before = pc.detail_stats(img[..., :3], target)["detail_mean"]
    after = pc.detail_stats(out[..., :3], target)["detail_mean"]
    assert after > before * 2.0
    assert pc.detail_stats(out[..., :3], target)["flat_frac"] < 0.25
    # alpha is untouched
    assert np.array_equal(out[..., 3], img[..., 3])


# ---------------------------------------------------------------- blending
def test_laplacian_blend_preserves_outside():
    a = synthetic_hair(seed=9)
    b = a.copy()
    b[100:180, 100:180, :3] = 200
    mask = np.zeros(a.shape[:2], bool)
    mask[90:190, 90:190] = True
    out = hp.laplacian_blend(a, b, mask)
    outside = ~cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    assert np.abs(out[..., :3].astype(float) - a[..., :3].astype(float))[outside].mean() < 1.0
    inside = np.zeros_like(mask)
    inside[120:160, 120:160] = True
    assert out[..., :3][inside].mean() > a[..., :3][inside].mean() + 20


# ---------------------------------------------------------------- metrics
def test_histogram_distance_detects_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(50, 8, 4000)
    assert pc.histogram_distance(a, a) < 1e-6
    assert pc.histogram_distance(a, a + 40) > pc.histogram_distance(a, a + 10) > 0


def test_consistency_report_flags_outlier():
    good = {"after": {"detail_defect": 10.0, "detail_donor": 12.0, "material_w1": 5.0}}
    rep = {"a": good, "b": good, "c": {"after": {"detail_defect": 10.0, "detail_donor": 12.0,
                                                 "material_w1": 20.0}}}
    out = hp.consistency_report(rep)
    assert out["pairwise_w1"]["a|b"] == 0.0
    assert out["pairwise_w1"]["a|c"] == 15.0
    assert out["detail_ratio_spread"] == 0.0


def test_evaluate_reports_worst_case():
    img = flat_blob(synthetic_hair(seed=10), box=(80, 80, 180, 200))
    ref = hp.build_reference([synthetic_hair(seed=11)])
    target = np.zeros(img.shape[:2], bool)
    target[80:200, 80:180] = True
    donor = (img[..., 3] > 20) & (pc.detail_map(img[..., :3].astype(np.float32)) > 5)
    ev = hp.evaluate(img, ref, target, donor)
    assert ev["p5_detail"] is not None and ev["p5_detail"] < ev["detail_defect"]
    assert ev["material_w1"] is not None


def test_deartifact_removes_white_sliver():
    img = synthetic_hair(seed=12)
    ref = hp.build_reference([synthetic_hair(seed=13)])
    dirty = img.copy()
    dirty[100:150, 200:206, :3] = 252
    region = np.zeros(img.shape[:2], bool)
    region[90:160, 190:216] = True
    clean, rep = hp.deartifact(dirty, ref, region=region)
    assert rep["removed_px"] >= 200
    sliver = np.zeros(img.shape[:2], bool)
    sliver[100:150, 200:206] = True
    d_before = pc.lab_distance(pc.to_lab(dirty[..., :3]), ref.med, ref.scale)[sliver].mean()
    d_after = pc.lab_distance(pc.to_lab(clean[..., :3]), ref.med, ref.scale)[sliver].mean()
    assert d_after < d_before * 0.5
    outside = ~region
    assert np.array_equal(clean[outside], dirty[outside])


def test_semantic_audit_detects_skin_patch():
    img = synthetic_hair(seed=14)
    ref = hp.build_reference([synthetic_hair(seed=15)])
    region = np.zeros(img.shape[:2], bool)
    region[80:120, 80:120] = True
    clean = hp.semantic_audit(img, ref, region)
    dirty = img.copy()
    dirty[80:120, 80:120, :3] = np.array([238, 206, 196], np.uint8)
    dirty_audit = hp.semantic_audit(dirty, ref, region)
    assert dirty_audit["skin_frac"] > clean["skin_frac"]
    assert hp.semantic_ok(clean, dirty_audit) is False
    assert hp.semantic_ok(clean, clean) is True


def test_score_penalises_foreign_semantics():
    m = {"detail_defect": 10.0, "flat_frac_defect": 0.0, "material_w1": 5.0}
    clean = {"skin_frac": 0.0, "off_palette_frac": 0.0}
    dirty = {"skin_frac": 0.5, "off_palette_frac": 0.4}
    assert hp._score(m, dirty) < hp._score(m, clean)
