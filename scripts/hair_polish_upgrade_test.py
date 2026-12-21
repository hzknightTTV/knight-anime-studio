"""Regression tests for hair_polish.py engineering upgrades."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import hair_polish as hp  # noqa: E402
import polish_core as pc  # noqa: E402


def _make_bimodal_hair_tex(h: int = 80, w: int = 80) -> np.ndarray:
    """Create a synthetic black-and-platinum hair texture (like Vesper)."""
    rng = np.random.default_rng(7)
    tex = np.zeros((h, w, 4), np.uint8)
    # Left half: dark/black hair with subtle strand variation
    tex[:, : w // 2, :3] = np.clip(28 + rng.normal(0, 8, (h, w // 2, 1)), 0, 255).astype(np.uint8)
    # Right half: platinum/near-white hair with subtle strand variation
    tex[:, w // 2 :, :3] = np.clip(225 + rng.normal(0, 8, (h, w - w // 2, 1)), 0, 255).astype(np.uint8)
    tex[..., 3] = 255
    return tex


def test_multimaterial_reference_and_contamination_preserves_platinum() -> None:
    tex = _make_bimodal_hair_tex()
    ref = hp.build_reference([tex])
    assert ref.materials is not None and len(ref.materials) >= 2
    assert ref.has_light_material() is True

    contam = hp.contamination_mask(tex, ref)
    # Platinum half must NOT be flagged as white contamination
    platinum_frac = contam[:, tex.shape[1] // 2 :].mean()
    assert platinum_frac < 0.05


def test_improved_handles_zero_metrics_without_or_bug() -> None:
    before = {"detail_defect": 4.0, "flat_frac_defect": 0.25, "material_w1": 20.0}
    after = {"detail_defect": 10.0, "flat_frac_defect": 0.0, "material_w1": 0.0}
    assert hp._improved(before, after) is True

    # Before having 0.0 flat_frac must not silently become 1.0
    before_clean = {"detail_defect": 4.0, "flat_frac_defect": 0.0, "material_w1": 10.0}
    after_worse_flat = {"detail_defect": 10.0, "flat_frac_defect": 0.15, "material_w1": 10.0}
    assert hp._improved(before_clean, after_worse_flat) is False


def test_score_penalizes_noise_overshoot_and_rewards_coherence() -> None:
    matched = {"detail_defect": 12.0, "detail_donor": 10.0, "flat_frac_defect": 0.0,
               "material_w1": 5.0, "coherence_defect": 0.8, "curvature": 0.05}
    noisy = {"detail_defect": 45.0, "detail_donor": 10.0, "flat_frac_defect": 0.0,
             "material_w1": 5.0, "coherence_defect": 0.1, "curvature": 0.4}
    assert hp._score(matched) > hp._score(noisy)


def test_bidirectional_lic_runs_on_curved_flow() -> None:
    h, w = 48, 48
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = np.arctan2(yy - h / 2, xx - w / 2) + np.pi / 2
    flow = {"dx": np.cos(theta), "dy": np.sin(theta)}
    sig = np.random.default_rng(1).normal(0, 1, (h, w)).astype(np.float32)
    mask = np.ones((h, w), bool)
    out = hp.lic(sig, flow, mask, length=12)
    assert out.shape == sig.shape
    assert np.isfinite(out).all()
    assert out.std() < sig.std()


def test_palette_match_full_blend_strength() -> None:
    tex = _make_bimodal_hair_tex(40, 40)
    mask = np.ones((40, 40), bool)
    ref_lab = pc.to_lab(tex[..., :3])[mask]
    noop = hp.palette_match_full(tex, ref_lab, mask, blend_strength=0.0)
    assert np.array_equal(noop, tex)
    blended = hp.palette_match_full(tex, ref_lab, mask, blend_strength=0.5)
    assert blended.shape == tex.shape
    assert np.isfinite(blended).all()
