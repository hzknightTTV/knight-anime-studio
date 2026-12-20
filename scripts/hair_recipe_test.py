"""Tests for registry-driven hair recipe selection and the adaptive prompt."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import hair_polish as hp  # noqa: E402


class _Ref:
    def __init__(self, med):
        self.med = np.asarray(med, np.float32)


def test_selection_prefers_dreamshaper_for_defective_hair():
    r = hp.select_hair_recipe({"detail_ratio": 0.5, "flat_frac": 0.3})
    assert r is not None and r["id"] == "hair.dreamshaper65.backstrand"
    assert r["params"]["denoise"] == 0.65
    assert r["params"]["model"] == "dreamshaper-lightning"


def test_selection_escalates_for_mid_defect():
    r = hp.select_hair_recipe({"detail_ratio": 0.8})
    assert r is not None and r["id"] == "hair.dreamshaper65.escalation"


def test_selection_keeps_procedural_when_healthy():
    r = hp.select_hair_recipe({"detail_ratio": 0.98})
    assert r is not None and r["id"] == "hair.procedural_only"
    assert not r["params"]


def test_prompt_adapts_to_silver_hair():
    prompt, negative = hp.hair_prompt(_Ref([142, 132, 128]))
    assert "silver white" in prompt
    assert "white patches" not in negative


def test_prompt_keeps_dark_default_for_dark_hair():
    prompt, negative = hp.hair_prompt(_Ref([33, 130, 126]))
    assert "black" in prompt
    assert "white patches" in negative


def test_condition_matching():
    assert hp._cond_match({"detail_ratio": {"lt": 0.75}}, {"detail_ratio": 0.5})
    assert not hp._cond_match({"detail_ratio": {"lt": 0.75}}, {"detail_ratio": 0.8})
    assert hp._cond_match({"any": True}, {})
    assert not hp._cond_match({"flat_frac": {"max": 0.05}}, {})
