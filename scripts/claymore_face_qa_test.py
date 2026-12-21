"""Visual regression checks for Claymore's extracted face & eye layers."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import claymore_face_extract as cfe  # noqa: E402
from k2d_bundle import read_bundle  # noqa: E402


def test_claymore_live_bundle_face_and_eyes_qa():
    k2d = LAB / "outputs" / "studio" / "claymore" / "claymore.k2d"
    src_p = LAB / "outputs" / "studio" / "claymore" / "rgba.png"
    if not (k2d.exists() and src_p.exists()):
        return
    raw, jl, model = read_bundle(k2d)
    pay = raw[8 + jl :]
    src_2k = np.asarray(Image.open(src_p).convert("RGBA").resize((2048, 2048), Image.Resampling.LANCZOS))
    qa = cfe.run_visual_qa(model, pay, src_2k)
    assert qa["face_base_white_hair_frac"] < 0.02, qa
    assert qa["face_base_baked_dark_frac"] < 0.02, qa
    assert qa["anatomical_bounds_ok"] is True, qa
    assert qa["curves_sync_ok"] is True, qa
    assert qa["ipd_ok"] is True, qa
    assert qa["eye_corr_vs_source"] >= 0.865, qa
    assert qa["pass"] is True, qa
