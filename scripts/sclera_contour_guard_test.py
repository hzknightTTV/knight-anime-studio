"""Regression tests for scripts/sclera_contour_guard.py."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import sclera_contour_guard as scg  # noqa: E402


def test_lilith_and_vesper_v1_are_clean_noops(tmp_path: Path) -> None:
    """Guard must NOT alter already-valid Lilith V1 or Vesper V1 sclera layers."""
    for cid in ("lilith_v1_baseline", "vesper_v1_baseline"):
        src = LAB / "outputs" / "studio" / cid / f"{cid}.k2d"
        if not src.exists():
            continue
        aud = scg.audit_bundle(src)
        assert aud["available"] is True
        assert aud["needs_fix"] is False, f"{cid} unexpectedly flagged: {aud}"
        dst = tmp_path / f"{cid}.out.k2d"
        res = scg.apply_guard(src, dst)
        assert res["changed"] is False
        assert dst.read_bytes() == src.read_bytes()


def test_claymore_v1_oversized_overlapping_sclera_fixed(tmp_path: Path) -> None:
    """Guard must detect and fix Claymore V1's overlapping 80x49 sclera cleanly."""
    src = LAB / "outputs" / "studio" / "claymore_v1_baseline" / "claymore_v1_baseline.k2d"
    if not src.exists():
        return
    before = scg.audit_bundle(src)
    assert before["needs_fix"] is True
    assert before["sclera_gap_px"] < 0  # confirmed overlap in V1 extraction

    dst = tmp_path / "claymore_v1_sclera_fix.k2d"
    res = scg.apply_guard(src, dst)
    assert res["changed"] is True
    after = res["after"]
    assert after["needs_fix"] is False
    assert after["sclera_gap_px"] > 0
    assert after["R"]["w_over_ipd"] <= scg.MAX_W_OVER_IPD
    assert after["L"]["w_over_ipd"] <= scg.MAX_W_OVER_IPD
    assert after["R"]["h_over_iris_h"] <= scg.MAX_H_OVER_IRIS_H
    assert after["L"]["h_over_iris_h"] <= scg.MAX_H_OVER_IRIS_H
