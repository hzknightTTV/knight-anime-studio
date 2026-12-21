"""Regression tests for scripts/promotion_guard.py."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import promotion_guard as pg  # noqa: E402


def test_blocks_unapproved_promotion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pg, "OUT", tmp_path)
    monkeypatch.delenv("KNIGHT_APPROVE_PROMOTE", raising=False)

    char_dir = tmp_path / "vesper"
    char_dir.mkdir(parents=True)
    active = char_dir / "vesper.k2d"
    active.write_bytes(b"active-v1")

    cand_src = tmp_path / "built.k2d"
    cand_src.write_bytes(b"candidate-v2")
    meta = pg.stage_candidate("vesper", "r1", cand_src, metadata={"note": "test"})
    assert meta["approved"] is False

    with pytest.raises(pg.PromotionBlockedError):
        pg.promote_candidate("vesper", "r1")

    # Active bundle must remain untouched
    assert active.read_bytes() == b"active-v1"


def test_allows_sha_matched_approval_and_creates_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pg, "OUT", tmp_path)
    monkeypatch.delenv("KNIGHT_APPROVE_PROMOTE", raising=False)

    char_dir = tmp_path / "vesper"
    char_dir.mkdir(parents=True)
    active = char_dir / "vesper.k2d"
    active.write_bytes(b"active-v1")

    cand_src = tmp_path / "built.k2d"
    cand_src.write_bytes(b"candidate-v2")
    meta = pg.stage_candidate("vesper", "r2", cand_src)

    with pytest.raises(pg.PromotionBlockedError):
        pg.promote_candidate("vesper", "r2", approve_sha="0000000000")

    res = pg.promote_candidate("vesper", "r2", approve_sha=meta["sha10"])
    assert active.read_bytes() == b"candidate-v2"
    backup = Path(res["backup_bundle"])
    assert backup.exists()
    assert backup.read_bytes() == b"active-v1"
