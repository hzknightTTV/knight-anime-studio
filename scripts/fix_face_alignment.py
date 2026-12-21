"""Surgical facial layer alignment & back-hair width fixer.

Fixes exact measured layer misalignment defects against Celeste's proportions:
* Vesper: Shifts all left-eye layers (and curves) horizontally so both eyes sit
  symmetrically around the face/nose center (x = 1019.5).
* Lilith: Lifts 眉R/眉L above the upper sclera line (no eyebrows on eyeballs)
  and widens 後頭部 around her neck/shoulders to close vertical gaps.

Always preserves a timestamped pre_facealign_* backup and stages/promotes via
promotion_guard.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402
import promotion_guard as pg  # noqa: E402

OUT = LAB / "outputs" / "studio"

LEFT_EYE_LAYERS = {
    "白目L", "瞳ベースL", "瞳孔L", "ハイライト1L",
    "上まぶた肌L", "上まつ毛L", "下まつ毛L", "閉じ目L", "眉L",
}


def write_bundle_json(src: Path, model: dict, dst: Path) -> None:
    """Write a K2D bundle preserving the exact binary payload with updated JSON."""
    raw, jl, _ = read_bundle(src)
    payload = raw[8 + jl :]
    new_json = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header = raw[:4] + struct.pack("<I", len(new_json))
    dst.write_bytes(header + new_json + payload)


def fix_vesper(model: dict) -> list[str]:
    changes: list[str] = []
    # Face/nose center = 1019.5; 白目R center = 990.5 (-29), 白目L center = 1079.5 (+60)
    # Shift L-side eye layers left by 31 px so L center = 1048.5 (+29)
    dx = -31
    for L in model["layers"]:
        name = L.get("name", "")
        if name in LEFT_EYE_LAYERS:
            old_x = int(L["x"])
            L["x"] = old_x + dx
            changes.append(f"{name}: x {old_x} -> {L['x']}")
    return changes


def fix_lilith(model: dict) -> list[str]:
    changes: list[str] = []
    # Lift eyebrows above sclera top (y=86)
    for L in model["layers"]:
        name = L.get("name", "")
        if name in ("眉R", "眉L"):
            old_y = int(L["y"])
            L["y"] = max(0, old_y - 12)
            changes.append(f"{name}: y {old_y} -> {L['y']}")
        elif name == "後頭部":
            # Widen 後頭部 centered horizontally to close neck/shoulder gaps
            old_x, old_w = int(L["x"]), int(L["w"])
            cx = old_x + old_w / 2.0
            new_w = int(round(old_w * 1.48))
            new_x = int(round(cx - new_w / 2.0))
            L["x"] = new_x
            L["w"] = new_w
            changes.append(f"後頭部: x={old_x},w={old_w} -> x={new_x},w={new_w}")
    return changes


def run(cid: str, promote: bool = False) -> dict:
    k2d = OUT / cid / f"{cid}.k2d"
    _, _, model = read_bundle(k2d)
    if cid == "vesper":
        changes = fix_vesper(model)
    elif cid == "lilith":
        changes = fix_lilith(model)
    else:
        return {"cid": cid, "changes": []}

    stage_dir = OUT / cid / "candidates" / "face_align"
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp_k2d = stage_dir / f"{cid}.tmp.k2d"
    write_bundle_json(k2d, model, tmp_k2d)
    meta = pg.stage_candidate(cid, "face_align", tmp_k2d, metadata={"changes": changes})
    if tmp_k2d.exists():
        tmp_k2d.unlink()

    res = {"cid": cid, "sha10": meta["sha10"], "changes": changes}
    if promote:
        prom = pg.promote_candidate(cid, "face_align", approve_sha=meta["sha10"])
        res["promoted"] = True
        res["backup"] = prom["backup_bundle"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--promote", action="store_true")
    args = ap.parse_args()
    for cid in ("vesper", "lilith"):
        print(json.dumps(run(cid, promote=args.promote), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
