"""Generalized semantic alpha & layer-integrity audit across all characters.

Inspired by Krita Split Alpha (RGB/Alpha separation) and Live2D material-separation
QA: detects comb/scanline tears, enclosed hairline alpha cracks, detached stray
fragments, and excessive semi-transparent pixels inside major structural layers.

Usage:
  python scripts/semantic_alpha_audit.py --all
  python scripts/semantic_alpha_audit.py --id knight_operator_v4
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
STAGE = LAB / "forge-src" / "stage"
CHECK_LAYERS = ("輪郭ベース", "上衣", "下装", "前髪", "後頭部", "後髪右束", "後髪左束")


def audit_layer_alpha(rgba: np.ndarray) -> dict:
    a = rgba[..., 3]
    h, w = a.shape[:2]
    nz = a > 18
    nz_px = int(nz.sum())
    if nz_px < 40:
        return {"nz_px": nz_px, "semi_frac": 0.0, "enclosed_cracks_px": 0, "stray_px": 0, "comb_rows": 0}

    semi_px = int(((a > 18) & (a < 245)).sum())
    # Connected-component stray fragment detection (< 60 px detached islands)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(nz.astype(np.uint8), 8)
    stray_px = sum(int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n) if int(st[i, cv2.CC_STAT_AREA]) < 60)

    # Enclosed hairline cracks inside solid mask
    solid = (a > 180).astype(np.uint8)
    closed = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cracks_px = int(((closed > 0) & (solid == 0)).sum())

    # Scanline / comb tear detector: sudden >38px single-row width spikes vs median of neighbors
    widths = np.array([int((row > 180).sum()) for row in a], dtype=np.float32)
    comb_rows = 0
    for r in range(2, h - 2):
        nbr = np.median(np.concatenate([widths[r - 2 : r], widths[r + 1 : r + 3]]))
        if widths[r] > 20 and nbr > 20 and abs(widths[r] - nbr) > 48:
            comb_rows += 1

    return {
        "nz_px": nz_px,
        "semi_frac": round(semi_px / max(1, nz_px), 4),
        "enclosed_cracks_px": cracks_px,
        "stray_px": stray_px,
        "comb_rows": comb_rows,
    }


def audit_character(cid: str) -> dict:
    p = OUT / cid / f"{cid}.k2d"
    if not p.exists():
        p = STAGE / f"{cid}.k2d"
    raw, jl, model = read_bundle(p)
    pay = raw[8 + jl :]
    by = {L["name"]: L for L in model.get("layers", [])}
    results = {}
    warnings = []
    for nm in CHECK_LAYERS:
        L = by.get(nm)
        if not L:
            continue
        arr = np.asarray(Image.open(io.BytesIO(pay[L["off"] : L["off"] + L["len"]])).convert("RGBA"))
        st = audit_layer_alpha(arr)
        results[nm] = st
        if st["comb_rows"] > 0:
            warnings.append(f"{nm}: {st['comb_rows']} comb/scanline spike row(s)")
        if st["stray_px"] > 200:
            warnings.append(f"{nm}: {st['stray_px']}px detached stray fragments")
    report = {"schema": "knight_semantic_alpha_audit/1", "id": cid, "layers": results, "warnings": warnings}
    sheets = OUT / cid / "sheets"
    if sheets.parent.exists():
        sheets.mkdir(parents=True, exist_ok=True)
        (sheets / "alpha_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        cids = [e["id"] for e in json.loads((STAGE / "manifest.json").read_text(encoding="utf-8"))]
    elif args.id:
        cids = [args.id]
    else:
        ap.error("Specify --id or --all")
    for cid in cids:
        rep = audit_character(cid)
        low = rep["layers"].get("下装") or {}
        print(
            f"[alpha] {cid:20} warns={len(rep['warnings'])} "
            f"下装(comb={low.get('comb_rows',0)}, crack={low.get('enclosed_cracks_px',0)}, stray={low.get('stray_px',0)})"
        )
        for w in rep["warnings"]:
            print(f"    WARN: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
