"""Cumulative visual regression benchmarks for rigged characters.

Every character's rest composite (render_k2d, the same compositing the stage
does at rest) is compared against its own source artwork and against a stored
baseline. A candidate that gets visually worse than a previous success is
rejected, so pipeline changes cannot silently regress a character while unit
tests stay green.

Metrics per character (full canvas, source resized to the bundle size):
  - silhouette IoU between source alpha and render alpha;
  - per region (face / torso / legs, split of the character bbox):
    coverage = how much of the source region the render covers,
    mae      = mean |source - render| RGB on the overlap.

Usage:
  python scripts/visual_regression.py --all                 # report + gate
  python scripts/visual_regression.py --id knight_operator_v5
  python scripts/visual_regression.py --id knight_operator_v4 --accept
  python scripts/visual_regression.py --all --gate --json

Baselines live in reports/visual-baselines.json (tracked). Accept a baseline
only for a candidate that was visually reviewed - the numbers cannot judge art.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from render_k2d import render_bundle  # noqa: E402

LAB = SCRIPTS.parent
STUDIO = LAB / "studio"
OUT = LAB / "outputs" / "studio"
BASELINES = LAB / "reports" / "visual-baselines.json"

# vertical splits of the character bounding box
REGIONS = [("face", 0.0, 0.22), ("torso", 0.22, 0.55), ("legs", 0.55, 1.0)]
TOLERANCE = {"iou": 0.01, "coverage": 0.05, "mae_rel": 0.25}


def source_image(cid: str) -> Path | None:
    for name in ("rgba.png", "art.png"):
        p = OUT / cid / name
        if p.exists():
            return p
    return None


def character_metrics(cid: str) -> dict | None:
    mp = STUDIO / cid / "character.json"
    if not mp.exists():
        return None
    m = json.loads(mp.read_text(encoding="utf-8"))
    k2d = (m.get("rig") or {}).get("k2d")
    src_p = source_image(cid)
    if not k2d or not src_p or not Path(k2d).exists():
        return None
    canvas, model, _ = render_bundle(Path(k2d))
    W, H = model.get("size") or [2048, 2048]
    src = np.asarray(Image.open(src_p).convert("RGBA").resize((W, H), Image.Resampling.LANCZOS),
                     dtype=np.float32)
    rend = canvas * 255.0
    sa = src[..., 3] > 20
    ra = rend[..., 3] > 20
    union = int((sa | ra).sum())
    iou = float((sa & ra).sum() / union) if union else 0.0
    ys, _ = np.where(sa | ra)
    y0, y1 = (int(ys.min()), int(ys.max())) if len(ys) else (0, H - 1)
    ch = max(1, y1 - y0)
    regions = {}
    for name, f0, f1 in REGIONS:
        ry0, ry1 = int(y0 + ch * f0), int(y0 + ch * f1)
        sm, rm = sa[ry0:ry1], ra[ry0:ry1]
        coverage = float((rm & sm).sum() / max(1, int(sm.sum())))
        both = sm & rm
        s_rgb = src[ry0:ry1, :, :3]
        r_rgb = rend[ry0:ry1, :, :3]
        mae = (float(np.abs(s_rgb[both] - r_rgb[both]).mean())
               if both.sum() else 255.0)
        regions[name] = {"coverage": round(coverage, 4), "mae": round(mae, 2)}
    return {"k2d_sha": (m.get("rig") or {}).get("sha256"),
            "source_sha": (m.get("prep") or {}).get("sha256"),
            "iou": round(iou, 4), "regions": regions}


def floor_problems(cur: dict, floors: dict | None) -> list:
    """Problems against the V3-derived acceptance floors (empty = at/above benchmark).

    Floors are absolute quality bars derived from the strongest proven rig
    (knight_operator_v3, see reports/visual-baselines.json).  They apply even
    when a character's own stored baseline is defective, so a known-bad rig
    can never lower the bar for its own replacement.
    Floors schema: {"iou_min": float, "regions": {name: {"coverage_min": float,
    "mae_max": float}}}.
    """
    problems = []
    if not floors:
        return problems
    if cur["iou"] < float(floors.get("iou_min", 0)):
        problems.append(f"FLOOR silhouette IoU {cur['iou']} < {floors['iou_min']}")
    for name, r in cur["regions"].items():
        f = (floors.get("regions") or {}).get(name)
        if not f:
            continue
        if "coverage_min" in f and r["coverage"] < float(f["coverage_min"]):
            problems.append(f"FLOOR {name} coverage {r['coverage']} < {f['coverage_min']}")
        if "mae_max" in f and r["mae"] > float(f["mae_max"]):
            problems.append(f"FLOOR {name} color MAE {r['mae']} > {f['mae_max']}")
    return problems


def compare(cur: dict, base: dict | None, floors: dict | None = None) -> list:
    """Regression problems of cur against a stored baseline (empty = no regression).

    A baseline marked ``status: defective`` is NOT used as the bar: its numbers
    describe a known-bad rig (V4 missing thighs, V5 corrupted face), so only the
    floors judge its replacement.  Floors are always checked when given.
    """
    problems = floor_problems(cur, floors)
    if base is None or base.get("status") == "defective":
        return problems
    if cur["iou"] < float(base.get("iou", 0)) - TOLERANCE["iou"]:
        problems.append(f"silhouette IoU {cur['iou']} < baseline {base['iou']}")
    for name, r in cur["regions"].items():
        b = (base.get("regions") or {}).get(name)
        if not b:
            continue
        if r["coverage"] < float(b["coverage"]) - TOLERANCE["coverage"]:
            problems.append(f"{name} coverage {r['coverage']} < baseline {b['coverage']}")
        if r["mae"] > float(b["mae"]) * (1 + TOLERANCE["mae_rel"]) + 2:
            problems.append(f"{name} color MAE {r['mae']} > baseline {b['mae']} "
                            f"(+{TOLERANCE['mae_rel']:.0%})")
    return problems


def can_accept(cur: dict, base: dict | None, floors: dict | None = None,
               force: bool = False) -> tuple:
    """(allowed, reasons) for storing `cur` as a new baseline.

    Defective outputs must never become accepted baselines: acceptance is
    refused when the candidate fails the floors or regresses against an
    accepted baseline, unless explicitly forced (reviewed visual check).
    """
    if force:
        return True, []
    reasons = compare(cur, base, floors=floors)
    # a candidate no worse than a defective baseline but still below floors is
    # still not acceptable - the floor problems already carry that verdict
    return (not reasons), reasons


def load_baselines() -> dict:
    if BASELINES.exists():
        return json.loads(BASELINES.read_text(encoding="utf-8"))
    return {"characters": {}}


def save_baselines(doc: dict) -> None:
    BASELINES.parent.mkdir(parents=True, exist_ok=True)
    BASELINES.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--accept", action="store_true", help="store the measured values as the new baseline")
    ap.add_argument("--force-reviewed", action="store_true",
                    help="accept even when floors/regression fail (requires a human visual review)")
    ap.add_argument("--gate", action="store_true", help="exit 1 on any regression")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    ids = a.id or ([p.parent.name for p in sorted(STUDIO.glob("*/character.json"))] if a.all else [])
    if not ids:
        ap.error("pass --id <id> (repeatable) or --all")
    baselines = load_baselines()
    floors = baselines.get("floors")
    report = {"floors": floors}
    regressed = []
    accept_refused = []
    for cid in ids:
        cur = character_metrics(cid)
        if cur is None:
            print(f"[visual] {cid}: no rigged bundle + source, skipped")
            continue
        base = baselines["characters"].get(cid)
        problems = compare(cur, base, floors=floors)
        report[cid] = {"current": cur, "baseline": base, "regressions": problems}
        if problems:
            regressed.append(cid)
        if a.accept:
            ok, reasons = can_accept(cur, base, floors, force=a.force_reviewed)
            if ok:
                baselines["characters"][cid] = {**cur, "status": "accepted"}
            else:
                accept_refused.append(cid)
                print(f"[visual] {cid}: baseline accept REFUSED (defective candidates "
                      f"never become baselines): {reasons}", flush=True)
        if not a.json:
            face = cur["regions"]["face"]
            flag = "REGRESSED" if problems else ("baseline" if base else "new")
            print(f"[visual] {cid:20s} iou={cur['iou']:.4f} face(cov={face['coverage']:.3f} "
                  f"mae={face['mae']:.1f}) {flag}")
            for p in problems:
                print(f"         - {p}")
    if a.accept and not accept_refused:
        save_baselines(baselines)
        print(f"[visual] baselines updated: {BASELINES}")
    elif a.accept:
        print(f"[visual] no baselines written (refused: {accept_refused})")
    if a.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    if a.accept and accept_refused:
        return 2
    if a.gate and regressed:
        print(f"[visual] GATE FAILED: {regressed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
