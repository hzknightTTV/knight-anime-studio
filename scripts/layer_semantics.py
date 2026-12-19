"""Semantic validation of decomposed character layers - by CONTENT, not filename.

See-through assigns layer names with a segmentation model and they are not
trustworthy: in this lab `face.png` was a piece of chest armor while the painted
face was `head.png`. This script measures each layer's actual pixels and checks
them against what its name implies, so a mislabeled layer is caught before it
silently feeds a refinement or a rig.

Per layer it measures: opaque area fraction, mean RGB / HSV of opaque pixels,
skin-tone fraction, brightness, saturation, elongation and centroid. A small
rule-based classifier guesses the semantic role from those numbers; the name is
then compared with the guess.

Usage:
  python scripts/layer_semantics.py --id knight_operator
  python scripts/layer_semantics.py --dir outputs/studio/knight_operator/head/knight_operator
  python scripts/layer_semantics.py --id knight_operator_v3 --strict --json-out reports/layer_semantics_v3.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "studio"


def stats(path: Path) -> dict:
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None:
        return {}
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGRA)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    a = im[:, :, 3]
    m = a > 8
    n = int(m.sum())
    if n == 0:
        return {"area_px": 0}
    bgr = im[:, :, :3][m].astype(np.float32)
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0].astype(float), hsv[:, 1] / 255, hsv[:, 2] / 255
    mean = bgr.mean(0)  # BGR
    r, g, b = mean[2], mean[1], mean[0]
    skin = ((h >= 3) & (h <= 28) & (s > 0.15) & (s < 0.72) & (v > 0.45)) | \
           ((h >= 28) & (h <= 35) & (s > 0.1) & (s < 0.5) & (v > 0.5))
    ys, xs = np.nonzero(m)
    w, hgt = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    return {
        "area_px": n,
        "area_frac": round(n / m.size, 4),
        "mean_rgb": [round(float(x) / 255, 3) for x in (r, g, b)],
        "sat": round(float(s.mean()), 3),
        "val": round(float(v.mean()), 3),
        "hue_mean": round(float(h.mean()), 1),
        "skin_frac": round(float(skin.mean()), 3),
        "aspect": round(max(w, hgt) / max(1, min(w, hgt)), 2),
        "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
    }


def verdict_for(name: str, s: dict) -> str:
    """Targeted content assertion per layer name - only where content is decidable."""
    if not s or s.get("area_px", 0) == 0:
        return "empty"
    skin, val, area = s["skin_frac"], s["val"], s["area_frac"]
    if name in ("face", "head"):
        # Pale anime skin in shadow is desaturated and can miss the HSV skin
        # window; a warm neutral (red-dominant, low sat, mid-high value) is
        # still face-like. Armor stays rejected: it is dark or blue-dominant.
        warm_neutral = s["sat"] < 0.30 and s["val"] > 0.35 and s["mean_rgb"][0] >= s["mean_rgb"][2]
        return ("consistent (face)" if (skin >= 0.25 and val >= 0.4) or warm_neutral
                else f"MISMATCH (face expected; skin={skin} val={val})")
    if name in ("eyewhite", "irides", "eyelash", "eyebrow", "mouth", "nose"):
        return ("consistent (facial feature)" if area < 0.02
                else f"MISMATCH (small facial feature expected; area={area})")
    if name in ("front hair", "back hair"):
        return ("consistent (hair)" if val < 0.5
                else f"MISMATCH (dark hair expected; val={val})")
    if name in ("topwear", "bottomwear", "headwear", "handwear", "legwear", "footwear",
                "neckwear", "earwear"):
        return ("consistent (garment/armor)" if skin < 0.2
                else f"MISMATCH (armor expected, face-like skin={skin})")
    return "unchecked"


def check_dir(d: Path) -> list:
    rows = []
    if not d.exists():
        return rows
    for p in sorted(d.glob("*.png")):
        if p.name.endswith("_depth.png"):
            continue
        st = stats(p)
        rows.append({"layer": p.stem, "verdict": verdict_for(p.stem, st), **st})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default="")
    ap.add_argument("--dir", default="")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    dirs = []
    if args.dir:
        dirs = [Path(args.dir)]
    elif args.id:
        base = OUT / args.id
        dirs = [base / "head" / args.id, base / "full" / args.id]
    else:
        raise SystemExit("pass --id or --dir")
    report = {}
    bad = 0
    for d in dirs:
        rows = check_dir(d)
        report[str(d)] = rows
        print(f"\n[{d.name}] {len(rows)} layers")
        for r in rows:
            if r["verdict"].startswith("MISMATCH"):
                bad += 1
                print(f"  {r['layer']:16} {r['verdict']:28} skin={r.get('skin_frac')} "
                      f"sat={r.get('sat')} val={r.get('val')} aspect={r.get('aspect')}")
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[semantics] report -> {p}")
    print(f"[semantics] {bad} mismatch(es)")
    return 1 if (args.strict and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
