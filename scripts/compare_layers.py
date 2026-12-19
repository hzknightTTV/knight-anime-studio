"""Compare two decomposed layer directories (A/B of a decomposition change).

For every PNG present in both dirs: alpha-mask IoU, RGB MAE inside the union
mask, and alpha MAE. Reports missing/extra files and a per-tag table plus a
summary, and exits 1 when any shared layer's alpha IoU drops below --min-iou.

Usage:
  python scripts/compare_layers.py --a outputs/bench/base/r2/full/<id> \
      --b outputs/bench/opt/r2/full/<id> [--min-iou 0.98] [--json-out cmp.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGBA"), dtype=np.float32)


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    ma = a[..., 3] > 30
    mb = b[..., 3] > 30
    inter = np.logical_and(ma, mb).sum()
    union = np.logical_or(ma, mb).sum()
    iou = float(inter / union) if union else 1.0
    m = np.logical_or(ma, mb)
    rgb_mae = float(np.abs(a[..., :3] - b[..., :3])[m].mean()) if m.any() else 0.0
    alpha_mae = float(np.abs(a[..., 3] - b[..., 3]).mean())
    return {"alpha_iou": round(iou, 4), "rgb_mae": round(rgb_mae, 2),
            "alpha_mae": round(alpha_mae, 2), "px_a": int(ma.sum()), "px_b": int(mb.sum())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--min-iou", type=float, default=0.98)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    da, db = Path(args.a), Path(args.b)
    names_a = {p.name for p in da.glob("*.png")}
    names_b = {p.name for p in db.glob("*.png")}
    shared = sorted(names_a & names_b)
    rows = {}
    fails = []
    for name in shared:
        r = compare(load(da / name), load(db / name))
        rows[name] = r
        if r.get("alpha_iou", 1.0) < args.min_iou:
            fails.append(name)
    summary = {"a": str(da), "b": str(db), "shared": len(shared),
               "only_a": sorted(names_a - names_b), "only_b": sorted(names_b - names_a),
               "min_iou": min((r.get("alpha_iou", 1) for r in rows.values()), default=1.0),
               "mean_iou": round(float(np.mean([r.get("alpha_iou", 1) for r in rows.values()])), 4) if rows else 1.0,
               "fails": fails, "layers": rows}
    print(f"shared={summary['shared']} only_a={len(summary['only_a'])} only_b={len(summary['only_b'])} "
          f"min_iou={summary['min_iou']:.4f} mean_iou={summary['mean_iou']:.4f}")
    for name in shared:
        r = rows[name]
        if "alpha_iou" in r:
            print(f"  {name:16} IoU {r['alpha_iou']:.4f}  rgb_MAE {r['rgb_mae']:6.2f}  "
                  f"px {r['px_a']:6d}/{r['px_b']:6d}")
    if summary["only_a"]:
        print("only in A:", summary["only_a"])
    if summary["only_b"]:
        print("only in B:", summary["only_b"])
    if fails:
        print(f"FAIL: alpha IoU below {args.min_iou}: {fails}")
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
