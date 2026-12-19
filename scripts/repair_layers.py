"""Repair decomposed layer colors from the original artwork, across whole dirs.

Runs recolor_layer_from_source.py on every color layer of a decomposition:
- skips depth maps, source copies and the reconstruction composite,
- head layers are mapped through the recorded head crop box (head_crop_meta.json),
- originals are kept as <name>.orig on first run,
- layers whose visible fraction is tiny are left alone (nothing to fix).

Usage:
  python scripts/repair_layers.py --source outputs/studio/<id>/rgba.png \
    --full outputs/studio/<id>/full/<id> --head outputs/studio/<id>/head/<id> [--dry-run]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SKIP = {"reconstruction.png", "src_img.png", "src_head.png"}
PY = Path(__file__).resolve().parents[1] / "env-seethrough" / "Scripts" / "python.exe"
TOOL = Path(__file__).resolve().parent / "recolor_layer_from_source.py"


def head_crop_box(head_dir: Path):
    meta = head_dir / "head_crop_meta.json"
    if not meta.exists():
        return None
    return ",".join(str(int(v)) for v in json.loads(meta.read_text())["box"])


def visible_fraction(layer: Path, source: np.ndarray, crop: str | None) -> float:
    la = np.asarray(Image.open(layer).convert("RGBA"))[:, :, 3] > 8
    if la.sum() == 0:
        return 0.0
    src = source
    if crop:
        x0, y0, x1, y1 = [int(v) for v in crop.split(",")]
        src = src[y0:y1, x0:x1]
    if src.shape[:2] != la.shape:
        import cv2
        src = cv2.resize(src, (la.shape[1], la.shape[0]), interpolation=cv2.INTER_AREA)
    sa = src[:, :, 3] > 8
    return float((la & sa).sum() / la.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--head", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-visible", type=float, default=0.05)
    args = ap.parse_args()

    source = np.asarray(Image.open(args.source).convert("RGBA"))
    jobs = []
    for label, d, crop in (("full", Path(args.full), None),
                          ("head", Path(args.head) if args.head else None,
                           head_crop_box(Path(args.head)) if args.head else None)):
        if not d or not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            if p.name in SKIP or p.name.endswith("_depth.png") or p.name.endswith(".orig"):
                continue
            vf = visible_fraction(p, source, crop)
            if vf >= args.min_visible:
                jobs.append((label, p, crop, vf))

    for label, p, crop, vf in jobs:
        print(f"[repair] {label} {p.name} visible={vf:.2f}"
              + (" (dry-run)" if args.dry_run else ""), flush=True)
        if args.dry_run:
            continue
        orig = p.with_name(p.name + ".orig")
        if not orig.exists():
            orig.write_bytes(p.read_bytes())
        cmd = [str(PY), str(TOOL), "--layer", str(p), "--source", args.source]
        if crop:
            cmd += ["--crop", crop]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[repair] FAILED {p.name}: {(r.stderr or r.stdout)[-300:]}", flush=True)
    print(f"[repair] {len(jobs)} layer(s) processed")


if __name__ == "__main__":
    sys.exit(main())
