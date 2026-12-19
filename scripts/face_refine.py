"""Refine the character's face texture with SDXL evolution and apply it back.

Takes a refined face image from an evolve project (SDXL Base+Refiner img2img at
low noise - the working recipe is denoise 0.28, refiner share 0.3, 5GB VRAM,
~20s on the RTX 2060) and maps it back into the head decomposition:

  face_refined.png      the refined texture at head-layer resolution
  --apply               face.png RGB is replaced (alpha kept, .orig backup)

Usage:
  python scripts/face_refine.py --id knight_operator --project operator_face_evo \
      --node n008 --apply
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "studio"
EVOLVE = LAB / "outputs" / "evolve"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--node", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--expand", type=float, default=0.2, help="face bbox expansion")
    ap.add_argument("--layer", default="head.png",
                    help="face layer filename inside the head dir (See-through names vary: head.png is the painted face)")
    ap.add_argument("--extra", default="",
                    help="comma-separated extra face layer paths to refine (e.g. the full-body face)")
    args = ap.parse_args()

    d = OUT / args.id
    head = d / "head" / args.id
    tree = json.loads((EVOLVE / args.project / "tree.json").read_text(encoding="utf-8"))
    node = tree["nodes"].get(args.node)
    if not node or not node.get("image"):
        raise SystemExit(f"[face-refine] node {args.node} has no image")
    refined = Image.open(node["image"]).convert("RGB")

    targets = [head / args.layer] + [Path(x) for x in args.extra.split(",") if x.strip()]
    for face_p in targets:
        if not face_p.exists():
            print(f"[face-refine] skip missing {face_p}")
            continue
        out = refine_one(face_p, refined, args.expand)
        fp = d / f"face_refined_{face_p.parent.parent.name}_{face_p.stem.replace(' ', '_')}.png"
        Image.fromarray(out).save(fp)
        print(f"[face-refine] {fp}")
        if args.apply:
            orig = face_p.with_name(face_p.name + ".orig")
            if not orig.exists():
                orig.write_bytes(face_p.read_bytes())
            Image.fromarray(out).save(face_p)
            print(f"[face-refine] applied -> {face_p} (original kept at {orig.name})")


def refine_one(face_p: Path, refined: Image.Image, expand: float):
    face = np.array(Image.open(face_p).convert("RGBA"))
    H, W = face.shape[:2]
    ref_rgb = np.array(refined.resize((W, H), Image.Resampling.LANCZOS))

    a = face[:, :, 3]
    m = (a > 8).astype(np.uint8)
    m[:6, :] = 0; m[-6:, :] = 0; m[:, :6] = 0; m[:, -6:] = 0
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP],
                 stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT])
    ex, ey = int(w * expand), int(h * expand)
    x0, y0 = max(0, x - ex), max(0, y - ey)
    x1, y1 = min(W, x + w + ex), min(H, y + h + ey)

    out = face.copy()
    zone = np.zeros((H, W), bool)
    zone[y0:y1, x0:x1] = True
    take = zone & (a > 8)
    out[take, :3] = ref_rgb[take]
    print(f"[face-refine] {face_p.name} zone=({x0},{y0},{x1},{y1}) px={int(take.sum())}")
    return out


if __name__ == "__main__":
    main()
