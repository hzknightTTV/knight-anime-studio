"""Side-by-side comparisons at every processing stage of a character.

Builds a labeled contact sheet from the artifacts in outputs/studio/<id>/:
  original art | matte (rgba) | decomposition reconstruction | rig rest render
and, when a .k2d exists, a 1:1 Forge diff-panel [Orig | Before | After | Heatmap].

Usage:
  python scripts/compare_stages.py --id knight_operator [--k2d path.k2d] --out sheet.png
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "studio"
FORGE = LAB / "forge-src" / "live2d-forge.exe"


def label_panel(im: Image.Image, text: str, height: int) -> Image.Image:
    im = im.convert("RGBA")
    w = int(im.width * height / im.height)
    im = im.resize((w, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (w, height + 26), (18, 18, 22, 255))
    canvas.alpha_composite(im, (0, 26))
    d = ImageDraw.Draw(canvas)
    d.text((6, 5), text, fill=(235, 235, 235, 255))
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--k2d", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=700)
    args = ap.parse_args()

    d = OUT / args.id
    panels = []
    stages = [
        ("original", d / "art.png"),
        ("matte", d / "rgba.png"),
        ("reconstruction", d / "full" / args.id / "reconstruction.png"),
    ]
    for name, p in stages:
        if p.exists():
            panels.append(label_panel(Image.open(p), name, args.height))
        else:
            print(f"[compare] missing {name}: {p}")
    if not panels:
        print("[compare] nothing to compare")
        return 1

    sheet = Image.new("RGBA", (sum(p.width for p in panels) + 8 * (len(panels) - 1),
                              panels[0].height), (10, 10, 12, 255))
    x = 0
    for p in panels:
        sheet.alpha_composite(p, (x, 0))
        x += p.width + 8
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out)
    print(f"[compare] sheet -> {out} ({sheet.width}x{sheet.height})")

    k2d = Path(args.k2d) if args.k2d else (d / f"{args.id}.k2d")
    if FORGE.exists() and k2d.exists() and (d / "art.png").exists():
        panel = out.with_name(out.stem + "_diffpanel.png")
        r = subprocess.run([str(FORGE), "diff-panel", "--before", str(d / "art.png"),
                            "--after", str(k2d), "--orig", str(d / "art.png"),
                            "--out", str(panel)])
        print(f"[compare] diff-panel rc={r.returncode} -> {panel if panel.exists() else 'n/a'}")
        return 0 if r.returncode == 0 else r.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
