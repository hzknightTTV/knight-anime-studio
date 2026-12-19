"""Cut a character out with rembg (u2net / isnet-anime) - reliable local matting.

Forge prep only punches holes; neural mattes are needed for painted anime
backgrounds. rembg ships u2net by default; `isnet-anime` is trained on anime.

Usage: python scripts/matte_rembg.py --input art.png --out rgba.png [--model isnet-anime]
"""
import argparse
from pathlib import Path

from PIL import Image
from rembg import new_session, remove


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="isnet-anime")
    ap.add_argument("--pad-square", type=int, default=0,
                    help="after matting, fit into an NxN white-padded square (pipeline-aligned)")
    args = ap.parse_args()

    im = Image.open(args.input).convert("RGBA")
    session = new_session(args.model)
    out = remove(im, session=session)
    if args.pad_square:
        n = args.pad_square
        fit = out.copy()
        fit.thumbnail((n, n), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (n, n), (255, 255, 255, 255))
        canvas.alpha_composite(fit, ((n - fit.width) // 2, (n - fit.height) // 2))
        out = canvas
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    import numpy as np
    a = np.asarray(out)[:, :, 3]
    print(f"[matte] {args.out} model={args.model} coverage={float((a > 24).mean()):.3f}")


if __name__ == "__main__":
    main()
