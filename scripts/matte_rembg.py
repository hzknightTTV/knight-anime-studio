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
    ap.add_argument("--defringe", action="store_true",
                    help="decontaminate edge colors: semi-transparent pixels take the "
                         "nearest fully-opaque color so white background never bleeds "
                         "into hair/armor edges")
    args = ap.parse_args()

    im = Image.open(args.input).convert("RGBA")
    session = new_session(args.model)
    out = remove(im, session=session)
    if args.defringe:
        import cv2
        import numpy as np
        a = np.array(out)  # writable copy (np.asarray of a PIL image is read-only)
        alpha = a[:, :, 3]
        edge = (alpha > 0) & (alpha < 250)
        opaque = alpha >= 250
        rgb = a[:, :, :3].astype(np.float32)
        ocol = rgb.copy()
        omask = opaque.astype(np.uint8)
        for _ in range(6):  # spread opaque color into the edge band
            dil = cv2.dilate(ocol, np.ones((3, 3), np.uint8))
            dmask = cv2.dilate(omask, np.ones((3, 3), np.uint8))
            grow = (dmask > 0) & (omask == 0)
            ocol[grow] = dil[grow]
            omask = np.maximum(omask, grow.astype(np.uint8))
        rgb[edge] = ocol[edge]
        a[:, :, :3] = rgb.clip(0, 255).astype(np.uint8)
        out = Image.fromarray(a)
        print(f"[matte] defringed {int(edge.sum())} edge pixels")
    if args.pad_square:
        n = args.pad_square
        fit = out.copy()
        fit.thumbnail((n, n), Image.Resampling.LANCZOS)
        # transparent padding: keep the true matte alpha (an opaque white square
        # destroys alpha fidelity for --orig checks and downstream compositing)
        canvas = Image.new("RGBA", (n, n), (0, 0, 0, 0))
        canvas.alpha_composite(fit, ((n - fit.width) // 2, (n - fit.height) // 2))
        out = canvas
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    import numpy as np
    a = np.asarray(out)[:, :, 3]
    print(f"[matte] {args.out} model={args.model} coverage={float((a > 24).mean()):.3f}")


if __name__ == "__main__":
    main()
