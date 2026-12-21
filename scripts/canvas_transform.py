"""One coordinate system for source artwork, alpha mattes, layers and rigs.

Every stage that maps the original character artwork onto a square model canvas
must use the SAME aspect-preserving transform: LANCZOS thumbnail, centred, on a
transparent canvas.  Stretching a tall character into a square shifts every
landmark and has poisoned facial QA before (see workflows/failed_approaches.json:
"square-stretch QA normalization").  This module is the single implementation.

Usage:
    from canvas_transform import source_in_canvas, canvas_to_source
    canvas, tr = source_in_canvas(Image.open(path), (1024, 1024))
"""
from __future__ import annotations

from PIL import Image


def source_in_canvas(src: Image.Image, size: tuple[int, int]) -> tuple[Image.Image, dict]:
    """Aspect-preserving fit of the source artwork into the model canvas.

    Returns (canvas RGBA, transform).  The transform is
    ``canvas_xy = source_xy * scale + (ox, oy)``; the inverse is
    :func:`canvas_to_source`.
    """
    W, H = size
    s = min(W / src.width, H / src.height)
    nw, nh = max(1, round(src.width * s)), max(1, round(src.height * s))
    im = src.convert("RGBA").resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ox, oy = (W - nw) // 2, (H - nh) // 2
    canvas.alpha_composite(im, (ox, oy))
    return canvas, {"scale": s, "ox": ox, "oy": oy, "src_size": list(src.size),
                    "fit_size": [nw, nh], "canvas": [W, H]}


def canvas_to_source(x: float, y: float, tr: dict) -> tuple[float, float]:
    """Inverse of :func:`source_in_canvas`."""
    return (x - tr["ox"]) / tr["scale"], (y - tr["oy"]) / tr["scale"]


def validate_transform(src: Image.Image, canvas: Image.Image, tr: dict,
                       min_alpha_iou: float = 0.98) -> dict:
    """Prove the padded canvas carries the source silhouette unstretched.

    Re-projects the source alpha through the recorded transform (resize to the
    fitted size, paste at the offset) and measures IoU.  A stretched fit scores
    far below 1 on any non-square source.
    """
    import numpy as np
    a = src.convert("RGBA").getchannel("A")
    nw, nh = tr["fit_size"]
    fitted = np.asarray(a.resize((nw, nh), Image.Resampling.NEAREST)) > 16
    exp = np.zeros((tr["canvas"][1], tr["canvas"][0]), bool)
    exp[tr["oy"]:tr["oy"] + nh, tr["ox"]:tr["ox"] + nw] = fitted
    b = np.asarray(canvas.getchannel("A")) > 16
    if exp.sum() == 0 or b.sum() == 0:
        return {"ok": False, "reason": "empty alpha", "transform": tr}
    src_ar = src.width / src.height
    fit_ar = nw / nh
    inter = int((b & exp).sum())
    union = int((b | exp).sum())
    iou = inter / max(1, union)
    return {"ok": bool(iou >= min_alpha_iou and abs(src_ar - fit_ar) < 0.02),
            "alpha_iou": round(iou, 5), "src_aspect": round(src_ar, 4),
            "fit_aspect": round(fit_ar, 4), "no_stretch": abs(src_ar - fit_ar) < 0.02,
            "transform": tr}


def _resample(mask, size):
    import numpy as np
    from PIL import Image as _I
    im = _I.fromarray((mask.astype(np.uint8) * 255), "L").resize(size, _I.Resampling.NEAREST)
    return np.asarray(im) > 16
