"""Two-stage See-through decomposition helpers.

Extracted from the ComfyUI integrations that split the v3 LayerDiff pass into a
body stage and an optional head stage:

- tackcrypto1031/tk_seethrough ``SeeThrough_GenerateLayers_Custom``
  (``enable_head_detail``): https://github.com/tackcrypto1031/tk_seethrough
- jtydhr88/ComfyUI-See-through ``nodes.py`` (head crop/paste arithmetic and the
  per-stage node layout): https://github.com/jtydhr88/ComfyUI-See-through

The tag lists and the crop/paste math are copied from the v3 branch of
``seethrough-src/common/utils/inference_utils.py`` so the output stays
canvas-compatible with ``scripts/run_decompose.py``.
"""
from pathlib import Path
import shutil

import numpy as np

BODY_TAGS_V3 = [
    'front hair', 'back hair', 'head', 'neck', 'neckwear', 'topwear', 'handwear',
    'bottomwear', 'legwear', 'footwear', 'tail', 'wings', 'objects',
]
HEAD_TAGS_V3 = [
    'headwear', 'face', 'irides', 'eyebrow', 'eyewhite', 'eyelash', 'eyewear',
    'ears', 'earwear', 'nose', 'mouth',
]


def plan_stages(enable_head_detail=True):
    """Return the v3 stages to run, in order: ('body',) or ('body', 'head')."""
    return ('body', 'head') if enable_head_detail else ('body',)


def head_bbox_from_layer(head_rgba, scale, pad_pos, alpha_threshold=15):
    """Map the alpha bbox of the body-stage ``head`` layer back to source pixels.

    Same arithmetic as inference_utils.py:185-190 and jtydhr88 nodes.py:592-598.
    Returns ``(x, y, w, h)`` or ``None`` when the layer is empty.
    """
    mask = np.asarray(head_rgba)[..., -1] > alpha_threshold
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    x0, y0 = int(xs.min()), int(ys.min())
    w, h = int(xs.max()) - x0 + 1, int(ys.max()) - y0 + 1
    return (int(x0 * scale) - pad_pos[0], int(y0 * scale) - pad_pos[1],
            int(w * scale), int(h * scale))


def crop_head_region(img, xywh):
    """Crop the head box out of the source image, padding by up to 1/5 of the box.

    Mirrors inference_utils.py ``_crop_head`` but clamps the box to the image in
    every branch. Upstream only clamps the padded branch, so a box starting at a
    negative coordinate can reach numpy as a negative slice index (which wraps).
    """
    x, y, w, h = (int(v) for v in xywh)
    ih, iw = img.shape[:2]
    x1, y1, x2, y2 = x, y, x + w, y + h
    if w < iw // 2:
        px = min(iw - x - w, x, w // 5)
        x1 = max(x - px, 0)
        x2 = min(x + w + px, iw)
    if h < ih // 2:
        py = min(ih - y - h, y, h // 5)
        y1 = max(y - py, 0)
        y2 = min(y + h + py, ih)
    x1, x2 = min(max(x1, 0), iw), min(max(x2, 0), iw)
    y1, y2 = min(max(y1, 0), ih), min(max(y2, 0), ih)
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def paste_head_layers(images, tags, head_pad_size, head_pad_pos, page_pad_pos,
                      scale, crop_xyxy, resolution, resize=None):
    """Paste head-stage layer canvases back at their source position.

    Mirrors inference_utils.py:228-239. ``crop_xyxy`` is the head box in source
    image coordinates, ``page_pad_pos`` the padding of the full-page square and
    ``head_pad_pos`` the padding of the head crop (the two differ - upstream
    reassigns ``pad_pos`` between the two uses). ``resize`` defaults to
    ``utils.cv.smart_resize``, imported lazily so this module stays importable
    without seethrough-src on the path.
    """
    if resize is None:
        from utils.cv import smart_resize as resize
    hx1, hy1, hx2, hy2 = (int(v) for v in crop_xyxy)
    ih, iw = hy2 - hy1, hx2 - hx1
    canvas = np.zeros((resolution, resolution, 4), dtype=np.uint8)
    coords = np.array([head_pad_pos[1], head_pad_pos[1] + ih,
                       head_pad_pos[0], head_pad_pos[0] + iw])
    py1, py2, px1, px2 = (coords / scale).astype(np.int64)
    scale_size = (int(head_pad_size[0] / scale), int(head_pad_size[1] / scale))
    page_hx1 = int(hx1 / scale + page_pad_pos[0] / scale)
    page_hy1 = int(hy1 / scale + page_pad_pos[1] / scale)

    out = {}
    for rst, tag in zip(images, tags):
        rst = resize(rst, scale_size)[py1:py2, px1:px2]
        full = canvas.copy()
        full[page_hy1:page_hy1 + rst.shape[0], page_hx1:page_hx1 + rst.shape[1]] = rst
        out[tag] = full
    return out


def run_group(pipeline, fullpage, tags, group_index, steps, generator):
    """Run one v3 LayerDiff group (0=body, 1=head) and return the image list.

    Matches the call in inference_utils.apply_layerdiff so it can be dropped into
    callers that already hold a loaded pipeline.
    """
    out = pipeline(
        strength=1.0,
        num_inference_steps=steps,
        batch_size=1,
        generator=generator,
        guidance_scale=1.0,
        prompt=list(tags),
        negative_prompt='',
        fullpage=fullpage,
        group_index=group_index,
    )
    return out.images


def merge_head_layers(head_dir, full_dir, tags=HEAD_TAGS_V3):
    """Copy head-stage layers into the full-stage dir and return the tags copied.

    Both stages write full-canvas RGBA PNGs, so the head-pass copy of a tag is a
    drop-in replacement for the lower-quality full-pass copy (the SPEEDUP #1
    optimization in reports/SPEEDUP-SEETHROUGH.md).
    """
    copied = []
    for tag in tags:
        src = Path(head_dir) / f'{tag}.png'
        if src.is_file():
            dst = Path(full_dir) / f'{tag}.png'
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied.append(tag)
    return copied
