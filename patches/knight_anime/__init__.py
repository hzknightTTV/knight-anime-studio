"""Vendored See-through integration pieces; see reports/REPO-EVAL-SEETHROUGH.md.

Only the pieces that a repo did clearly better than our baseline and that do not
need a GPU to exercise live here:

- ``staged``: body/head stage control, head crop/paste and head-layer merging
  (from tk_seethrough and ComfyUI-See-through).
- ``quant``: NF4 repo mapping and bitsandbytes-aware casting (from
  ComfyUI-See-through). Imported on demand because it needs torch.
"""
from .staged import (
    BODY_TAGS_V3,
    HEAD_TAGS_V3,
    crop_head_region,
    head_bbox_from_layer,
    merge_head_layers,
    paste_head_layers,
    plan_stages,
    run_group,
)

__all__ = [
    'BODY_TAGS_V3',
    'HEAD_TAGS_V3',
    'crop_head_region',
    'head_bbox_from_layer',
    'merge_head_layers',
    'paste_head_layers',
    'plan_stages',
    'run_group',
]
