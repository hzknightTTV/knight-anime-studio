# Optional Post-V1 Fix — Reference-Matched Eye Halo & Sclera Feathering

> **Status:** Optional future post-V1 refinement ONLY. Does **NOT** modify the canonical December 18 V1 (`3061ace`) default workflow.  
> **Note:** Saved here because the `mnemosyne` MCP server is mounted read-only in this session (`DENIED: agent 'readonly' has read-only access`).

## Problem Observed (Claymore V1 `8c4df96691`)
1. `瞳ベースR/L` (iris) had a hard 1-px bright white circular halo ring around the outer edge.
2. `白目R/L` (sclera) came out oversized (`80×49` / `80×48`, overlapping by `-8 px` across the nose) because pale skin leaked into `eyewhite.png` from a narrower `368 px`-wide front view cropped from a `1152×864` 3-view sheet (`inputs/Claymore.png`).
3. **What failed (do NOT repeat):** Stamping a generic `cv2.ellipse` over `白目R/L` (`scripts/sclera_contour_guard.py`) created bulging wide white ovals below the upper lashes, turning calm narrow eyes into startled bug-eyes.

## What Actually Worked (`16303b20a6` — visually verified)
1. Upscale the original single-view reference RGBA to the K2D canvas resolution (`2048×2048` via `LANCZOS`).
2. **Iris (`瞳ベースR/L`)**:
   - Erode alpha by `1 px` (`3×3` kernel) to drop the hard 1-px bright circular halo ring.
   - Feather alpha with `GaussianBlur(..., sigma=1.4)`.
   - Replace RGB strictly with the exact reference pixels at the layer's canvas bbox `[y:y+h, x:x+w]`.
3. **Sclera (`白目R/L`)**:
   - Replace RGB strictly with the exact reference eye-socket pixels at `[y:y+h, x:x+w]`.
   - Erode alpha with a `5×5` kernel to remove the dark 1-px outer border ring.
   - Feather alpha with `GaussianBlur(..., sigma=3.0)`.
4. **Mandatory visual gate BEFORE updating Live2D Forge**: Render a `3×` face close-up side-by-side against the original reference PNG and inspect visually. Never trust numerical ratios (`w/IPD`, `h/iris_h`) alone.
5. Always keep the untouched `immutable_v1/<id>.packaged.k2d` backup intact.

## Preserved Artifacts
- Immutable V1 baseline: `outputs/studio/claymore_v1_baseline/immutable_v1/claymore_v1_baseline.packaged.k2d` (`8c4df96691`)
- Visually verified updated bundle: `outputs/studio/claymore_v1_baseline/claymore_v1_baseline.k2d` (`16303b20a6`)
- Saved previous pupils (optional): `outputs/studio/claymore_v1_baseline/saved_pupils/瞳孔R.png`, `瞳孔L.png` (`22×18`)
