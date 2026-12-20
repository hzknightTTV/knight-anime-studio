# Claymore evidence pack - 2026-12-20

Session report: `reports/CLAYMORE-POLISH-2026-12-20.md`.

| File | What it shows | Status |
|---|---|---|
| `multiview_registry.png` | original three-view master, native front/3-4/back, enhanced front 2x | verified extraction |
| `sr_model_comparison.png` | head/armor/legs crops: Lanczos baseline vs RealESRGAN x4plus vs anime 6B | measured; x4plus selected |
| `claymore_face_restore_compare.png` | rendered face before vs after mask-guided 2048 texture restore | visible improvement |
| `claymore_texture_restore_compare.png` | per-layer before/after textures used for the restore decision | measured |
| `claymore_face_sr_vs_ds.png` | original vs ESRGAN restore vs DreamShaper Lightning @.30 | DreamShaper rejected (no detail gain) |
| `claymore_blink_states.png` | live stage eye states open / half / closed with painted blink | verified in WebGPU stage |
| `claymore_vs_celeste_face.png` | Claymore stage face vs Celeste benchmark stage face | reference, not parity |

The full intermediate runs stay in `outputs/studio/claymore/` (gitignored);
this folder keeps the curated comparisons that justify each decision.
