# Multiview ingestion + adaptive source-resolution enhancement

Date: 2026-12-20. Code: `scripts/multiview_extract.py`,
`scripts/multiview_enhance.py`, `scripts/multiview_ingest.py`.
Tests: `multiview_extract_test.py`, `multiview_enhance_test.py`,
`multiview_ingest_test.py`.

## Why one master upscale, not three view upscales

A three-view sheet spends its canvas on three characters, so each view has far
fewer pixels than the sheet. Upscaling each extracted view independently would
make three different restoration decisions and could drift the shared character
identity. The pipeline instead enhances the **master sheet once**, then extracts
all views from that single derivative. Cross-view consistency is therefore a
property of the pipeline, not a hope.

The original master and the native extracted views are never overwritten.
Enhancement is a derivative under `<views>/enhanced/`.

## Adaptive scale policy

`choose_target_scale` targets the view long side at `1.6 x` the downstream
decomposition resolution (1024 -> 1638 px), snaps to half steps, caps at 2.5x
and skips below 1.15x. For Claymore the native view heights are 830/839/823 px
(median 814), so the raw scale is 2.01 and the policy selects **2.0x**. The
cost factor vs native is 4.0 in output pixels, but the restoration model runs
once on the sheet and the result is cached.

## Model comparison on Claymore

Only the models registered in the studio ComfyUI were eligible:
`RealESRGAN_x4plus.pth` and `RealESRGAN_x4plus_anime_6B.pth`. A classical
Lanczos + restrained unsharp baseline measured the no-invention floor.

| Candidate | Identity SSIM (masked) | Lab MAE | Edge correlation | Sharpness ratio | Score | Selected |
|---|---:|---:|---:|---:|---:|---|
| RealESRGAN x4plus | 0.8906 | 5.239 | 0.9660 | 1.0107 | **0.8368** | **yes** |
| RealESRGAN anime 6B | 0.8691 | 5.324 | 0.9573 | 0.9983 | 0.8230 | no |
| Classical edge-aware | 0.9953 | 1.039 | 0.9984 | 1.0407 | 0.9605 | not production-eligible |

Both restoration models passed the identity limits (SSIM >= 0.85, Lab MAE <=
7, edge correlation >= 0.93, alpha IoU >= 0.98). **x4plus wins on Claymore**:
it preserves armor engraving, metallic texture and fine hair better than the
anime 6B variant, which smooths them slightly. The classical baseline has the
highest identity score by construction (it invents no detail), so it is kept as
a reported floor and is deliberately not eligible for production selection.

This is a per-artwork decision, not a global switch: the anime model remains a
candidate for future sheets and for isolated line-art components, and the
selection code re-measures every new master.

## Cache and reproducibility

Cache key = source RGBA content hash + model + target scale + tile + overlap +
policy version. The cache lives in `outputs/sr_cache/multiview/` with a PNG and
JSON sidecar (source/output hashes, sizes, seconds, runner report). A hit
returns the exact previous bytes; a different configuration cannot overwrite
it. The registered enhanced master is a copy of the selected cached texture.

## Claymore results

- Master: 1152x864 RGBA (WebP bytes stored with a `.png` name), sha256
  `0c594718b1...`.
- Enhanced master: 2304x1728, selected `RealESRGAN_x4plus.pth` at 2x,
  sha256 `c199fddfbb...`.
- Native views: 298x830 front, 296x839 three-quarter, 292x823 back.
- Enhanced views: 580x1644 front, 578x1661 three-quarter, 569x1632 back.
- Correspondence: every view keeps its content label; size ratios are
  1.946-1.983 against the expected 2.0, all within tolerance.
- Clipping/contamination audit: no view touches a master border; detached
  alpha wisps are preserved; no resampling happens during extraction.

Reports: `studio/claymore/views/views.json`,
`studio/claymore/views/enhanced/enhancement.json`,
`studio/claymore/views/ingest.json`.

## Downstream use

The native front decomposition is authoritative for the current POLISH phase
(it was already running when the enhanced master was produced). The enhanced
front is the refinement source for hair reconstruction / adaptive DreamShaper
polishing and for any future re-decomposition. The three-quarter and rear
enhanced views are registered but remain reserved for future multiview
animation and SCULTA integration.
