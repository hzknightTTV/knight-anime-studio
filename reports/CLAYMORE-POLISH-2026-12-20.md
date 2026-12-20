# Claymore POLISH phase - 2026-12-20

Repo: `knight-anime-studio`, baseline `c082eff` (clean, no changes after the
POLISH closeout). Character: Claymore, a silver-haired knight in silver-black
plate. This phase processes the front view only; the three-quarter and rear
views are registered but deliberately not decomposed or rigged.

## 1. What is now working

| Area | Result |
|---|---|
| Multiview ingestion | three views extracted at native resolution, master preserved, shared identity registered |
| Adaptive SR | master 2x with RealESRGAN x4plus, cached by content hash |
| Decomposition | ALONSO RTX 2060, balanced/1024/18 steps, structure-opt, 509.1 s |
| Rig | 31-layer K2D, visual gate PASS (IoU .9876, face MAE 5.8, legs .995) |
| Face/eye texture restore | 8 layers restored from the enhanced master; mean detail gain 5.21x |
| Hair | back hair reconstructed + DreamShaper; front hair kept |
| Mouth interior | mesh-aware repaint, sampled detail 4.01 -> 12.39 |
| Facial layers | pupil R/L, highlight R/L, painted blink R/L, under-jaw added; blink verified in the live stage |
| Live stage | `http://127.0.0.1:8798/stage/?char=claymore` |

## 2. Multiview ingestion and the selected upscaler

The source is a 1152x864 RGBA WebP stored with a `.png` name. Alpha connected
components give three full-body views; labels are inferred from content (least
warm face evidence = back, then the more symmetric silhouette = front). Every
view is cropped natively with a transparent margin, never resampled.

Adaptive policy: target view long side = 1.6 x decomposition resolution
(1638 px), snapped to half steps, capped at 2.5x. Median native view height is
814, so **2.0x** was selected.

| Model | Identity SSIM | Lab MAE | Edge corr. | Sharpness | Score |
|---|---:|---:|---:|---:|---:|
| RealESRGAN x4plus | .8906 | 5.239 | .9660 | 1.0107 | **.8368** |
| RealESRGAN anime 6B | .8691 | 5.324 | .9573 | .9983 | .8230 |
| Classical edge-aware | .9953 | 1.039 | .9984 | 1.0407 | floor, not eligible |

**Selected: RealESRGAN x4plus at 2x** - it preserved Claymore's armor engraving,
metallic texture and fine hair better than the anime variant. The anime model
remains a candidate for other sheets; the choice is re-measured per artwork.
The enhanced master is 2304x1728 and cached in
`outputs/sr_cache/multiview/` by source hash + model + scale + tiling.

## 3. Resolution bottleneck (measured, not assumed)

Trace of one front view through the pipeline:

| Stage | Resolution |
|---|---|
| Native front view | 298x830 |
| Enhanced front view | 580x1644 (2x) |
| `run_decompose` input fit | **hard-capped at 1024 square** -> 368x1024 effective |
| Full inference | 1024 (balanced profile) |
| Head crop | 360 px span, then head inference 1024 -> **2.84x upscale** |
| PSD canvas / K2D model | 2048x2048 (2x the 1024 work canvas) |
| Final texture source | 1024-era artwork upscaled into 2048 |

The dominant loss is the hard 1024 input fit: the enhanced 2x master is
discarded before inference. Head inference then magnifies a ~80 px face to
1024, and PSD packing doubles it again without new information. Running more
diffusion on the 1024 decomposition cannot recover information that was never
carried in.

**Bypass:** keep decomposition masks/geometry at 1024, but sample visible RGB
from the enhanced master at the 2048 K2D texture coordinates. This is
`bundle_texture_restore.py`. It patches only visible texels inside each layer's
own alpha mask; alpha, boxes and rig geometry are unchanged.

Measured on face/eye layers: 14 layers, 8 accepted, mean detail gain 5.21x.
The rendered face before/after is in
`reports/claymore/2026-12-20/claymore_face_restore_compare.png`; the face
texture after the restore has actual eye, lash, nose and lip paint instead of a
smooth 1024-era blur.

## 4. Targeted face comparison: enhanced vs DreamShaper

| Face candidate | Detail (Laplacian) | SSIM vs original | Time | Decision |
|---|---:|---:|---:|---|
| Original bundle face | 5.43 | 1.000 | - | baseline |
| Enhanced-master restore | **16.93** | .666 | seconds, no model | **integrated** |
| DreamShaper XL Lightning @.30 | 5.68 | .853 | 20.2 s | rejected |

DreamShaper at 512 did not add facial detail; it mostly smoothed/redrew. It is
still the right tool for hair, where it demonstrably lifted flat mass. ControlNet
Tile weights are not installed (only openpose); tiled VAE nodes exist, but the
face probe shows no benefit to justify a tiled diffusion detour.

## 5. Hair correction

Reused the V5/POLISH hair workflow (`hair_polish.py`: harmonic flow, multi-octave
LIC, palette cohesion, deartifact, diffusion refine) in `full-hybrid` mode with
DreamShaper XL Lightning @.5, max side 1440.

Selected back-hair results (before -> after):

| Component | Detail | Flat fraction | Material W1 |
|---|---:|---:|---:|
| Back head | 5.60 -> 8.77 | .218 -> 0 | 24.75 -> 2.80 |
| Back right strand | 7.38 -> 12.73 | .112 -> 0 | 31.24 -> 1.39 |
| Back left strand | 7.73 -> 13.23 | .104 -> .001 | 27.22 -> 1.58 |

Front hair was **not** promoted: material W1 moved 7.08 -> 61.76 despite more
detail, so the original was kept. Only the three back-hair textures were patched
from the staged bundle. This is the "adapt, do not blindly apply" rule.

Known remaining hair defects: duplicated/ghosted strands and a hard silver
hairline still exist at the crown. The high-res master restore and the back-hair
reconstruction reduced pixelation, but they are not a full solution; the next
pass should rebuild the crown mask and split overlapping locks before more
diffusion.

## 6. Facial layers and animation

`facial_layers.py` adds the semantic parts Celeste has and our decomposition
does not:

- `瞳孔R/L` - pupil lifted from the iris, iris base inpainted so it is not
  double-darkened.
- `ハイライト1R/L` - specular glint lifted separately.
- `閉じ目R/L` - painted closed lid from existing lid skin and lash colours.
- `顎裏` - soft chin/neck shadow.

The bundle is marked `paintedBlink: true`, `browAmp: 15`, and the eye curves get
a `C` closed-lash line. In the live WebGPU stage, forcing eye open = 1 / .5 / 0
gave the three states in
`reports/claymore/2026-12-20/claymore_blink_states.png`. The first build without
`C` snapped fully closed at half blink; with `C` the half state is a geometric
half-lid and the painted layer only appears at full closure.

Celeste comparison: `claymore_vs_celeste_face.png`. Celeste still has stronger
eye rendering and a richer expression system. Claymore now has the layer
vocabulary to animate, but the painting is simpler and the mouth/teeth/tongue
interior is still a reconstruction, not Celeste-level illustration.

## 7. QA and honest failures

- `studio.py rig --visual-gate` PASS on the current bundle (IoU .9876, face MAE
  5.8, legs coverage .995).
- Full hybrid promotion was **rejected** by its own gate: repair/clip emptied
  `eyewhite` and `irides`, so the staged bundle dropped the whole eye group
  (20 layers vs 30 benchmark). Body winners were selectively promoted instead;
  eye layers were kept and restored separately.
- `auto_qa.py --dry-run` blocks the current character on render-relative
  geometry checks (silhouette IoU .30, missing face/mouth layer). These disagree
  with the live stage and the rig visual gate; its renderer compares a 2048
  bundle against a 1024 source without accounting for the new facial layers.
  This is recorded as a QA-tool mismatch to fix, not hidden.
- Forge `verify` still reports `hair_white_fringe` and `bust_cups`; the PSD was
  packed directly. The live stage is visually coherent, but those two gates are
  not cleared.
- DreamShaper face refinement was measured and rejected (section 4).

## 8. Model/compute evidence

- Decomposition: ALONSO RTX 2060 12 GB, 509.1 s, peak allocated 10.34 GB.
- Master SR: x4plus 26.33 s vs anime 18.71 s on the 1152x864 sheet; quality won.
- Hair DreamShaper: 36.3 s (736x1024), 30.2 s (664x1440), 14.1 s (680x1440),
  24.2 s (front, rejected).
- Face DreamShaper probe: 20.2 s at 440x512, rejected.
- No ALONSO CUDA work was used for See-through after the 2060 run; the RX 6700
  XT only handled ComfyUI SR/diffusion, under a GPU lease.

## 9. Files

New code: `multiview_extract.py`, `multiview_enhance.py`, `multiview_ingest.py`,
`bundle_texture_restore.py`, `facial_layers.py` plus their tests.
Manifest: `studio/claymore/character.json`. Evidence:
`reports/claymore/2026-12-20/`, `reports/MULTIVIEW-INGESTION.md`.

## 10. Continuation - semantic correction and ALONSO recovery

- **ALONSO is reachable again** at the canonical `1@100.70.231.35` with the
  existing OpenSSH identity (`BatchMode=yes` works). The earlier rejection came
  from using `100.100.107.71`, which is HZKNIGHT's own Tailscale address.
  RTX 2060 12 GB and RTX 4060 6 GB were idle, torch 2.8.0+cu128. Method:
  `reports/ALONSO-ACCESS.md`; recovery notice on NATS
  `knight.events.connectivity.alonso.recovered`.
- **Face-in-hair failure root-caused**: the back-head texture contains the
  whole face. Full reconstruction repainted it as silver hair and DreamShaper
  then generated a face inside the hair asset.
- **Engine corrections** (`hair_polish.py`):
  - `face_skin_mask`: face/head/neck/ear layer alpha is protected in *every*
    hair component (front hair additionally protects the face ellipse).
  - Donors, flow orientation and palette come only from hair-manifold pixels.
  - Detail-preserving synthesis: authentic strands are kept; LIC only fills
    flat/contaminated/missing pixels. Claymore detail 25.4 -> 24.4 (was
    25.4 -> 16.6).
  - `semantic_audit` / `semantic_ok`: rejects candidates that gain skin or
    off-palette material, regardless of texture detail.
  - `--inspect` read-only diagnosis, registered as `enhance.hair_inspect`.
- **Corrected Claymore back-hair promotion**: detail 13.1 -> 20.1,
  13.7 -> 20.7, 19.8 -> 20.5; material W1 16.5 -> 2.0, 16.5 -> 1.9,
  23.9 -> 12.0; bundle gate passed and the rig was updated.
- **Live verification**: WebGPU stage `?char=claymore`, captured at rest and
  with `mouth=0.9` + head turn; hair follows the head and the face is intact.
- Remaining: crown duplication/hard hairline, Forge `hair_white_fringe` and
  `bust_cups`, `auto_qa` render-space mismatch, eye/mouth expression depth.

