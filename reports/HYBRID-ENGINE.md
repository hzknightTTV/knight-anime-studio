# HYBRID-ENGINE - adaptive component production, what we learned

Living playbook for the hybrid component engine and the review workspace.
Companion to `ITERATIONS.md` (chronological) and to MNEMOSYNE
(`knowledge/11-Agent-Summaries/2026-12-20-anime-studio-hybrid-engine.md`).
Update this file whenever a new measured finding changes how the pipeline works.

## 1. Where things are

| What | Path |
|---|---|
| Engine | `scripts/hybrid_engine.py` (CLI `studio.py hybrid <id> [--stage] [--apply]`) |
| Engine tests | `scripts/hybrid_engine_test.py` |
| Review workspace generator | `scripts/production_sheets.py` (per character `--id`, fleet `--all`) |
| Motion capture server | `scripts/motion_capture.py` (stage page POSTs real frames) |
| Regression gate | `scripts/visual_regression.py` + `reports/visual-baselines.json` (floors, statuses) |
| Workspaces (generated) | `outputs/studio/<id>/sheets/index.html` |
| Baselines | `reports/visual-baselines.json` |
| Chronological log | `reports/ITERATIONS.md` |

Reproduce:

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
python scripts\visual_regression.py --all --gate
python scripts\hybrid_engine.py --id <id>                    # audit + select (no writes)
python scripts\hybrid_engine.py --id <id> --stage            # staging rig + gate
python scripts\hybrid_engine.py --id <id> --stage --apply    # promote if the gate passes
python scripts\production_sheets.py --id <id>                # review workspace
```

## 2. Pipeline model

Per component (layer file in `full/` or `head/`), never per character:

```
candidates -> score vs own source -> pick winner -> stage -> rig -> gate -> promote
```

- **Candidates**: as-is, recolor, alpha-fix, occlusion-recolor, gap-fill,
  leg-source, cross-dir, alonso-legacy, (optional) evolve-refine.
- **Scoring** (deterministic, no VLM): 0.42 coverage of the consensus region +
  0.28 (1 - MAE/30 on visible pixels) + 0.12 solidity/255 + 0.08 (1 - spill) +
  0.10 centroid agreement.
- **Winner rules**: safe techniques (same alpha footprint) may win by 0.005;
  rescue techniques need a defective as-is component AND a 0.08 margin (0.03
  for a fresh ALONSO decomposition); cross-dir wins only on feature layers.
- **Gate**: V3-derived floors + bundle-model audit + "must measurably improve".
- **Promote**: layer backups `*.pre_hybrid_<ts>`, k2d backup, re-rig via
  `studio.py rig`, bundle patch, manifest sha resync, register (+`site sync`).

## 3. Technique catalogue (what each is for, with evidence)

| Technique | Fixes | Evidence |
|---|---|---|
| alpha-fix (solidify) | translucent features wash out in the rig | V5 brow/eye/iris/lash median alpha 36-107 vs V3 128-234 |
| alpha-fix (eyewhite clip) | eyewhite bled to the chest, broke eye assembly | V5 Law9 eye group 237x183 px |
| occlusion-recolor | layers carrying foreign pixels under occluders | V4 back hair 51%, V5 74% of hidden alpha copied (MAE < 4 vs source) |
| leg-source | empty legwear/bottomwear -> missing thighs | V4: gap y495..574 owned by no layer |
| gap-fill | holes in contour layers (face/head/topwear) | restricted to contour slots adjacent to existing alpha |
| cross-dir | head-dir layer in the wrong space or under-resolved | V5 head/face as-is 0.59 vs cross-dir 0.94 |
| source-restore | contour rescues only | never a default winner (trivially MAE 0) |
| alonso-legacy | another decomposition of the same art joins candidacy | V5legacy: legacy head layers clean |
| bundle source patch | Forge strand/contour rebuild offsets textures | V4 bundle .827 vs layer composite .974 -> .9777 |

## 4. Defect classes: detect, prevent, repair

Rule (from the V5 session): every defect class gets (a) a measured root cause,
(b) a guard, (c) a line here.

| Defect class | Detector | Guard / repair |
|---|---|---|
| Missing body region (thighs) | `audit_bundle`: 下装 top below 上衣 bottom; floors legs coverage | leg-source rescue; can no longer be accepted as a baseline |
| Contaminated hair strands | `audit_bundle`: strand hidden MAE vs source < 4 | occlusion-recolor (inpaint from own colors) |
| Corrupted face contour | `audit_bundle`: contour coverage vs filled visible-skin shape | contour rebuild from source oval; bundle patch |
| Translucent face/features | `tech_alpha_fix`; mouth stage refusing | solidify alpha > 24 |
| Defective output as baseline | floors + `status: defective` | `--accept` refuses floor failures (exit 2) |
| Stale stage after promotion | bundle sha vs served bytes | `register` runs `site sync` |
| Wrong GPU selected | torch probe order != nvidia-smi order | `studio.alonso_cuda_index()` probes torch |
| Remote harness import error | run fails instantly with no harness output | scp every imported module (`head_layers.py`) |
| Head-dir space mismatch | cross-dir candidate scores | rebase in run_decompose + hybrid cross-dir |

## 5. Measured production results

Rest composite vs own source artwork (silhouette IoU / face MAE / legs coverage):

| Character | Before | After | What won |
|---|---|---|---|
| V4 | .8274 / 6.9 / .8776 | **.9777 / 1.6 / .9949** | leg-source thighs, 22 bundle textures |
| V5 | .9686 / 15.3 / .9988 | **.9890 / 1.5 / .999** | alpha-fix, cross-dir head, contour rebuild, 18 bundle textures |
| V6 | .9623 / 19.7 / .999 | **.9882 / 2.2 / .999** | bundle patch (21) on its first pass |
| V3 (benchmark) | .9901 / 5.2 | untouched | passes floors - engine does not churn it |
| V1 (benchmark) | .9851 / 6.5 | untouched | passes floors |

Production rule: **repair what fails the floors, never churn what passes.**
Acceptance is a floor, not approval - a passing baseline can still be replaced
by a better reviewed candidate.

## 6. Infrastructure gotchas (each cost real debugging time)

- The stage server serves `pages_dist/`, not `stage/`: after any bundle or voice
  change run `site sync` (registration now does it).
- ALONSO: nvidia-smi index order differs from CUDA order (CUDA 1 = RTX 2060).
  Never hardcode a device index.
- ALONSO SSH decompose needs every module `run_decompose.py` imports.
- The persistent worker needs a scheduled task (SSH children die with the session).
- `outputs/` is gitignored: workspaces and motion frames are local artifacts;
  the generators and reports are tracked.
- Browser file:// pages are cached: reload with cache bypass or open a new tab
  when a regenerated workspace looks stale.

## 7. Character naming, selector and archives (final state)

- **Display versions are sequential over the five completed characters**; the
  current flagship is the highest:
  V1=`knight_operator`, V2=`knight_operator_v3`, V3=`knight_operator_v4`,
  V4=`knight_operator_v5`, **V5=`knight_operator_v6` (flagship, `default: true`)**.
- Internal ids never change: manifests, benchmark history
  (`visual-baselines.json` keeps its keys, with `display` added) and artifacts
  stay keyed by the original ids. The mapping lives in
  `visual-baselines.json#version_map` and in each manifest entry
  (`displayVersion`, `internalId`).
- There is **no separate V2 character**: the pre-V3 experiment
  (`operator-v2` artwork, `second_char`) has no usable rig (never decomposed,
  `rig: {}`), so it does not occupy a display slot.
- Experimental probes (V4 probe..probe4) are removed from the selector and kept
  in `forge-src/stage/dev-archive/` (bundles byte-identical + `probes.json`
  with their original manifest entries). The selector is a scrollable strip, so
  future characters scale without layout work.
- `register_stage_char.py` merges in place and never clobbers presentation
  fields, so re-registering a character cannot undo the naming scheme.

## 8. Open items / next optimizations

- V5 live face: residual shading artifacts around the mouth under the bangs
  (rest metrics are strong; needs a live-frame defect sheet + regional refine).
- Speech storyboard frames are captured but not yet numerically verified
  (mouth aperture deltas per frame) - add a check to production_sheets.
- V1 has no motion storyboard yet (capture for all characters when the stage
  is next driven).
- `--gpu-refine` (evolve-refine candidate) is implemented but untested with a
  real GPU provider; needs a measured round-trip on ALONSO.
- Two-GPU parallel head pass: code path exists; the 4060 could not host the head
  pass (8 GB). Re-test if the 4060 is freed or the head pass shrinks.
- Benchmark library: characters are covered; external reference assets should
  only be added where licensing permits (owner's NightCafe archive is eligible).
- The review workspace could gain a viseme/expression matrix panel from the
  voice track JSON and an inline "regional regenerate" button wired to
  `studio.py hybrid --apply`. **Done:** the Polish tab now talks to
  `scripts/workspace_server.py` (:8801) and exposes version history, rollback,
  open-in-Krita/InvokeAI, regenerate, approve, recipes and jobs; the viseme
  matrix and speech verification are shown from `speech/verify.json`.

## 9. POLISH engine - structure-aware material reconstruction (2026-12-20)

New layer above the hybrid engine: it fixes the *material* of a component
without re-decomposing the character.

| Tool | Responsibility |
|---|---|
| `scripts/polish_core.py` | shared Lab statistics, defect masks, structure tensor, harmonic fields, LIC, tracing, material metrics |
| `scripts/hair_polish.py` | full/partial hair reconstruction, generative refine, cohesion pass, bundle gate/promotion |
| `scripts/component_polish.py` | universal per-component polish (skin, eye, mouth, cloth, hair, generic) |
| `scripts/super_resolve.py` | tiled alpha-preserving Real-ESRGAN through ComfyUI, honest classical fallback |
| `scripts/polish_bench.py` | processing-sequence matrix with time/detail/material records |
| `scripts/hair_gen_compare.py` | procedural base vs DreamShaper vs SDXL Base+Refiner at several denoise strengths |
| `scripts/speech_verify.py` | mouth-aperture numbers, viseme matrix, captured-frame check |
| `scripts/workspace_server.py` | interactive workspace API (versions, rollback, editors, jobs, recipes) |
| `scripts/editors.py` | Krita launch / InvokeAI upload bridge |
| `scripts/gpu_lease.py` | HYDRA-compatible GPU lease client |
| `scripts/forge_capture.py` | tracked recovery overlay for the gitignored `forge-src/` |

### 9.1 Hair defect classes and their repair

| Defect | Measurement | Repair |
|---|---|---|
| Flat reconstructed mass (entire lower half) | local detail 1.5-4 vs intact 15-20; flat fraction 30-45% | full-mode target = whole opaque interior, multi-octave LIC along a harmonic flow field |
| Randomly oriented strands | structure-tensor coherence; orientation propagated by nearest neighbour produced blocky patches | harmonic double-angle diffusion (coarse-to-fine) instead of nearest propagation |
| Gray/green contamination from occluders | off-manifold Lab distance; source non-hair under strand alpha | rebuild from hair statistics, never copy the occluder; palette cohesion pass |
| White patches / excessive highlights | near-white low-chroma blobs inside alpha | contamination mask includes white explicitly; quantile material match to the shared palette |
| Inconsistent material across components | pairwise Wasserstein distance of Lab distributions | one shared reference (front hair weighted 2x) + per-component quantile match |
| Artificial transition original/rebuilt | gradient step across the mask border | Laplacian pyramid blend + byte-identical outside the repair |

### 9.2 Flagship V6 results (promoted)

Measured on the three back-hair and one front-hair bundle textures:

| Metric | Before | After |
|---|---|---|
| Detail (back hair) | 4.0-4.8 | 10.0-13.9 |
| Flat fraction | 31-43% | 0.0-0.3% |
| Material W1 vs shared palette | 7.2-8.3 | 2.1-4.1 |
| Bundle IoU | .9882 | .9882 |
| Face identity diff (skin pixels) | - | 0.002 |

The bundle gate accepted it (`kept=True`) and it was promoted in place with a
`pre_hairpolish_*` backup. The existing face-band MAE rises from 2.18 to 7.21
because that band contains repainted hair; the rendered face itself is
pixel-identical (skin-only A/B diff 0.002, p99 0.02). The baseline entry was
therefore left unchanged pending human review - the floors still pass.

### 9.3 Processing-sequence measurements (right back-hair strand, RX 6700 XT)

| Sequence | Common detail | Material W1 | Time |
|---|---|---|---|
| partial procedural | 8.09 | 35.6 | 0.7 s |
| full procedural | 8.20 | 5.66 | 1.0 s |
| full procedural + SR (anime 6B) | **14.11** | 4.39 | 4.7 s |
| DreamShaper XL Lightning (6 steps) | 8.78 | 2.42 | 33.5 s |
| DreamShaper + SR | **14.56** | **2.42** | 19.2 s |
| Illustrious XL (24 steps) | 7.81 | 2.43 | 55.8 s |

DreamShaper Lightning is the fast quality model on this GPU; a 6-step pass at
768x1440 costs ~32 s (the 9.7 s figure was RTX 2060 CUDA). The adaptive engine
already refuses a diffusion pass that does not beat the procedural+SR result.

### 9.4 Super-resolution

`RealESRGAN_x4plus_anime_6B` restores detail at a fraction of the generic
`x4plus` cost (4.7 s vs ~38 s for one 354x666 strand) and is preferred for
anime line-art automatically. Alpha is preserved by premultiplied upscaling and
recompositing; tiling is seam-free (Hanning overlap). A model is only reported
as `genuine` when detail actually increases; the classical fallback is labelled.

### 9.5 Gotchas added
- `cv2.inpaint` over a huge region does not continue hair volume - it produced
  a mid-gray field (L mean 132 vs 23). Harmonic fill seeded from the nearest
  donor fixed it.
- Diffusion on a nearly empty mask at extreme aspect can decode black; every
  diffusion output is now rejected when degenerate or worse than the
  procedural input, so a failed pass never replaces good art.
- The face-band MAE is not a face metric. Judge identity on the face layer's
  skin pixels; the band is dominated by hair.
- RealESRGAN models must be chosen by material (anime vs generic); the first
  registered model is not the right default.
- GPU work takes a HYDRA lease (`%LOCALAPPDATA%/KNIGHT/gpu-leases`); the lease
  is only valid while its owning PID lives.

### 9.6 Generative polish selection and semantic QA

Measured on the right back-hair strand (RX 6700 XT, ComfyUI, 544x1024):

| Variant | Detail | Material W1 | Time |
|---|---|---|---|
| full procedural | 8.20 | 5.66 | 1.0 s |
| DreamShaper XL Lightning @ .50 | 8.78 | 2.42 | 26.2 s |
| **DreamShaper @ .65** | **selected visually** | - | **14.1 s** |
| SDXL Base+Refiner @ .50 | - | - | 117.4 s |
| SDXL Base+Refiner @ .65 | - | - | 90.4 s |

DreamShaper @ .65 gives the crispest strand definition and organised
highlights; SDXL Base+Refiner is 6-8x slower and its .65 result had a long
unnatural strand artifact.  SDXL is kept for cases where DreamShaper fails,
not as the default.

- **SDXL black-output root cause:** the checkpoint VAE decoded to black at
  these sizes on gfx1031. Using `sdxl-vae-fp16-fix` for both encode and decode
  fixed Base, Refiner and Base+Refiner output.
- **Deartifact:** pale/warm off-palette slivers are replaced by the nearest
  valid hair colour. On the selected DreamShaper textures it removed 0.44% and
  0.66% of alpha; right strand detail 10.02 -> 12.20, material 2.33 -> 1.73;
  front 9.75 -> 11.26, material 6.89 -> 5.85. The two improved components were
  promoted (bundle sha `8e98119b2e`); unchanged components are not counted
  against the gate.
- **Semantic QA:** `scripts/semantic_qa.py` calls HYDRA's `vision` capability
  (GOAT provider, deepseek-v4-flash-vision-exp). It independently flagged the
  pale right-edge artifact, warm rim and flat lower third. Its verdict is
  recorded but not yet a hard gate: it still says "reject" for remaining
  flatness in the lower third, which matches the measured detail deficit.
- **Adaptive rule:** procedural first; run one fast DreamShaper pass only when
  procedural detail is below ~75% of the intact donor or flatness is high;
  choose denoise from defect severity (0.5-0.65); escalate to SDXL only if the
  fast pass fails; keep the procedural result when the generative pass does
  not beat it. Results are content-hash cached.

### 9.7 Semantic hair reconstruction (2026-12-20 continuation)

A hair component is not a semantic island: Claymore's back-head texture
contains the entire face, and a naive "rebuild everything" pass repainted it as
silver hair. DreamShaper then invented a whole face inside the hair asset. The
fixes are now part of the engine:

- **Skin is protected in every hair component** (`face_skin_mask`): the
  face/head/neck/ear layer alpha is mapped into the component's box and removed
  from both the reconstruction target and the donor. Only the front hair also
  protects the face ellipse.
- **Donors come from valid hair only**: structure-tensor orientation, palette
  and strand statistics use pixels that are on the hair colour manifold and not
  protected. Facial/clothing pixels can no longer steer strand direction.
- **Detail-preserving synthesis**: existing authentic high-detail strands are
  kept; LIC synthesis only takes over flat, contaminated or missing pixels.
  Measured on Claymore: 25.4 -> 24.4 instead of the earlier 25.4 -> 16.6.
- **Semantic audit** (`semantic_audit` / `semantic_ok`): skin-chroma and
  off-palette fractions inside the rebuilt region; a candidate that gains skin
  or foreign material is rejected and penalised in the score, even if its
  texture detail is higher.
- **Adaptive generative pass**: the registry recipe selects model/denoise from
  measured context; a generative candidate is kept only if it beats the
  procedural result on quality *and* semantics. `hair_gen_compare` records the
  semantic verdict per candidate.

Result on Claymore's back hair through the corrected path: detail
13.1 -> 20.1, 13.7 -> 20.7, 19.8 -> 20.5; material W1 16.5 -> 2.0,
16.5 -> 1.9, 23.9 -> 12.0; bundle gate passed and was promoted. The face
identity is preserved (skin A/B diff < 1).

`hair_polish.py --inspect` is the read-only diagnosis entry point: target
overlay, flow quiver, procedural preview and semantic report per component.
It is registered as stage `enhance.hair_inspect` in
`workflows/pipeline_registry.json`.

## 10. Facial atlases and the Celeste benchmark (2026-12-20)

The mouth is drawn by `p2lMouth` meshes from atlas textures (`口P2L_0..3`).
The atlas layer entries are `hidden: true`, yet the meshes still sample them -
so they are internal rig data, not dead layers.  In the review sheet they look
vertically stretched because they are atlases; the mesh maps a small UV region
onto the mouth.

- `scripts/mouth_interior.py`: inverse-maps every sampled texel through the
  mesh's own rest geometry and repaints an anatomical interior only there
  (cavity depth, teeth band with separations, tongue, gums, gloss). Measured on
  the sampled region: detail 5.56 -> 15.88, chroma 11.8 -> 15.4. The bundle is
  patched surgically, backed up, registered and synced.
- Review sheets now label atlas layers `(mouth atlas)`, dim hidden layers and
  draw a `HIDDEN / INTERNAL` badge; labels use a CJK-capable font (Yu Gothic)
  and wrap, and component tiles are larger.
- Celeste benchmark (`reports/CELESTE-BENCHMARK.md`): 48 layers vs 31, with
  painted blink (`閉じ目`), separate `瞳孔` and `ハイライト1`, an `顎裏`, and
  earring pendulum physics. `paintedBlink`, `faceOutlineless` and
  `faceCenterUV` are set on her model but absent from ours; `browAmp` is 15 vs
  8. The engine already supports all of these layer semantics - the gap is
  that our decomposition does not produce those parts.
- Next facial work: generate/extract pupil, highlight and closed-lid layers,
  then re-rig; tune stage driver curves (blink anticipation, saccades, jaw and
  brow coordination); add accessory physics. These are system-level changes,
  not per-character repairs.

## 11. Resolution cap and mask-guided texture restore (2026-12-20, Claymore)

The decomposition input is still fitted into a hard 1024 square
(`run_decompose.py`), regardless of the enhanced master's size. A 2x master is
therefore discarded before inference; head inference then magnifies a ~360 px
crop to 1024 and PSD packing doubles the 1024 work canvas to 2048. More diffusion
on that decomposition cannot recover the lost information.

`scripts/bundle_texture_restore.py` bypasses the cap without re-decomposing:
align the enhanced master to the K2D 2048 canvas, use each layer's existing
alpha as a semantic/geometry mask, and replace only visible RGB. Alpha, boxes
and rig geometry stay byte-identical. On Claymore's face/eye set: 14 layers
measured, 8 accepted, mean detail gain 5.21x. The rendered face gains real eye,
lash, nose and lip paint. DreamShaper XL Lightning at denoise .30 on the same
face added no measurable detail (5.43 -> 5.68) in 20.2 s, so it was rejected.

`scripts/facial_layers.py` now supplies the parts the engine already animates:
pupil and highlight split from the iris (iris base inpainted), painted closed
lids, and an under-jaw shadow. It sets `paintedBlink`, `browAmp`, and the eye
curve `C` lash line. Without `C`, the half-blink snapped fully closed; with it,
the half state is a geometric half-lid and the painted layer appears at closure.
Verified in the live WebGPU stage at eye open 1 / .5 / 0.
