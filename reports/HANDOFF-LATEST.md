# KNIGHT Anime Studio - development handoff

Generated: 2026-12-21 11:26:06

## Repository

- Branch: `main` at **`02b0261`**
- Remote: https://github.com/hzknightTTV/knight-anime-studio.git
- Working tree: DIRTY
- Local vs origin/main: synchronized

### Closeout & sync policy (permanent)

- Merge all validated work into `main` and push to `origin` before concluding any session (see [AGENTS.md](../AGENTS.md)).
- Reconcile all worktrees and branches; never leave completed work stranded in feature branches.
- Preserve development history and all `pre_*` character bundle backups.
- If unfinished work cannot safely be merged, push it separately with explicit recovery instructions here.

### Branches

- `* main`
- `remotes/origin/HEAD -> origin/main`
- `remotes/origin/main`

### Worktrees

- `D:/ChatGPT-Work/knight/knight-2d-lab 02b0261 [main]`

Recent commits:

- `02b0261 Vesper facial diagnosis & repair (f69ee685af): eye symmetry, canonical draw order, missing parts, face-base holes/hair; mouth mesh diagnostic; reusable facial fixes`
- `b94e005 Facial detail sheet: tight-crop and upscale layers so tiny eye/lid parts are inspectable`
- `affbd44 Face reconstruction from source (Lilith 672cf0b08c), add Vesper end-to-end (7655e1c5cd), previewer upgrades`
- `09eca2d Review workspace: fix horizontal overflow, add click-to-enlarge layer lightbox & session handoff`
- `21e6d3f Lilith eyes: remove circular baked skin rings from irises (f6840e7453), tighten sclera & fix manifest labels`

## Services

| Service | Port | State |
|---|---|---|
| ComfyUI | 8188 | UP |
| Forge stage | 8798 | UP |
| Workspace API | 8801 | UP |
| InvokeAI | 9090 | UP |

## ALONSO

- 1@100.70.231.35: reachable (OK)

## Workspace freshness

| Character | Workspace fresh | Current bundle | Sheets bundle |
|---|---|---|---|
| claymore | yes | `923c6f954e` | `923c6f954e` |
| knight_operator | yes | `153d08907d` | `153d08907d` |
| knight_operator_v3 | yes | `34f36860b0` | `34f36860b0` |
| knight_operator_v4 | yes | `cb366a966a` | `cb366a966a` |
| knight_operator_v5 | yes | `24b0c680e9` | `24b0c680e9` |
| knight_operator_v5legacy | no active bundle | - | - |
| knight_operator_v6 | yes | `a2b896102b` | `a2b896102b` |
| lilith | yes | `5eb4fcb30b` | `5eb4fcb30b` |
| oc_celeste | yes | `364eccf292` | `364eccf292` |
| second_char | no active bundle | - | - |
| vesper | yes | `7597bda51b` | `7597bda51b` |

## Current plan

# Continuation brief for the incoming agent (2026-12-21)

This is the current-plan section of `reports/HANDOFF-LATEST.md`. Details:
`reports/SEPARATION-2026-12-21.md`, `reports/CLAYMORE-POLISH-2026-12-20.md`,
`reports/DEMO-ANATOMY.md`, `reports/CELESTE-BENCHMARK.md`, vault note
`Grijalva-Brain/10-Shared/KNIGHT-ANIME-SEPARATION-2026-12-21.md`.

## Identity

- Repo: `knight-2d-lab` (git remote `knight-anime-studio`)
- Path: `D:\ChatGPT-Work\knight\knight-2d-lab`
- Branch `main` @ `d5ce966`, synchronized with origin, tree clean.
- Vault: `D:\ChatGPT-Work\Grijalva-Brain` (shared notes in `10-Shared`).
- ALONSO machine: `1@100.70.231.35` (Windows, RTX 2060 12 GB + RTX 4060 8 GB).

## Objectives (original assignment)

Build a professional anime-character production pipeline (KNIGHT Anime
Studio / Project POLISH): semantic decomposition -> clean components ->
rig -> animation -> visual QA -> review workspace, generalized across
characters. Claymore is the test subject; Celeste (Forge demo) is the
quality reference; KNIGHT Operator V1-V6 are the flagship line.

## Launch

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
.\forge-src\live2d-forge.exe site serve 8798      # stage (ALREADY RUNNING)
python scripts\workspace_server.py --port 8801    # review workspace (RUNNING)
python scripts\comfy_client.py start              # local ComfyUI (RUNNING)
ssh -N -L 127.0.0.1:8189:127.0.0.1:8188 1@100.70.231.35   # ALONSO Comfy tunnel (RUNNING)
python -m pytest scripts -q
```

- Stage: http://127.0.0.1:8798/stage/?char=claymore
- Workspace: http://127.0.0.1:8801/workspace/oc_celeste
- Primary handoff entry point: `reports/HANDOFF-LATEST.md`.

## Character assets

`studio/<id>/character.json` is the manifest (history, rig sha, naming).
Original sources: `inputs/` (canonical names, see `naming/character_registry.json`
+ `reports/NAMING.md`). Workspace outputs: `outputs/studio/<id>/` - `rgba.png`,
decomposed `full/` + `head/`, `open_mouth*.png`, bundle `.k2d` (+ every
`pre_*` backup), sheets, inspect/benchmark dirs.

| Character | Artwork | Promoted bundle (sha10) | Notes |
|---|---|---|---|
| claymore | v1 | `40bd8fd314` | promoted 2026-12-21: crown split, artist correction, DreamShaper 0.65 |
| knight_operator_v6 (flagship, display V5) | v5 | `cc842f9de4` | hair promoted 2026-12-21 via orchestrator |
| knight_operator_v5 (display V4) | v4 | `afcb3f82b9` | |
| knight_operator_v4 (V3) | v3 | `97a46ac4ec` | |
| knight_operator_v3 (V2) | v2 | `e7716e7ea9` | |
| knight_operator (V1) | v1 | `89d993d55d` | |
| oc_celeste | reference | `364eccf292` | Forge demo, benchmark only |

Never delete `pre_*` bundles or historical versions; rollback is
non-destructive in the workspace version selector.

## Permanent Git / Closeout Policy

See [AGENTS.md](../AGENTS.md): before concluding any session, merge all
validated work into `main`, reconcile worktrees and branches, verify `0 / 0`
sync against `origin/main`, and push to GitHub. Never leave completed work
stranded in feature branches; if unfinished work cannot safely be merged,
preserve and push it on a separate branch with explicit recovery instructions.

## Capabilities and status

Legend: **I** implemented, **T** tested, **VV** visually verified,
**RU** registered but unused, **M** manual, **INC** incomplete.

| Capability | Entry point | Status |
|---|---|---|
| Decomposition (See-through, ALONSO) | `studio.py decompose` | I T VV |
| Rig (Forge K2D) | `studio.py rig` | I T VV |
| Crown lock split | `crown_split.py` | I T VV (Claymore) |
| Artist correction (traced polygons, flow-guided) | `artist_correction.py` + `workflows/corrections/` | I T VV (Claymore) |
| Hair polish (flow-LIC + DreamShaper) | `hair_polish.py` | I T VV (Claymore, V6) |
| Facial semantic layers | `facial_layers.py` | I T VV (Claymore only; V6 backport open) |
| Mouth interior | `mouth_interior.py` | I T VV-partial (contrast defect) |
| Separation QA (localized) | `separation_qa.py` | I T |
| Render-space QA | `render_qa.py` / `auto_qa.py` | I T (render part passes; layer-space checks still noisy) |
| Krita headless jobs | `krita_refine.py` + `scripts/krita_plugin/` | I T VV (Claymore + V6 docs) |
| Krita manual correction | `.kra` in Krita + AI Diffusion | M (artist session) |
| Master benchmark (M1/M2, BiRefNet) | `component_benchmark.py` | I T; candidates measured and NOT promoted |
| Capability discovery | `capability_index.py --query/--preflight` | I T |
| GPU routing | `gpu_router.py` + `workflows/gpu_policy.json` | I T VV (2060 verified) |
| One-command stage orchestrator | `character_pipeline.py` | I T VV (V6 hair) |
| Invocation evidence | `invocation_log.py` + `workflow_evidence.py` | I T (13 invoked / 21 registered-unused) |
| ViTMatte / SAM2 / LaMa | - | INC: code in env-comfy, NO weights |
| HYDRA vision QA | `semantic_qa.py` | INC: advisory only, not a stage |
| NATS capability publishing | - | INC this session: no publish tool exposed |
| Live stage interaction/animation | Forge stage | I VV |

Registered-but-unused stages (no invocation evidence): see
`python scripts/workflow_evidence.py`. That includes `enhance.krita_manual`,
`refine.component_cleanup`, `enhance.component_polish`,
`verify.semantic_qa`, `verify.auto_qa`, `verify.visual_regression`,
`verify.speech`, `publish.psd2live`, and others. Registration is not usage.

## Tools, models, dependencies

- Host python (system 3.11): cv2, numpy, PIL, scipy, onnxruntime. No torch.
- `env-comfy` (ROCm, local 6700 XT): torch 2.9.1+rocm, transformers 5.27,
  ComfyUI. Used for BiRefNet matte (`matte_birefnet.py`, needs `timm`).
- ALONSO `C:\Users\1\knight-anime-studio\env-cuda`: torch 2.8.0+cu128,
  ComfyUI deployment `comfy-src` (deps installed via uv; `torchsde` etc.),
  DreamShaper XL Lightning checkpoint, SDXL VAE. GPU pinned by UUID
  `GPU-6906e27d-...` because torch's device 0 is the 4060.
- Krita 5.3.5 (`C:\Program Files\Krita (x64)`), plugin installed in
  `%APPDATA%\krita\pykrita\knight_polish`, enabled in `kritarc`
  (`[python] enable_knight_polish=true`). AI Diffusion plugin is user-level,
  GUI-only.
- ComfyUI local model paths via `comfy-src/extra_model_paths.yaml`
  (G:\LocalLLM caches); RealESRGAN anime 6B + x4plus available.
- Cloud inference: HYDRA/GOAT provider via `semantic_qa.py`
  (deepseek vision), `cloud_image.py` (Cloudflare workers AI),
  `image_router.py` (model registry). `knight_ai_gateway` MCP is read-only
  discovery in this environment.
- Ecosystem: SCULTA MCP available (Roblox procedural mesh - not used in this
  project yet); PSD2Live 4.0 MCP evaluated (registry `publish.psd2live`).

## Recipes and presets (validated)

From `workflows/pipeline_registry.json` (single source of truth; use
`capability_index.py --query "<task>"`):

- `hair.dreamshaper65.alonso` - DreamShaper XL Lightning @0.65, max_side 1440,
  Comfy on ALONSO 2060 (verified 2026-12-21).
- `hair.crown_split_reconcile` - crown band split, gate detail >= 90%.
- `hair.artist_correction_v6` - `workflows/corrections/claymore_front_hair_v6.json`.
- `krita.headless_plugin_job` - `krita_refine.py --run-job <job.json>`.
- `mouth.mesh_aware_interior`, `face.texture_restore_2048` (see registry).

## GPU routing

`workflows/gpu_policy.json` executed by `gpu_router.py`:
hair/general diffusion -> `alonso_2060` (http://127.0.0.1:8189 tunnel) then
`local_6700xt` (http://127.0.0.1:8188); decompose -> ALONSO only
(See-through never on the RX 6700 XT); interactive -> local. Routing is
live-verified (reachable + reported device name), never assumed.

## Successful vs failed techniques

Successful: measured crown duplicate detection + keep-best reconciliation;
canvas-origin fix for derived facial parts; aspect/bbox-affine render QA;
registered Krita plugin with job JSON; DreamShaper 0.65 on the 2060;
orchestrator-driven stage reuse; localized separation metrics.

Failed (recorded in `workflows/failed_approaches.json`, do not repeat
blindly): global warm-pixel purge; BiRefNet alpha; full-patch flow fill;
procedural-only repaint; AA on wisp edges; DreamShaper 0.50 on front hair;
SDXL refiner @0.65; smooth mouth shading; square-stretch QA normalization;
mis-centred master mapping.

## Acceptance criteria

Numerical gates (bundle IoU not regressed, coverage, face-skin MAE < 1,
material W1 not worsened, flat fraction <= 0.02) **and** enlarged visual A/B
at 100/200/400% against checker/black/white, composite inspection, and live
stage animation (blink 0/0.5/1, gaze, mouth, head turn). Numerical
improvement alone never promotes a candidate.

## Outstanding items for the incoming agent

1. 21 registered stages lack invocation evidence (see workflow_evidence).
2. ViTMatte / SAM2 / LaMa weights missing (only code in env-comfy).
3. Krita AI Diffusion and painterly corrections remain manual.
4. NATS publishing unavailable in this session (announce capabilities when
   the network tools are available).
5. HYDRA vision QA is advisory only, not integrated as a stage.
6. Mouth interior contrast still below the plan target.
7. V6 lacks semantic facial layers (pupil/highlight/closed lid/under-jaw);
   `facial_layers.py` now has the placement fix, backport pending.
8. `auto_qa` layer-space checks remain noisy on decomposition PNGs.
9. True hair-lock separation for bridged masses (flow watershed or manual).
10. ALONSO ComfyUI runs in a persistent ssh session, not a service.

## Session closeout (2026-12-21, second pass)

### Completed & promoted
- **Claymore (`80fee9f97e`)**: Replaced face-contaminated `full/back hair.png` layers with pure faceless silver hair from `head/claymore/back hair.png` (`後頭部` `skin_frac=0.0002`, `flat=0.0000`, `detail=7.08`), decontaminated crown edges, cleaned static baked eyes & center forehead smudge out of `輪郭ベース`, realigned all eye parts to measured sockets, rebuilt 4x supersampled sclera/iris/pupil/dual-glint highlight/winged lashes/closed lid/crescent under-jaw, rebuilt anti-aliased `口P2L_0` teeth/tongue, enabled `cornealGloss: true`. Verified on live WebGPU stage, `render_qa` PASS (`iou=0.9635`, `profile_corr=0.9992`), 0 audit defects.
- **V5 hair workflow across all operators (ALONSO RTX 2060, `hair.dreamshaper65.alonso`, DreamShaper XL Lightning @ 0.65)**:
  - `knight_operator` (`b2d7f016e5`): detail 3.01-11.21 -> 7.53-17.23, flat -> 0.000-0.015, W1 improved on back strands.
  - `knight_operator_v3` (`5cd8429896`): detail 2.90-14.14 -> 7.66-16.86, flat -> 0.000-0.005.
  - `knight_operator_v4` (`52bbb337b0`): detail 2.90-6.58 -> 7.42-11.52, flat 0.24-0.29 -> 0.000-0.009.
  - `knight_operator_v5` (`45112d9cd1`): detail 1.85-8.52 -> 9.53-12.59, flat 0.33-0.47 -> 0.001-0.005.
  - `knight_operator_v6` (`40289cdbf6`): superior existing V5 hair preserved; 7 Celeste facial layers backported.
- **Celeste demo facial parity**: 6/6 characters now carry `paintedBlink: true`, `browAmp: 15`, `瞳孔`, `ハイライト1`, `閉じ目`, and `顎裏` (`knight_operator_v5` emits right-eye parts where bangs occlude left eye).
- **Review workspace (`http://127.0.0.1:8801`)**: Added `GET /api/parity` JSON endpoint, Library parity matrix dashboard with quick actions (`Inspect`, `Compare vs Celeste`, `Stage`), fixed paired A/B synchronized viewer bug, added Compare filter chips (`all`/`diff`/`hair`/`eye`/`face`), background selector (`dark`/`checker`/`white`/`black`), alpha mask toggle, and `?tab=&b=` deep-linking. All workspace sheets refreshed (0 audit defects).
- **Registry**: Added `hair.pure_back_hair_swap`, `face.celeste_demo_upgrade`, and `verify.parity_matrix` to `workflows/pipeline_registry.json`. Verified discoverable via `capability_index.py`.
- **Tests**: `270 passed, 5 subtests passed`. All `pre_*` bundle backups preserved.

### Remaining visual & workflow deficiencies
1. **Claymore mislabeled decomposition layers**: `[12] 鼻` carries chest armor pixels and `[27]/[28] 眉R/L` carry shoulder armor pixels (kept intact so armor remains visible); proper semantic relabeling/extraction of dedicated eyebrows & nose belongs in a future decomposition/rig pass.
2. **Operators `後頭部` face-occluded center**: `knight_operator`, `v3`, `v4`, and `v5` still have face/skin pixels or flat occluded fill inside the center of `後頭部` (hidden behind `輪郭ベース` at rest, but visible if isolating `头发`). Replacing with pure faceless hair requires clean faceless source separation or manual Krita masking.
3. **`knight_operator_v4` render_qa IoU**: `0.8761` (still `PASS=True`, `profile_corr=0.9997`, sheet IoU `0.9777`, zero detached/misaligned layers) — slightly tighter silhouette margin against `rgba.png` than other rigs.
4. **Claymore mid-blink & teeth**: Full blink (`eyeOpen=0`) is crisp, while frozen mid-blink frames show slightly soft descending lid edges; `口P2L_0` teeth arch is clean and anti-aliased but further anatomical polish (hand-painted lip/teeth/tongue texture) can bring it closer to Celeste's illustrated mouth.
5. **Operator facial layers are procedurally derived**: `facial_layers.py` lifts/paints pupil, highlight, closed lid, and under-jaw from existing textures rather than originating from an NB3-style semantic decomposition.
6. **Workflow gaps carried over**: `knight_operator_v5` / `v4` / `v3` / `v1` automated `hair_polish` gate returned `kept=False` solely due to warm-pixel checks in the face-occluded center (requiring a face-occlusion mask in `hair_polish` semantic checks); ViTMatte/SAM2/LaMa weights still missing; HYDRA vision QA advisory only; NATS publishing unavailable; ALONSO ComfyUI runs in an ssh session rather than a service.

## Session closeout (2026-12-21, face reconstruction + Vesper)

### Lilith face reconstruction (`672cf0b08c`)
- Rebuilt `輪郭ベース` from her own artwork inside the rig silhouette (interior
  holes filled inside the convex hull + landmark prior; hair and lashes
  inpainted; centre seam removed).
- Rebuilt `白目R/L` (clean almond aperture), `瞳ベースR/L` (real ruby iris
  pattern clipped strictly inside the aperture), `瞳孔R/L`,
  `ハイライト1R/L`, `上まつ毛R/L`, `下まつ毛R/L`, `上まぶた肌R/L`
  (above the lash only - no pale crescent below the eye), `閉じ目R/L`,
  `眉R/L` and `鼻`.
- `model.curves` U/L/C now have exactly one sample per sclera pixel (the
  engine indexes `x - xa`); gaze travel uses the real visible aperture.
- Audit: IPD error 0.37 px vs source, iris-inside-sclera 1.0,
  sclera-inside-curves 1.0, iris palette dE 5.7 / 15.3, `paintedBlink: true`.
- Every prior bundle preserved as `pre_facerecon_*` backups.

### Vesper introduced end-to-end
- Source located: `inputs/Vesper.png` (WebP payload, 768x1376 RGBA).
- `init -> prep` (Forge prep preserves the original canvas and matte).
- Decompose on ALONSO RTX 2060 (`--device alonso --structure-opt`,
  421.1 s, 49 layers; the 4060 parallel-head variant failed, sequential is
  the proven path).
- `repair` (source clipping), `open-mouth`, `rig` (29 layers, Forge
  integrity gate reported accessory_leak / eyelash_clean / chin_notches /
  hair_white_fringe / neck_jaw_bite / bust_cups - recorded, not hidden),
  `register` (stage manifest + pages_dist synced).
- `face_reconstruct` (`7655e1c5cd`): mint spiral irises preserved from the
  source pattern (dE 8.0 / 14.5), IPD error 0.48 px, containment 1.0.
- Workspace regenerated; character selectable in the stage and the review app.

### Pipeline improvements (permanent)
- `scripts/canvas_transform.py`: one aspect-preserving source->canvas
  transform (square pad, never stretch) + `validate_transform`.
- `scripts/face_reconstruct.py`: generalized, spec-driven facial
  reconstruction (`workflows/face_specs/<id>.json`), source-pattern irises,
  strict clipping, curve sync, audit and A/B sheet.
- `facial_landmarks.py` no longer stretches non-square sources.
- Registry: `enhance.face_reconstruct`, `face.reconstruct_from_source`,
  `quality_rules.source_coordinate_consistency`.
- `scripts/face_reconstruct_test.py`: 14 regression tests (non-square
  source, skin-contaminated iris, oversized sclera/lid, curve/layer width
  mismatch, ring/spiral iris, hair overlap on the face base, source hue
  fidelity, audit detection). Full suite: 298 passed, 5 subtests passed.

### Review workspace
- Draggable A/B divider, synchronized facial close-up mode, fullscreen
  viewers, zoom/pan lightbox for every layer, persistent defect annotations
  (`POST /api/annotate`, `GET /api/annotations?id=`; character, bundle,
  version, layer, box, note, screenshot), responsive no-overflow layouts.
- Facial detail sheet tiles now tight-crop every layer to its content and upscale 8-10x, so tiny eye/lid/mouth parts are actually inspectable instead of near-empty checkerboards.
- All character workspaces regenerated.

### Known remaining defects
- Vesper face band MAE 28.97 (face base white-hair contamination 6.4 %,
  brow 76 % occluded by 前髪); Lilith face MAE 16.15 (baked dark features
  8.7 % in the face base). Both are dominated by the tiny face size of these
  full-body artworks on a 1024/2048 canvas, not by misalignment.
- The stage camera cannot be driven programmatically; facial close-ups are
  verified in the review workspace and the A/B sheets instead.
- `inputs/Lillith` (the user's source file) is intentionally left untracked.

## Closeout addendum (facial diagnosis pass)

- **Vesper face (`f69ee685af`)**: diagnosed before enhancing. Confirmed and
  fixed: left/right eye vertical asymmetry (10 px - now levelled), wrong
  facial draw order (16 layers re-sorted into the canonical Live2D order:
  sclera -> iris -> pupil -> glint -> lid -> upper lash -> lower lash ->
  closed lid), missing `眉L` and `鼻`, face-base interior holes that showed
  the neck as grey patches, and face-base hair baked in (landmark-prior alpha
  trim). Audited: IPD error -0.08 px, iris-inside-sclera 1.0,
  sclera-inside-curves 1.0, mint spiral palette dE 28.0/25.3, mouth mesh
  rest bbox bottom-aligned with the measured lips.
- **Reusable diagnostics**: `scripts/mouth_mesh_render.py` rasterizes the
  P2L mouth meshes at rest (the mouth is a mesh, invisible in layer
  composites) so mouth registration can be checked against source lips;
  `facial_landmarks.py` now pads non-square sources; `face_reconstruct.py`
  normalizes facial draw order and levels eye symmetry.
- Full suite: 298 passed, 5 subtests passed.

## Known defects still open
- Vesper face band MAE 29.08 (hair over the face and the pale face base
  dominate the metric); her brow is still partly occluded by `前髪`.
- Lilith face band MAE 16.15.
- Hair DreamShaper 0.65 pass not run in this session: ALONSO ComfyUI is not
  running and the 8189 tunnel is down; local ComfyUI (RX 6700 XT, :8188) is up.
  Commands when the tunnel is restored:
  `python scripts\hair_polish.py --id <cid> --mode full-hybrid --denoise 0.65 --max-side 1440 --stage --apply`

## Closeout addendum (hair reconstruction + DreamShaper 0.65)

- **ALONSO ComfyUI restored and verified**: service started in a persistent
  ssh session (CUDA_VISIBLE_DEVICES=1 = RTX 2060), 8189 tunnel live
  (`/system_stats` -> 200, `NVIDIA GeForce RTX 2060`, 11 GB free),
  `dreamshaper-xl-lightning.safetensors` present in `comfy-src/models/checkpoints`.
- **Real bug fixed in `hair_polish.py`**: inputs were uploaded before GPU
  routing switched `comfy_client.HOST`, so images landed on the local ComfyUI
  while the prompt went to ALONSO (`Invalid image file` on LoadImage). Routing
  now happens before the upload.
- **DreamShaper XL Lightning @ 0.65, max side 1440, 6 steps, cfg 2.0 on the
  2060** (verified runs):
  - Claymore: 4 hair textures, kept=True, IoU 0.9852; 後髪右束 detail
    18.5->35.2, 後髪左束 18.9->34.9, 後頭部 material W1 17.5->9.7.
  - Vesper: 4 hair textures, kept=True, IoU 0.9291; detail 3.6->21.9 /
    2.6->20.5, flat fraction 0.19-0.23 -> 0.00-0.02.
  - Lilith: 4 hair textures, kept=False (gate kept the existing hair -
    no churn without measured gain).
- **Semantic hair decontamination** `scripts/hair_semantic_cut.py` (registered
  `enhance.hair_semantic_cut` / recipe `hair.semantic_cut`): classifies each
  hair layer against its OWN k-means hair palette, cuts face/eye/lip/clothing
  contamination inside the face region with a curvature-smoothed feathered
  mask, never touches bangs, and reports `skin_frac_after`. Applied: Vesper
  `f946047f38`, Lilith `5eb4fcb30b`, Claymore `cfa4d4234b`.
- `scripts/mouth_mesh_render.py`: rasterizes P2L mouth meshes at rest for
  registration diagnostics.
- Tests: 301 passed, 5 subtests passed (incl. 3 hair-cut regression tests).

## Remaining honest limitations
- Semantic masks are heuristic: the source-skin evidence limits the cut, so
  some face paint can remain where the source face is occluded. A
  Celeste-benchmarked component gate (structural comparison rather than
  threshold checks) is the next step.
- Vesper face band MAE 31.86 / Lilith 16.24 remain dominated by the small
  facial resolution of full-body artwork; the visible neutral composite is
  much closer to the source than before.

## Resume

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
python scripts\workspace_server.py --port 8801
python scripts\comfy_client.py start
python -m pytest scripts -q
```

Workspace: http://127.0.0.1:8801/  · Stage: http://127.0.0.1:8798/stage/


## Permanent Default Workflow Policy (2026-12-21): V1 FIRST → SAVE BASELINE → VERIFY → OPTIONAL NON-DESTRUCTIVE REFINEMENTS

The recovered **December 18 V1 (`3061ace`)** workflow is now the **canonical default** for all new KNIGHT 2D Lab character models (`default_preset: legacy_v1_original_dec18` in `workflows/pipeline_registry.json`):

1. **Prep (preserve aspect ratio & valid alpha)**
   ```powershell
   python scripts\legacy_v1_pipeline.py --id <id> --input <original_art>
   ```
2. **Decompose (exact `3061ace` harness on ALONSO RTX 2060 12GB, `CUDA_VISIBLE_DEVICES=1`)**
   ```cmd
   env-cuda\Scripts\python.exe scripts\run_decompose_v1_3061ace.py ^
     --input studio\<id>\in\<id>.png --char-id <id> ^
     --out-full studio\<id>\out\full --out-head studio\<id>\out\head ^
     --resolution 1024 --steps 18 --head-steps 14 ^
     --depth-resolution 512 --depth-steps 1 --group-offload --psd ^
     --metrics-out studio\<id>\out\metrics.json
   ```
3. **Assemble, Package & Save Immutable Baseline (zero post-V1 stages)**
   ```powershell
   python scripts\legacy_v1_pipeline.py --id <id> --assemble-only
   ```
   Immutable outputs written to `outputs/studio/<id>/immutable_v1/`.
4. **Verify** — Register in Live2D Forge and inspect side-by-side at `http://127.0.0.1:8798/stage/compare_v1.html`.
5. **Optional Non-Destructive Refinements** — `hair_polish`, `hair_semantic_cut`, `face_reconstruct`, `rebuild_clean_back_hair`, `fix_face_alignment` are strictly **optional**, stage isolated candidates via `scripts/promotion_guard.py`, and require explicit SHA-matched approval before replacing active bundles.
6. **Rollback** — Restore any `pre_*` backup or `immutable_v1/<id>.packaged.k2d` and re-run `studio.py register <id>` + `production_sheets.py --id <id>`.

### Immutable V1 Quality References (SHA-256 Verified)
- `outputs/studio/knight_operator/history/2026-12-19_v1/knight_operator.k2d`: `D91A24AAB2219DE97FAED514ABC504A0B3CDBF3BC3A03A6FC3946C3FAFB42AA1`
- `outputs/studio/lilith_v1_baseline/immutable_v1/lilith_v1_baseline.packaged.k2d`: `C6ED01FA89F85DE4A2055B31016A7A1617B4752E49281C50E13AC5818D536EB4`
- `outputs/studio/vesper_v1_baseline/immutable_v1/vesper_v1_baseline.packaged.k2d`: `928FE7EAB85A38D731FB07DEB71FEDEC1BDF1120BEC458455787AFCC1BAEDCC6`

Full forensic report: `reports/V1-PIPELINE-REGRESSION-INVESTIGATION.md`
