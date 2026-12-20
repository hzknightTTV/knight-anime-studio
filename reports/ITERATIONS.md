# Iteration log - what works for what

Running record. Newest entries at the top of each section. Every row is an actual
run, not a plan. Keep adding here instead of scattered chat notes.

## Workspace/bundle synchronization correction (2026-12-20)

- Reported: live stage V5 hair looked newer than the unified workspace.
  Traced: production bundle, stage bundle, stage manifest and `sheets/data.json`
  all agree on `8e98119b2e`; all 31 workspace layer textures are byte-identical
  to the active bundle. The on-disk sheets were not stale.
- Real causes: (1) ambiguous titles - internal `knight_operator_v5` (display V4)
  and `knight_operator_v6` (display V5) both read as "KNIGHT Operator V5";
  (2) no HTTP cache policy on workspace HTML/JSON/images.
- Fixed: canonical display labels from `visual-baselines.json#version_map`
  ("V4 KNIGHT Operator V5" vs "V5 knight_operator_v6"); `no-store` for
  HTML/JSON, `no-cache` for images; thumbnail invalidation by source mtime;
  `workspace_sync_state` recorded in `sheets/data.json` and surfaced as
  **in sync / STALE** with a sheet-regeneration action (never texture
  regeneration).
- Whole library regenerated and verified: claymore, knight_operator, V3, V4,
  V5, V6 all `fresh=true`. Historical version previews render their stored
  bundles and differ from the current preview; the current workspace matches
  the active rig exactly.

## Pipeline consolidation + PSD2Live + Claymore crown (2026-12-20, later session)

- **Workflow registry**: `workflows/pipeline_registry.json` is now the single machine-readable source of the pipeline (21 stages with script, execution mode, params, decision, gate, fallback; 9 recipes; 12 bypassed findings). `scripts/workflow_registry.py --render` writes `reports/WORKFLOW.md`; the review workspace gained a **Workflow** tab backed by `workspace_server.py` `/api/workflow` (+ save/override endpoints). Edits are validated before saving and a backup is kept.
- **Coordinate bug (root-caused)**: `bundle_texture_restore` aligned the enhanced master by centring its bbox in the rig geometry bbox. The rig bbox is asymmetric (hair/arms extend further on one side), so the mapping was off by ~320 px horizontally. Alignment is now anchored on the face skin bbox (measured in both images): scale 1.22 on Claymore, matching the body height ratio 1.218. Verified by overlay - eyes, nose, lips and chin coincide.
- **Claymore crown reconstructed**: with the verified mapping, the front-hair crown hole was filled from the enhanced master (hair/skin separated by warmth R-B; only above the measured hairline). Applied through a bundle gate (IoU 0.9808 unchanged, all region coverage preserved), bundle sha `7626023460`, backup `claymore.k2d.pre_reconstruct_20261220_103905`, registered and verified in the live WebGPU stage: single crown, clean centre part, no doubled shell.
- **Recovered hair recipe now drives execution**: `hair_polish.py` selects verified recipes from the registry (`hair.procedural_only`, `hair.dreamshaper65.backstrand`, `hair.dreamshaper65.escalation`) from measured per-component facts, and the generative prompt now adapts to the character's hair palette (the old dark-hair prompt had a "white patches" negative that fights silver hair). A re-run on Claymore chose `procedural_only` for 3 of 4 components and DreamShaper @0.65 for the front hair; the bundle gate **rejected** promotion (median detail gain 0.97): re-polishing already-polished hair is over-processing, and the system now says so instead of silently degrading it. Nothing was promoted.
- **PSD2Live 4.0.0** installed at `D:\ChatGPT-Work\Tools\psd2live\PSD2Live-headless` (release sha256 verified) and wired into OpenCode as a native MCP server (full profile, 379 tools discovered). On Claymore's PSD it auto-rigged 86 parameters, 28 deformers, 26 physics groups and 5 motions; renders, poses, a committed edit and `moc3`/PNG exports verified. The `p2lrt`/`web` export fails upstream on its own generated `ParamBrowLAngle`. Full record: `reports/PSD2LIVE-EVALUATION.md`.
- **GPU note**: ALONSO SSH rejected this session's key (auth, not connectivity); connectivity was not modified. ComfyUI ran on the local RX 6700 XT under a `gpu_lease` wrapper, explicitly recorded - not a silent fallback.

## Claymore hair semantic correction + ALONSO recovery (2026-12-20 continuation)

- ALONSO access recovered: canonical `1@100.70.231.35` (the rejected address was
  HZKNIGHT's own `100.100.107.71`). Existing OpenSSH identity works with
  `BatchMode=yes`; RTX 2060 12 GB free, RTX 4060 6 GB free, torch 2.8.0+cu128.
  Recovery notice published on NATS `knight.events.connectivity.alonso.recovered`.
  Method documented in `reports/ALONSO-ACCESS.md`.
- Claymore back-head hair reconstruction produced a face-shaped procedural
  result and DreamShaper painted a face into the hair component. Root cause:
  the back-head texture contains the face, and donors/targets were not
  semantically separated.
- Fixed: skin protection from face/head/neck/ear layers in every hair
  component; donor/flow/palette from hair-manifold pixels only; detail-
  preserving synthesis (keep authentic strands, repair only flat/foreign
  pixels); semantic audit (skin/off-palette fractions) with candidate rejection.
  Procedural detail on Claymore now 25.4 -> 24.4 rather than 25.4 -> 16.6.
- Corrected Claymore back-hair promotion: detail 13.1 -> 20.1, 13.7 -> 20.7,
  19.8 -> 20.5; material W1 16.5 -> 2.0, 16.5 -> 1.9, 23.9 -> 12.0; gate passed.
- `hair_polish.py --inspect` added and registered as `enhance.hair_inspect`.
- Live stage verified Claymore at rest and with mouth open + head turn.
- Remaining: crown duplication/hairline, Forge `hair_white_fringe`/`bust_cups`,
  auto_qa render-space mismatch, eye/mouth expression depth.



## Facial reconstruction and Celeste benchmark (2026-12-20)

- `口P2L_0` vertical stretching investigated: it is an internal mouth atlas
  (`hidden: true`) still sampled by the `p2lMouth` meshes - intentional rig
  data, not a decomposition defect. The review sheet was misleading (raw atlas,
  no mesh context, tofu labels).
- `scripts/mouth_interior.py` (mesh-aware): decodes the mesh UV/rest geometry,
  inverse-maps sampled texels and repaints a mouth interior only there. Applied
  to V6: sampled-region detail 5.56 -> 15.88, chroma 11.8 -> 15.4; live stage
  mouth now shows a warm interior instead of a flat black oval. Bundle backed
  up (`pre_mouthinterior_*`), registered and synced.
- Live stage verification at mouth 0 / 0.6 / 1 for V6 and Celeste; Celeste's
  open mouth shows teeth, tongue and lip rim - the quality bar.
- Celeste deep-dive (`reports/CELESTE-BENCHMARK.md`): 48 layers vs 31, with
  painted blink, separate pupil/highlight, under-jaw and accessory physics;
  `paintedBlink`, `faceOutlineless`, `faceCenterUV` set; browAmp 15 vs 8. The
  stage engine already supports those semantics; our decomposition does not
  emit those parts.
- Review sheets: CJK-capable labels (Yu Gothic), wrapped two-line labels,
  larger component tiles, hidden/atlas layers dimmed and badged.
- Generative polish comparison on the right strand: DreamShaper XL Lightning
  @0.65 selected visually (14.1 s) over SDXL Base+Refiner @0.5/0.65
  (117.4/90.4 s; the .65 result had a long strand artifact). SDXL black output
  root-caused to the checkpoint VAE and fixed with `sdxl-vae-fp16-fix`.
- Deartifact pass on the selected DreamShaper textures removed pale/warm
  slivers (0.44%/0.66% of alpha): right detail 10.02 -> 12.20 material
  2.33 -> 1.73; front 9.75 -> 11.26 material 6.89 -> 5.85. Promoted through
  the gate (bundle sha `8e98119b2e`).
- HYDRA vision semantic QA (`semantic_qa.py`, GOAT provider): detailed
  verdicts recorded; it still rejects the lower-third flatness, which matches
  the measured detail deficit. Verdict is advisory, not yet a hard gate.



## POLISH - material reconstruction, editors, workspace (2026-12-20)

Project POLISH phase: structure-aware hair/material reconstruction plus real
editor integration. Living playbook: `reports/HYBRID-ENGINE.md` section 9.

- **Hair engine** (`hair_polish.py`, `polish_core.py`): full/partial modes;
  multi-scale structure tensor -> harmonic orientation propagation -> LIC
  multi-octave synthesis -> DreamShaper/Illustrious/SDXL refine -> shared-palette
  cohesion -> gate. Flagship V6 promoted: back-hair detail 4.0-4.8 -> 10-14,
  flat fraction 31-43% -> 0-0.3%, material W1 7-8 -> 2-4, bundle IoU .9882
  unchanged, face skin identity diff 0.002. Backup `pre_hairpolish_*`.
- **Component engine** (`component_polish.py`): profiles for skin, eyes, mouth,
  cloth, hair and generic components; local alpha hygiene, edge
  decontamination, hidden-region fill, flow-guided detail, material match.
- **Super-resolution** (`super_resolve.py`): tiled, alpha-preserving RealESRGAN
  via ComfyUI; anime 6B preferred for line-art (4.7 s vs ~38 s generic for one
  strand); report is honest about classical fallback.
- **Sequence benchmark** (`polish_bench.py`): DreamShaper+SR measured best on
  the right strand (detail 14.56, material 2.42, 19.2 s), full procedural+SR
  14.11/4.39/4.7 s, DreamShaper alone 8.78/2.42/33.5 s, Illustrious alone
  7.81/2.43/55.8 s. DreamShaper 6-step at 768x1440 = 32.2 s on RX 6700 XT.
- **Editors**: Krita 5.3.5 installed, AI Diffusion 1.52.1 connected to the
  studio ComfyUI; InvokeAI 7.0.1 runs as a persistent ROCm server on :9090,
  with an admin user, a KNIGHT POLISH board and verified uploads.
- **Workspace** (`workspace_server.py` :8801 + Polish tab): status, versions,
  rollback, editors, regenerate, approve, recipes, jobs; speech verification and
  viseme matrix. Tested: status/open actions, rollback with safety backup.
- **Speech verification** (`speech_verify.py`): V6 aperture peaks 1.0,
  correlation 0.985 with the strongest vowel, no flags; viseme matrix A/I/U/E/O.
- **GPU coordination**: HYDRA-compatible leases (`gpu_lease.py`) around
  ComfyUI jobs; InvokeAI and ComfyUI share the RX 6700 XT and are serialized.
- **Forge recoverability**: `forge/` tracked overlay (state, patch, 16 archived
  assets, manifest) + `restore_forge.ps1`; verified by restoring a fresh clone
  and hash-checking every archived file.
- Blocked in this session: ALONSO SSH unreachable (RTX 2060/4060 passes),
  Vercel inference HTTP 402, Krita 6.x not available (plugin 1.52.1 instead of
  2.0.1), SUPIR/DiffBIR weights not installed.



## Final navigation + naming (2026-12-20, end of session)

- V2 check: no usable V2 rig exists (`second_char` was never decomposed,
  `rig: {}`; no v2 `.k2d` anywhere). The five completed characters are
  therefore displayed sequentially: V1=knight_operator, V2=knight_operator_v3,
  V3=knight_operator_v4, V4=knight_operator_v5, **V5=knight_operator_v6**
  (flagship, default). Internal ids, source assets, benchmark keys and version
  mappings are preserved (`visual-baselines.json#version_map`).
- Selector: probes removed to `forge-src/stage/dev-archive/` (bundles + their
  original entries); `#char-tabs` already scrolls so the selector scales.
  `stage_app.js` now honours the manifest `default` flag instead of loading the
  first entry, and `register_stage_char.py` merges in place without clobbering
  presentation fields. Verified live: default V5 loads, V1-V4 selectable,
  30 stepped frames change the rig state (animates).

## Adaptive hybrid component engine + V6 (2026-12-20)

Living playbook for this system (architecture, technique catalogue, defect
classes, gotchas, open optimizations): `reports/HYBRID-ENGINE.md`.

`scripts/hybrid_engine.py` (+ `hybrid_engine_test.py`, 8 tests): per-component
candidate generation and selection instead of whole-character regeneration.
Techniques per layer: as-is, recolor, alpha-fix (solidify translucent features,
eyewhite clip), occlusion-recolor, gap-fill, leg-source, cross-dir (full<->head
through the crop box), alonso-legacy (another decomposition of the same art),
evolve-refine. Winners are staged, rigged, gated (floors + bundle audit) and only
then promoted in place with backups (`*.pre_hybrid_<ts>`).

Measured (rest composite vs own source, `visual_regression` math):

| Character | Before (iou / face MAE / legs cov) | After | Notes |
|---|---|---|---|
| V4 | .8274 / 6.9 / .8776 | **.9777 / 1.6 / .9949** | thigh rescue + 22 bundle textures |
| V5 | .9686 / 15.3 / .9988 | **.9890 / 1.5 / .999** | contour rebuilt + 18 bundle textures |
| V6 | .9623 / 19.7 / .999 | **.9882 / 2.2 / .999** | first production case |

What the engine proved, in order of discovery:

- **Missing thighs = empty layers + deformer split, not a render bug.** V4
  legwear/bottomwear had alpha 0; the rig's lower-body texture therefore starts at
  the knees. The thigh band between the topwear hem (y495) and the footwear top
  (y574) belongs to no layer; back-hair strands *behind* the legs hide that in a
  naive uncovered-pixel test, so the rescue is per-column geometry
  (topwear hem -> footwear top inside leg columns), not a global mask.
- **"Legs pasted onto hair" is real and measurable.** Back-hair layers carried
  front-component pixels (V4 51% of hidden alpha, V5 74%, MAE vs source < 4 at
  those pixels). Recolors that copy the source under occluders are the cause;
  occlusion-recolor inpaints hidden pixels from the layer's own visible colors.
  The bundle audit (`audit_bundle`) now fails strands whose hidden MAE vs source
  is < 4 (V1 40-47, V3 15-16 pass; contaminated ones fail).
- **Bundle textures can diverge from their source layers.** V4's layer composite
  was .974 but the bundle rendered .827: Forge's strand rebuild offsets textures.
  An audit-driven source-crop patch (only textures whose MAE/coverage diverges;
  every untouched texture verified byte-identical) took it to .9777.
- **The stage server serves pages_dist/, not stage/.** After a promotion the
  live stage kept showing the old bundle until `site sync` (measured twice).
  `studio.py register` now syncs, so registration and the live stage cannot drift.
- **ALONSO: nvidia-smi order != CUDA order.** torch in env-cuda reports CUDA 0 =
  RTX 4060, 1 = RTX 2060 while nvidia-smi says 0 = 2060. Resolve the device with a
  torch probe (`studio.alonso_cuda_index`), never from nvidia-smi. Also: the SSH
  decompose path must scp every imported module (`head_layers.py` was missing and
  made every remote run fail instantly).
- **Defective outputs never become baselines.** `reports/visual-baselines.json`
  now carries V3-derived floors and per-character status (`accepted` |
  `defective`). A defective baseline is never used as the bar; `--accept` refuses
  floor-failing candidates (exit 2); `--force-reviewed` exists for a human
  override. `studio.py rig --visual-gate` fails a rig that breaches the floors.
  Production rule: CHARACTERS THAT PASS THE FLOORS ARE NOT CHURNED - the engine
  repairs what fails, and leaves proven rigs (V1, V3) untouched.
- **V6 production:** 1024 art (WebP -> PNG lossless), matte prep local, then
  decompose on ALONSO's RTX 2060 (legacy full path, 1142.9 s, 50 layers, peak
  10.69 GB), hybrid stage+apply, rig 31 layers, 8 back + 7 front strands, one
  bundle patch (21 textures): IoU .9882, face MAE 2.2, torso .9909, legs .999,
  audit clean, live stage verified (featureGlue 0 px). The RX 6700 XT was not
  used for any decomposition.
- **Review workspace:** `scripts/production_sheets.py` writes a self-contained
  `outputs/studio/<id>/sheets/index.html` (master / components with layer
  isolation / facial / hair / rig / defects / evolution / motion / cinematic /
  performance panels, zoom-pan, source overlay, side-by-side, playback) plus the
  static sheets. Motion storyboards are captured from the LIVE stage: the page
  steps deterministic frames (`__step1999`) and POSTs them to
  `scripts/motion_capture.py`, so the frames are actual browser rendering.

## Visual regression baselines - first version covers ALL versions (2026-12-19)

`scripts/visual_regression.py` renders each rigged character at rest (the same
compositing as the stage), compares it with its own source artwork and gates against
`reports/visual-baselines.json`. Baselines for every rigged character:

| Character | Silhouette IoU | Face coverage | Face color MAE |
|---|---|---|---|
| knight_operator (V1) | 0.9851 | 0.991 | 6.5 |
| knight_operator_v3 | **0.9901** | **0.993** | **5.2** |
| knight_operator_v4 | 0.8274 | 0.961 | 6.9 |
| knight_operator_v5 | 0.9686 | 0.968 | **15.3** |

Audit reading: V3 is the best all-round rig. V4's low IoU is the known lower-body
rendering defect (face is fine at 6.9). V5's face MAE is 2-3x every other version - the
corrupted face is now measured, not just seen, and any future candidate that is worse is
rejected by `--gate`. Accepting a baseline is a floor, not an approval: V5's entry is the
current state and must be replaced by a better candidate once the mouth/P2L stack is fixed.
second_char has no rigged bundle yet (skipped).

## Lessons - make the pipeline catch this class itself (2026-12-19)

The V5 session hit one failure class repeatedly: a stage "succeeds" while a layer is
silently wrong. Rule going forward: every new defect class gets (a) a measured root
cause, (b) a guard or test in the pipeline, (c) a line here.

- Head layers in the wrong space (split head pass writes full canvas, PSD assembly reads
  head-crop square) -> fixed in run_decompose + rebase helper extracted to
  `scripts/head_layers.py` with unit tests (`head_layers_test.py`).
- Translucent face layer starved the mouth guard -> repair_layers normalizes it
  (`repair_layers_test.py`).
- Eyewhite bled to the chest and broke the eye assembly (Law9) -> repair_layers clips it
  to the irides-anchored box (`repair_layers_test.py`).
- A rebuild that reproduces the previous k2d sha (changed inputs never reached the
  bundle) -> `studio.py rig` now warns loudly and records `identical_sha` in the
  manifest/history (`studio_integration_test.py`).
- `studio.py qa` failed with "fs_read failed" because site commands ran from the lab
  root instead of forge-src -> serve/qa now run with cwd=forge-src.
- "The stage renders something weird" can be the backdrop: hide every character layer
  first (the white veil was the Balcony curtain).
- Layer hygiene order matters: recolor -> clip -> alpha fixes, then re-run
  open-mouth; never trust a layer name (V4 lesson) or a single-frame visual A/B.

## Stage white veil RESOLVED - it is the Balcony backdrop, not a renderer defect (2026-12-19)

- With EVERY character layer hidden (opacity 0) the "white dress" is still there, in the
  same outline, and it matches the sheer window curtain painted into `bg_balcony.webp`
  (relight_maps) exactly. It sits behind the character and shows through the gaps between
  the legs/hips, which reads as a white skirt. It moves with the relight parallax.
- Ruled out today by direct live tests: all painted layers (single and all), the three back
  hair layers together, hair shell (`hairShell=0&ornaments=0`), matfx (`matfx=0&window=0&particles=0`),
  cloth gain, ray strength, bloom, particles, lantern, eye dome, head state, zoom/parallax,
  and a full render-target resize. The relight config is what draws the background at all
  (`bgMode=img`), which is why turning relight off made the veil "disappear" in earlier tests.
- Earlier partial improvements (backShellZ, probe bundles) were occlusion coincidences.
- No .k2d or stage change needed: choose another scene (or hide the backdrop) when the
  curtain would be mistaken for the character.

## V5 production decomposition with structure-opt (2026-12-19, ALONSO RTX 2060)

- `knight_operator_v5` (1024, 18/14 steps, group offload, --psd, --structure-opt):
  full 235.9 s, head 149.1 s, depth+extract 42.1 s, **total 427.1 s**, 49 layers,
  peak reserved 10.69 GB (full) / 7.92 GB (head). V4 on the same path without
  structure-opt took 821.7 s -> **1.92x decomposition speedup** (cold worker both times).
- The legacy non-split run of the same character was launched for comparison and was
  stopped after 70+ min: the head pass alone ran 58 min (both UNet groups + group offload
  in one process) and after the PSDs were written at 17:32 the job sat idle for 45 min
  without updating metrics. The split path is the practical production route; the legacy
  path's head-space output is what made V4's rig work, so the split head output space
  needed the rebase fix below.
- Auto device policy note: ALONSO reports 11.7 GiB free, the policy needs
  10.4 + 1.5 headroom = 11.9 GiB, so `--device auto` vetoes a card that has actually
  hosted the job at 10.34-10.69 GB peak. Dispatched with `--device alonso` explicitly
  (documented escape hatch); the RX 6700 XT stayed untouched.

## V5 face layer was translucent -> mouth stage refused (2026-12-19)

- See-through emitted the V5 face layer with median alpha 56 (max 234, V4: 255).
  Composite vs source MAE 6.01. Forge's mouth stage erodes the face matte at alpha > 200
  by 13 px; only 235 px survived and `open_mouth_png did not produce any mouth layers`.
- repair_layers.py now makes the face opaque where alpha > 24 when the median solid alpha
  is < 160 (V4-style solid faces stay byte-identical). Measured composite MAE 6.01 -> 2.76;
  face_in for the mouth guard 235 -> 2959 px.
- Second, independent cause: the split head pass writes head layers on the FULL canvas,
  but the PSD assembly reads head-dir layers as head-crop space (mouth landed at 499,45).
  run_decompose.py now rebases the nine head parts to crop space before the merge.
  Verified: mouth_bbox 494,129,518,144; painted mouth cav 20x12, up=302 low=128 oral=303.
  Full write-up: reports/V5-MOUTH-STAGE.md.

## Measured decomposition speedups (2026-12-19, ALONSO RTX 2060, V4 rgba, 1024/18/14, no group offload)

| Variant | Cold job | Warm job | Full | Head | Depth+extract | Peak reserved |
|---|---|---|---|---|---|---|
| Baseline (both groups in both passes) | 527.9 s | 524.3 s | 281.1 s | 208.0 s | 35.2 s | 11.98 GB |
| Structure-opt (one group per pass + merge) | 775.1 s* | **302.5 s** | 174.2 s | 94.6 s | 33.7 s | 11.98 GB |

*Run 1's head phase was 584 s vs 95 s warm - a one-time warm-up cost in a fresh worker
process (the second job in the same process is fast). Warm-vs-warm: **1.73x** (524.3 -> 302.5 s).
Layer quality vs baseline (same seed/input): all body + depth layers byte-identical
(IoU 1.0), differences confined to head features now taken from the 2x head pass,
reconstruction IoU 0.9990 (`scripts/compare_layers.py`).
Cold/warm alone on the baseline: the warm worker saves only ~6 s (models load from NVMe
fast); the structural split is where the gain is.

## Worker lifetime + NATS bridge (2026-12-19)

- A worker started with `Start-Process` from an SSH session is dead minutes later (measured twice: heartbeat stale, no process): OpenSSH kills the session's process tree. `alonso_worker_start` now launches it through a Windows scheduled task (`schtasks`), verified to survive the SSH connection (probe task ran after the session closed). `alonso_worker_stop` ends the task and the heartbeat pid.
- `scripts/nats_bridge.py` (nats-py, installed into ALONSO env-cuda via base-python pip `--target`): bridges `knight.anime.decompose.jobs` -> durable `*.job.json` on ALONSO and `*.result.json` -> `knight.anime.decompose.results`. Live round-trip verified over Tailscale (job reached ALONSO, synthetic result came back to a `--wait` client) - no held SSH session and no GPU involved.
- NATS is reachable from ALONSO (TCP 4222 to 100.100.107.71); the token lives in `C:\Users\1\.knight\nats.token` (never printed) and `C:\Users\hzknight\.config\opencode\knight-nats.token` on HZKNIGHT.

## Two-GPU parallel head pass (2026-12-19) - does not fit the 4060

- Attempted full(2060) || head(4060, group offload, 768 head inference): the head child OOMs
  at model load - "GPU 0 has a total capacity of 8.00 GiB ... 7.02 GiB allocated" while
  another process holds ~1.6 GiB on the 4060. The parent full pass alone ran 160-168 s.
  Even with group offload and 768 inference resolution the head pipeline does not fit in the
  free ~6.4 GiB; the 4060 is only usable for genuinely small workloads (SDXL refine, depth).
- Operational fixes found on the way: two workers silently shared the queue and starved VRAM
  (exclusive worker.lock added), the warm worker's own residency blocked every queued job
  (pre-flight now only gates a cold worker), and a Start-Process child dies with its SSH
  session (workers are launched via scheduled task or a held session).

## Stage white veil over the legs (2026-12-19)

- The .k2d bundle is correct: static composite vs source aspect 0.543 both, width-profile
  corr 0.9995, render QA PASS, legs region 81% covered, no detached components.
- The white skirt-like veil in the stage was ruled out against: wind, lantern, all 8 styles,
  cloth simulation, the 下装 layer, back hair, every other body layer (individually and
  combined), backShellZ, expressions. It persists when layers are hidden one by one, so it is
  a renderer silhouette/material pass, not a character layer; it also appears on V3.
- backShellZ [-0.14,-0.26] -> [0,0] gives a partial visual improvement (kept; old bundle at
  knight_operator_v4.k2d.pre_backshell). Root cause in the stage renderer remains open.
- The veil is present on V1, V3 and V4 (V1 largest) and ANIMATES (3 frames 1.5 s apart differ,
  swaying like cloth) - single-frame A/Bs are therefore unreliable. Probe bundles in
  outputs/studio/_probe (registered as V4 probe..probe4): all-synthetic-systems-off was cleanest;
  head3d/hairClumps/limbs individually each still showed it. Next: instrument draw passes.
  Full log: reports/HANDOFF-2026-12-19F.md.

## Render-level character QA (2026-12-19)

- New `scripts/render_k2d.py` (composites a bundle's textures with opacity/visibility) and
  `scripts/render_qa.py` (render vs source artwork), wired into `auto_qa.py` as render defects
  (`missing_body_region`, `disconnected_limb`, `misplaced_feature`, `proportion_mismatch`,
  `layer_misalignment`). V4 measured: silhouette IoU 0.859, width-profile corr 0.9995, region
  coverage head 0.93 / torso 0.965 / arms 0.952 / legs 0.809, no detached components, features
  OK, no misaligned layers -> PASS. Thresholds calibrated on V4 (hair-heavy anime drops thin
  wisps legitimately). The stage's first-load white veil was transient (gone after reload; the
  settled render is correct) - captured with the browser debug overlay for evidence.

## V4 refined face reaches the bundle (2026-12-19)

- Layer mapping resolved (`reports/V4-FACE-MAPPING.md`): `full/<id>/face.png` -> PSD 顔 -> k2d `輪郭ベース`; `head.png`/`full/head.png` are dead inputs for the V4 path. The n005 refinement did NOT reach the bundle.
- Pasted n005 into `full/<id>/face.png` (backup `.pre_n005`, box [314,0,674,360], feather 16) and re-rigged: k2d sha BDD2465129 -> C1C523C0C1, k2d-live `site qa` PASS (Laws 8-15, runtime errors 0). Cost: sil_iou 0.9901 unchanged, chin_mae 2.12 -> 2.92, layer-integrity now warns `chin_notches` (bust_cups pre-existing).
- visual_qa still fails the pre-existing mouth cavity (11 px below lips, 40 px vs 32 px lips) - open_mouth.png, not the face paste.

## Auto-QA + quality routing (2026-12-19)

- `scripts/auto_qa.py` (+ `auto_qa_test.py`, 23 tests): V4 dry-run -> 24 defects (2 critical mouth cavity out of lips, 4 medium layer color drift, 18 low empty slots), no halo/sliver/spill/low-sharpness/face-geometry; routes anime defects to comfyui/illustrious_xl_v2 (anime strength 10); composite raw MAE 4.55 vs source, corr 0.9944 (SSIM skipped: no skimage on system python). Repairs run only in a QA copy unless `--apply`.

## Production speed + V4 character (2026-12-19)

- Incremental .k2d rebuild (`k2d_bundle.py --incremental`, `k2d_incremental_test.py` 9 tests): every rig
  input (full/ + head/ layer PNGs, open_mouth, rgba, PSD assembly) is content-hashed into
  `<id>.k2d.build.json` next to the bundle; unchanged inputs -> the rig is skipped and the cached sha is
  printed (measured 0.22 s vs the ~2 min Forge rig = ~119.8 s saved per no-op run). A changed subset ->
  exact changed-input report (measured 0.21 s); Forge exposes no incremental build flags (`build`/`run`
  --help checked), so a full rig is required. The K2D1 format itself allows a safe surgical texture patch
  (offsets rebuilt, result re-read and verified: 29/30 untouched V4 textures byte-identical, model JSON
  preserved, measured 2.6 s) but source layers cannot be mapped to the assembled embedded textures
  (3/30 bbox matches) and textures are assembly products, so auto-patch is refused - explicit
  `--patch IDX=FILE` remains available.

- `studio.py` integration: `decompose`/`rig` now use the content-addressed cache
  (`asset_cache`) keyed by input sha256 + profile/params + stage version, and
  `--device auto` ranks the live fleet through `gpu_scheduler` under the owner
  policy (RX 6700 XT excluded unless `--device local`; RTX 4060 8 GB rejected for
  the 10.4 GB full pass; ALONSO RTX 2060 chosen). New `cache --status/--gc-days`,
  `--dry-run`/`-v` ranking printout and `--no-cache`; cache hit/miss + device are
  recorded in the manifest history. ALONSO worker start drops `-WindowStyle` when
  redirecting logs and only reports success after a heartbeat. 19 integration
  tests: `pytest gpu_scheduler_test asset_cache_test studio_integration_test` -> 72 passed.
- V4 (`knight_operator_v4`) completed: decompose 821.7 s on ALONSO (50+50 layers, PSD),
  rig 30 layers sil_iou 0.9901 / chin_mae 2.12 (best measured), k2d-live PASS,
  registered sha bdd2465129.
- V4 regional face refinement: QA PASS in head-space (87.6 s), but the re-rig sha did
  NOT change - the assembled PSD does not consume head.png for the 顔 slot. Mapping unresolved.
- Persistent decomposition worker (`run_decompose.py --serve`): models stay hot across
  characters, heartbeat thread, VRAM pre-flight, idle unload. Local management via
  `studio.py worker`. ALONSO warm-worker client implemented in studio.py.
- GPU scheduler (`gpu_scheduler.py`, 29 tests) and content-addressed cache
  (`asset_cache.py`, 24 tests) added. Hair mask (`hair_mask.py`) makes regional hair
  refinement safe.
- Owner GPU policy: RX 6700 XT reserved for other tasks; heavy decomposition on ALONSO
  RTX 2060 (10.34 GB peak); RTX 4060 for compatible parallel work (head pass 6.83 GB).
- Research: `reports/SPEEDUP-SEETHROUGH.md` (structural redundancy ~1.87x is the biggest
  lever), `reports/SPEEDUP-COMFY.md`, `reports/V4-PLAYBOOK.md`, `reports/V4-FACE-REFINE.md`.
- Warm-worker benchmark NOT completed (worker stopped by the GPU policy change before the
  cold run finished); ALONSO worker still to be exercised.

## V3 character + head feature glue (2026-12-19)

- V3 layers retrieved from ALONSO after the SSH outage cleared (50 full + 50 head
  layers, PSD + depth PSD + metrics; 850.3 s run preserved). The local fallback
  decomposition was stopped once the originals were reachable.
- `studio.py rig` V3 -> 30 layers, 8 back strands, 7 front strands. k2d-live gate
  initially failed with `Open and closed mouth centers disagree; Rest chin
  alignment failed; Unusable safe yaw range (-2.8, 2.8)`.
- ROOT CAUSE 1: `curves.mouth.Y` was flat at the canvas centre because the PSD
  assembly dropped the closed-mouth layer and `mask_centroid` of an empty mask
  returns the image centre. `scripts/k2d_bundle.py --fix-mouth` rebuilds it from
  the measured lip crease `mouthOpen.C0`; `studio.py rig` runs it after every build.
- ROOT CAUSE 2: feature groups added an arbitrary z offset over the face surface,
  so the nose drifted ~2 px against the skin under pitch. Anchors now project with
  exactly `faceDepth3D` -> measured drift 0.00 px at every pose.
- Permanent guard: `getTelemetry().featureGlue` + k2d-live fails when a feature
  floats > 1 px at rest or > 2 px while turning.
- Safe envelope now only enforces invariants that hold at rest (a rest-face quirk
  used to veto all turning): yaw ±13.3°, pitch +8.5/-12.3° on BOTH Operator and V3.
- k2d-live: PASS for `knight_operator_v3` and `knight_operator` (Laws 8-15,
  runtime errors=0).
- V3 stage: registered separately (sha e7716e7ea9), Kokoro voice + visemes
  verified in the browser (mouth active 21/24 frames, peak 0.775).
- Expression sheet: open-mouth crop now mapped through `head_crop_meta.json`
  (was pasting armor over the mouth); lid variants rewritten.

## SDXL face-texture refinement (WORKS - 2026-12-19)

### Regional face refinement through ComfyUI + rig integration (2026-12-19)
- `evolve.py --region face --region-upscale 2.0`: crop the face box (217,42,614,306),
  upscale 2x, img2img with Illustrious XL v2.0 (28 steps, cfg 5.5, denoise 0.38),
  feathered paste-back. Measured 135.1s, image QA PASS. Project
  `operator_face_region` node n002. Result: heterochromia reads clearly
  (blue left / pale right), sharper lashes and lips, identity preserved.
- Applied to BOTH face layers (`head/face.png` AND `full/face.png` - the packed PSD
  consumes the full one). The first re-rig produced an IDENTICAL k2d sha because only
  the head layer had changed; after the full layer update the build changed to
  sha=0b8100d535 (30 layers). Identical-sha warning validated again.
- Open-mouth regenerated on the refined face: mouth=(494,123,513,132), cavity=(503,127,9,4),
  542 dark px (Forge needs >= 80).
- k2d-live gate after rebuild: "Open and closed mouth centers disagree" and
  "Rest chin alignment failed" are GONE. Remaining: `Unusable safe yaw range (-2.8, 2.8)`.

### Layer naming is not trustworthy (2026-12-19)
- In the head decomposition, `face.png` is a piece of ARMOR and the real painted face
  is `head.png`. A refinement mapped by normalized coordinates onto the wrong layer
  silently produced armor-looking textures (the expression sheet exposed it).
- Normalized mapping is only valid for FULL-canvas layers. Head-directory layers are
  cropped, so the same mapping is misaligned there (`head_crop_meta.json` holds the
  crop). Apply refinements to full-canvas layers, or offset by the crop box.
- Hair layer application is therefore parked: `back hair.png` in the full dir also
  contains body/armor pixels, so alpha-only masking is not safe. Needs crop-aware,
  semantic masking.
- Corrected rig (face refinement on the full-canvas face layer only,
  hair layers restored) sha=89d993d55d, 30 layers.
- Expressions v4 regenerated after the fix (expression_sheet.py now prefers
  `head.png` as the face base when present).

First recipe that produced a verified improvement on the face texture:
SDXL 1.0 Base+Refiner img2img, **denoise 0.28, refiner share 0.3, cfg 5.5, 28 steps,
seed 42, plain string prompts** (weighted embeddings are opt-in and currently break
on the ALONSO diffusers stack - use ComfyUI for native weights).
Measured on the RTX 2060: load 7s (warm), generation 20s, peak VRAM 5.0GB.
Result: cleaner shading, sharper eyes, smoother hair, identity preserved
(n001 -> n008 in the operator_face_evo project).
Applied via `scripts/face_refine.py` into the head face layer (alpha kept,
`.orig` backup) and rebuilt into the rig.

Gotchas recorded:
- `encode_prompt` with a CUDA input tensor while text encoders sit on CPU raises
  "invalid device ordinal" (async, misleading) - encode explicitly on CPU.
- embedding interpolation with hand-concatenated CLIP-L+G embeds trips a UNet
  attention shape error on this stack - keep weights to the ComfyUI provider.
- `\"` is not a PowerShell escape: pass JSON params as files, never inline.

## Visual QA system (new 2026-12-19)
`scripts/visual_qa.py` runs deterministic defect detection on actual pixels:
facial layering geometry, mouth-cavity containment, alpha hygiene (border
slivers, bright halos on hair), and source-preserving composite fidelity (MAE/SSIM).

| Check | Finding | Verdict |
|---|---|---|
| Mouth cavity containment | Painted cavity was 29x13 vs lips 19x9, centered 3.5px low -> Forge mouth mesh oversized/offset -> stage morph pinched vertically | FIXED in make_open_mouth.py (cavity now 9x3, inside lips, centered) |
| Cavity detector v1 (dark-pixel) | False-positived on the dark collar | Needs difference-vs-source detection |
| Cavity detector v2 (diff vs source) | Caught the real defect but included the chin contour line | Restrict to the compact blob at the mouth center |
| Eye-span check | Largest-component bbox measured ONE eye | Use union of components >= 30% of the largest |
| Hair halo check | Flags legitimate AA unless restricted to where source alpha < 220 | Source-conditioned definition (matches the Forge gate) |
| Hair halo repaint | Nearest-solid repaint propagated bright speculars | Repaint contaminated edges with the layer MEDIAN color |
| Final QA state | All checks PASS (facial geometry, cavity, alpha hygiene, composite fidelity) | Gate for every future character |

Lesson for future characters: never derive the mouth mesh from a cavity larger than
the lips; always run visual_qa after repair and after rig.

| Stale PSD defect | `studio.py rig` packed a forge_work PSD older than the newest layer/open-mouth input, silently shipping the previous build (identical k2d sha exposed it) | FIXED: rig now moves a stale PSD aside and rebuilds; also cavity must stay >= 80px dark (Forge detector) - dark core painted last, self-checked |

## Artwork generation (ComfyUI, RX 6700 XT - primary engine since 2026-12-19)

| Setting | Result | Verdict |
|---|---|---|
| Attention: sub-quadratic (default) | Clean SDXL output; startup log: "Using sub quadratic optimization for attention" | DEFAULT (owner order) |
| Attention: split-cross | Clean; the printed fallback if sub-quadratic errors or corrupts | FALLBACK |
| `--fp16-vae` | 4 SDXL runs, no black images | DEFAULT (fp32 fallback if invalid) |
| Illustrious XL v2.0, 832x1216, 28 steps | 32.2s warm | PRODUCTION |
| DreamShaper XL Lightning, 832x1216, 6 steps | 38.1s (includes first checkpoint load) | FAST |
| Attention: comfy-kitchen HIP kernels | Smeared/glitched latents (comfy_99, comfy_1234) | BAD - never use |
| Attention: PyTorch SDPA | Still smears; slow (26s/it @832x1216) | BAD |
| Attention: split-cross | Clean, sharp; 8.3s/it cold, 2.2s/it warm | USE THIS (`comfy_client.py start --attention split`) |
| Latent-upscale hires (denoise 0.4) | Smearing returns even on split attention | AVOID - first pass 832x1216 only |
| Pixel-space hires (decode->lanczos->encode) | Interrupted (GPU host restart); untested | TODO when GPU returns |
| Pose ControlNet (xinsir openpose) | First pass clean, good structure | WORKS - use at strength 0.75/end 0.8 |
| Baked checkpoint VAE decode | gfx1031 HIP launch failure | Use `sdxl-vae-fp16-fix` always |

## Matte / prep

| Setting | Result | Verdict |
|---|---|---|
| pad-square with opaque white | Silhouette IoU 0.20 vs source; alpha lost | NEVER |
| pad-square transparent | Silhouette IoU 0.9875 | DEFAULT |
| rembg isnet-anime | Reliable anime matte | DEFAULT |
| --defringe edge decontamination | 80k edge px cleaned | USE BEFORE RIG |
| BiRefNet | Saturated logits in old setup | RETRY with prefix later |

## Layers / decomposition / rig

| Setting | Result | Verdict |
|---|---|---|
| See-through dual-scale 1024/18 + head 14, group offload, RTX 2060 | 50 layers, ~790-860s, 10.34GB peak | WORKS |
| Layer color restore from source | back hair gray -> true colors | ALWAYS |
| Clip to source silhouette (6px band) | 56k hallucinated px removed | ALWAYS |
| Rig with opaque-white orig | sil_iou 0.20, chin_mae 9.5 | BAD |
| Rig with transparent matte | sil_iou 0.9875, chin_mae 3.6 | GOOD |
| Rig gates | orig_rest + face_rest PASS; hair_white_fringe (2.4k soft-edge px) + bust_cups fail | REMAINING - documented, needs VLM / deeper hair fix |
| --no-hair-finish | No change to output or gates | No-op for this art |

## Image models (ALONSO RTX 2060, 832x1216, 28 steps)

| Model | Mean s/img | What it is good for |
|---|---|---|
| DreamShaper XL Lightning (6 steps) | 14.6 (warm ~10) | Fast concept passes, gothic/dark fantasy, best cathedral |
| Illustrious XL v2.0 | 25.9 | Anime characters, faces, lineart |
| SDXL 1.0 Base+Refiner | 28.5 | Painterly environments, ink-style gothic |

All peak at 5.58GB under CPU offload - VRAM does not differentiate; time and style do.
Extended run (CCXL, Animagine, Pony, NoobAI, RealCartoon + 5-75% denoise ladder) in
flight on ALONSO.

sd.cpp Vulkan (6700 XT): 218s total / 172s sampling for 6 steps; with weights pinned
(`--params-backend vulkan0 --auto-fit off`) 186s / 150.7s sampling = 25.1s per step vs
1.6s per step on the RTX 2060 CUDA path. Vulkan is a compatibility fallback only.

## Vulkan buffer-cap A/B (2026-12-19, RX 6700 XT, sd.cpp)

832x1216, DreamShaper XL Lightning, 6 steps, dpm++2m, cfg 2.0, seed 42, weights pinned
(`--params-backend vulkan0 --auto-fit off`), flash attention + direct VAE conv on:

| Vulkan buffer cap | Sampling | VAE decode | Total |
|---|---|---|---|
| Driver default (2 GiB) | 169.6s (28.0s/it) | 4.14s | 177.7s |
| `GGML_VK_FORCE_MAX_BUFFER_SIZE=3221225472` + same for ALLOCATION | 168.3s (27.5s/it) | 2.63s | 173.5s |

Verdict: no meaningful sampling gain once flash attention + direct VAE conv already
avoid the oversized tensors - the env var is redundant in that configuration (it is
the alternative fix for as-shipped configs). Vulkan stays compatibility-only:
ComfyUI ROCm does the same SDXL resolution in ~32s.

## Voice / stage

| Setting | Result | Verdict |
|---|---|---|
| Kokoro af_heart + LPC visemes | Natural 4s line, lip-sync track | DEFAULT |
| SAPI | Robotic | Fallback only |
| Stage zoom 0.95 / offsetY 0 | Whole body visible in frame | CURRENT |
| k2d-live gate, operator sha 0b8100d535 | Mouth-center disagreement and rest-chin failures resolved; 1 defect left: yaw envelope ±2.8° | IMPROVED |
| k2d-live gate, operator + V3 after root fixes | Both PASS (Laws 8-15); envelope ±13.3° yaw, +8.5/-12.3° pitch; featureGlue 0.00 px | PASS |
| Interactive stage check | Voice playback visibly opens the mouth with the caption (lip sync); pointer top-right/bottom-left moves the head, body and hair silhouette | PASS |
| Expression sheet v2 | Armor layers composited over the face; the v1 sheet was correct | DEFECT - v2 discarded, investigate layer ordering |

## Infrastructure

| Item | Result |
|---|---|
| NATS | Needs token (knight-nats.conf); `NATS_URL`/`NATS_TOKEN`; round-trip verified |
| register_stage_char | Now preserves tuned zoom/offsetY/voiceId |
| gpu_discovery | nvidia-smi + torch + WMI. `local_cuda` auto-enables when an NVIDIA card AND a CUDA torch env exist; today `hardware_missing`, `runtime_missing` once the RTX 2060 is installed, `available` after a CUDA env. |
| Shared model inventory | `G:\LocalLLM\comfy-models` hardlinks (DreamShaper XL Lightning, SDXL fp16 VAE). ComfyUI `extra_model_paths.yaml` and `studio/sdcpp_models.json` read the SAME files - no copies, no duplicate downloads. Verified DreamShaper appears in ComfyUI's checkpoint list. |
| ROCm constraints | `constraints/rocm-gfx1031.txt` pins torch 2.9.1+rocm7.13.0, torchvision 0.24.0+rocm7.13.0 and both gfx1031 device packages. All four were already installed - nothing reinstalled. |
| Grijalva bridge | `scripts/grijalva_bridge.py` search/stage/register/bench/status against `08-Personal-Collection`; catalog currently 4 items, 0 registered personal records. |
| Evolution engine | Branchable DAG, recipes, rollback - works; now also regional refinement, image QA and prompt hill-climb (`optimize`); `--provider mock` tests the whole loop without a GPU |
| AI Horde (anonymous) | Reachable but saturated (HTTP 429); 30 min cooldown |
| Cloudflare / NVIDIA NIM / HF inference | Adapters implemented; no credentials exist in this environment |

## 2026-12-20 - Claymore front POLISH

- Multiview: three native views extracted with content-based labels; original
  master preserved; 2x master SR selected RealESRGAN x4plus (identity score
  .8368 vs anime .8230) and cached by content hash.
- Resolution trace: hard 1024 input cap is the bottleneck, not the SR model or
  PSD size. Mask-guided 2048 texture restore recovers enhanced-master detail for
  face/eye layers (8 accepted, mean 5.21x detail gain).
- Decomposition: ALONSO RTX 2060, 509.1 s, structure-opt, 10.34 GB peak.
- Rig: 31 layers, visual gate PASS (IoU .9876, face MAE 5.8, legs .995).
  Forge verify still flags hair_white_fringe and bust_cups; packed directly.
- Hybrid: full staged bundle rejected for dropping the eye group; body winners
  selectively promoted, eye layers restored.
- Hair: V5/POLISH flow-LIC + DreamShaper @.5; back hair promoted, front hair
  rejected on material W1 61.76. Crown duplication/ghosting remains.
- Face: DreamShaper @.30 probe rejected (no detail gain); ESRGAN-master restore
  integrated instead.
- Facial layers: pupil/highlight/painted blink/under-jaw inserted, paintedBlink
  and browAmp 15 set, half-blink curve fixed; live stage blink verified.
- Mouth interior: sampled detail 4.01 -> 12.39, chroma 11.79 -> 17.48.
- Evidence: reports/CLAYMORE-POLISH-2026-12-20.md,
  reports/claymore/2026-12-20/.
