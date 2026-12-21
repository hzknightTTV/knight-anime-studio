# WORKFLOW - KNIGHT Anime Studio production pipeline

Generated from `workflows/pipeline_registry.json` by `scripts/workflow_registry.py --render`. Do not edit by hand: edit the registry (or the Workflow tab in the review workspace) and re-render.

Registry version: `2026-12-20.7` - updated 2026-12-20

> Execution fields describe what the code actually runs. A stage marked `documented` exists only as a capability note, never as executed work.

## Pipeline diagram

```mermaid
flowchart TB
  subgraph P_ingest[ingest]
    s_ingest_multiview["Multiview extraction + adaptive source enhanc…"]
  end
  subgraph P_prepare[prepare]
    s_prepare_prep["Artwork preparation (matte, RGBA, composition…"]
  end
  subgraph P_decompose[decompose]
    s_decompose_seethrough["Semantic layer decomposition (See-through)"]
  end
  subgraph P_assemble[assemble]
    s_assemble_repair["Layer hygiene repair"]
    s_assemble_open_mouth["Open-mouth artwork + mouth layers"]
    s_assemble_hybrid["Adaptive hybrid component engine"]
    s_assemble_repair --> s_assemble_open_mouth
    s_assemble_open_mouth --> s_assemble_hybrid
  end
  subgraph P_rig[rig]
    s_rig_forge["Forge K2D bundle"]
    s_publish_psd2live["PSD2Live alternative authoring/rig path (eval…"]
    s_rig_forge --> s_publish_psd2live
  end
  subgraph P_publish[publish]
    s_publish_register["Register in the live stage"]
    s_publish_review_workspace["Review workspace generation + actions"]
    s_publish_character_compare["Universal character/version comparison + refe…"]
    s_publish_handoff_report["Development handoff snapshot"]
    s_publish_register --> s_publish_review_workspace
    s_publish_review_workspace --> s_publish_character_compare
    s_publish_character_compare --> s_publish_handoff_report
  end
  subgraph P_enhance[enhance]
    s_enhance_texture_restore["Mask-guided 2048 texture restore from the enh…"]
    s_enhance_mouth_interior["Mesh-aware mouth interior reconstruction"]
    s_enhance_facial_layers["Semantic facial layers the engine animates"]
    s_enhance_hair_polish["Structure-aware hair/material reconstruction"]
    s_enhance_hair_inspect["Hair component inspection and flow diagnosis"]
    s_enhance_component_polish["Universal per-component polish"]
    s_enhance_super_resolve["Tiled alpha-preserving super-resolution"]
    s_enhance_texture_restore --> s_enhance_mouth_interior
    s_enhance_mouth_interior --> s_enhance_facial_layers
    s_enhance_facial_layers --> s_enhance_hair_polish
    s_enhance_hair_polish --> s_enhance_hair_inspect
    s_enhance_hair_inspect --> s_enhance_component_polish
    s_enhance_component_polish --> s_enhance_super_resolve
  end
  subgraph P_verify[verify]
    s_verify_semantic_qa["Semantic QA through HYDRA vision"]
    s_verify_auto_qa["Automated character QA + repair routing"]
    s_verify_naming_registry["Character naming registry and source-asset al…"]
    s_verify_visual_regression["Visual regression floors"]
    s_verify_speech["Speech / viseme verification"]
    s_verify_stage["Live stage visual verification"]
    s_verify_semantic_qa --> s_verify_auto_qa
    s_verify_auto_qa --> s_verify_naming_registry
    s_verify_naming_registry --> s_verify_visual_regression
    s_verify_visual_regression --> s_verify_speech
    s_verify_speech --> s_verify_stage
  end
  s_ingest_multiview --> s_prepare_prep
  s_prepare_prep --> s_decompose_seethrough
  s_decompose_seethrough --> s_assemble_repair
  s_assemble_hybrid --> s_rig_forge
  s_publish_psd2live --> s_publish_register
  s_publish_handoff_report --> s_enhance_texture_restore
  s_enhance_super_resolve --> s_verify_semantic_qa
  classDef c_automatic fill:#1f6f43,color:#fff
  class s_prepare_prep,s_decompose_seethrough,s_assemble_open_mouth,s_rig_forge,s_publish_register c_automatic
  classDef c_conditional fill:#8a5a12,color:#fff
  class s_ingest_multiview,s_assemble_repair,s_assemble_hybrid,s_enhance_texture_restore,s_enhance_mouth_interior,s_enhance_facial_layers,s_enhance_hair_polish,s_enhance_hair_inspect,s_enhance_component_polish,s_verify_naming_registry c_conditional
  classDef c_manual fill:#1d4f77,color:#fff
  class s_verify_semantic_qa,s_verify_auto_qa,s_verify_visual_regression,s_verify_speech,s_verify_stage,s_publish_review_workspace,s_publish_character_compare,s_publish_handoff_report c_manual
  classDef c_manual_utility fill:#1d4f77,color:#fff
  class s_enhance_super_resolve c_manual_utility
  classDef c_experimental fill:#5b2d6e,color:#fff
  class s_publish_psd2live c_experimental
```

Execution mix: **automatic** 5, **conditional** 10, **experimental** 1, **manual** 8, **manual/utility** 1 (25 stages).

## Stages

### ingest

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `ingest.multiview` | Multiview extraction + adaptive source enhancement | `scripts/multiview_ingest.py` | conditional | master artwork contains more than one view (front / three-quarter / back) | Claymore: native views 298x830 / 296x839 / 292x823, selected RealESRGAN x4plus at 2.0x (score .8368 vs anime .8230); enhanced master 2304x1728 sha c199fddfbb |

### prepare

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `prepare.prep` | Artwork preparation (matte, RGBA, composition check) | `scripts/studio.py prep` | automatic | new artwork | - |

### decompose

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `decompose.seethrough` | Semantic layer decomposition (See-through) | `scripts/studio.py decompose` | automatic | prepared RGBA and no cache hit | Claymore: 509.1 s on ALONSO RTX 2060, 49 layers, structure-opt, peak 10.34 GB. V6: 1142.9 s legacy path, 50 layers. V5 structure-opt: 427.1 s total vs 821.7 s without (1.92x). |

### assemble

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `assemble.repair` | Layer hygiene repair | `scripts/studio.py repair` | conditional | translucent face layer (median alpha < 160), eyewhite bleed, mouth guard starvation | V5 face median alpha 56 -> mouth guard 235 -> 2959 px; composite MAE 6.01 -> 2.76 |
| `assemble.open_mouth` | Open-mouth artwork + mouth layers | `scripts/studio.py open-mouth` | automatic | after decomposition/repair, before rig | - |
| `assemble.hybrid` | Adaptive hybrid component engine | `scripts/studio.py hybrid` | conditional | a component fails the visual floors or the bundle audit | V4 .8274/.6.9/.8776 -> .9777/1.6/.9949; V5 .9686/15.3/.9988 -> .9890/1.5/.999; V6 first pass bundle patch (21). |

### rig

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `rig.forge` | Forge K2D bundle | `scripts/studio.py rig` | automatic | PSD assembly ready | Claymore: 3 rig attempts, final IoU .9876 face MAE 5.79 legs .9945; V4 best chin MAE 2.12; V3 IoU .9901. |
| `publish.psd2live` | PSD2Live alternative authoring/rig path (evaluated) | `external: PSD2Live 4.0.0 headless + native MCP` | experimental | explicit request - compares automatic rigging/articulation against Forge | Claymore PSD imported: 25 layers, 86 parameters, 26 meshes, 28 deformers, 26 physics groups, 5 motions generated automatically; rest and 9-pose renders verified; an edit committed through history; exports moc3 and png-sequence completed; p2lrt and web failed with upstream 'Unknown parameter: ParamBrowLAngle' |

### publish

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `publish.register` | Register in the live stage | `scripts/studio.py register` | automatic | after every bundle/manifest change | - |
| `publish.review_workspace` | Review workspace generation + actions | `scripts/production_sheets.py` | manual | after a production step | - |
| `publish.character_compare` | Universal character/version comparison + reference inspection | `scripts/character_compare.py` | manual | comparing two characters, two versions, or a production character against Celeste | Celeste vs V6: 48 vs 31 layers, 18 matched semantic categories; live A/B sync verified in both iframes |
| `publish.handoff_report` | Development handoff snapshot | `scripts/handoff_report.py` | manual | end of session, after merging and regression | generated at 2026-12-21 with all four services up, ALONSO reachable and six workspaces fresh |

### enhance

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `enhance.texture_restore` | Mask-guided 2048 texture restore from the enhanced master | `scripts/bundle_texture_restore.py` | conditional | an enhanced master exists AND the K2D texture canvas is 2048 | Claymore face/eye layers: 14 measured, 8 accepted, mean detail gain 5.21x. DreamShaper @.30 on the same face was rejected (5.43 -> 5.68). |
| `enhance.mouth_interior` | Mesh-aware mouth interior reconstruction | `scripts/mouth_interior.py` | conditional | the rig has p2lMouth meshes with atlas textures | V6 sampled-region detail 5.56 -> 15.88, chroma 11.8 -> 15.4; Claymore 4.01 -> 12.39, chroma 11.79 -> 17.48 |
| `enhance.facial_layers` | Semantic facial layers the engine animates | `scripts/facial_layers.py` | conditional | the rig lacks 瞳孔 / ハイライト / 閉じ目 / 顎裏 | - |
| `enhance.hair_polish` | Structure-aware hair/material reconstruction | `scripts/hair_polish.py` | conditional | a hair component is flat / detail-poor / material-drifted | V6 promoted: back-hair detail 4.0-4.8 -> 10-14, flat 31-43% -> 0-0.3%, material W1 7-8 -> 2-4; Claymore: 3 back-hair textures promoted, front hair rejected (material W1 7.08 -> 61.76) |
| `enhance.hair_inspect` | Hair component inspection and flow diagnosis | `scripts/hair_polish.py --id <id> --inspect` | conditional | hair component suspected defective, or before a generative polish | Claymore 2026-12-20: face-containing back-head texture protected; detail 25.4 -> 24.4 instead of being replaced; skin fraction 0 |
| `enhance.component_polish` | Universal per-component polish | `scripts/component_polish.py` | conditional | a non-hair component needs material repair | - |
| `enhance.super_resolve` | Tiled alpha-preserving super-resolution | `scripts/super_resolve.py` | manual/utility | line-art or texture needs more effective resolution | anime 6B 4.7 s vs x4plus ~38 s for one 354x666 strand |

### verify

| id | stage | script | execution | trigger | evidence |
|---|---|---|---|---|---|
| `verify.semantic_qa` | Semantic QA through HYDRA vision | `scripts/semantic_qa.py` | manual | after a visual change, as an independent judgement | - |
| `verify.auto_qa` | Automated character QA + repair routing | `scripts/auto_qa.py` | manual | before declaring a character done | - |
| `verify.naming_registry` | Character naming registry and source-asset aliases | `scripts/naming_registry.py --audit` | conditional | after adding or renaming a character, source picture or bundle | 9 source pictures migrated with aliases; 9 manifests and 7 stage entries annotated; V5/V6 discrepancy documented; no texture regenerated |
| `verify.visual_regression` | Visual regression floors | `scripts/visual_regression.py` | manual | after a rig or any facial/hair change | - |
| `verify.speech` | Speech / viseme verification | `scripts/speech_verify.py` | manual | after a voice track exists | V6: peaks 1.0, correlation 0.985, no flags |
| `verify.stage` | Live stage visual verification | `forge stage at http://127.0.0.1:8798/stage/?char=<id>` | manual | after register - the assembled character is the primary quality test | - |

## Stage parameters, decisions and gates

#### `ingest.multiview` - Multiview extraction + adaptive source enhancement

- **Parameters**: `{"target_scale": "1.6 x decomposition resolution (1024 -> 1638 px long side), snapped to half steps, capped at 2.5x, skipped below 1.15x", "cache_key": "source RGBA content hash + model + target scale + tile + overlap + policy version"}`
- **Decision logic**: enhance the master ONCE (cross-view identity consistency), then extract views; model chosen by score = 0.45*SSIM(masked) + 0.3*(1-labMAE/255) + 0.15*edge_corr + 0.1*sharpness_ratio, eligible only with SSIM>=0.85, Lab MAE<=7, edge corr>=0.93, alpha IoU>=0.98
- **Fallback**: classical Lanczos + restrained unsharp is measured as a floor but deliberately not production-eligible

#### `prepare.prep` - Artwork preparation (matte, RGBA, composition check)

- **Decision logic**: matte the artwork and validate composition (full body expected); the original art is never overwritten
- **Fallback**: none recorded

#### `decompose.seethrough` - Semantic layer decomposition (See-through)

- **Parameters**: `{"profile": "balanced (default)", "inference_resolution": 1024, "input_cap": "hard 1024 square fit - the dominant resolution bottleneck (measured)", "structure_opt": "optional flag, one UNet group per pass + merge (1.73-1.92x speedup)", "device": "auto policy: ALONSO RTX 2060 for the 10.4 GiB full pass; RX 6700 XT reserved unless --device local"}`
- **Decision logic**: content-addressed cache (input sha + profile + params + stage version) skips the run on a hit; device ranking through gpu_scheduler under the owner policy; never See-through on the HZKNIGHT RX 6700 XT
- **Fallback**: none - a failed remote run can be retried locally only with explicit --device local (policy-forbidden for decomposition)

#### `assemble.repair` - Layer hygiene repair

- **Parameters**: `{"face_opacity_rule": "alpha > 24 becomes opaque when median solid alpha < 160"}`
- **Decision logic**: only defective layers are rewritten; V4-style solid faces stay byte-identical

#### `assemble.open_mouth` - Open-mouth artwork + mouth layers

- **Parameters**: `{"face_matte_erosion": "13 px at alpha > 200"}`
- **Decision logic**: regenerate whenever face/mouth layers change; after layer hygiene, never before

#### `assemble.hybrid` - Adaptive hybrid component engine

- **Parameters**: `{"techniques": ["as-is", "recolor", "alpha-fix", "occlusion-recolor", "gap-fill", "leg-source", "cross-dir", "alonso-legacy", "evolve-refine"], "score": "0.42 coverage + 0.28 (1-MAE/30) + 0.12 solidity + 0.08 (1-spill) + 0.10 centroid", "winner_margins": "safe techniques 0.005; rescue techniques need a defective as-is and 0.08 (0.03 fresh ALONSO)"}`
- **Decision logic**: per component: candidates -> score vs own source -> winner -> stage -> rig -> gate -> promote only if the gate passes
- **Fallback**: keep as-is when no candidate beats the margin

#### `rig.forge` - Forge K2D bundle

- **Parameters**: `{"cache": "content hash of every rig input", "fix_mouth": "always after build", "visual_gate": "--visual-gate fails hard; default warns"}`
- **Decision logic**: identical sha is warned loudly (identical_sha=true); a rig that breaches the floors is recorded with visual_problems; CHARACTERS THAT PASS THE FLOORS ARE NOT CHURNED
- **Fallback**: none - the bundle is the production artifact

#### `publish.register` - Register in the live stage

- **Decision logic**: register now runs site sync so the served stage cannot drift from the bundle (measured twice as a real bug)

#### `enhance.texture_restore` - Mask-guided 2048 texture restore from the enhanced master

- **Parameters**: `{"min_alpha": 32, "groups": ["face", "eyes", "all-face"]}`
- **Decision logic**: align master to rig geometry bbox; replace only RGB inside each layer's alpha; accept a layer when mask_px>=40 AND detail_gain>=1.10 AND (SSIM vs master>=0.80 OR detail_before<8 with SSIM>=0.60); alpha/offsets/geometry untouched
- **Fallback**: keep the original texture for rejected layers
- **Limitation**: only RGB is restored and only for the groups listed above. After the face-anchored alignment fix (2026-12-20) the master maps to the bundle at only 1.22x, so small features (eyes, lashes) have NO extra information in the master - they are already higher-resolution in the bundle. The earlier '8 layers accepted, mean gain 5.21x' came from a mis-centred mapping and must not be trusted; restore is useful for large regions (face contour, hair mass), not for small features.

#### `enhance.mouth_interior` - Mesh-aware mouth interior reconstruction

- **Parameters**: `{"paint": "cavity depth, teeth band with separations, tongue, gums, gloss only on sampled texels"}`
- **Decision logic**: inverse-map every sampled texel through the mesh rest geometry; paint only there; other atlas texels stay byte-identical

#### `enhance.facial_layers` - Semantic facial layers the engine animates

- **Parameters**: `{"browAmp": 15}`
- **Decision logic**: lift the pupil and glint from the iris, inpaint the iris base so it is not double-darkened, paint the closed lid from lid skin + lash colours, derive the under-jaw shadow from neck/face
- **Fallback**: paintedBlink is only set after the stage A/B passes at blink 0 / 0.5 / 1

#### `enhance.hair_polish` - Structure-aware hair/material reconstruction

- **Parameters**: `{"modes": ["partial", "full-procedural", "full-hybrid", "full-diffusion"], "model_presets": {"dreamshaper-lightning": {"denoise": 0.5, "steps": 6}, "illustrious-xl": {"denoise": 0.55}, "sdxl-base": {"denoise": 0.45}, "crystal-clear-xl": {"denoise": 0.5}, "sdxl-base-refiner": {"denoise": 0.5}}, "cli_defaults": {"model": "illustrious-xl", "denoise": "0.55 for full modes, 0.45 for partial"}, "procedural": "multi-scale structure tensor -> harmonic double-angle orientation -> multi-octave LIC -> palette cohesion -> deartifact"}`
- **Decision logic**: procedural first; diffusion candidate is kept only when its score >= the procedural score; deartifact always; per mode when --compare
- **Gate**: `{"bundle_iou": "after >= before - 0.002", "regions": "no region MAE > 1.25x before + 2 and no coverage drop > 0.05 (face MAE exempted when face identity is OK)", "face_identity": "mean_diff <= 1.0 and changed_gt5_frac <= 0.05", "hair_improved": "median detail gain >= 1.15 AND mean flat fraction <= 0.05 AND median material W1 ratio <= 1.1"}`
- **Fallback**: keep the procedural result when diffusion does not beat it; keep the original component when the bundle gate fails

#### `enhance.hair_inspect` - Hair component inspection and flow diagnosis

- **Parameters**: `{"semantic_gate": "skin/off-palette fraction must not increase", "flow": "multi-scale structure tensor + harmonic double-angle propagation", "source": "hair-manifold donor only; face/neck/ear layers protected"}`
- **Decision logic**: promote only components whose procedural detail does not drop and whose semantic audit gains no skin or foreign material
- **Fallback**: read-only diagnosis; never modifies the bundle

#### `enhance.component_polish` - Universal per-component polish

- **Parameters**: `{"profiles": ["skin", "eye", "mouth", "cloth", "hair", "generic"], "diffusion": "optional (--diffusion)"}`
- **Decision logic**: profile chosen by component semantics; local alpha hygiene, edge decontamination, hidden-region fill, flow-guided detail, material match

#### `enhance.super_resolve` - Tiled alpha-preserving super-resolution

- **Parameters**: `{"tile": 512, "overlap": 64, "keep_size": "optional"}`
- **Decision logic**: a model is reported genuine only when detail actually increases; otherwise the classical result is labelled

#### `verify.semantic_qa` - Semantic QA through HYDRA vision

- **Decision logic**: advisory, not a hard gate (it still rejects the lower-third flatness that the numbers also show)

#### `verify.auto_qa` - Automated character QA + repair routing

- **Decision logic**: routes anime defects to comfyui/illustrious_xl_v2; repairs only in a QA copy unless --apply
- **Known issue**: render-relative geometry compares a 2048 bundle against the 1024 source and does not know the new facial layers - it blocks Claymore while the rig visual gate and the live stage pass. Tool mismatch, not a hidden defect.

#### `verify.naming_registry` - Character naming registry and source-asset aliases

- **Parameters**: `{"identity": "family, stable", "artwork": "v1..v5 follows the display sequence", "production": "directory suffix / bundle sha, never the artwork version", "aliases": "old source filenames stay hardlinks; old ids resolve in the workspace"}`
- **Decision logic**: an exact production id wins over an alias; unresolved pictures are reported, never guessed; no rig is rebuilt for a naming change
- **Fallback**: if a canonical file already exists with different bytes, keep both and report a conflict

#### `verify.visual_regression` - Visual regression floors

- **Decision logic**: V3-derived floors; a baseline marked defective is never used as the bar; --accept refuses floor failures (exit 2)
- **Known issue**: Claymore has no accepted baseline entry yet; the gate is not recorded in its manifest

#### `verify.speech` - Speech / viseme verification

- **Decision logic**: aperture must correlate with the strongest vowel and have no flags

#### `verify.stage` - Live stage visual verification

- **Decision logic**: blink at 1 / 0.5 / 0, mouth 0 / 0.6 / 1, head turn and hair follow; numerical improvements alone are insufficient when the visible result is defective

#### `publish.review_workspace` - Review workspace generation + actions

- **Parameters**: `{"tabs": ["Overview", "Master", "Components", "Facial", "Hair", "Rig", "Defects", "Evolution", "Polish", "Workflow", "Motion", "Cinematic", "Performance"], "library": "characters discovered from studio/*/character.json and outputs/studio/*/sheets; Celeste is included as a forge demo", "version_selector": "current + every k2d backup/staged bundle; rendered preview and non-destructive rollback", "component_actions": "open in Krita, send to InvokeAI, hair inspect, hair repair (full-hybrid)", "workflow_scope": "global registry editing plus per-character override JSON (validated, backed up)", "thumbnails": "/api/thumbnail (cached); version previews /api/version_preview (rendered and cached)"}`
- **Decision logic**: one production application: the Polish tab talks to workspace_server (:8801) for status, versions, rollback, editors, regenerate, approve, recipes and jobs; the Workflow tab edits the global registry and the per-character override; reusable hair capabilities are available from the component panel

#### `publish.character_compare` - Universal character/version comparison + reference inspection

- **Parameters**: `{"matching": "semantic category first, then greedy pairing by aspect, alpha coverage, hidden state, side and mean colour", "viewer": "shared zoom/pan; side, overlay, diff, isolate A/B, checkerboard", "live_ab": "two stage iframes driven by postMessage (mouth, eyes, gaze, brow, yaw/pitch/roll, pause)", "persistence": "selected pair stored in localStorage across panels and pages", "reference": "Celeste is ingested for inspection only; inferred and unavailable fields are labelled"}`
- **Decision logic**: use Celeste as a quality benchmark for research, not as an artistic template; style differences are recorded, not treated as defects
- **Fallback**: if a component is unavailable or a category exists on one side only, report it explicitly instead of pairing unrelated layers

#### `publish.handoff_report` - Development handoff snapshot

- **Parameters**: `{"out": "reports/HANDOFF-LATEST.md", "plan": "reports/CLAYMORE-FIX-PLAN.md"}`
- **Decision logic**: record only measured state: clean/dirty, ahead/behind, ports up/down, ALONSO reachable, per-character sheet freshness
- **Fallback**: a service or host that cannot be checked is written as not checked, never assumed up

#### `publish.psd2live` - PSD2Live alternative authoring/rig path (evaluated)

- **Parameters**: `{"tool_profile": "full (flat shape, scope all)", "auth": "local bearer token in the instance registry"}`
- **Decision logic**: integrate only capabilities that substantially improve the existing pipeline; do not duplicate working Forge functionality

## Verified recipes

| id | component | params | measured | status | source |
|---|---|---|---|---|---|
| `hair.dreamshaper65.backstrand` | hair | `{"model": "dreamshaper-lightning", "denoise": 0.65, "max_side": 1024}` | `{"detail": "selected visually over SDXL Base+Refiner", "time_s": 14.1}` | verified | reports/polish/2026-12-20/INDEX.md |
| `hair.dreamshaper65.escalation` | hair | `{"model": "dreamshaper-lightning", "denoise": 0.65, "sr": "RealESRGAN_x4plus_anime_6B"}` | `{"detail": 14.56, "material_w1": 2.42, "time_s": 19.2}` | verified | reports/HYBRID-ENGINE.md#9.3 |
| `hair.procedural_only` | hair | `{}` | `{"detail": 8.2, "material_w1": 5.66, "time_s": 1.0}` | verified | reports/HYBRID-ENGINE.md#9.3 |
| `hair.dreamshaper_sr` | hair | `{"sequence": "DreamShaper Lightning 6 steps + RealESRGAN anime 6B"}` | `{"detail": 14.56, "material_w1": 2.42, "time_s": 19.2}` | verified | reports/HYBRID-ENGINE.md#9.3 |
| `hair.procedural_sr` | hair | `{"sequence": "full procedural + RealESRGAN anime 6B"}` | `{"detail": 14.11, "material_w1": 4.39, "time_s": 4.7}` | verified | reports/HYBRID-ENGINE.md#9.3 |
| `face.texture_restore_2048` | face | `{"master": "enhanced front 2x", "layers": "face,eyes"}` | `{"detail": 16.93, "ssim_vs_original": 0.666, "mean_gain": "5.21x", "time": "seconds, no model"}` | verified | reports/CLAYMORE-POLISH-2026-12-20.md#4 |
| `mouth.mesh_aware_interior` | mouth | `{"script": "mouth_interior.py"}` | `{"v6_detail": "5.56 -> 15.88", "claymore_detail": "4.01 -> 12.39"}` | verified | reports/CELESTE-BENCHMARK.md |
| `sdxl.fp16_fix_vae` | generative | `{"vae": "sdxl-vae-fp16-fix for encode AND decode"}` | `{"fix": "black output on gfx1031 with the checkpoint VAE"}` | verified | reports/HYBRID-ENGINE.md#9.6 |
| `decompose.structure_opt` | decompose | `{"flag": "--structure-opt"}` | `{"speedup": "1.73x warm (524.3 -> 302.5 s), 1.92x vs V4 path"}` | verified | reports/ITERATIONS.md |

## Executed sequences (manifest evidence)

### claymore

Commit: `90c7687` - manifest `studio/claymore/character.json`

Executed: init -> prep -> decompose -> hybrid (0 candidates, not applied) -> open_mouth -> rig -> rig (3 visual problems) -> rig -> texture_restore (8 layers) -> mouth_interior -> register -> hair_polish_selective (DreamShaper .5, 3 back-hair layers) -> facial_layers -> register -> painted_blink_curve -> register

Hair: hair_polish.py in full-hybrid mode, DreamShaper XL Lightning @0.5, max side 1440, then only the 3 back-hair textures were patched from the staged bundle

> the selective promotion is a MANUAL step - the manifest records hair_polish_selective, the CLI has no selective flag

### knight_operator_v6

Executed: init -> prep -> decompose (1142.9 s, 50 layers, legacy full path) -> open_mouth -> rig -> hybrid_bundle_patch -> register -> hair_polish (partial) -> register -> mouth_interior -> register -> mouth_interior -> register -> hair_polish (partial) -> register

Recovered hair commands:

```powershell
python scripts\hair_polish.py --id knight_operator_v6 --stage --no-diffusion
python scripts\hair_polish.py --id knight_operator_v6 --stage --mode full-hybrid --max-side 1440
python scripts\hair_polish.py --id knight_operator_v6 --apply --reuse-staged <bundle.k2d>
python scripts\hair_gen_compare.py --id knight_operator_v6 --component "後髪右束" --models dreamshaper-lightning,sdxl-base-refiner --denoise 0.5,0.65 --max-side 1024
python scripts\polish_bench.py --id knight_operator_v6 --component "後髪右束" --max-side 1440
```

## Findings bypassed or misapplied

1. **Hybrid per-component selection is the promoted technique for V4/V5/V6, but Claymore's hybrid run produced zero candidates and was never applied.**
   - Evidence: claymore manifest history: hybrid rc=0 apply=false candidates=[]
   - Impact: the headline 'adaptive component engine' did not touch Claymore
2. **DreamShaper XL Lightning @0.65 was the preferred hair experiment (14.1 s), but Claymore's hair pass used 0.5 with no recorded re-measurement.**
   - Evidence: reports/polish/2026-12-20/INDEX.md vs claymore manifest hair_polish_selective denoise=0.5
   - Impact: possibly under-refined hair; the adaptive rule says choose by defect severity, which was not measured
3. **The 1024-cap bypass (mask-guided 2048 restore) is applied only to face/eye groups although the enhanced master covers hair, armor and clothing.**
   - Evidence: bundle_texture_restore groups face/eyes/all-face; claymore history texture_restore layers 8
   - Impact: hair and armor keep 1024-era detail
4. **Front hair was rejected on material drift and the defective original was kept; no reconstruction from the enhanced master was attempted.**
   - Evidence: reports/CLAYMORE-POLISH-2026-12-20.md#5
   - Impact: the known crown/hairline defect survived
5. **Celeste-style semantic facial layers were built only for Claymore; the flagship V6 still lacks painted blink, pupil, highlight and under-jaw.**
   - Evidence: facial_layers chars_run=[claymore]; V6 manifest has no facial_layers stage
   - Impact: blink quality remains below the benchmark on the flagship
6. **auto_qa is not part of any recorded stage sequence, and for Claymore its render-space checks contradict the rig gate and live stage.**
   - Evidence: no auto_qa stage in any manifest; reports/CLAYMORE-POLISH-2026-12-20.md#7
   - Impact: QA either not run or producing false blockers
7. **The visual regression gate is never recorded in Claymore's manifest and Claymore has no accepted baseline entry.**
   - Evidence: claymore history has no visual_regression stage; reports/visual-baselines.json
   - Impact: no regression protection for the newest character
8. **The repair stage was skipped for Claymore although Forge verify later flagged hair_white_fringe and bust_cups.**
   - Evidence: claymore history lacks repair; reports/CLAYMORE-POLISH-2026-12-20.md#7
   - Impact: known gates not cleared
9. **The sequence benchmark says DreamShaper+SR is the best hair sequence (detail 14.56), but Claymore's hair pass used DreamShaper without super-resolution.**
   - Evidence: reports/HYBRID-ENGINE.md#9.3 vs claymore hair stage
   - Impact: lower detail than the measured optimum
10. **Celeste's faceOutlineless and faceCenterUV semantics are supported by the engine but still absent from our bundle JSON.**
   - Evidence: reports/CELESTE-BENCHMARK.md section 2
   - Impact: feature registration under head rotation remains weaker
11. **PSD2Live generates whole hair chains, physics groups, blink and mouth blend shapes automatically on PSD import, while our K2D rig relies on the stage-side animation and has no generated hair physics.**
   - Evidence: PSD2Live import of the Claymore PSD: 26 physics groups, 5 motions, 86 parameters
   - Impact: candidate capability source for hair physics / facial articulation
12. **The evolve-refine hybrid candidate (--gpu-refine) is implemented but has never been exercised with a real GPU provider.**
   - Evidence: reports/HYBRID-ENGINE.md#8
   - Impact: documented capability, unverified

## Documented only (not implemented or never exercised)

- **two-GPU parallel head pass** - code path exists, does not fit the RTX 4060 (OOM at model load) (`reports/ITERATIONS.md`)
- **evolve-refine / --gpu-refine** - implemented, never run with a real GPU provider (`reports/HYBRID-ENGINE.md#8`)
- **motion storyboards for every character** - captured only where the stage was driven; V1 has none (`reports/HYBRID-ENGINE.md#8`)
- **speech storyboard numeric verification** - frames captured, aperture deltas not yet checked in production_sheets (`reports/HYBRID-ENGINE.md#8`)
- **local RTX 2060 on HZKNIGHT (Monday hardware upgrade)** - planned; not installed. Mixed ROCm/CUDA requires separate envs and processes; See-through stays off the RX 6700 XT (`reports/HARDWARE-UPGRADE-2026-12-23.md`)

## Quality rules

- **never_accept_defective_baseline**: True
- **repair_failing_do_not_churn_passing**: True
- **numerical_improvement_is_insufficient_without_visual_verification**: True
- **gpu_policy**: See-through never on the HZKNIGHT RX 6700 XT; ALONSO RTX 2060 for the full pass; RTX 4060 only for small workloads
- **preserve_history_and_originals**: backups before every bundle promotion (*.pre_<stage>_<ts>); original artwork never overwritten
