# Iteration log - what works for what

Running record. Newest entries at the top of each section. Every row is an actual
run, not a plan. Keep adding here instead of scattered chat notes.

## SDXL face-texture refinement (WORKS - 2026-12-19)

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

## Artwork generation (ComfyUI, RX 6700 XT - out of service since 2026-12-19)

| Setting | Result | Verdict |
|---|---|---|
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

## Voice / stage

| Setting | Result | Verdict |
|---|---|---|
| Kokoro af_heart + LPC visemes | Natural 4s line, lip-sync track | DEFAULT |
| SAPI | Robotic | Fallback only |
| Stage zoom 0.95 / offsetY 0 | Whole body visible in frame | CURRENT |

## Infrastructure

| Item | Result |
|---|---|
| NATS | Needs token (knight-nats.conf); `NATS_URL`/`NATS_TOKEN`; round-trip verified |
| register_stage_char | Now preserves tuned zoom/offsetY/voiceId |
| Evolution engine | Branchable DAG, recipes, rollback - works; NightCafe weight mapping is a hypothesis to benchmark |
| AI Horde (anonymous) | Reachable but saturated (HTTP 429); 30 min cooldown |
| Cloudflare / NVIDIA NIM / HF inference | Adapters implemented; no credentials exist in this environment |
