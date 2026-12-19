# SPEEDUP-COMFY - fastest practical speedups for SDXL regional face refinement

Date: 2026-12-19. Scope: regional face refinement through ComfyUI on the RX 6700 XT
(ROCm 7.13, torch 2.9.1+rocm7.13.0, ComfyUI 0.49.0), production checkpoint
Illustrious XL v2.0. No GPU job was run for this report; every number below is either
quoted from an existing local measurement or derived from one (clearly marked
"estimate"). Only this file was written.

Read for context: `scripts/evolve.py`, `scripts/comfy_client.py`, `scripts/face_refine.py`,
`scripts/image_router.py`, `workflows/*.json`, `comfy-src/` (samplers, cli_args, main),
`reports/ITERATIONS.md`, `reports/V4-FACE-REFINE.md`, `reports/RX6700XT-RESEARCH.md`,
`studio/router_config.json`.

---

## 0. What actually runs today (facts that change the plan)

1. **There is no refiner in the regional path.** `run_comfyui()` only overrides nodes
   2 (prompt), 3 (negative), 4 (image), 6 (seed/steps/cfg/denoise)
   (`scripts/evolve.py:139-142`). `workflows/knight_sdxl_img2img_api.json` is one
   checkpoint + one KSampler + one VAE. `--refiner 0.3` is recorded in the tree but
   never reaches the graph (`reports/V4-FACE-REFINE.md:38-40`). The only refiner graph
   is `workflows/sdxl_base_refiner_api.json` (base KSamplerAdvanced 0-24, refiner
   24+), used by the ALONSO/diffusers path, not by the ComfyUI regional path.
2. **`--denoise` does not reduce the number of UNet calls in ComfyUI.**
   `KSampler.set_steps()` computes `new_steps = int(steps/denoise)`, builds the
   schedule for `new_steps`, then keeps the last `steps+1` sigmas
   (`comfy-src/comfy/samplers.py:1449-1459`). With `--steps 28 --denoise 0.38` the
   sampler still runs **28 denoising steps** (56 UNet forwards with CFG > 1) - just on
   a denser low-sigma tail of a 73-step schedule. Step count is the compute knob,
   denoise only chooses where on the trajectory you start.
3. **CFG doubles the cost.** `cfg != 1` evaluates cond and uncond; `cfg == 1` skips
   the uncond pass (`comfy-src/comfy/samplers.py:621`).
4. **The region is 0.42 MP, not ~1 MP.** Face preset on an 832x1248 canvas gives
   box `(217,42,614,306)` = 397x264 px (`reports/V4-FACE-REFINE.md:33-34`); at
   `--region-upscale 2.0` the UNet sees 794x528 = 419k px. Paste-back then
   downscales that to 397x264 (`scripts/evolve.py:226-249`).
5. **Sampling at 0.42 MP should be ~14 s, but the run measured 135.1 s.** Illustrious
   at 832x1216, 28 steps is 32.2 s warm (`reports/ITERATIONS.md:108`). Scaling by
   area: 32.2 x (419/1011) = **~13.4 s** of UNet work (estimate, same model/sampler
   class). The measured 135.1 s (`reports/ITERATIONS.md:35-39`) means roughly
   **120 s is overhead**, not diffusion. The 87-312 s spread in the task baseline
   points the same way. A comparable refine on the RTX 2060 took ~20 s generation
   (`reports/ITERATIONS.md:64-68`) - a card that should be several times slower than
   the RX 6700 XT finishing 6x faster is a red flag that must be attributed before
   tuning steps.
6. **Likely overheads, in order of plausibility** (each must be measured):
   queue contention on the shared :8188 instance, checkpoint reload when another
   workflow evicted Illustrious (6.94 GB from `G:\`), MIOpen kernel tuning at a new
   crop shape (`studio/router_config.json:33` warns "may tune for minutes"), venv
   startup + 2 s polling in `comfy_client.py:138-147`, VAE encode/decode (~1-3 s).
7. **The instance is already configured well:** sub-quadratic/quad attention
   (measured best on this box: +23% at 512, 2x at 768 vs pytorch-cross,
   `reports/RX6700XT-RESEARCH.md:35`), `--fp16-vae`, `MIOPEN_FIND_MODE=FAST`
   (`scripts/comfy_client.py:67,73-86`), MIOpen cache preserved.

**Cost model used for all estimates below**

```
UNet forwards per run = steps x (2 if cfg > 1 else 1)
per-forward cost      ~ scales with W x H
wall clock            = forwards x per-forward + load/queue/VAE overhead
baseline              = 28 steps x 2 = 56 forwards at 0.42 MP (~14 s UNet, est.)
```

---

## 1. Ranked overview

### A. Measurable now (no downloads)

| # | Change | Where | Expected speedup | Quality risk | Confidence |
|---|---|---|---|---|---|
| A1 | Attribute the ~120 s overhead, then keep the instance warm/dedicated | `outputs/comfy.log` (`comfy-src/main.py:412-414`), `comfy_client.py status` | up to 5-7x on repeat runs if tuning/queue/reload is confirmed | none | high that overhead exists, attribution pending |
| A2 | Refine the face **once** and map into head + full layers | `scripts/face_refine.py:48-68` | 2x per character face rebuild | low (needs crop-aware mapping) | high |
| A3 | `--steps 28 -> 12` (then 8-10) | command, `evolve.py` `--steps` | 2.3x fewer UNet forwards (56->24); ~8 s saved warm | low-medium, A/B with `--qa` | high |
| A4 | `--region-upscale 2.0 -> 1.5` | command, `--region-upscale` | 1.7x fewer pixels (419->236k); ~5 s saved warm | medium, A/B | high |
| A5 | Run ALONSO decomposition in parallel with local refinement | `evolve.py --provider alonso` + `--provider comfyui`; `image_router.py` | up to 2x pipeline throughput | none | high |
| A6 | Keep current flags; do not add `--disable-smart-memory`; try `--fast fp16_accumulation` | `comfy_client.py:73-86` | 0 to +10%, avoids regressions | low | medium |
| A7 | TunableOp A/B (`PYTORCH_TUNABLEOP_ENABLED`) | env var | 0-10% | medium (known ROCm view faults) | low-medium |
| A8 | `TorchCompileModel` (inductor only) trial at fixed shape | new workflow node | 0-30%, compile cost first | medium-high on gfx1031 | low |
| A9 | HyperTile / Triton flash-attention trial | workflow node / `--enable-triton-backend --use-flash-attention` | usually 0 at 0.42 MP | medium-high (smearing) | low |

### B. Needs downloads

| # | Change | Download | Expected speedup | Quality risk | Confidence |
|---|---|---|---|---|---|
| B1 | SDXL-Lightning 8-step LoRA, cfg 1.5-2 | `sdxl_lightning_8step_lora.safetensors` | 56 -> 8-16 forwards, up to 7x; 3-5x wall clock | medium | high |
| B2 | Hyper-SDXL 8-step **CFG** LoRA (cfg 5-8 kept) | `Hyper-SDXL-8steps-CFG-lora.safetensors` | 56 -> 16 forwards, 3.5x | low-medium | high |
| B3 | 4x-AnimeSharp upscale + short low-denoise polish | 63.9 MB `.pth` | most of the diffusion work removed; 3-6x | medium (ringing) | medium-high |
| B4 | LCM-LoRA SDXL (lcm sampler) | lcm-lora-sdxl | 56 -> 4-8 forwards, up to 9x | medium-high | medium |
| B5 | DMD2 4-step LoRA | `dmd2_sdxl_4step_lora_fp16.safetensors` | 56 -> 4 forwards | medium-high, CC-BY-NC-SA | medium |

Combined steady state (A1 + A2 + A3 + A4 + B1) is roughly **8-17x less GPU time per
refined face** than today's 135 s run; the exact figure must be measured.

---

## 2. A-items in detail

### A1. Attribute the missing ~120 s before optimizing anything else

- **Why:** at 0.42 MP the UNet work is ~14 s (estimate, section 0.5). 135 s measured
  means the dominant term is not sampling. Optimizing steps first would be tuning 10%
  of the run.
- **Where / how (read-only):**
  - `outputs/comfy.log` contains ComfyUI's own `Prompt executed in X seconds` line
    (`comfy-src/main.py:412-414`, written because `comfy_client.py:88` redirects
    stdout to that file). Compare it to `sec` in
    `outputs/evolve/<project>/tree.json`: `tree sec - executed` is queue + client
    overhead; `executed` minus sampling is load/VAE/tuning.
  - `env-comfy\Scripts\python.exe scripts\comfy_client.py status` before each run
    shows `queue running/pending` (`comfy_client.py:101-110`).
  - MIOpen: the first run at a **new** crop shape may tune for minutes
    (`studio/router_config.json:33`); `~/.miopen` is preserved, so a second run at
    the identical shape should be much faster. Keep `--region-upscale` and the box
    fixed during any A/B, and do one warm-up run per shape.
- **Then:** dedicate the :8188 instance to the refinement while sweeping (no
  txt2img with other checkpoints in between), and A/B `--highvram` (keeps models in
  VRAM; 12 GB fits Illustrious + CLIPs + VAE at 0.42 MP). `--disable-smart-memory`
  is the opposite of what you want - it forces aggressive offload to RAM
  ([startup flags](https://docs.comfy.org/development/comfyui-server/startup-flags)).
- **Expected:** if MIOpen tuning or reload is the cause, repeat runs drop toward
  ~20 s (5-7x). If queue, dedicating the instance removes the 87-312 s spread.
- **Quality risk:** none.
- **Sources:** local (`ITERATIONS.md:35-39,108`, `router_config.json:33`,
  `comfy_client.py:67-98`, `comfy-src/main.py:412-414`); flags doc above.

### A2. Refine once, map into both the head and full-canvas face layers

- **Why:** the operator face was refined twice - `head/face.png` and `full/face.png` -
  and the packed PSD consumes the full one (`reports/ITERATIONS.md:40-43`). Two
  ComfyUI runs for one face is 2x the work for one visual result.
- **Where:** `scripts/face_refine.py:48-62` loops over `--layer` + `--extra` and
  `refine_one()` simply resizes the refined image to each target (`face_refine.py:68`),
  which is exactly the normalized mapping that `ITERATIONS.md:49-55` says is invalid for
  cropped head layers.
- **Change (not made here):** run the refine once on the full-canvas face layer, then
  for the head layer crop the matching window using `head_crop_meta.json` (the inverse
  mapping is derived in `reports/V4-FACE-REFINE.md:27-34`) instead of resizing.
- **Expected:** 2x per character rebuild.
- **Quality risk:** low; removes a known misalignment rather than adding one.
- **Sources:** local `ITERATIONS.md:40-55`, `face_refine.py:48-68`,
  `V4-FACE-REFINE.md:27-34`.

### A3. Cut steps: 28 -> 12, then 8-10

- **Why:** step count - not denoise - sets the UNet call count (section 0.2). At
  denoise 0.38 the schedule is already compressed into the low-sigma tail, where
  `dpmpp_2m` converges quickly; the last ~16 of 28 steps are very small moves.
- **Command:**
  ```powershell
  & $py scripts\evolve.py evolve --project knight_operator_v4_face --provider comfyui `
    --region-box $box --region-upscale 2.0 --region-feather 16 `
    --denoise 0.38 --refiner 0.3 --cfg 5.5 --steps 12 --seed 42 --qa `
    --prompt "..." --negative "..."
  ```
- **Expected:** 56 -> 24 forwards (2.3x) at 12 steps; 2.8x at 10; 3.5x at 8. Warm
  wall clock ~14 s -> ~6 s of sampling (estimate).
- **Quality risk:** low-medium. Gate with `--qa` (`image_qa`: sharpness, contrast,
  drift) and `scripts/visual_qa.py`; compare the sheet with `evolve.py compare`.
- **Sources:** local `comfy-src/comfy/samplers.py:1449-1459`, `evolve.py:796-810`,
  `V4-FACE-REFINE.md:20-25,51-60`.

### A4. Shrink the crop: `--region-upscale 1.5`

- **Why:** per-forward cost scales with pixels; 2.0 -> 1.5 is 0.56x pixels (419k ->
  236k). Paste-back downscales to the box anyway, so 2x buys "draw at 2x, keep the
  crisp parts"; 1.5x keeps most of that at 1.7x less compute.
- **Command:** `--region-upscale 1.5` (keep the same box and seed for the A/B).
- **Expected:** ~1.7x on the sampling term.
- **Quality risk:** medium - less headroom for fine lashes/eyes. A/B against 2.0 with
  `visual_qa.py` and a side-by-side sheet.
- **Sources:** local `evolve.py:206-223,226-249,810`, `V4-FACE-REFINE.md:33-34`.

### A5. Parallelize across GPUs/hosts instead of serializing

- **Why:** the 6700 XT refinement and the See-through decomposition are independent.
  ALONSO is a separate machine (RTX 2060 + 4060): `evolve.py --provider alonso` SSHes
  to `1@100.70.231.35` (`evolve.py:44,99-128`), while `--provider comfyui` runs on the
  local AMD card. Just run both at once.
- **On this host:** `image_router.py`'s `local_cuda` provider uses an NVIDIA card when
  a CUDA torch env exists (`image_router.py:92-97,298-307`,
  `studio/router_config.json:35-43`); today it reports hardware/runtime missing
  (`ITERATIONS.md:189`). Once the 2060 is installed with a CUDA env,
  `image_router.py generate --capabilities img2img --reference ...` can run there
  while ComfyUI runs on the AMD card.
- **What does NOT work:** putting the AMD and NVIDIA cards in one ComfyUI process -
  a process uses one torch build (ROCm *or* CUDA). Use two instances
  (`--port 8189 --cuda-device ...`) or two hosts. `ComfyUI-MultiGPU`/DisTorch only
  helps models *fit*; it does not speed up one image
  ([freakyjolly guide](https://freakyjolly.com/comfyui-multi-gpu-guide/),
  [repo](https://github.com/pollockjj/ComfyUI-MultiGPU)).
- **Expected:** up to ~2x pipeline throughput; single-run latency unchanged.
- **Quality risk:** none.
- **Sources:** local files above; guide/repo links.

### A6. Flag hygiene: keep what you have, add nothing risky

- **Keep:** sub-quadratic/quad attention (best measured here,
  `RX6700XT-RESEARCH.md:35`), `--fp16-vae` (4 clean runs; RDNA2 has no bf16,
  `ITERATIONS.md:107`), `MIOPEN_FIND_MODE=FAST`.
- **Do not add `--disable-smart-memory`:** it aggressively offloads to RAM
  ([flags doc](https://docs.comfy.org/development/comfyui-server/startup-flags)).
  Only for OOM.
- **`--fast`: try only `fp16_accumulation`.** `fp8_matrix_mult` needs fp8 hardware
  (RDNA2 has none), `cublas_ops` is NVIDIA-only
  (`comfy-src/comfy/cli_args.py:198-202`; flags doc). A/B it; ComfyUI's own README
  warns most "performance" flags hurt ([README](https://github.com/Comfy-Org/ComfyUI)).
- **Expected:** neutral today; maybe +5-10% from fp16 accumulation.
- **Quality risk:** low (fp16 accumulation is a precision change - check the QA gate).

### A7. TunableOp A/B

- **Why:** PyTorch's ROCm TunableOp autotunes GEMMs per shape; community reports on
  RDNA2 are positive but small. `PYTORCH_TUNABLEOP_ENABLED` is documented as enabled
  by default in recent ROCm stacks - verify with `PYTORCH_TUNABLEOP_VERBOSE=1` before
  expecting a win; the first run tunes (slow), later runs reuse the cache.
- **Risk:** known memory-access faults with tensor views on some ops
  ([pytorch#140278](https://github.com/pytorch/pytorch/issues/140278)); keep the
  previous run as fallback.
- **Sources:** [PyTorch TunableOp README](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/tunable/README.md),
  [ROCm workload optimization](https://rocm-team.pages.debian.net/rocm-doc/how-to/rocm-for-ai/inference-optimization/workload.html).

### A8. `TorchCompileModel` trial (inductor only, fixed shape)

- **Where:** add the built-in `TorchCompileModel` node (`comfy-src/comfy_extras/nodes_torch_compile.py:8-30`)
  between the checkpoint and sampler, backend `inductor`.
- **Caveats:** `reduce-overhead`/`cudagraphs` is the mode that breaks on ROCm because
  it relies on CUDA graph capture ([torch.compile docs](https://docs.pytorch.org/docs/stable/generated/torch.compile.html),
  [ROCm torch.compile blog](https://rocm.blogs.amd.com/artificial-intelligence/torch_compile/README.html));
  gfx1031 is not an officially supported inductor target; compilation costs minutes
  and only pays off if the shape is fixed and the graph cached.
- **Expected:** 0-30% per step after warm-up; likely not worth it for 10-20 s runs.

### A9. HyperTile / Triton flash attention trial (expected no)

- **HyperTile** is built in (`comfy-src/comfy_extras/nodes_hypertile.py:25-41`); it
  splits self-attention into tiles and mainly helps at high token counts (>1 MP).
  At 0.42 MP the attention maps are small; A/B optional.
- **Flash attention:** `--use-flash-attention --enable-triton-backend`
  (`cli_args.py:118,153`). On this gfx1031 box comfy-kitchen HIP attention already
  smears (`ITERATIONS.md:110`, `RX6700XT-RESEARCH.md:35`). High risk, low expected gain.
- **VAE tiling:** `VAEDecodeTiled` (`comfy-src/nodes.py:348`) only helps VRAM at big
  resolutions; at 0.42 MP decode is a few seconds and tiling usually makes it slower.

---

## 3. B-items in detail (needs downloads)

Install location for all LoRAs: `comfy-src/models/loras/` (ComfyUI reads it via the
existing `extra_model_paths.knight.yaml` setup). Add a `LoraLoader` between
`CheckpointLoaderSimple` (node 1) and the KSampler (node 6), then keep the same
`--set` override mechanism (`evolve.py:139-142`); a new workflow file is the clean way
(`workflows/knight_sdxl_img2img_api.json` must not be edited in place during an A/B).

### B1. SDXL-Lightning 8-step LoRA (first pick)

- **Get it:** [ByteDance/SDXL-Lightning](https://huggingface.co/ByteDance/SDXL-Lightning),
  file `sdxl_lightning_8step_lora.safetensors` (also 2/4-step variants - use the
  matching one).
- **ComfyUI settings (from the model card):** KSampler `euler` + `sgm_uniform`,
  steps **exactly 8** (matching the LoRA), cfg **1.5-2** (the card's CFG 0 in
  diffusers means no guidance, i.e. cfg 1 here), denoise 0.35-0.45 for the refine.
- **At low denoise:** ComfyUI expands the schedule (`int(8/0.38) = 21`, last 9 sigmas,
  `samplers.py:1449-1459`), so the run is *denser* than the LoRA was trained for. The
  4-step LoRA is the safer match at denoise <= 0.4; alternatively keep 8 steps and
  lower the LoRA weight to 0.6-0.8.
- **Expected:** 8 forwards (cfg <= 2) vs 56 = up to 7x fewer; realistic 3-5x wall clock
  once the A1 overheads are fixed.
- **Quality risk:** medium - step-distilled adapters on a heavily finetuned anime
  checkpoint can flatten line work; gate with `--qa` + `visual_qa.py`.
- **Second source:** hires-fix practice for distilled models is 8-9 steps, cfg ~1,
  denoise 0.3-0.4 in pass 2 ([freakyjolly](https://freakyjolly.com/comfyui-hires-fix/)).

### B2. Hyper-SDXL 8-step CFG LoRA (best quality preservation)

- **Get it:** [ByteDance/Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD),
  `Hyper-SDXL-8steps-CFG-lora.safetensors` (the CFG-preserving variant, supports
  guidance 5-8).
- **ComfyUI settings:** steps **exactly 8**, cfg 5-8 (keeps your 5.5), scheduler
  `sgm_uniform`; the card also ships ComfyUI workflows under
  `comfyui/` in the repo.
- **Expected:** 16 forwards (CFG still 2x) vs 56 = 3.5x.
- **Quality risk:** low-medium - the 8-step CFG model is reported as slightly
  over-smoothed ([stable-diffusion-art](https://stable-diffusion-art.com/hyper-sdxl/));
  keeping CFG means better prompt/tag adherence on Illustrious.
- **Note:** lower than 8 steps is reported blurry for the CFG variant.

### B3. 4x-AnimeSharp + short low-denoise polish (quality-preserving path)

- **Get it:** [4x-AnimeSharp on OpenModelDB](https://openmodeldb.info/models/4x-AnimeSharp)
  (Kim2091, 4x ESRGAN, 63.9 MB, CC-BY-NC-SA-4.0) -> `comfy-src/models/upscale_models/`.
- **Graph:** `UpscaleModelLoader` + `ImageUpscaleWithModel` (both built in,
  `comfy-src/comfy_extras/nodes_upscale_model.py:25,57`) -> `ImageScale` down to 2x of
  the box -> the existing VAEEncode/KSampler at **denoise 0.15-0.25, 8 steps**.
- **Why:** the ESRGAN pass does the line/detail synthesis in ~1 s; the diffusion pass
  only cleans artifacts instead of drawing detail from scratch, so it can run far
  fewer steps and lower denoise.
- **Expected:** 8 forwards vs 56 (7x); quality depends on how much the ESRGAN overshoots.
- **Quality risk:** medium - ESRGAN ringing/over-sharpening; the low-denoise polish is
  exactly the mitigation. A/B against the pure diffusion refine with `visual_qa.py`.

### B4. LCM-LoRA SDXL (fastest, riskiest)

- **Get it:** [latent-consistency/lcm-lora-sdxl](https://huggingface.co/latent-consistency/lcm-lora-sdxl).
- **ComfyUI settings:** `LoraLoader`, KSampler sampler **`lcm`** (present in this
  build, `comfy-src/comfy/samplers.py:984`), scheduler `sgm_uniform`, 4-8 steps,
  cfg 1-2.
- **Expected:** 4-8 forwards = 7-14x fewer.
- **Quality risk:** higher - consistency distillation changes texture character at
  low denoise; community reports it works well for upscale/refine but needs the LCM
  sampler ([reddit](https://www.reddit.com/r/StableDiffusion/comments/17v1a1a/some_interrogations_about_lcm_lora_is_it_only_for/)).

### B5. DMD2 4-step LoRA (license caveat)

- **Get it:** [tianweiy/DMD2](https://github.com/tianweiy/DMD2) /
  [HF tianweiy/DMD2](https://huggingface.co/tianweiy/DMD2), file
  `dmd2_sdxl_4step_lora_fp16.safetensors`; ComfyUI workflow:
  [comfyanonymous gist](https://gist.github.com/comfyanonymous/fcce4ced378f74f4c46026b134faf27a).
- **Settings per the card:** LCM scheduler, 4 steps, cfg 0 (1 here), timesteps
  `[999,749,499,249]`.
- **License:** CC-BY-NC-SA-4.0 - check it against production use.
- **Expected:** 4 forwards.
- **Quality risk:** medium-high at low denoise; fewest community reports for anime.

---

## 4. Research notes (2025-2026 sources)

### 4.1 Few-step SDXL at low denoise (0.25-0.45)

- SDXL-Lightning: step count must match the LoRA; Euler + sgm_uniform; CFG 0
  (diffusers) / 1 (ComfyUI); full UNet checkpoints beat LoRAs on base SDXL, LoRAs are
  for other finetunes ([card](https://huggingface.co/ByteDance/SDXL-Lightning)).
- Hyper-SD: 8-step CFG LoRA is the recommended standard for SDXL (cfg 5-8, exactly 8
  steps, `sgm_uniform`); unified 1-step LoRA needs the TCD scheduler custom node
  ([card](https://huggingface.co/ByteDance/Hyper-SD),
  [sda](https://stable-diffusion-art.com/hyper-sdxl/)).
- LCM-LoRA: 2-8 steps, guidance 1-2, LCMScheduler; explicitly works for inpainting
  and with other LoRAs ([card](https://huggingface.co/latent-consistency/lcm-lora-sdxl)).
- DMD2: multi-step sampling is supported; 4 steps with LCM scheduler and explicit
  timesteps ([repo](https://github.com/tianweiy/DMD2)).
- Low-denoise refinement practice: 0.2-0.3 denoise is often enough for upscale
  polishing ([r/comfyui](https://www.reddit.com/r/comfyui/comments/1jw94j7/current_best_upscale_method/));
  distilled models in pass 2: 8-9 steps, cfg ~1, denoise 0.3-0.4
  ([freakyjolly](https://freakyjolly.com/comfyui-hires-fix/)).
- **Honest gap:** there is no controlled published benchmark of these adapters at
  denoise 0.25-0.45 on an anime SDXL finetune. Local A/B with `image_qa` +
  `visual_qa.py` is required; treat all speedups above as forward-pass ratios until
  measured.

### 4.2 ComfyUI performance flags on AMD ROCm

- Startup flag reference (what each flag does, defaults, mutual exclusions):
  [docs.comfy.org startup flags](https://docs.comfy.org/development/comfyui-server/startup-flags).
- This box's measured attention result: ComfyUI default (sub-quadratic) beat
  `--use-pytorch-cross-attention` by 23% at 512 and 2x at 768; `--fp16-vae` is a free
  win; comfy-kitchen HIP kernels smear; split-cross is the clean fallback
  (`reports/RX6700XT-RESEARCH.md:35`, `reports/ITERATIONS.md:101-116`).
- `--fast` = experimental opt-ins (`fp16_accumulation`, `fp8_matrix_mult`,
  `cublas_ops`, `autotune`); only fp16 accumulation is plausible on RDNA2
  (`comfy-src/comfy/cli_args.py:198-202`, flags doc).
- torch.compile on ROCm: works, but `reduce-overhead` (CUDA graphs) is the known
  broken mode ([torch.compile docs](https://docs.pytorch.org/docs/stable/generated/torch.compile.html),
  [ROCm blog](https://rocm.blogs.amd.com/artificial-intelligence/torch_compile/README.html)).
- SageAttention: CUDA-only kernels for Ampere/Ada/Hopper
  ([repo](https://github.com/thu-ml/SageAttention)) - **not applicable to the RX 6700 XT**;
  do not install it here.
- VAE tiling: only for VRAM at large resolutions (`VAEDecodeTiled`,
  `comfy-src/nodes.py:348`); not a speedup at 0.42 MP.
- Multi-GPU: `ComfyUI-MultiGPU`/DisTorch spreads a model across GPUs/RAM to make it
  fit; it does not speed up one image
  ([repo](https://github.com/pollockjj/ComfyUI-MultiGPU),
  [guide](https://freakyjolly.com/comfyui-multi-gpu-guide/)). Native CFG split exists
  ([docs](https://docs.comfy.org/built-in-nodes/MultiGPU_WorkUnits)) but needs all GPUs
  in one torch build - impossible with mixed ROCm + CUDA.

### 4.3 Reducing work per refinement; is the refiner worth it?

- The cost is `steps x (2 if cfg>1) x pixels` (section 0). Levers in order: fewer
  steps, cfg 1 with a distilled adapter, fewer pixels, fewer runs (A2).
- **Refiner:** in the ComfyUI regional graph it does not exist, so it already costs
  zero. Adding one (`sdxl_base_refiner_api.json` pattern) would run the generic SDXL
  refiner - anime quality 7.5 vs Illustrious 9.0 in `studio/router_config.json:218-235` -
  on the last part of an already-short low-denoise schedule, plus a checkpoint swap.
  At denoise 0.38 the expected quality gain is small and the cost is real; keep the
  refiner out of the regional path and A/B it only if you suspect detail loss.
- Latent vs pixel region refine: `evolve.py` already does the standard pixel-space
  crop -> VAE encode -> refine -> paste (`evolve.py:206-249`); an inpaint-node variant
  saves no meaningful time (same encode/decode), so it is not a speed lever.

### 4.4 Parallelism and routing

- ALONSO (separate host, RTX 2060 + 4060) is reachable over SSH from `evolve.py`:
  `run_alonso()` uploads input + params and runs `evolve_gen_alonso.py`
  (`evolve.py:99-128`). Local ComfyUI owns the RX 6700 XT. Running both is free
  parallelism, no router change needed.
- `scripts/image_router.py` already models the split: `comfyui` (AMD, local),
  `local_cuda` (NVIDIA when a CUDA torch env is discovered, `image_router.py:92-97,
  298-307`), `illustrious` (diffusers), `sdcpp_vulkan`. Its scoring (`score()`,
  `image_router.py:328-352`) weights quality 0.5 / latency 0.2, so for latency-critical
  refine jobs prefer explicit `--provider` over auto-selection.
- Two ComfyUI instances on one host need different ports and `--cuda-device`
  (Windows defaults to GPU 0 only, flags doc).

### 4.5 Quality-preserving anime face speedups

- ESRGAN anime upscale (4x-AnimeSharp, [OpenModelDB](https://openmodeldb.info/models/4x-AnimeSharp))
  + low-denoise polish (0.15-0.25, few steps): the network does detail synthesis,
  diffusion only repairs. This is the best "same quality, less diffusion" candidate.
- Lower denoise (0.25-0.3) with fewer steps both reduces work and identity drift; gate
  with `image_qa`'s drift/SSIM check (`evolve.py:404-428`) and `visual_qa.py`.
- Refine once and map to both layers (A2) - same pixels, half the work.
- Keep the MIOpen cache and shapes stable so warm runs stay warm
  (`router_config.json:33`, `comfy_client.py:65-68`).

---

## 5. A/B protocol (so every claim above becomes a local measurement)

1. Start clean and dedicated: `env-comfy\Scripts\python.exe scripts\comfy_client.py start`
   with no other prompts on :8188; one warm-up run at the exact crop shape (MIOpen).
2. For each variant (same seed, same prompt, same box): run 3 times, keep the median
   of `sec` from `outputs/evolve/<project>/tree.json`, and read `Prompt executed in`
   from `outputs/comfy.log` to separate queue from execution.
3. Quality gate: `--qa` on the evolve run, then
   `& $py scripts\visual_qa.py --id <character> --out-json ... --out-sheet ...`,
   plus `evolve.py compare --nodes a,b --out sheet.png` for a visual side-by-side.
4. Only accept a variant if median time drops and QA passes (sharpness, drift,
   facial geometry, alpha hygiene).
5. Record results in `reports/ITERATIONS.md` - one row per actual run.

Suggested first matrix (cheap, no downloads):
`steps {28,14,12,8}` x `region-upscale {2.0,1.5}` at fixed seed/prompt, then repeat
the winner with `--highvram` and with the instance dedicated.

---

## 6. Sources

Local:
- `scripts/evolve.py`, `scripts/comfy_client.py`, `scripts/face_refine.py`, `scripts/image_router.py`
- `workflows/knight_sdxl_img2img_api.json`, `workflows/sdxl_base_refiner_api.json`, `workflows/dreamshaper_lightning_api.json`
- `comfy-src/comfy/samplers.py:621,1449-1459`; `comfy-src/comfy/cli_args.py:99,149-154,198-205`;
  `comfy-src/main.py:412-414`; `comfy-src/comfy_extras/nodes_hypertile.py`;
  `comfy-src/comfy_extras/nodes_torch_compile.py`; `comfy-src/comfy_extras/nodes_upscale_model.py:25,57`;
  `comfy-src/nodes.py:348`
- `reports/ITERATIONS.md`, `reports/V4-FACE-REFINE.md`, `reports/RX6700XT-RESEARCH.md`,
  `studio/router_config.json`

Web:
- https://huggingface.co/ByteDance/SDXL-Lightning
- https://huggingface.co/ByteDance/Hyper-SD
- https://huggingface.co/latent-consistency/lcm-lora-sdxl
- https://github.com/tianweiy/DMD2
- https://gist.github.com/comfyanonymous/fcce4ced378f74f4c46026b134faf27a (DMD2 ComfyUI workflow)
- https://docs.comfy.org/development/comfyui-server/startup-flags
- https://github.com/Comfy-Org/ComfyUI (README troubleshooting)
- https://docs.pytorch.org/docs/stable/generated/torch.compile.html
- https://rocm.blogs.amd.com/artificial-intelligence/torch_compile/README.html
- https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/cuda/tunable/README.md
- https://github.com/thu-ml/SageAttention
- https://github.com/pollockjj/ComfyUI-MultiGPU
- https://freakyjolly.com/comfyui-multi-gpu-guide/
- https://freakyjolly.com/comfyui-hires-fix/
- https://openmodeldb.info/models/4x-AnimeSharp
- https://stable-diffusion-art.com/hyper-sdxl/
- https://www.reddit.com/r/StableDiffusion/comments/17v1a1a/some_interrogations_about_lcm_lora_is_it_only_for/
- https://www.reddit.com/r/comfyui/comments/1jw94j7/current_best_upscale_method/
- https://docs.comfy.org/built-in-nodes/MultiGPU_WorkUnits
