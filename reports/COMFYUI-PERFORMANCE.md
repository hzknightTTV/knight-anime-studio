# COMFYUI-PERFORMANCE - maximum performance and automation out of ComfyUI as the unified Anime Studio backend

Date: 2026-12-19. Read-only investigation; no server was started, stopped or reconfigured, and no
GPU job was run. Every number is either an existing local measurement (cited file:line), a web
source, or a model derived from one - each row is labelled **MEASURED**, **MODELED** or **UNKNOWN**.

Hardware in scope:

| Host | GPU | Backend | Notes |
|---|---|---|---|
| HZKNIGHT | RX 6700 XT 12 GB, `gfx1031` | ROCm 7.13, torch 2.9.1+rocm7.13.0 | reserved for interactive work; no heavy decomposition in production |
| ALONSO | RTX 2060 12 GB (device 1) + RTX 4060 8 GB (device 0) | CUDA, torch 2.8.0+cu128 in `env-cuda` | reached over SSH `1@100.70.231.35` |

Sources read: `comfy-src/comfy/{model_management,cli_args,samplers,ops,sd,multigpu}.py`,
`comfy-src/{main,execution,server}.py`, `comfy-src/comfy_execution/caching.py`,
`comfy-src/comfy/ldm/modules/attention.py`, `comfy-src/comfy_extras/nodes_{multigpu,torch_compile,hypertile}.py`,
`scripts/{comfy_client,evolve,gpu_scheduler}.py`, `studio/router_config.json`, `outputs/comfy.log`,
`reports/{RX6700XT-RESEARCH,SPEEDUP-COMFY,SPEEDUP-SEETHROUGH,ITERATIONS,OVERHAUL-2026-12-19}.md`,
`seethrough-src/common/{utils/inference_utils.py,modules/layerdiffuse/*}`.

---

## 0. What runs today (the baseline every recommendation builds on)

**HZKNIGHT, ComfyUI 0.49.0 on the RX 6700 XT** (`outputs/comfy.log`, startup block):

| Setting | Value today | Evidence |
|---|---|---|
| VRAM state | `NORMAL_VRAM` (not `--highvram`) | `outputs/comfy.log`; `comfy-src/comfy/model_management.py:572-594` |
| Attention | sub-quadratic (`--use-quad-cross-attention`) | `scripts/comfy_client.py:73-77`; `attention.py:956-961` |
| VAE | fp16, slice attention | `scripts/comfy_client.py:83-86`; `comfy/ldm/modules/diffusionmodules/model.py:475-484` |
| Async weight offload | 2 streams (default on AMD) | `model_management.py:1379-1392` |
| Cache | RAM-pressure cache (default) | `main.py:341-360`; `comfy_execution/caching.py:563-661` |
| DynamicVRAM | **not active** - comfy-aimdo requires ROCm 7.14 on AMD, this box is 7.13 | `main.py:286-292` |
| Resident working set | UNet 4897 MB + CLIP 1561 MB + VAE 160 MB, fully loaded | `outputs/comfy.log` (`loaded completely` lines) |

**ALONSO** currently runs the *standalone* See-through pipeline in `env-cuda` (diffusers 0.37.0,
torch 2.8.0+cu128); ComfyUI is not installed there yet (`scripts/alonso-bootstrap.ps1:1-73`,
`reports/OVERHAUL-2026-12-19.md:12`).

Two facts that frame everything else:

1. **Models already stay hot in ComfyUI.** Across 27 executed prompts in `outputs/comfy.log`,
   23 ended with `0 models unloaded`; the 16 `Unloaded partially` lines happen only when a
   different checkpoint/VAE asks for VRAM. The server does not reload Illustrious between
   small jobs (`comfy/model_management.py:892-940, 942-1042`).
2. **The dominant cost in the refine path is overhead, not diffusion.** A 0.42 MP regional
   refine measured **135.1 s** where area-scaling from the 32.2 s full-image run predicts
   ~14 s of UNet work (`reports/ITERATIONS.md:57-59`; `reports/SPEEDUP-COMFY.md:38-46`).

---

## 1. Persistent model residency

### Current state (evidence)

- Loaded models live in `current_loaded_models` and are only unloaded when a new job actually
  needs the VRAM (`model_management.py:632, 892-940`). Smart memory is on by default; only
  `--disable-smart-memory` forces aggressive offload (`model_management.py:915-921, 596-599`).
- `--highvram` sets `HIGH_VRAM`, makes the UNet offload device the GPU itself and keeps the text
  encoder on GPU (`model_management.py:572-577, 1117-1121, 1128-1130, 1230-1241`). It also
  disables DynamicVRAM (`cli_args.py:341-344`) - irrelevant on ROCm 7.13, which already has no
  DynamicVRAM.
- Consequence of `HIGH_VRAM`: `loaded_model.model_unload()` tries `partially_unload(offload_device)`
  where the offload device **is the GPU** (`model_management.py:834-844`), so graceful partial
  offload no longer frees anything - the model is detached entirely or the process OOMs. On a
  shared 12 GB desktop card (4.36 GB already used at baseline, `reports/research-notes.md:6`)
  that is a real OOM risk once ControlNet/refiner enters the same session.
- `--cache-lru N` / `--cache-ram` / `--cache-classic` only control the **node-result cache**
  (see section 2), not VRAM residency (`main.py:341-360`).
- `--async-offload [N]` defaults to 2 streams on AMD and NVIDIA (`model_management.py:1379-1392`).
  The engine's own pin-offload machinery keeps ~13 GB of pinned host memory by default
  (`outputs/comfy.log`: `Enabled pinned memory 13013.0`).
- See-through keeps its models hot in a different way: the pipeline object is a module global
  built once (`seethrough-src/common/utils/inference_utils.py:28, 46-100`) and the warm worker
  `run_decompose.py --serve` keeps it across jobs, unloading after 240 s idle
  (`scripts/run_decompose.py:194-200, 429-497`).

### Best option

- **Keep one long-lived ComfyUI server per GPU role** and never restart it between jobs. This is
  already the pattern (`comfy_client.py start` is idempotent, `scripts/comfy_client.py:57-60`).
- **HZKNIGHT: stay in `NORMAL_VRAM` (no `--highvram`) unless the instance is dedicated to one
  model family with the desktop trimmed.** With a 6.6 GB working set on a 12 GB card that shares
  the desktop, `NORMAL_VRAM` + smart memory gives full residency in practice while keeping
  graceful partial offload for spikes. Measured: full loads and zero unloads between prompts.
- **ALONSO 2060: no `--highvram` for decomposition.** The full pass peaks at 10.34 GB
  (`reports/SPEEDUP-SEETHROUGH.md:11-19`); partial offload is part of the reason it fits.
- **Keep `--async-offload` at the default 2 streams.** If gfx1031 HIP faults appear on a new
  model, `--disable-async-offload` is the documented fallback (`reports/research-notes.md:37`),
  not a speed option.
- Use `--serve` warm workers for See-through instead of a fresh process per character.

### Expected gain

| Change | Gain | Label |
|---|---|---|
| Long-lived server (vs process per job) | removes 5-30 s model load per job; removes MIOpen re-tuning at new shapes (minutes) | MODELED from `router_config.json:33`, `reports/SPEEDUP-COMFY.md:47-55` |
| `--highvram` on a dedicated instance | avoids CLIP/UNet reload churn seen in the log (20 CLIP loads, 16 partial unloads in one session) - order of 1-5 s per affected job | MODELED from `outputs/comfy.log` |
| Warm See-through worker | 10-30 s per character | MODELED (`reports/SPEEDUP-SEETHROUGH.md:67`) |

### Risk

`--highvram` trades graceful offload for OOM (see above). Large `--cache-lru` values grow RAM
without bound. Pinned-memory budgeting can push Windows into swap on a 32 GB box when the
See-through models are also in RAM - watch `virtual_memory_available`.

### Exact flags

```powershell
# HZKNIGHT, shared desktop, generation/refine only - keep defaults
env-comfy\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188 `
  --use-quad-cross-attention --fp16-vae --reserve-vram 1.0
# MIOPEN_FIND_MODE=FAST is set by scripts/comfy_client.py:67; keep ~/.miopen

# HZKNIGHT, dedicated sweep instance (nothing else on the GPU) - optional
#   add: --highvram

# ALONSO 2060 decomposition instance - do NOT add --highvram
#   default NORMAL_VRAM, default async offload
```

---

## 2. Workflow caching

### Current state (evidence)

- The executor caches node results per **input signature**: `class_type` + `IS_CHANGED` result +
  every input value, recursively including the signature of every ancestor
  (`comfy_execution/caching.py:84-129`). Node ids are not part of the key unless a node declares
  `NOT_IDEMPOTENT`, uses `UNIQUE_ID`, or the cache set overrides `include_node_id_in_input`
  (`caching.py:90-91, 119-120, 21-26`).
- A node without `IS_CHANGED` is treated as unchanged (`execution.py:66-107`, default at
  `execution.py:88-90`), so identical inputs hit the cache. `CheckpointLoaderSimple` has no
  `IS_CHANGED` (`nodes.py:621-642`): the checkpoint is identified by its **filename string**, and
  the cached MODEL/CLIP/VAE objects are shared across *different workflows* as long as the
  ancestry matches.
- `LoadImage.IS_CHANGED` hashes the file **contents** in this build (`nodes.py:1808-1814`), so the
  `evolve.py` workaround of unique input filenames (`scripts/evolve.py:133-138`) is belt-and-braces
  rather than strictly required - keep it anyway, it costs nothing and protects against older builds.
- Entries persist across prompts; they are evicted by the RAM-pressure policy (default), or by
  LRU when `--cache-lru N` is set (`main.py:341-360`; `caching.py:152-188, 473-534, 563-661`).
  `--cache-classic` dumps entries as soon as a prompt ends; `--cache-none` re-executes everything.
- In the default RAM-pressure cache, **old ModelPatcher outputs are the first to be evicted**
  (`caching.py:629-631`) - on a RAM-tight box that silently turns a loader cache hit into a
  full checkpoint reload.
- `--force-output-rerun` re-executes output nodes on a cache hit so files are rewritten, for
  servers that delete artifacts after each job (`cli_args.py:145`).

### Best option

- Keep the default **RAM-pressure cache**; it is exactly "keep everything until RAM is needed".
  Only add `--cache-lru 200` (or `--high-ram`) if you observe ModelPatcher evictions between jobs
  (watch for repeated `Model storage policy` / `Requested to load SDXL` lines in `outputs/comfy.log`).
- Structure graphs so invariant stages are separate upstream nodes whose inputs never change
  between jobs: `CheckpointLoaderSimple`, `VAELoader`, `ControlNetLoader`, static `CLIPTextEncode`.
  Change only sampler inputs (seed/steps/denoise/prompt). Because the key is ancestry-only, the
  same loader node in *another* workflow also hits the cache.
- Submit batches of jobs to one server instead of restarting; the cache is per-process.
- For multi-tenant artifact cleanup, add `--force-output-rerun`.
- Do not use `--cache-none` for production; reserve it for memory emergencies.

### Expected gain

Per job that reuses a graph: checkpoint/VAE/CLIP loads and VAE encode of the unchanged input are
skipped. On the 135 s refine the sampleable part is ~14 s, so cache misses on loads can be a
large share of the remainder; on a 24-32 s txt2img job it is a few seconds. **MODELED** - the
reuse itself is MEASURED (documented behaviour and log), the saved seconds are not.

### Risk

Stale entries when a model file changes under the same name (checkpoint loaders have no content
hash) - version model filenames. RAM growth with unbounded caches.

### Exact flags

```
# default is already correct: --cache-ram (RAM pressure)
# fallbacks, in order of preference:
--cache-lru 200        # if RAM pressure evicts hot loader entries
--high-ram             # if pagefile is preferred over reloading (also enables classic)
--force-output-rerun   # multi-tenant servers that delete outputs
```

---

## 3. Batching

### Current state (evidence)

- **ComfyUI batches cond/uncond automatically.** `calc_cond_batch` concatenates all conditionings
  that fit in one UNet call when shapes match (`samplers.py:262-284`; `can_concat_cond`,
  `samplers.py:121-139`). With CFG > 1 that is a batch of 2; with `cfg == 1` the uncond pass is
  skipped entirely (`samplers.py:618-624`).
- Batch generation: `EmptyLatentImage.batch_size` (`nodes.py:1255`), the sampler runs the whole
  batch, and the VAE decode auto-chunks by free VRAM
  (`batch_number = int(free_memory / memory_used)`, `comfy/sd.py:1421-1451`) with tiled fallback.
- **The LayerDiff 3D UNet already batches all tags as frames.** v3 has 13 body tags + 11 head tags
  = 24 tags (`layerdiff3d.py:720` `group_embedding_num=(13, 11)`,
  `diffusers_kdiffusion_sdxl.py:242-273`). Each pipeline call runs `num_frames = len(prompt)`
  frames in **one** UNet forward per step (`diffusers_kdiffusion_sdxl.py:366-380`), flattened to
  one batch dimension (`layerdiff3d.py:1667-1674`). Guidance is 1.0, so no CFG batch.
- **The standalone VAE decode is per frame** (`seethrough-src/common/modules/layerdiffuse/vae.py:252-256`),
  and the transparency UNet loops per frame (`vae.py:268-269`); only the CPU path chunks by 4
  (`vae.py:247-251`).

### Best option

- **SDXL in ComfyUI:** keep batch 1 for latency jobs; use batch 2-4 only for throughput
  (candidate grids, expression sheets) and measure - on 12 GB the weights leave little room for
  doubled activations, and ComfyUI will partially load instead of failing.
- **LayerDiff:** the 24 tags are already batched; do not try to merge the 13+11 calls into one
  24-frame call - the group embedding indexes assume 13/11 and the head call needs the crop
  (`inference_utils.py:157-243`). The remaining batching win is the **VAE decode chunk** (2-4) on
  CUDA, and the per-frame transparency UNet.
- **Multiple characters per prompt:** only supported for plain SDXL txt2img (batch_size). In
  LayerDiff one `c_concat` image conditions every frame (`diffusers_kdiffusion_sdxl.py:352-357, 376-380`),
  so two characters cannot share one call; run them in parallel on separate GPUs instead.

### Expected gain

| Change | Gain | Label |
|---|---|---|
| SDXL batch 2-4 for throughput | better GPU utilization; wall time per image falls, VRAM rises | UNKNOWN (must measure on 12 GB) |
| LayerDiff VAE decode chunk 2-4 (CUDA) | few % of decomposition (decode is seconds, UNet is minutes) | MODELED (`reports/SPEEDUP-SEETHROUGH.md:72, 201-206`) |
| Transparency UNet batched decode | few % | MODELED |

### Risk

OOM / partial offload at larger batches; no quality risk for identical seeds.

### Exact config

```
# ComfyUI: EmptyLatentImage batch_size = 2..4 for throughput jobs; keep 1 for latency
# LayerDiff: KNIGHT_VAE_CPU_CHUNK already exists (default 4) for the CPU path;
#            GPU decode chunking is a code change in vae.py:252-256, not a flag.
```

---

## 4. Quantization

### Current state (evidence)

- `--fp8_e4m3fn-unet` / `--fp8_e5m2-unet` store UNet weights in fp8 (`cli_args.py:94-96`). When the
  GPU has no fp8 compute the op dequantizes to the compute dtype before the matmul
  (`ops.py:957-996, 2009-2036`) - **VRAM savings only, no math speedup**.
- `supports_fp8_compute` is False on `gfx1031` and on sm75 (needs NVIDIA sm89/sm90 or the
  `--supports-fp8-compute` override) (`model_management.py:2122-2147`).
- `--fast fp8_matrix_mult` only selects `fp8_ops` when `supports_fp8_compute` is true
  (`ops.py:2016-2022`) - a no-op on the 6700 XT and 2060; real on the 4060 (sm89).
- `--fast cublas_ops` needs the `cublas_ops` package and an NVIDIA fp16 path
  (`ops.py:1017-1039, 2024-2031`); not installed anywhere in the fleet.
- `--fast fp16_accumulation` sets `torch.backends.cuda.matmul.allow_fp16_accumulation` and prefers
  fp16 (`model_management.py:552-559`). Allowed on AMD and NVIDIA.
- `--fast autotune` turns on `cudnn.benchmark` (`model_management.py:562-564`) - CUDA only;
  MIOpen ignores cudnn.
- `--fast diffusion_graphs` is only for DiT-style models with `diffusion_graphs` and requires the
  cudaMallocAsync allocator (`model_prefetch.py:32-50`; `model_base.py:1255`) - SDXL's UNet is not
  one of them.
- bf16 has no matrix hardware on RDNA2 or Turing; ComfyUI explicitly rejects bf16 for RDNA2
  (`model_management.py:2072-2120`, especially 2097-2102).
- GGUF needs the `ComfyUI-GGUF` custom node - not installed (`comfy-src/custom_nodes/` holds only
  `websocket_image_save.py`). NF4/bitsandbytes is not part of this ComfyUI environment either; the
  See-through NF4 path is the standalone repo's own script (`inference_psd_quantized.py`).
- comfy-kitchen HIP backend on this box exposes int8 quantize/dequantize kernels but no attention
  kernels (`outputs/comfy.log` backend capabilities); `supports_int8_compute` is true on AMD
  (`model_management.py:2196-2212`), but actual `torch._int_mm` throughput on HIP is unmeasured.

### Best option

- **6700 XT:** fp16 weights. Optionally A/B `--fast fp16_accumulation` (quality-gated). Use fp8
  *weight storage* only if VRAM is the binding constraint (e.g. sharing with the desktop), and
  accept it as a memory setting, not a speed setting.
- **2060:** fp16, `--fast fp16_accumulation` A/B, `--fast autotune` for cuDNN shape autotuning.
- **4060:** the one card where fp8 is real: `--fast fp8_matrix_mult` with an fp8-capable UNet
  loader (`fp8_e4m3fn_fast`).
- GGUF/NF4 for SDXL on 12 GB: not worth it - SDXL fp16 already fits. They matter only for larger
  models (FLUX/Qwen) or for the See-through NF4 memory path.

### Expected gain

| Change | Gain | Label |
|---|---|---|
| `--fast fp16_accumulation` on 6700 XT / 2060 | 0 to +10% | UNKNOWN (quality risk) |
| `--fast autotune` on 2060/4060 | 0-8% on conv-heavy graphs | MODELED |
| fp8 weight storage (6700 XT/2060) | ~50% weight VRAM, ~0% speed | MEASURED by code path (`ops.py:957-996`) |
| fp8 fast matmul on 4060 | real speedup | UNKNOWN (no local measurement) |

### Risk

fp16 accumulation changes numerics (test with `--qa` + `visual_qa.py`). fp8 weight storage can
degrade fine detail on anime line art.

### Exact flags

```
# 6700 XT / 2060 (A/B only, one at a time):
--fast fp16_accumulation
# 2060 / 4060 additionally:
--fast autotune
# 4060 only:
--fast fp8_matrix_mult          # with UNETLoader weight_dtype = fp8_e4m3fn_fast
# never on 6700 XT / 2060:
--fast fp8_matrix_mult --fast cublas_ops --fast diffusion_graphs
```

---

## 5. Accelerated attention

### Current state (evidence)

ComfyUI attention dispatch (`comfy/ldm/modules/attention.py:941-969`):

- On NVIDIA without explicit flags, PyTorch SDPA is selected (`model_management.py:466-470`).
- On AMD `gfx1031`, PyTorch attention is **not** enabled (the AOTriton arch list does not include
  RDNA2, `model_management.py:528-539`), so the default is sub-quadratic, or split with
  `--use-split-cross-attention` (`attention.py:956-961`). `--use-quad-cross-attention` maps to the
  same sub-quadratic function in this build (`scripts/comfy_client.py:73-77`).
- Sub-quadratic is the chunked algorithm from "Self-attention Does Not Need O(n²) Memory"
  (`comfy/ldm/modules/sub_quadratic_attention.py:1-10`, chunk sizing at
  `attention.py:373-404`).
- Sage needs the `sageattention` package (`attention.py:27-39`), flash needs `flash_attn`
  (`attention.py:48-55`); neither is installed in `env-comfy`. No Triton either.

Local measurements (`reports/ITERATIONS.md:121-136`, `reports/RX6700XT-RESEARCH.md:35`):

| Attention on RX 6700 XT | Result | Verdict |
|---|---|---|
| sub-quadratic (default) | clean SDXL output | DEFAULT |
| split-cross | clean, sharp; 2.2 s/it warm at 832x1216 | FALLBACK (USE THIS per ITERATIONS:141) |
| PyTorch SDPA | smears; 26 s/it at 832x1216 | BAD |
| comfy-kitchen HIP kernels | smeared/glitched latents | BAD - never |
| sub-quad vs pytorch-cross (research source) | 23% faster at 512, 2x at 768 | MEASURED by source |

The tension between "sub-quad default" and "split is the clean path" is a per-workflow result:
sub-quad is the owner-ordered default, split is the fallback when a graph misbehaves. Both are
clean; SDPA and kitchen are not.

**LayerDiff 3D UNet vs SDXL 2D UNet:** the LayerDiff UNet is a diffusers model - it uses
`AttnProcessor2_0` (torch SDPA) by default (`diffusers/models/attention_processor.py:307`) and is
**not affected by ComfyUI's attention flags**. Backend selection is diffusers' own
`DIFFUSERS_ATTN_BACKEND` env var (`diffusers/models/attention_dispatch.py:266-272`). Its frames are
flattened into the batch (`layerdiff3d.py:1667-1674`), with cross-frame attention only in the mid
block. On sm75 SDPA can use memory-efficient attention; flash needs sm80+; on gfx1031 torch has no
flash kernel for RDNA2, so SDPA falls back to math. The SDXL 2D UNet, in contrast, uses Comfy's
own dispatch and honors all the flags above.

### Best option

- **6700 XT:** keep sub-quadratic (`--use-quad-cross-attention`); split-cross is the fallback.
  Never SDPA, never kitchen attention.
- **2060 (sm75):** SDPA memory-efficient is the default and the reasonable choice; A/B
  sub-quadratic (`--use-quad-cross-attention`) and split-cross on a real graph. `xformers` is an
  optional CUDA wheel if SDPA disappoints.
- **4060 (sm89):** SDPA will pick the flash kernel; leave the default.
- **LayerDiff:** leave `DIFFUSERS_ATTN_BACKEND=native`; on the 6700 XT there is no better option
  (math SDPA is slow), which is one more reason decomposition stays on ALONSO.
- **HyperTile** (`comfy_extras/nodes_hypertile.py:25-86`) only helps Comfy 2D UNets at high token
  counts; at 0.42-1 MP expect ~0.

### Expected gain

| Change | Gain | Label |
|---|---|---|
| sub-quad vs pytorch-cross on 6700 XT | 23% @512, 2x @768 | MEASURED (research source) |
| SDPA on 6700 XT | -2x to -20x, plus quality loss | MEASURED (local) |
| 2060 sub-quad vs SDPA | 0-30% | UNKNOWN |
| HyperTile at ≤1 MP | ~0 | MODELED |

### Risk

Quality corruption from unsupported backends (measured on gfx1031). Benchmark with the QA gate.

### Exact flags

```
# 6700 XT (current, keep):
--use-quad-cross-attention
# fallback if a graph errors/corrupts:
--use-split-cross-attention
# 2060 - try in this order on a fixed seed graph:
#   (default)                   -> SDPA
#   --use-quad-cross-attention  -> sub-quad
#   --use-split-cross-attention -> split
# never on 6700 XT: --use-pytorch-cross-attention --use-ck-attention
```

---

## 6. Distributed execution across ALONSO's two GPUs

### Current state (evidence)

- ComfyUI now ships native multi-GPU nodes: `MultiGPU_WorkUnits` (CFG split),
  `SelectModelDevice`, `SelectCLIPDevice`, `SelectVAEDevice` (`comfy_extras/nodes_multigpu.py:19-47, 160-341`).
- On Windows ComfyUI **forces single-GPU mode unless `--cuda-device all`** (`main.py:50-57`);
  `--cuda-device` sets `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES` (`main.py:99-105`).
- CFG split distributes the cond/uncond passes across devices round-robin
  (`samplers.py:369-429, 409-415`), each device holding a full deep clone
  (`multigpu.py:129-199`). The `MultiGPU_Options` node that would express relative speed is
  **not registered** (`nodes_multigpu.py:344-357, 389-398`) - the scheduler ignores GPU speed.
- Official docs: CFG split is for **identical Ampere-or-newer GPUs**, up to 1.95x
  ([docs.comfy.org MultiGPU_WorkUnits](https://docs.comfy.org/built-in-nodes/MultiGPU_WorkUnits),
  [embedded docs](https://github.com/Comfy-Org/embedded-docs/blob/main/comfyui_embedded_docs/docs/MultiGPU_WorkUnits/en.md)).
  ALONSO is a Turing 2060 + Ada 4060 - heterogeneous, outside the supported envelope, and the
  slowest card would set each step's time.
- Two instances on one host: different `--port` and `--cuda-device` per instance.
- Mixed ROCm + CUDA **in one process is impossible** - one torch build per process
  (`reports/SPEEDUP-COMFY.md:188-194`). Across hosts it is fine: separate processes.
- The decomposition harness already implements two-GPU pipelining: `--parallel-head-gpu` launches
  the head pass as a child with `CUDA_VISIBLE_DEVICES=<gpu>` while the full pass runs on the parent
  device (`run_decompose.py:188-189, 290-309`), with `--structure-opt` to drop the redundant
  group (`run_decompose.py:182-185`).

### Best option

**ALONSO: two ComfyUI instances, one per GPU, plus a dispatcher - not CFG split.**

1. 4060 (device 0), port 8188: SDXL generation/refine (fastest CUDA card, fp8 capable).
2. 2060 (device 1), port 8189: decomposition / large-VRAM jobs (group offload).
3. Dispatcher routes by stage using `gpu_scheduler.py` ranking and per-instance URLs
   (`scripts/gpu_scheduler.py:1-29`; note `comfy_client.py` currently hardcodes `:8188`,
   `scripts/comfy_client.py:31` - a per-instance URL is the missing piece).

Alternative for sequential stage placement in one server: `--cuda-device all` plus
`Select Model Device` per workflow. Acceptable, but it serializes jobs.

For decomposition keep the standalone warm worker and add `--parallel-head-gpu 0`
(head on 4060, full pass on 2060).

CFG split on ALONSO: do not deploy. Documented for identical Ampere+; with a 2060 the step time is
bounded by the slower card.

**HZKNIGHT + ALONSO:** run one ComfyUI per host and dispatch by capability (generation on the 6700 XT,
decomposition on ALONSO). This is the only way to combine ROCm and CUDA - two processes.

### Expected gain

| Change | Gain | Label |
|---|---|---|
| Parallel head GPU for decomposition (full 2060 ∥ head 4060) | 821.7 s → ~501 s max(full, head) + depth ≈ 1.6x; ~292 s with structure-opt | MODELED (`reports/SPEEDUP-SEETHROUGH.md:209-225`) |
| Two instances vs one for mixed jobs | removes head-of-line blocking; up to ~2x throughput for batch work | MODELED |
| CFG split 2060+4060 | ~0 to +small (slowest card dominates), unsupported | MODELED - not recommended |

### Risk

Two instances double model RAM on ALONSO (31.9 GB) - the 2060 instance holds LayerDiff while the
4060 holds SDXL. Windows single-GPU default can silently mask the second card if `--cuda-device`
is forgotten. Heterogeneous CFG split can silently produce wrong device placement.

### Exact commands

```powershell
# on ALONSO, two instances:
# 4060 - generation
python main.py --listen 127.0.0.1 --port 8188 --cuda-device 0 --fp16-vae
# 2060 - decomposition / big jobs
python main.py --listen 127.0.0.1 --port 8189 --cuda-device 1 --fp16-vae

# decomposition with head on the 4060, full pass on the 2060:
$env:CUDA_VISIBLE_DEVICES = '1'
env-cuda\Scripts\python.exe scripts\run_decompose.py --input art.png --char-id X `
  --out-full outputs\full --out-head outputs\head --resolution 1024 --steps 18 --head-steps 14 `
  --group-offload --offload-stream --blocks-per-group 2 `
  --structure-opt --matte-head --parallel-head-gpu 0
```

---

## 7. Automation

### Current state (evidence)

`scripts/comfy_client.py` is the existing driver: `start` (detached process, log to
`outputs/comfy.log`, MIOpen env), `status` (`/system_stats` + `/queue`), `run` (POST `/prompt` with
a `client_id`, poll `/history/{pid}` every 2 s, download images via `/view`), `import`
(`scripts/comfy_client.py:57-178`).

Server endpoints available for a production scheduler (`comfy-src/server.py`):

| Endpoint | Use | Evidence |
|---|---|---|
| `POST /prompt` | submit; accepts client-supplied UUID `prompt_id`, `extra_data`, `partial_execution_targets` | `server.py:1166-1248` |
| `GET /history[/{id}]` | results; in-memory, capped at 10 000 entries, lost on restart | `server.py:1139-1156`; `execution.py:1414, 1455-1476` |
| `GET/POST /queue` | inspect; delete by id; clear | `server.py:1158-1164, 1250-1262` |
| `POST /interrupt` | cancel: targeted by `prompt_id` or global | `server.py:1264-1294`; `execution.py:1493-1506` |
| `POST /free` | unload models / free memory between families | `server.py:1296-1305` |
| `GET /api/jobs[/{id}]`, `POST /api/jobs/{id}/cancel` | job dashboard over running+queued+history | `server.py:915-1110` |
| `GET /view` | artifact fetch | `server.py:601` |
| `GET /system_stats` | device/VRAM/queue health | `server.py:776` |
| `GET /ws` | websocket events: `status`, `execution_start`, `execution_cached`, `executing`, `progress`, `executed`, `execution_success`, `execution_error`, `execution_interrupted` | `server.py:338-398`; `execution.py:793, 838, 879, 931` |

Existing lab infrastructure that a scheduler can reuse: `gpu_scheduler.py` (live VRAM ranking,
heartbeat), `asset_cache.py` (content-addressed artifacts), `nats_jobs.py` (NATS queue).

### Best option

A thin orchestrator around the API:

1. Mint a UUID `prompt_id` client-side before submit (supported, `server.py:1184-1198`) so the job
   id is known even if the HTTP response is lost.
2. Submit to the instance chosen by `gpu_scheduler`; poll `/history/{id}` (2 s is fine;
   websocket if progress is needed).
3. On `status_str != success` or timeout: `POST /interrupt {prompt_id}`, then
   `POST /queue {delete: [id]}`, then retry with a **new** id and exponential backoff.
4. Fetch artifacts from history outputs via `/view`, verify sha256 (`asset_cache`), record them
   externally - ComfyUI history is RAM-only.
5. Use `/free` only when switching model families; never between same-family jobs.
6. `--max-concurrent-workflows N` only pays off with multiple GPUs/instances or async nodes
   (`cli_args.py:146`; `main.py:420-440`).

### Expected gain

Reliability/throughput, not per-image speed: eliminates lost jobs (history is in-memory), enables
retry, and lets two instances saturate. **MODELED** (no benchmark required to justify).

### Risk

Polling hides queue-vs-execution time (the 87-312 s spread, `reports/SPEEDUP-COMFY.md:42-46`);
log `Prompt executed in X` (`main.py:407-414`) alongside wall time. Client-supplied ids must be
unique UUIDs or the server returns 400 (`server.py:1189-1198`).

### Exact config

```
POST /prompt      {"prompt": {...}, "client_id": "knight-...", "prompt_id": "<uuid>"}
GET  /history/<uuid>
POST /interrupt   {"prompt_id": "<uuid>"}
POST /queue       {"delete": ["<uuid>"]}
GET  /api/jobs?status=failed
GET  /view?filename=...&subfolder=...&type=output
```

---

## 8. Recommended production configuration

### (a) HZKNIGHT - RX 6700 XT 12 GB, single GPU, interactive + generation/refine

Role: SDXL generation, regional face refinement, QA renders. **No heavy decomposition** (owner
policy, `reports/HANDOFF-2026-12-19E.md:63-70`).

```powershell
# launch (comfy_client.py start does this today):
$env:MIOPEN_FIND_MODE = "FAST"
env-comfy\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188 `
  --use-quad-cross-attention --fp16-vae --reserve-vram 1.0
# defaults kept: NORMAL_VRAM, smart memory, RAM-pressure cache, async offload 2 streams
```

| Knob | Value | Why |
|---|---|---|
| Attention | `--use-quad-cross-attention` | best measured (23%/2x over SDPA at 512/768); split is fallback |
| VAE | `--fp16-vae` | free win, 4 clean runs; fp32 only if a VAE goes black |
| VRAM mode | default (`NORMAL_VRAM`) | 6.6 GB working set on a shared 12 GB desktop card |
| Cache | default RAM pressure | keeps loader outputs across jobs |
| Async offload | default 2 streams | measured working; disable only on HIP faults |
| Quantization | none (fp16) | no fp8 compute on RDNA2 |
| `--fast` | none; A/B `fp16_accumulation` only | everything else is dead on this GPU |
| Reserve | `--reserve-vram 1.0` | desktop/other apps share the card |
| Steps | 12-20 for refine/denoise jobs; 28-30 only for final passes | forward count = steps x (2 if cfg>1) |

A/B queue (one at a time, same seed, 3 repeats): `--fast fp16_accumulation`,
`--force-channels-last`, `--highvram` (dedicated instance only), steps 28→12 on the refine.
If ROCm 7.14 lands, re-evaluate DynamicVRAM (`main.py:286-292`) and `--vram-headroom`.

### (b) ALONSO - RTX 2060 12 GB + RTX 4060 8 GB (CUDA, SSH)

Role: decomposition (2060) + generation (4060), 24/7 batch worker.

| Instance | GPU | Port | Purpose | Key flags |
|---|---|---|---|---|
| A | 4060 8 GB (device 0) | 8188 | SDXL generation/refine, fp8-capable | `--cuda-device 0 --fp16-vae` (+ `--fast fp16_accumulation autotune` A/B) |
| B | 2060 12 GB (device 1) | 8189 | LayerDiff decomposition, large models | `--cuda-device 1 --fp16-vae` + group offload in the pipeline |

- **No CFG split** between the two cards (heterogeneous, Turing unsupported; slowest card dominates).
- **No `--highvram`** on the 2060 instance (10.34 GB peak with group offload).
- Decomposition command (standalone warm worker, current proven stack):
  `run_decompose.py --resolution 1024 --steps 18 --head-steps 14 --group-offload --offload-stream --blocks-per-group 2 --structure-opt --matte-head --parallel-head-gpu 0 --serve <jobdir>`
  with `HF_HUB_OFFLINE=1` set once and the worker itself launched under
  `CUDA_VISIBLE_DEVICES=1` (so the child's device `0` resolves to the 4060,
  `run_decompose.py:304-307`). Steps 18/14 → 14/12 only after QA.
- Dispatcher: `gpu_scheduler.py` ranking → `comfy_client` per port (needs a URL parameter) or
  jobdir for the standalone worker.

### Do not bother

| Idea | Why not |
|---|---|
| Mixed ROCm + CUDA in one process | one torch build per process; use two instances/hosts (`reports/SPEEDUP-COMFY.md:188-194`) |
| CFG split on 2060+4060 | documented for identical Ampere+ GPUs; Turing + heterogeneous; slowest card sets step time (`docs.comfy.org/built-in-nodes/MultiGPU_WorkUnits`) |
| `--disable-smart-memory` for speed | forces aggressive offload - the opposite (`model_management.py:915-921`) |
| `--lowvram` / `--novram` as speed flags | OOM fallbacks only (`cli_args.py:170-175`) |
| `--highvram` on the 2060 decomposition instance | 10.34 GB peak; loses graceful partial offload (`model_management.py:834-844`) |
| bf16 anywhere in the fleet | no bf16 matrix hardware on RDNA2 or Turing (`model_management.py:2097-2102`) |
| `--fast fp8_matrix_mult` on 6700 XT / 2060 | `supports_fp8_compute` false (`ops.py:2016-2022`) |
| `--fast cublas_ops` without the package | `ops.py:1017-1039` |
| `--fast diffusion_graphs` for SDXL | DiT-only + cudaMallocAsync (`model_prefetch.py:35-50`) |
| SageAttention on 6700 XT | CUDA-only kernels |
| SageAttention on 2060 | SM80+ required; Turing only via unsupported forks ([thu-ml/SageAttention#137](https://github.com/thu-ml/SageAttention/issues/137)) |
| `flash-attn` package on 2060 | requires sm80+; SDPA mem-efficient is already available on sm75 |
| `flash-attn` package on 4060 | SDPA already selects the flash kernel - the extra package adds nothing |
| comfy-kitchen HIP attention on gfx1031 | measured smeared latents (`reports/ITERATIONS.md:130`) |
| PyTorch cross attention on 6700 XT | measured smear + 26 s/it (`reports/ITERATIONS.md:131`) |
| `--enable-triton-backend` on HZKNIGHT | no Triton installed |
| torch.compile on HZKNIGHT | Inductor needs Triton on Windows; not installed; gfx1031 unsupported target |
| GGUF / NF4 for SDXL on 12 GB | SDXL fp16 already fits; weight-only dequant gives no speed |
| VAE tiling at ≤1 MP | slower unless OOM (`comfy/sd.py:1421-1451`) |
| HyperTile at ≤1 MP | small token counts; expected ~0 (`nodes_hypertile.py`) |
| Merging the 24 tags into one LayerDiff call | group embeddings are 13/11 and the head needs the crop (`layerdiff3d.py:720`) |
| `--cache-none` in production | re-executes everything (`main.py:341-360`) |
| DynamicVRAM flags on ROCm 7.13 | requires ROCm 7.14 (`main.py:286-292`) |
| `--fast` on the 6700 XT as a blanket flag | enables dead/unsafe features; pass one feature at a time (`cli_args.py:198-205`) |

---

## 9. Top 5 levers, ranked

1. **Kill per-run overhead on HZKNIGHT** (queue contention, checkpoint reload, MIOpen shape
   tuning): the refine measured 135.1 s against ~14 s of predicted UNet work - up to **5-7x** on
   repeat runs. MEASURED that the overhead exists; attribution pending (`reports/SPEEDUP-COMFY.md:38-55`).
2. **Fewer sampling steps** - 28 → 12 is **2.3x** fewer UNet forwards; a step-distilled LoRA
   (SDXL-Lightning / Hyper-SDXL) reaches 3.5-7x. Step math MEASURED (`samplers.py:1449-1459`),
   wall clock MODELED.
3. **Remove structural redundancy in decomposition** - don't run both UNet groups twice
   (`--structure-opt`): **~1.87x** MODELED from measured per-frame cost
   (`reports/SPEEDUP-SEETHROUGH.md:113-117`).
4. **Two-GPU pipelining on ALONSO** - full pass on the 2060 ∥ head pass on the 4060
   (`--parallel-head-gpu`): **~1.6x** wall for decomposition, ~2.4x stacked with lever 3.
   MODELED.
5. **Persistent servers + workflow caching + warm workers** - keeps models hot (MEASURED: 23/27
   prompts with zero unloads) and reuses loader/text-encode stages across jobs; worth seconds per
   job and removes cold-start MIOpen tuning. MODELED.

Runner-up: group-offload streaming (`use_stream=True`) for 5-15% of the decomposition phases
(MODELED, `reports/SPEEDUP-SEETHROUGH.md:129-145`).
