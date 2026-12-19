# SPEEDUP - See-through LayerDiff decomposition

Date: 2026-12-19. Scope: fastest practical ways to speed up the dual-scale
See-through decomposition used by `scripts/run_decompose.py`.

**What was done this session:** code reading, local metrics analysis, web research.
**No GPU jobs were run** (per task constraints), so every speedup below is either
*measured elsewhere already* or *modeled* from the measured per-frame cost of existing
runs - all of them still need an on-GPU A/B before being trusted.

Measured reference (RTX 2060 12 GB, CUDA, 1024 res, 18/14 steps, Marigold 512/1,
group offload - `outputs/studio/knight_operator_v4/metrics.json`):

| Phase | Sec | Peak alloc | Peak reserved |
|---|---|---|---|
| full-body LayerDiff | 457.2 | 10.34 GB | 10.69 GB |
| head LayerDiff | 321.0 | 6.83 GB | 7.92 GB |
| depth + extract | 43.5 | 5.50 GB | 6.66 GB |
| **Total** | **821.7** | | |

Same config across 5 runs in `outputs/studio/*/metrics.json`: total 793.8 - 935.1 s
(+/- ~9%), full 429.6 - 508.7 s, head 321.0 - 375.2 s. **Any A/B needs 2-3 repeats or a
>15% delta to mean anything.**

---

## 0. Where the time goes (the model used for every estimate below)

`apply_layerdiff` (`seethrough-src/common/utils/inference_utils.py:29`) runs the UNet
**twice per call** in the v3 branch: once for the 13 body tags (`group_index=0`,
`inference_utils.py:144-154`) and once for the 11 head tags (`group_index=1`,
`inference_utils.py:203-213`). The 3D UNet processes all tags as *frames* in one batch
(`num_frames = len(prompt)`, `diffusers_kdiffusion_sdxl.py:368-371`; `group_embedding_num=(13, 11)`,
`layerdiff3d.py:720`), and `guidance_scale=1.0` means **no CFG** - one UNet forward per step.

Frame accounting from the measured runs:

| Call | Steps | Frames/step | Frames | Sec | Sec/frame |
|---|---|---|---|---|---|
| full | 18 | 13 + 11 = 24 | 432 | 457.2 | 1.058 |
| head | 14 | 13 + 11 = 24 | 336 | 321.0 | 0.955 |

Cost is close to linear in `steps x frames` (sec/frame 0.99-1.10 across runs). That is the
basis for the estimates below - they are models, not measurements.

```mermaid
xychart-beta
    title "Baseline wall time by phase (s) - knight_operator_v4"
    x-axis ["full LayerDiff", "head LayerDiff", "depth+extract"]
    y-axis "seconds" 0 --> 500
    bar [457.2, 321.0, 43.5]
```

---

## 1. Ranked list - executable now on existing hardware (no downloads)

| # | Change | Est. saving | Quality risk | Effort | Location |
|---|---|---|---|---|---|
| 1 | Full call: skip the head group; merge head-pass head layers into `full/` | ~180-210 s | Medium | M | `inference_utils.py:144-154`, `run_decompose.py:78-93` |
| 2 | Head call: skip the body group, reuse full-pass head bbox | ~130-170 s | Medium | M | `inference_utils.py:203-213`, `run_decompose.py:162-184` |
| 3 | Fewer steps (18->12-14, 14->10-12) | ~170-260 s | Medium-high | S | `run_decompose.py:103-104`, `studio.py:33` |
| 4 | Group offload with `use_stream=True` (+ `non_blocking`) | ~5-15% of LayerDiff phases (~40-110 s) | None | S | `inference_utils.py:84` |
| 5 | `num_blocks_per_group` 1 -> 2-4 (if VRAM allows) | ~few % (fewer transfers) | None | S | `inference_utils.py:84` |
| 6 | `cudnn.benchmark=True` on CUDA only | 0-8% on the 2060 | None | S | `run_decompose.py:49` |
| 7 | `HF_HUB_OFFLINE=1` (no hub round-trip at load) | seconds per cold run | None | S | `run_decompose.py:25-30` |
| 8 | Use the warm worker (`--serve`) instead of a fresh process per character | model load amortized (~10-30 s/char) | None | - | `run_decompose.py:227-278`, `studio.py:453-491` |
| 9 | Stop forcing `KNIGHT_VAE_CPU_DECODE=1` on ROCm where MIOpen FAST is stable | potentially large locally | Medium (HIP fault may return) | S | `studio.py:158,294,471` |
| 10 | Scheduler variants at equal steps (deterministic / Karras) | quality-per-step, enables #3 | Low-medium | S | `diffusers_kdiffusion_sdxl.py:126-129` |
| 11 | Attention experiments (backend select, fused QKV, xformers) | 0-20% | Low | M | `inference_utils.py:42` |
| 12 | Head pass at 768 instead of 1024 | ~44% of head phase (~140 s) | Medium | S | `run_decompose.py:102,180-182` |
| 13 | Batch VAE decode / transparency UNet across frames | few % | Low | M | `vae.py:252-256,268-269` |
| 14 | Concurrent full+head on 2 GPUs (ALONSO 2060+4060) | up to 1.6x wall time | Medium | L | harness |
| 15 | Layerwise FP8 weight casting (diffusers 0.37) | memory only; enables more blocks/group or less offload | Medium | S | `inference_utils.py:42-84` |

### 1.1 (#1) Stop re-running the head group inside the full call

The full call's head group (11 frames x 18 steps = 198 of 432 frames) produces
`face.png`, `mouth.png`, ... at full-image scale - and then the dedicated head call
re-does exactly those layers from a 2-3x zoom crop (`run_decompose.py:177-184`).
The full-dir copies are only used for (a) the head crop heuristic, which reads
`face.png` (`run_decompose.py:79`), and (b) the downstream rig/repair PSD.

- Change: call the pipeline with only `group_index=0` in the full pass, then copy the
  11 head-tag PNGs from `head/<id>/` into `full/<id>/` (both are full-canvas 1024 RGBA -
  the head group writes into `np.zeros((resolution, resolution, 4))`, `inference_utils.py:214`).
  Switch `head_crop()` to read `head.png` instead of `face.png`.
- Estimate: 457.2 x 234/432 = 248 s (-209 s), plus the head decode shrinks too.
- Risk: the merged face/mouth layers are the 14-step head-crop outputs, not the 18-step
  full-image outputs. Verify with `scripts/visual_qa.py` and the k2d-live gate before
  trusting. Keep the old path behind a flag.

### 1.2 (#2) Stop re-running the body group inside the head call

The head call repeats the 13-frame body group at 14 steps (182 of 336 frames), but the
head directory's body layers are duplicates of the full pass at lower quality (the crop
is upscaled 2-3x). Downstream consumers of `head/<id>/`: Forge rig
(`studio.py:410-411`), repair/clip (`studio.py:512-514`), `expression_sheet.py:13`,
`layer_semantics.py`.

- Blocker: the head group's *input crop* is computed from the body group's `head.png`
  output inside the same call (`inference_utils.py:159-201`). Skipping group 0 requires
  passing the already-known bbox in (or simply running group 1 on the whole head crop -
  it is already tight). This is why it is an M, not an S.
- Change: add a `head_bbox` parameter to `apply_layerdiff`; when set, skip the
  `group_index=0` call and the internal `_crop_head`.
- Fill the head dir's body tags by copying from `full/<id>/` (same canvas) so
  repair/expression_sheet keep working unchanged.
- Estimate: 321.0 x 154/336 = 147 s (-174 s).
- Risk: body layers in the head dir become full-image-resolution versions; hair around
  the head may be slightly less detailed. Medium.

### 1.3 Stacked scenario (items 1+2 only)

248 + 147 + 44 = **~439 s vs 821.7 s (~1.87x)**. Adding steps 18/14 -> 12/10 on top:
~165 + ~105 + 44 = **~314 s (~2.6x)** - but that stacks a high quality risk on top of a
medium one; land 1+2 first, verify, then try steps.

### 1.4 (#3) Steps

`--steps` defaults to 18 and `--head-steps` to `steps-4` (`run_decompose.py:103-104`);
the `balanced` profile pins 18/14 (`studio.py:33`). The sampler is DPM-Solver++
(`DPMPP_2M_SDE`, `diffusers_kdiffusion_sdxl.py:126`), which is already near-converged at
18 steps for SDXL-class models (DPM-Solver++ paper: 10-25 steps). Going below that is a
quality bet, not a known-safe knob - LCM/Lightning reach 4-8 steps only after distillation
(see section 3.1). Verify each step count with `scripts/visual_qa.py`, layer integrity and
the k2d-live gate; keep whichever count passes.

### 1.5 (#4/#5) Group-offload tuning - the cheapest real win

`enable_group_offload('cuda', num_blocks_per_group=1)` (`inference_utils.py:84`) moves
one block at a time with no overlap. Diffusers supports stream-based prefetching:

```python
layerdiff_pipeline.enable_group_offload(
    'cuda', num_blocks_per_group=1, use_stream=True, record_stream=True)
```

with the documented caveat that block-level streaming requires
`num_blocks_per_group=1` (already the case) and needs pinned CPU memory (~2x model
size; 32 GB RAM is fine). Upstream states group offload costs roughly 1.5x speed
(`seethrough-src/README.md:192`), so overlapping the copies can recover a real share of
that. Source: <https://huggingface.co/docs/diffusers/main/en/optimization/memory>.
If streams help, also try `num_blocks_per_group=2-4` to cut the number of transfers
(peak was 10.34/12 GB, so there is ~1.5 GB of headroom).

### 1.6 (#6) cudnn.benchmark

`run_decompose.py:49` sets `torch.backends.cudnn.benchmark = False` with a ROCm/MIOpen
comment, but it also runs on the CUDA 2060. Making it conditional
(`torch.version.hip is not None` for the off-switch) lets cuDNN autotune on CUDA.
Standard PyTorch advice; expect a few percent, zero quality risk.

### 1.7 (#7/#8) I/O and warm cache

- The HF cache already lives on an NVMe SSD (`G:` is on the Kingston SNV2S1000G, verified
  this session), so disk I/O is not the bottleneck - but every `from_pretrained` still
  does a hub metadata round-trip unless offline. Set `HF_HUB_OFFLINE=1` next to
  `HF_HOME` (`run_decompose.py:25`). Source:
  <https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables>.
- The repo already has a persistent warm worker that keeps both pipelines hot across
  jobs and unloads after 240 s idle (`run_decompose.py:227-278`, `studio.py:453-491`).
  Use it for multi-character batches - it removes the model load from every run
  (the load is currently inside the first timed phase).

### 1.8 (#9) CPU VAE decode on the local ROCm box

`studio.py` forces `KNIGHT_VAE_CPU_DECODE=1` for local/worker runs
(`studio.py:158,294,471`) because gfx1031 HIP-faulted in VAE convolutions. But
`run_decompose.py:29-30` documents that MIOpen FAST find-mode avoids those faults
(`scripts/probe_vae_decode.py` exists exactly to test this). If the probe passes with
`MIOPEN_FIND_MODE=FAST`, dropping the CPU-decode override removes 24 CPU decodes per
call from the local box - likely a large local win, no quality risk. If the probe
faults, keep it.

### 1.9 (#10) Scheduler at equal steps

`diffusers_kdiffusion_sdxl.py:89-166` builds the scheduler; line 126 selects
`DPMPP_2M_SDE` with `final_sigmas_type="zero"`. Try `DPMPP_2M` (deterministic) and
`DPMPP_2M_K` (Karras) at the same step count - better quality per step would let you
reduce steps (#3) with less loss. Pure config, same cost per step.

### 1.10 (#11) Attention

Default processor is SDPA (`AttnProcessor2_0`). On the RTX 2060 (sm_75) PyTorch can only
use memory-efficient attention - **FlashAttention requires sm_80+**
(<https://discuss.pytorch.org/t/scaled-dot-product-attention/201649>). On gfx1031 the
ROCm PyTorch build has no flash kernel for RDNA2, so SDPA can fall back to the math
backend. Options, all needing measurement: `pipe.unet.set_attention_backend(...)`
(diffusers 0.37), `xformers` (CUDA), or manually fusing QKV projections
(`Attention.fuse_projections`, cf. the PyTorch SDXL blog). Expected 0-20%; do it only
after 1-6.

### 1.11 (#12) Head-pass resolution

The head crop is only 360-560 source px upscaled to 1024 (`run_decompose.py:88-93,155-166`),
so a 768 head pass may lose little. Splitting `--head-resolution` from `--resolution`
is a small change; 768² is 56% of the compute (~-140 s). A/B the face/eye/mouth layers
before adopting.

### 1.12 (#13) Decode batching

`vae.py:252-256` decodes frames one at a time and `vae.py:268-269` runs the
transparency UNet per frame. Decoding in chunks of 2-4 (the same pattern already used
in the CPU path, `vae.py:247-251`) would use the GPU better at the cost of VRAM. Small
win; measure the decode share first.

### 1.13 (#14) Parallelism across GPUs

- **Single pass cannot be split across GPUs for speed**: `device_map="balanced"`
  distributes layers to *fit*, not to go faster (PCIe traffic).
  <https://huggingface.co/docs/diffusers/main/en/optimization/memory>
- **Phases can pipeline.** The head pass depends on the full pass only through the crop
  box (`run_decompose.py:79-93`). Two practical options on ALONSO (2060 = device 1,
  4060 = device 0):
  1. *Safe, small:* after the full pass, run the head pass on the 2060 while the
     full-dir Marigold depth + `further_extr` run on the 4060/CPU. Saves ~20 s.
  2. *Speculative head:* compute the crop from the input matte before the full pass and
     run both passes concurrently (full on 2060, head on 4060). Wall time becomes
     max(full, head) + depth ~ 501 s (1.64x) - or ~292 s with items 1+2 applied.
     Risk: the crop may be off; the 4060's 8 GB must hold the head pass
     (7.92 GB reserved peak on the 2060 - very tight; 768 res or group-offload streams
     recommended). The 4060 cannot run the full pass (OOM, `reports/V4-PLAYBOOK.md:41`,
     `reports/HANDOFF-2026-12-19.md:106`).
- **Throughput:** two characters in parallel (one per GPU) is a straight ~2x for batch work.

### 1.14 (#15) Layerwise FP8 weight casting (no download)

`unet.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.float16)`
(diffusers 0.37, confirmed installed) stores weights in 8 bits and upcasts per layer while
computing in fp16. Honest arithmetic: the measured 10.34 GB peak already has group offload
active (only one block resident), so most of that peak is activations - fp8 weights alone
will probably NOT free enough to drop offload entirely. Its value is reducing the
per-group footprint so `num_blocks_per_group` can grow (#5) or offload gets cheaper.
Quality risk is real: e4m3 has 3 mantissa bits vs fp16's 10 - A/B the layers.
<https://huggingface.co/docs/diffusers/main/en/optimization/memory>

---

## 2. Needs new downloads / credentials / environment changes

| # | Change | Est. gain | Risk | Requires |
|---|---|---|---|---|
| 16 | NF4 checkpoint + bitsandbytes, then `--no_group_offload` | ~1.3-1.5x on LayerDiff phases | Low-medium (PSNR ~30 dB per upstream) | `24yearsold/seethroughv0.0.2_layerdiff3d_nf4` download; bnb (CUDA OK on sm75; ROCm needs 7.14) |
| 17 | `torch.compile` on the UNet | 1.2-1.5x compute (PyTorch SDXL blog) | Medium (graph breaks, offload hooks) | Triton on Windows (`triton-windows`) or run on Linux |
| 18 | SDXL-Lightning / LCM-LoRA 8-step experiment | up to 2x the steps | High (unproven on LayerDiff) | LoRA download (~200 MB) |
| 19 | Distill LayerDiff itself (DMD2/LCM) | 4-8 steps | Needs training + validation | upstream `training/` code, GPU time |

### 2.1 (#16) NF4 quantized weights - the biggest ready-made lever

The upstream repo ships a quantized pipeline: `inference/scripts/inference_psd_quantized.py`
uses `24yearsold/seethroughv0.0.2_layerdiff3d_nf4` (and a Marigold NF4), claimed
**~8 GB peak at 1280** with "minimal speed overhead" and PSNR ~30 dB / SSIM ~0.96 vs bf16
(`seethrough-src/README.md:159-192`). 8 GB at 1280 means at 1024 the 12 GB card could run
**without group offload**, recovering the ~1.5x offload penalty. This is the only
documented path to a big speedup that does not touch quality settings.

- CUDA 2060: bnb NF4 supports compute capability 6.0+ (sm75 is fine)
  <https://huggingface.co/docs/bitsandbytes/en/installation>.
- RX 6700 XT: the bnb Windows ROCm wheels on PyPI target **ROCm 7.14** (gfx1031 is in
  that table) - the local stack is pinned to 7.13 (`constraints/rocm-gfx1031.txt`), so
  this needs a coordinated ROCm upgrade, not just `pip install bitsandbytes`.
- Quality check: same `scripts/visual_qa.py` + layer comparison against the fp16 run.

### 2.2 (#17) torch.compile

The PyTorch SDXL blog measured 3x on an A100 with bf16 + SDPA + `torch.compile(mode="max-autotune", fullgraph=True)` + channels_last + int8; the compile portion alone is a meaningful share, and Turing gets less than an A100 but still a real win.
<https://pytorch.org/blog/accelerating-generative-ai-3/>. Constraints here:
- Windows needs `triton-windows` (Inductor is Triton-based; official Windows GPU support has only recently become viable): <https://docs.pytorch.org/tutorials/unstable/inductor_windows.html>
- Group-offload hooks and compile do not mix well; compile only makes sense once offload is gone (with NF4/fp8 weights) - so it is downstream of #16.
- The custom `Transformer3DModel` / temporal blocks will probably graph-break; compile per-block or accept partial coverage.

### 2.3 (#18) Step-distillation LoRAs on a LayerDiff UNet - what is known

The question "can an SDXL few-step LoRA be applied to this UNet?" - technically yes:
`UNetFrameConditionModel` inherits `PeftAdapterMixin` and `UNet2DConditionLoadersMixin`
(`layerdiff3d.py:560-562`), so `load_lora_weights()` / `load_attn_procs()` work, and the
base 2D blocks use standard diffusers module names that Lightning/LCM LoRA keys target.
But the LoRA only covers the standard layers - the cross-frame temporal blocks are
absent - and the distillation was trained against *SDXL base's* trajectory, while
LayerDiff is a heavily fine-tuned model with extra input channels (`c_concat` concat,
`diffusers_kdiffusion_sdxl.py:442-449`) and group embeddings. The scheduler must also
match (Lightning: Euler + `timestep_spacing="trailing"`; LCM: `LCMScheduler`) - and this
pipeline builds its own DPM++ scheduler (`diffusers_kdiffusion_sdxl.py:89-166`), so you
would pass a scheduler explicitly.
Verdict: technically loadable, quality unproven; one cheap 8-step Lightning A/B is worth
it before any training investment. A proper solution is distilling THIS model with the
upstream training code (DMD2/LCM), which is a multi-GPU project (upstream trained on
8x H200, `seethrough-src/training/README.md`).

Sources: SDXL-Lightning (LoRA "can be applied to other base models")
<https://huggingface.co/ByteDance/SDXL-Lightning>, <https://arxiv.org/abs/2402.13929>;
LCM-LoRA <https://huggingface.co/latent-consistency/lcm-lora-sdxl>,
<https://arxiv.org/abs/2311.16822>; DMD2 <https://tianweiy.github.io/dmd2/>,
<https://arxiv.org/abs/2405.14867>; SDXL-Turbo <https://arxiv.org/abs/2311.17042>.

---

## 3. Dead ends - do not spend time here

| Idea | Why not |
|---|---|
| bf16 | No bf16 matrix hardware on Turing *or* RDNA2 - fp16 is correct (`constraints/rocm-gfx1031.txt:12-13`; PyTorch blog notes bf16 gains are hardware-dependent) |
| FP8 compute (W8A8) | Requires Ada+ / RDNA3+ - not Turing, not gfx1031 (<https://docs.vllm.ai/en/v0.6.6/quantization/supported_hardware.html>) |
| INT8/FP8 *weight-only* for compute speed | Weights are dequantized before compute - memory savings only (<https://virtuslab.com/blog/ai/diffusion-models-quantization-benchmark>) |
| `enable_attention_slicing` / `vae_slicing` | Memory, not speed (diffusers memory doc) |
| `device_map="balanced"` across the two GPUs for one pass | Capacity, not latency (diffusers memory doc) |
| Full pass on the RTX 4060 8 GB | CUDA OOM documented (`reports/V4-PLAYBOOK.md:41`) |
| `torch.inference_mode` | Already used everywhere (`run_decompose.py:152,179,189`) |
| channels_last on the UNet | Already applied (`inference_utils.py:42`) |

---

## 4. Suggested execution order

1. Zero-risk knobs: `use_stream=True` (#4), `HF_HUB_OFFLINE=1` (#7), cudnn.benchmark on
   CUDA (#6), warm worker (#8). Expect ~5-15% + faster cold starts.
2. Probe `probe_vae_decode.py` with MIOpen FAST; if clean, drop the CPU decode on the
   local box (#9).
3. A/B structural changes #1 then #2 with the same seed, 2 repeats, comparing layers
   (`scripts/visual_qa.py`, layer integrity, k2d-live). Target ~440 s (1.87x).
4. If #1+#2 pass, sweep steps 18/14 -> 14/12 -> 12/10 (#3) with the same gates.
5. Download NF4 (#16) on the CUDA box and test `--no_group_offload`; then (optionally)
   torch.compile (#17).
6. Multi-GPU concurrency only if batch latency matters more than engineering time (#14).

Every item should update this file and `reports/ITERATIONS.md` with the measured
before/after, the GPU, and the quality verdict - the +/-9% run-to-run noise means a
single run proves nothing.
