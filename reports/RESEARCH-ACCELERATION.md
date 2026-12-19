# RESEARCH-ACCELERATION - head detection, parallel decomposition, quantization, fast inference, incremental k2d

Date: 2026-12-19. Scope: the five questions handed to this research round for the
dual-scale See-through pipeline (`scripts/run_decompose.py`).

Method: code reading, **offline CPU-only measurements** on existing V4/V3 outputs,
environment inspection on HZKNIGHT, read-only `ssh` queries to ALONSO
(RTX 2060 + RTX 4060), and web research. **No GPU job was run for this report**, so
every speedup is either a number measured in an existing run or arithmetic on top of
one. Legend used on every number:

| Label | Meaning |
|---|---|
| **MEASURED** | produced by an actual run or measurement (this repo, this hardware, or a live probe) |
| **MODELED** | arithmetic derived from MEASURED numbers - a model, not a run |
| **UNKNOWN** | no local evidence; must be A/B-tested before being believed |

Baseline (V4, ALONSO RTX 2060, `outputs/studio/knight_operator_v4/metrics.json`):
full LayerDiff **457.2 s** (10.34 GB alloc / 10.69 reserved), head LayerDiff
**321.0 s** (6.83 / 7.92), depth+extract **43.5 s** (5.50 / 6.66), total **821.7 s**.
Run-to-run noise is ±9% (`reports/SPEEDUP-SEETHROUGH.md:21-23`): any A/B needs 2-3
repeats or a >15% delta.

---

## 0. Ranked summary

| # | Recommendation | Expected gain | Label | Quality risk | Confidence | Where |
|---|---|---|---|---|---|---|
| 1 | Speculative head crop from the source matte + run full pass (2060) and head pass (4060) concurrently | **1.64-1.72x** wall (821.7 -> ~501 s without depth overlap, ~479 s with it); **~3.0x** when stacked with #2 | MODELED | Medium (crop differs slightly) | Medium-high on the crop, medium on the VRAM fit | §2, `run_decompose.py:78-93,162-184` |
| 2 | Remove structural redundancy: skip the head group inside the full call and the body group inside the head call | **1.87x** (821.7 -> ~438 s) | MODELED | Medium | Medium | §2.4, `inference_utils.py:144-154,203-213` |
| 3 | Fewer steps: 18/14 -> 14/12 -> 12/10 | **1.2-1.5x** on top (438 -> ~314 s at 12/10) | step cost MEASURED linear; quality UNKNOWN | Medium-high | Low-medium | `run_decompose.py:103-104`, `studio.py:33` |
| 4 | Group-offload streams (`use_stream=True, record_stream=True`) + `cudnn.benchmark` on CUDA + `HF_HUB_OFFLINE=1` | **5-15%** of the LayerDiff phases (~40-110 s) + faster cold starts | MODELED (stream support MEASURED in the installed diffusers) | None | Medium | §4.1-4.3, `inference_utils.py:84`, `run_decompose.py:49` |
| 5 | Incremental `.k2d` texture rebuild (re-encode only changed layers, keep the JSON/rig) | avoids the ~2 min Forge rig + gate risk per texture-only edit (e.g. a face refine) | Structure MEASURED; gain per edit is workflow-dependent | Low (only valid when geometry is unchanged) | High on feasibility | §5 |
| 6 | NF4 quantized checkpoints + `--no_group_offload` | **1.3-1.5x** on the LayerDiff phases (removes the ~1.5x offload penalty, `seethrough-src/README.md:192`) | UNKNOWN (not runnable today) | Low-medium (upstream PSNR ~30 dB, `README.md:190`) | Low today - blocked | §3 |
| 7 | Head pass at 768 instead of 1024 | **-44%** head compute (~140 s) and a real VRAM cut - the enabler for running the head pass on the 4060 | MODELED | Medium | Low-medium | `run_decompose.py:102`, §2.3 |
| 8 | `torch.compile` on the UNet | n/a today | UNKNOWN | - | Not feasible (no Triton on any Windows env) | §4.5 |

Recommendations #1 and #2 are complementary: #2 shortens each pass, #1 overlaps
them. Together they are the only path to a ~3x on one character.

---

## 1. Independent head detection (validated, no GPU)

### 1.1 What the current crop depends on

`run_decompose.py:78-93` (`head_crop`) reads `full/<id>/face.png` - a **head-group**
output of the full pass - takes its largest connected component, strips a 24 px
border, and builds a square `span = clamp(max(fw,fh) * 2.55, 360, 560)` centred at
`(fcx - 0.50*span, fcy - 0.52*span)`. That is exactly the dependency that prevents
overlapping the two passes: the head pass cannot start until the full pass has
finished the head group.

It is also fragile: layer names are not trustworthy (`reports/ITERATIONS.md:69-75` -
in V4 `face.png` is an armor piece and the painted face is `head.png`; in
`knight_operator` the `face.png` alpha bbox is the whole 1024 canvas
[0,0,1024,1024], MEASURED this session, which today's rule would turn into a 560 px
crop), and `head.png` itself is a body-group output with a different meaning per
model.

### 1.2 What is actually available locally (checked this session)

| Candidate | State | Verdict |
|---|---|---|
| mediapipe / insightface / ultralytics / dlib | **not installed** in `env-seethrough` or `env-comfy` (site-packages listing, MEASURED) | needs a download |
| Forge mediapipe | browser-side WASM only (`forge-src/stage/face-track.js:1-6`, `stage_extras.pion:98-109`) - not a Python detector | not usable |
| rembg 2.0.94 + `isnet-anime.onnx` (176 MB) | **installed**, model present at `C:\Users\hzknight\.rembg\models\isnet-anime\isnet-anime.onnx` (MEASURED) | usable, but it is a salient matte, not a face detector |
| AnimeSeg (Mask2Former, 12 classes incl. `face`, `hair_main`, `left_eye`, `right_eye`) | weights **cached** on G: (1.26 GB + 432 MB + 866 MB, MEASURED); `anime_seg` package **not installed**; base models (dinov2-large / mask2former-swin) **not cached** | a real detector, but needs package + base-model downloads |
| `onnxruntime` 1.32.0, opencv 5.1.0 | installed | could host any future ONNX face detector |

So today **no face detector exists in the local envs** - the honest options are the
matte we already have (prep's alpha), or a downloaded detector later.

### 1.3 Proposed design (matte silhouette heuristic)

Input: the character's `rgba.png` alpha (already produced by prep). Steps:

1. `alpha = a > 15`; body bbox `(x0,y0,x1,y1)`; `H = y1-y0`.
2. **x centre** = mean x of alpha in the top band `y0 .. y0+0.10*H` (the skull/hair
   band; a 10% band is above the shoulders for all tested characters).
3. **neck** = first row after the head's widest point where the row width drops
   below 55% of that maximum (smoothed width profile, search limited to
   `y0+0.40*H`).
4. **y centre** = midpoint of `(y0, y_neck)`.
5. **span** = keep today's rule `clamp(2.55 * face_size, 360, 560)` with the
   conservative default 360 for full-body characters (all three validated
   characters land on the 360 floor). A span model for bust portraits is
   **UNKNOWN** - do not ship it without a bust character to validate on.
6. Box = `[cx - span/2, cy - 0.52*span, ...]`, clamped to the canvas - identical
   clamping to `run_decompose.py:88-93`.

Why this and not a learned detector: it needs no new weights, runs in ~10 ms on CPU,
and is validated below at IoU 0.987 mean against the current production boxes.

### 1.4 Validation (MEASURED, offline, no GPU)

Ground truth = the box each character's head pass actually used
(`head_crop_meta.json`). IoU of the proposed box vs that box:

| Character | GT box | top-10% centroid (proposed) | symmetry axis | neck narrowing |
|---|---|---|---|---|
| knight_operator | [322,0,682,360] | **0.989** | 0.978 | 0.930 |
| knight_operator_v3 | [326,0,686,360] | **0.978** | 1.000 | 0.994 |
| knight_operator_v4 | [314,0,674,360] | **0.994** | 0.983 | 0.935 |
| mean | | **0.987** | 0.987 | 0.953 |

The centroid heuristic is the simplest and best on average; symmetry is equal on
average but noisier per character. Crop-content fidelity for the proposed box
(RGBA crop resized to 1024 over white, vs the GT crop): SSIM 0.61 / 0.69 / 0.74,
MAE 14.0 / 14.7 / 9.1 (knight_operator / v3 / v4). The 2-4 px centre offsets become
6-11 px at 1024 after the 2.84x upscale, which is why SSIM is not 1 - **the head
pass will see a slightly different input and its outputs must be A/B'd**, not
assumed identical.

Caveats, stated honestly: only **3 characters**, all full-body front-facing anime
characters. The y placement is not discriminated by this test (all three GT boxes
clamp to y=0 because the 360 box centred on the head overflows the top). Hat-heavy,
asymmetric-hair or bust characters are unvalidated.

### 1.5 Integration

- Replace `head_crop()`'s `face.png` read with the matte-based function
  (`run_decompose.py:78-93`); the function signature already takes the source image
  (`white_rgb`) - it would need the RGBA (alpha) instead of the white-composited
  RGB (`run_decompose.py:133-139` keeps both).
- Write the speculative box into `head_crop_meta.json` exactly as today
  (`run_decompose.py:167-174`) so Forge (`--seethrough-head-dir`) and
  `expression_sheet.py` keep working unchanged.
- This detector is also the prerequisite for §2.4's "skip the body group inside the
  head call": that change needs the outer head bbox passed in, which the detector
  provides (`inference_utils.py:159-201` currently derives it from group 0).

---

## 2. Parallel decomposition across the 2060 and the 4060

### 2.1 Current serial timeline (MEASURED, V4)

| Phase | Sec | Peak reserved |
|---|---|---|
| full LayerDiff (groups 0+1) | 457.2 | 10.69 GB |
| head LayerDiff (groups 0+1 on the crop) | 321.0 | 7.92 GB |
| depth + extract (both dirs) | 43.5 | 6.66 GB |
| **total** | **821.7** | |

### 2.2 Proposed overlap

```mermaid
gantt
    title Serial vs parallel (MODELED from MEASURED phases)
    dateFormat X
    axisFormat %s
    section serial
    full (2060)          :a1, 0, 457
    head (2060)          :a2, after a1, 321
    depth+extract        :a3, after a2, 44
    section parallel
    full (2060)          :b1, 0, 457
    depth-full (2060)    :b2, after b1, 22
    head (4060)          :b3, 0, 321
    depth-head (4060)    :b4, after b3, 22
```

- Wall time parallel as-is: `max(457.2 + 21.8, 321.0 + 21.8) = 479 s` -> **1.72x**
  (MODELED; depth split evenly between the dirs, MEASURED peak 43.5 s for both).
- With §2.4 applied to both passes: `max(247.6 + 21.8, 147.1 + 21.8) = 269 s` ->
  **3.05x** vs 821.7 (MODELED).
- The extraction step (`further_extr`) is CPU and runs after both.

### 2.3 VRAM budget - the honest assessment

| Workload | Peak reserved | Card | Total | Fits? |
|---|---|---|---|---|
| full pass | 10.69 GB (MEASURED) | 2060 | 12.29 GB (12288 MiB, MEASURED via nvidia-smi) | yes, ~1.6 GB headroom |
| head pass | 7.92 GB (MEASURED on 2060) | 4060 | **8.59 GB** (8188 MiB, MEASURED) | on an empty card: 0.67 GB margin - **very tight**; right now only 6318 MiB is free (1870 MiB in use by other processes, MEASURED) - **does not fit as-is** |
| depth | 6.66 GB (MEASURED) | 4060 | 8.59 GB | fits alone, not next to the head pass |

So the naive plan "head pass on the 4060 at 1024 while the full pass runs" has a real
chance of OOM on the 4060 today. The 2060-side numbers are measured on sm75; the
4060 (sm89) will use different kernels and slightly different memory - the 7.92 GB
is the best available estimate, not the 4060's number.

What to cut, in order (each one needs a measurement):

1. **Skip the body group in the head call** (§2.4): the head call would run 11 frames
   instead of 24 at 1024. The UNet batch is per-frame (`layerdiff3d.py:1667-1674`
   reshapes `batch*num_frames`), so halving the frames should cut the activation
   part of the peak substantially. UNKNOWN exact number; likely the single biggest
   VRAM lever without touching quality settings.
2. **Head resolution 768**: latent 96x96 vs 128x128 = 0.56x activation area. MODELED
   30-45% VRAM reduction; -44% compute (SPEEDUP-SEETHROUGH §1.11). Quality UNKNOWN.
3. **Streams off for the head process** (pinned memory is the thing that does not
   fit next to the full pass - see RAM below); block offload without streams is
   already what runs today.
4. **VAE decode on CPU** for the head process (`KNIGHT_VAE_CPU_DECODE=1`, already
   used by the local worker, `studio.py:158,294,471`) - moves the decode peak off
   the card.
5. If it still does not fit: do not force it. Fall back to §2.5.

### 2.4 Synchronization and merge

The two passes share nothing except the crop box, so the merge contract is small:

- **Handoff:** the speculative box (computed once from `rgba.png`) is written to
  `head_crop_meta.json` before either pass starts; both processes read it.
- **No shared RNG state:** each pass seeds globally with the same seed
  (`run_decompose.py:151,178`); separate processes keep separate generators.
- **Join:** wait for both child processes; a non-zero exit from either fails the job.
- **Ordering:** depth needs the layer PNGs of its own directory, so depth-full can
  start as soon as the full pass ends (on the 2060) and depth-head after the head
  pass (on the 4060); `further_extr` (CPU) runs last for both.
- **Artifacts:** `full/<id>/` and `head/<id>/` are disjoint; `metrics.json` must be
  merged (two writers) - simplest is one JSON per pass and a merge in the parent,
  following the existing `metrics["phases"]` schema (`run_decompose.py:141-157`).

This is a new execution mode in `run_decompose.py` (e.g. `--parallel-head`), or two
jobs submitted to two worker instances (one per GPU via `CUDA_VISIBLE_DEVICES`,
the pattern already used at `studio.py:162`). The worker currently runs one job at a
time (`run_decompose.py:260-307`), so today it would be two worker instances with
separate job dirs, plus a small parent that waits on both.

### 2.5 RAM - the constraint nobody mentions

ALONSO has **34.2 GB RAM, 20.7 GB free** (MEASURED via wmic this session). Each
process loads the 8.14 GB fp16 UNet (MEASURED checkpoint size) plus VAE/trans-VAE
and activations: two concurrent processes need roughly 18-20 GB. It fits only if
nothing else is running, and it **conflicts with `use_stream=True`** (streams pin the
weights: ~2x model size per process, `group_offloading.py:149-155` - pinned memory
for the whole UNet would be ~16 GB per process). Pick streams **or** two processes,
not both.

If the head pass cannot fit the 4060, the alternative that still uses both cards is
**cross-character pipelining**: character N's head pass on the 4060 while character
N+1's full pass runs on the 2060. That roughly doubles batch throughput (MODELED:
two ~821 s characters in ~ (457+821) s), at the cost of a queue - it does nothing for
single-character latency but needs no speculative crop and no VRAM gamble.

---

## 3. Quantization (NF4 / bitsandbytes / layerwise casting)

### 3.1 What exists today (all checked this session)

| Check | HZKNIGHT (local) | ALONSO | Verdict |
|---|---|---|---|
| NF4 LayerDiff checkpoint `24yearsold/seethroughv0.0.2_layerdiff3d_nf4` | **not cached** (G:\LocalLLM\huggingface-cache\hub has only the fp16 `layerdifforg` + marigold) | **not cached** (HF_HUB_CACHE = `G:\Grijalva Studio\huggingface\hub`; only fp16 layerdiff3d + marigold) | must be downloaded |
| NF4 Marigold `24yearsold/seethroughv0.0.1_marigold_nf4` | not cached | not cached | must be downloaded |
| bitsandbytes | **not installed** (`env-seethrough`, `env-comfy`) | **not installed** (`env-cuda`) | must be installed |
| diffusers | 0.37.0 | 0.37.0 | OK - supports NF4 and layerwise casting |
| torch | 2.9.1+rocm7.13.0 | 2.8.0+cu128 | OK |
| triton / xformers / torchao | none | none | (triton matters, §4.5) |
| rembg + isnet-anime | installed | - | - |

### 3.2 What is feasible where

- **RTX 2060 (sm75, CUDA):** bitsandbytes NF4/FP4 supports Turing or newer
  ([bnb docs](https://huggingface.co/buckets/hf-doc-build/doc/tree/bitsandbytes/v0.49.2/en/llms-full.txt));
  Windows CUDA wheels have shipped since 0.43 (bnb release notes; Windows packaging is
  the documented caveat). So NF4 is *plausible* on the 2060 - but nothing is installed
  or cached, so it is a download-and-measure task, not a knob.
- **RX 6700 XT (gfx1031, ROCm):** bnb is not installed; ROCm support is Linux-first
  and the Windows ROCm wheel situation was already researched as "targets ROCm 7.14,
  local stack pinned to 7.13" (`SPEEDUP-SEETHROUGH.md:260-262`). Treat as blocked
  until a coordinated ROCm upgrade.
- **NF4 is weight memory only.** It does not make the math faster - its win is
  dropping `enable_group_offload` (upstream: group offload costs ~1.5x,
  `seethrough-src/README.md:192`; NF4 "minimal speed overhead", same line). 1.3-1.5x
  is MODELED from that 1.5x, not measured here.

### 3.3 Layerwise FP8 casting (no download)

`enable_layerwise_casting` exists in the installed diffusers 0.37
(`modeling_utils.py:433-515`) and this UNet is prepared for it
(`layerdiff3d.py:658` `_skip_layerwise_casting_patterns = ["norm"]`). It stores
weights in fp8 and computes in fp16. But the measured 10.34 GB peak already runs
with only one block resident (group offload) - most of the peak is activations, so
fp8 weights will not free enough to drop offload; their value is smaller per-group
footprints (more blocks per group / cheaper transfers). Quality risk is real
(e4m3 = 3 mantissa bits). On ROCm, whether the casting hook is fully supported is
UNKNOWN. Not a speed lever on its own.

---

## 4. Accelerated inference (existing hardware, no downloads)

### 4.1 Group-offload streams - supported in the installed diffusers

`enable_group_offload(..., use_stream=True, record_stream=True)` is available
(`env-seethrough/.../diffusers/models/modeling_utils.py:518-578`,
`hooks/group_offloading.py:480-483`), and `num_blocks_per_group` is forced to 1 when
streams are on (`group_offloading.py:633-637`). The call site to change is one line:
`inference_utils.py:84`. Cost: pinned memory ~= one copy of the UNet weights
(`group_offloading.py:149-155`) - fine on the 2060 alone (20.7 GB free RAM), not
alongside a second process (§2.5). Expected 5-15% of the LayerDiff phases
(MODELED from the ~1.5x offload penalty it partially recovers).

### 4.2 num_blocks_per_group 1 -> 2-3

Headroom on the 2060 is 12.29 - 10.69 = 1.6 GB reserved (MEASURED). The UNet is
8.14 GB across roughly 10-14 grouped modules => ~0.6-0.8 GB per block (MODELED), so
2 blocks should fit and 4 probably will not. Gain is "few %" (fewer transfers),
MODELED. It multiplies with 4.1 only if streams are off (streams force 1).

### 4.3 cudnn.benchmark

`run_decompose.py:49` hardcodes `torch.backends.cudnn.benchmark = False` with a
ROCm/MIOpen comment, but the CUDA runs go through the same line. Make it
`torch.version.hip is None` - cuDNN autotunes on CUDA, which is free 0-8% (MODELED;
the shapes are fixed across steps, which is exactly when benchmark helps).

### 4.4 Attention backends on sm75

The installed diffusers exposes all backends (`AttentionBackendName` list,
MEASURED), but on the RTX 2060 only the native SDPA path is hardware-supported:
FlashAttention needs sm80+, xformers and SageAttention are not installed, and Sage
also targets sm80+. Turing can use PyTorch's memory-efficient SDPA - already the
default processor (`AttnProcessor2_0`). Expected gain from "attention experiments"
here: 0-5%, UNKNOWN. On gfx1031 the ROCm SDPA may fall back to the math backend -
checking that is worth one measurement before optimizing attention at all.

### 4.4b Scheduler

`diffusers_kdiffusion_sdxl.py:126` selects `DPMPP_2M_SDE` with `final_sigmas_type="zero"`.
`DPMPP_2M` (deterministic) and `DPMPP_2M_K` (Karras) cost exactly the same per step;
if either is better per step it pays off in §0/#3 (fewer steps). Pure config change
(`diffusers_kdiffusion_sdxl.py:89-166`), quality UNKNOWN.

### 4.5 torch.compile

Dead on Windows today: Inductor requires Triton, and neither `env-seethrough`,
`env-comfy` nor ALONSO's `env-cuda` has Triton installed (MEASURED). `triton-windows`
exists, but PyTorch's own Windows guidance still treats GPU Inductor as Triton-fork
territory ([PyTorch forum](https://discuss.pytorch.org/t/windows-support-timeline-for-torch-compile/182268),
[Windows inductor docs](https://docs.pytorch.org/tutorials/unstable/inductor_windows.html)).
Additionally group-offload hooks and compile do not mix well, and the custom
Transformer3D blocks will graph-break. Revisit only after NF4 removes offload.

### 4.6 Step reduction - the evidence

Cost is linear in steps x frames (MEASURED across 5 runs, sec/frame 0.99-1.10,
`SPEEDUP-SEETHROUGH.md:36-44`); 18 -> 12 steps is a straight 1.5x on the full phase.
The sampler (DPM-Solver++ SDE) is near-converged at 18 steps per the DPM-Solver++
paper (10-25 steps), but whether the *layers* survive 12 is UNKNOWN - gate with
`scripts/visual_qa.py` + k2d-live + a layer-diff, and remember ±9% noise.

### 4.7 What not to touch (see §6)

bf16, fp8 compute, VAE slicing, `device_map="balanced"`, full pass on the 4060.

---

## 5. Incremental K2D rebuild

### 5.1 Format facts (MEASURED this session, V4 bundle)

`K2D1` = magic + `uint32` JSON length + JSON model + payload
(`scripts/k2d_bundle.py:1-25`). In `knight_operator_v4.k2d`: 2,273,410 bytes total =
252,176 JSON + 2,021,226 payload, 30 layers, every layer with
`off`/`len` into the payload, **contiguous with no gaps**, sum(len) == payload
exactly. Textures are `image/webp` (all 30). The JSON also carries the rig:
`curves`, `physics`, `p2lMouth`, `hairClumps`, `bustCups`, `params`, `view`,
`pitch`, `voices`, etc. Layer entries carry `path` (group hierarchy), `name`,
`x/y/w/h`, `opacity`, `blend`, `clip`, `hidden`, `mime`.

=> Textures are individually addressable; the rig data is separate (JSON).

### 5.2 What a safe incremental rebuild looks like

Valid when **only texture pixels changed and geometry did not** (w/h/x/y unchanged) -
e.g. `face_refine.py` writing a refined `head.png`/`face.png`:

1. Parse with `read_bundle` (`k2d_bundle.py:14-20`).
2. Map the changed PNG to its layer by `(path, name)` using the Forge build manifest
   (`outputs/studio/<id>/forge_work/<id>.build_manifest.json` lists PSD layer idx,
   name, bbox in the same order as the k2d layer ids - MEASURED) or the PSD itself
   (`psd_tools` is installed).
3. Assert the new image's w/h equals the layer's w/h - otherwise abort to a full
   Forge rebuild (geometry change -> JSON change).
4. Encode only the changed layer(s) to WebP, keep every other layer's original bytes,
   rebuild the payload in order and update `off`/`len`, then `write_bundle` to a new
   path (`k2d_bundle.py:23-25`). Cost is one WebP encode; the 2 MB copy is free.
5. Gate with k2d-live (the real check) and expect the sha to change.

This is the same shape as the already-shipped `--fix-mouth` path, which rewrites the
JSON and copies the payload (`k2d_bundle.py:44-91`) - the precedent exists.

What is **not** safely incremental: anything that changes the layer set, geometry,
curves, physics or expression morphs (eyelid variants, mouth P2L geometry) - those
live in the JSON and must go through the full Forge build. The V4 face-mapping
handoff issue (`HANDOFF-2026-12-19E.md:20-32`) is a reminder that the layer->slot
mapping must be verified per character, not assumed.

---

## 6. Dead ends - do not spend time here

| Idea | Why not |
|---|---|
| mediapipe / insightface as the head detector | not installed; a download for something the matte heuristic already does at IoU 0.987 (MEASURED) |
| AnimeSeg as today's detector | package not installed, base models not cached - a download; it segments 12 classes when we only need the head box |
| Full pass on the RTX 4060 | 10.69 GB reserved vs 8.59 GB total - OOM documented (`reports/V4-PLAYBOOK.md:41`, `reports/HANDOFF-2026-12-19.md:106`) |
| bf16 | no bf16 matrix hardware on Turing or RDNA2 (`constraints/rocm-gfx1031.txt:12-13`) |
| FP8 compute | needs Ada+ / RDNA3+ |
| `enable_attention_slicing` / `vae_slicing` | memory, not speed |
| `device_map="balanced"` to split one pass across two GPUs | capacity, not latency (PCIe traffic) |
| torch.compile today | no Triton in any env (§4.5) |
| NF4 today | no checkpoints cached, no bitsandbytes installed anywhere (§3.1) |
| Streams + two concurrent processes | pinned weights (~2x model RAM per process) exceed ALONSO's free RAM (§2.5) |
| Head pass at 1024 on the 4060 *right now* | 7.92 GB reserved vs 6.3 GB free (1870 MiB held by other processes) |

---

## 7. What I would do first

1. **Zero-risk knobs (one afternoon):** `use_stream=True, record_stream=True` at
   `inference_utils.py:84`, `cudnn.benchmark` conditional on CUDA at
   `run_decompose.py:49`, `HF_HUB_OFFLINE=1` next to `HF_HOME`
   (`run_decompose.py:25`). Measure 2-3 repeats, expect 5-15%.
2. **Speculative crop as an option, not a default:** implement the matte-based
   `head_crop`, run it once on a character and A/B the head outputs against the
   face.png-derived crop (the input differs by SSIM 0.61-0.74, so the outputs will
   differ - decide with `visual_qa.py` + k2d-live, not by eye).
3. **Parallel run on ALONSO with the head pass reduced to fit:** with #2 from
   §2.4 (head call runs the head group only) and/or 768 head resolution, then run
   full on the 2060 and head on the 4060 and compare against the serial 821.7 s.
   Verify with `nvidia-smi` peaks; keep the serial mode as the fallback.
4. **Structural redundancy (#1+#2)** if the head pass does not fit the 4060 -
   it is the same wall-time win without the VRAM gamble.
5. **Incremental k2d rebuild:** wire it into `studio.py rig` as a texture-only fast
   path (guarded by a geometry check) so face refinements stop paying for a full
   Forge rebuild.
6. Only then, with the pipeline smaller: NF4 download experiment on the 2060
   (needs bnb + 2 checkpoints) and step sweeps, each gated by the same A/B protocol.
