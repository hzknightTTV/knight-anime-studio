# REPO EVAL - See-through / LayerDiff ComfyUI implementations

Date: 2026-12-19. Scope: six public See-through integrations, evaluated against our
baseline (`seethrough-src`, `scripts/run_decompose.py`) to decide what to reuse.

**Method:** every repo was cloned shallow (`C:\Users\hzknight\AppData\Local\Temp\repo-eval\`)
and read file by file - README claims were not trusted. No GPU jobs were run (ALONSO
benchmark + shared ComfyUI); only CPU imports and unit tests.

## 1. Verdicts

| Repo | HEAD | Verdict | One-line reason |
|---|---|---|---|
| jtydhr88/ComfyUI-See-through | `98d754b` 2026-08-19, v0.5.0 | **ADOPT** (as the ComfyUI node architecture) | Most complete integration: separate stage nodes, NF4 mode, group offload, tag-embed cache, depth resolution, native layer-editor path |
| tackcrypto1031/tk_seethrough | `265d7ac` 2026-04-20, v1.2.9 | **ADOPT** the head-skip idea; ADAPT auto-fill | `enable_head_detail` skips the head encode+pass (~50%); multi-run auto-fill with a similarity gate |
| veko-supreme/ComfyUI-See-through-Optimized | `496c8c3` 2026-04-02 | **ADAPT** (memory knobs only) | Adds attention slicing / VAE tiling / VAE slicing / gradient-checkpointing toggles; the rest is an older jty fork |
| coa2duo/see-through-highres | `0e19fa2` 2026-07-04 | **REJECT** | Upstream snapshot + blockswap script that is byte-identical to the copy already in our tree; no tiling/upscale code despite the name |
| z2devil/see-through-forge | `1e97c39` 2026-04-13 | **REJECT** | It is the plain upstream See-through repo - no Forge integration code at all (`grep forge` finds only comments) |
| theCosmicCrafter/ComfyUI-See-through | `13ff2a2` 2026-04-13, v0.4.2 | **REJECT** | Older fork of jtydhr88's plugin: `nodes.py` diff vs 0.5.0 is deletions only (auto_download, recursive model scan, PartsToLayers) |

## 2. Technical comparison

| Criterion | jtydhr88 | tk_seethrough | veko-Optimized | highres | forge | cosmic |
|---|---|---|---|---|---|---|
| Weights expected | `layerdifforg/seethroughv0.0.2_layerdiff3d` (+ NF4 variant), marigold (+NF4) | same | same | same | same | same (+ NF4) |
| Bundled `layerdiff3d.py` vs ours | identical (MD5) | identical | identical | identical | identical | identical |
| Pipeline API it imports | our `KDiffusionStableDiffusionXLPipeline` API: `cache_tag_embeds(unload_textencoders=)`, `enable_group_offload`, `group_index=`, `get_tag_version()` | same minus cache/group-offload | same minus v3-our-patches | same | same | same |
| ComfyUI API | legacy `INPUT_TYPES`, `folder_paths.add_model_folder_path`/`get_folder_paths`, `mm.soft_empty_cache`, `mm.get_torch_device` - all exist in comfy-src 0.49.0 | same | same | n/a (CLI) | n/a (CLI) | same |
| Python/torch | >=3.10, diffusers>=0.25, accelerate, opencv, sklearn, bnb>=0.49.2 (NF4), matplotlib | >=3.10, same minus bnb | >=3.10, same minus bnb | upstream: py3.12, torch 2.8 CUDA / ROCm wheel | same | same as jty |
| NF4 support | yes - `quant_mode` combo, `_NF4_REPO_MAP`, bnb-aware cast, text encoders kept off GPU | no | no (CLI script exists in bundled upstream only) | via bundled `inference_psd_quantized.py` (pre-quantized Hub repos) | via same script (upstream) | yes (same code as jty, older) |
| Memory optimizations | group offload, tag-embed cache + text-encoder unload, VAE tiling | offload CPU<->GPU per run, head encode skipped | attention slicing, VAE tiling/slicing, gradient checkpointing, per-frame `empty_cache` | blockswap (per-block CPU<->GPU hooks), group offload | group offload (upstream) | group offload, tag cache |
| Separated stages | 7 nodes: LoadLayerDiff / LoadDepth / GenerateLayers / GenerateDepth / PostProcess / SavePSD / PartsToLayers | one custom node with body/head control | 6 nodes, same shape as jty | CLI functions | CLI | 6 nodes |
| Group skipping | none (both groups per call) | head group can be skipped (`enable_head_detail=false`) | none | none | none | none |
| Persistent residency | models held in ComfyUI's execution cache between prompts; weights moved to CPU after each run | same, UNet+VAE stay on GPU across auto-fill runs | same | none (one-shot CLI) | none | same as jty |
| High-res handling | resolution up to 2048 + group offload, separate depth resolution, VAE tiling | resolution up to 2048 | attention slicing + VAE tiling recommended >=1536 | blockswap to fit 1280 on 8 GB - no tiling | resolution arg only | resolution up to 2048 |
| Attention / offload / caching | group offload (`num_blocks_per_group=1`, no stream), tag-embed cache | none | `unet.set_attention_slice('auto')`, VAE slicing/tiling, grad checkpointing | block hooks + `empty_cache` per block | group offload | group offload, tag cache |
| Quality tricks | browser PSD export (ag-psd), depth PSD, PartsToLayers -> native `ImageCompositor`, nose/mouth colour restore, face depth ordering | auto-fill multi-run (MAE similarity <0.85 -> rerun up to 5x), grouped PSD (Original/Parts/Runs), Spine export, layer rename/filter, original image as PSD base layer | none | none | none | none |

Shared fact worth stating up front: **all four ComfyUI wrappers bundle the exact same
`layerdiff3d.py` as our baseline** (MD5 checked). None of them expects a different
checkpoint or a different UNet class - model compatibility is identical everywhere, and
our cached `layerdifforg/seethroughv0.0.2_layerdiff3d` works with all of them.

## 3. Per-repo evidence

### 3.1 jtydhr88/ComfyUI-See-through - ADOPT (architecture)

- `nodes.py:82-92` - `_NF4_REPO_MAP` maps the fp16 repos to
  `24yearsold/seethroughv0.0.2_layerdiff3d_nf4` and `24yearsold/seethroughv0.0.1_marigold_nf4`.
- `nodes.py:135-150` - `_cast_non_quantized_params` casts float params/buffers but skips
  `bnb.nn.Linear4bit`/`Linear8bitLt` modules. This is the correct mixed-dtype handling for
  a pre-quantized checkpoint; we vendored it (`patches/knight_anime/quant.py`).
- `nodes.py:343-416` - loaders expose `quant_mode`, `cache_tag_embeds`, `group_offload`,
  `auto_download`; in NF4 mode text encoders are deliberately not moved to GPU.
- `nodes.py:395-402` - group offload is applied to the pipeline only when the diffusers
  version supports it; a `_st_group_offload` flag is stored on the pipeline object.
- `nodes.py:404-412` - tag embeddings are cached and the text encoders unloaded before
  the diffusion run (the same pattern our `cache_tag_embeds` already implements).
- `nodes.py:582-618` - v3 runs the body group, derives the head bbox from the `head`
  layer, then runs the head group - the same two-call structure as
  `inference_utils.apply_layerdiff`, but split into reusable code.
- `nodes.py:650,710-714` - depth has its own `resolution_depth` (-1 = layer resolution).
- `nodes.py:970-1016` - PartsToLayers emits a `LAYERS` document for ComfyUI's native
  `ImageCompositor` (`comfy-src/comfy_extras/nodes_compositor.py:482` exists in 0.49.0).
- Compatibility: it bundles an older `see-through/` copy, but its nodes import only the
  pipeline classes (`nodes.py:68-73`), and every API it uses exists in our baseline.
- Weaknesses: bf16 everywhere (wrong for Turing/RDNA2 - fp16 is correct here,
  `constraints/rocm-gfx1031.txt:12-13`), no head-skip, no diffusion tiling, group offload
  without streams, weights offloaded after every run.

### 3.2 tackcrypto1031/tk_seethrough - ADOPT head-skip, ADAPT auto-fill

- Fork of jtydhr88 (README line 5). `enable_head_detail` default true
  (`nodes.py:542-543`); head embeddings are only encoded when it is on
  (`nodes.py:693-696`); the head diffusion call is inside
  `if enable_head_detail and "head" in run_layer_dict` (`nodes.py:615-643`).
  README: "saving approximately 50% of the total inference time" - matches our own
  measurement that the head group is 198 of 432 frames in the full call.
- `nodes.py:566-588` - similarity = `1 - MAE(layer RGB, source RGB)` over the layer's
  alpha mask.
- `nodes.py:711-822` - auto-fill: up to 5 runs with `seed + run_idx - 1`, keeping the
  highest-similarity version per tag; it also collects every run for a grouped PSD.
  Quality-only feature (costs more time), so ADAPT behind a flag.
- No NF4, no group offload, no tag cache - it is built on the older 0.2.2 base
  (`nodes.py` only calls `torch.bfloat16`, `mm.soft_empty_cache`).
- Also has the only real test folder of the six (`tests/`, 4 small pytest files that stub
  `folder_paths`/`comfy` - a pattern we reused in our own smoke test).

### 3.3 veko-supreme/ComfyUI-See-through-Optimized - ADAPT (memory knobs)

- `nodes.py:344-380` - `attention_slicing`, `vae_tiling`, `vae_slicing`,
  `gradient_checkpointing` toggles before the diffusion call; `vae.enable_slicing()`
  is unconditional.
- `nodes.py:450-454,485-486` - `torch.cuda.empty_cache()` between the body and head
  passes and after the decode. `see-through/common/modules/layerdiffuse/vae.py` also
  clears the cache after every decoded frame - that is a known way to *slow down*
  decoding (allocator churn), not a speedup; do not copy it.
- Bundled pipeline is older than ours: the diff removes our offline-scheduler and
  tag-cache patches (our baseline is strictly newer).
- No NF4 in the nodes, no group offload, no head-skip.

### 3.4 coa2duo/see-through-highres - REJECT

- Repo is an upstream See-through snapshot (README changelog 2026-04-14) plus
  `requirements-inference-bnb.txt` (`bitsandbytes==0.49.2`).
- Its `inference_psd_blockswap.py` and `inference_psd_quantized.py` are **byte-identical**
  (MD5 `78005CC7...`, `65B1EB17...`) to the copies already in
  `seethrough-src/inference/scripts/`. Nothing to vendor.
- No high-resolution logic beyond `--resolution` (1280 default): no tiling, no upscale
  strategy. Blockswap (`inference_psd_blockswap.py:20-164`) is a per-block CPU<->GPU
  hook pair with `empty_cache()` after every block - a manual, slower version of
  diffusers group offload, only defensible on the 8 GB RTX 4060 if group offload OOMs.

### 3.5 z2devil/see-through-forge - REJECT

- Top level is the upstream layout (`common/ annotators/ inference/ ui/`), README is the
  upstream See-through readme.
- `grep -i forge` over all `*.py` returns only commented-out `forge_online_loras` lines
  in `common/modules/layerdiffuse/utils.py:149-177` and a URL in `ui/ui/structures.py:14`.
  There is no Forge/WebUI extension code, no `webui` hook, no `sd_forge` import.
- Everything else is an older upstream snapshot (its `diffusers_kdiffusion_sdxl.py` diff
  vs ours is only the absence of our patches).

### 3.6 theCosmicCrafter/ComfyUI-See-through - REJECT

- `git diff` of its `nodes.py` against jtydhr88 0.5.0: 17 insertions, 122 deletions -
  it lacks `auto_download`, the recursive model-dir scan, the org/repo path fallback and
  the `PartsToLayers` node. Same NF4 code as jtydhr88, just older.
- No unique behaviour, so anything it has we take from jtydhr88 directly.

## 4. Cross-cutting findings

1. **Weights/API compatibility is a non-issue.** Every repo expects
   `layerdifforg/seethroughv0.0.2_layerdiff3d` (optional NF4 copy) and ships the identical
   `layerdiff3d.py`. Our baseline's pipeline API (`cache_tag_embeds`, `group_index`,
   `enable_group_offload`, `get_tag_version`) is a superset of what they call.
2. **Our `seethrough-src` is the newest upstream variant** of the six bundled copies -
   they are older snapshots missing the v3 group support and our offline/CPU-decode
   patches. Do not replace any of our files with theirs.
3. **NF4 is a download, not code.** No repo quantizes on the fly; they load the
   pre-quantized Hub repos. `bitsandbytes` is installed in neither `env-seethrough` nor
   `env-comfy`, and our HF cache has only the fp16 `layerdiff3d` (no `*_nf4`). This stays
   a CUDA-box A/B that needs a download + `pip install bitsandbytes`.
4. **Residency:** ComfyUI keeps loader-node outputs in its execution cache between
   prompts, but every wrapper still offloads weights to CPU after a run. Our warm worker
   (`scripts/run_decompose.py --serve`) is already the better residency story for the
   CLI path; only adopt the node pattern if we actually build a See-through custom node.
5. **bf16:** all ComfyUI wrappers cast to bf16. On RTX 2060 and gfx1031 that has no
   matrix hardware - if we port their code, change the dtype to fp16.
6. **No repo has real high-resolution diffusion tiling.** Our dual-scale head crop is
   already the high-res strategy; veko's VAE tiling/attention slicing is the only extra
   memory knob worth keeping as an option.

## 5. What was vendored

`patches/knight_anime/` (new package, importable with `env-seethrough` python, CPU only):

| File | Contents | Origin |
|---|---|---|
| `staged.py` | `BODY_TAGS_V3`/`HEAD_TAGS_V3`, `plan_stages`, `head_bbox_from_layer`, `crop_head_region`, `paste_head_layers`, `run_group`, `merge_head_layers` | head-skip idea: tk_seethrough `nodes.py:542-645`; crop/paste arithmetic: our `inference_utils.py:185-239` and jtydhr88 `nodes.py:287-299,582-618` |
| `quant.py` | `NF4_REPO_MAP`, `resolve_quant_repo`, `cast_non_quantized_params` | jtydhr88 `nodes.py:82-92,135-150` |
| `test_knight_anime.py` | 14 unittest cases (fake pipeline, synthetic layers, temp dirs, dtype cast) | new |
| `__init__.py` | exports the staged helpers | new |

Verified:

```
env-seethrough\Scripts\python.exe -c "import sys; sys.path.insert(0, r'...\patches'); import knight_anime"
env-seethrough\Scripts\python.exe patches\knight_anime\test_knight_anime.py
# -> Ran 14 tests ... OK (exit code 0)
```

`crop_head_region` intentionally deviates from upstream in one place: it clamps the box
in every branch. Upstream only clamps the padded branch, so a negative box start can
reach numpy as a negative slice index and silently return the wrong pixels
(`x=-20, w=10` on a 100 px image reads `img[80:90]`). A unit test pins this.

Not vendored, deliberately: block-swap (already present as
`seethrough-src/inference/scripts/inference_psd_blockswap.py`), the ComfyUI PSD/Spine
exporters (front-end JS, our studio has its own Python PSD path), and the bundled
upstream copies (older than ours).

## 6. Integration plan

Paths that another agent owns are marked **(owned)** - this plan describes what to wire,
not changes made now.

1. **Head-pass skipping (biggest lever, SPEEDUP #1/#2).**
   - `seethrough-src/common/utils/inference_utils.py` **(owned)**: add
     `enable_head_detail` and `head_bbox` parameters to `apply_layerdiff`; call
     `knight_anime.staged.run_group` for the body-only full pass and the head-only head
     pass; use `head_bbox_from_layer`, `crop_head_region`, `paste_head_layers`.
   - `scripts/run_decompose.py` **(owned)**: after the head phase call
     `merge_head_layers(head_dir, full_dir)` so downstream repair/expression code sees
     the head-pass copies of the 11 head tags (both are full-canvas RGBA).
   - Keep the current path behind a flag until the A/B passes.
2. **ComfyUI node (if wanted).** Base it on jtydhr88 0.5.0's node split
   (`nodes.py:1019-1037`), register it under `comfy-src/custom_nodes/knight_anime/`,
   use `quant.resolve_quant_repo` + `cast_non_quantized_params` for the NF4 combo and
   `plan_stages` for a head-detail toggle. Cast to fp16, not bf16.
   All `folder_paths`/`comfy.model_management` APIs it needs exist in comfy-src 0.49.0.
3. **NF4 (download-gated).** Download `24yearsold/seethroughv0.0.2_layerdiff3d_nf4`
   (and marigold NF4) on the CUDA box, `pip install bitsandbytes`, then run
   `seethrough-src/inference/scripts/inference_psd_quantized.py --quant_mode nf4
   --no_group_offload` against the fp16 + group-offload baseline.
4. **Group-offload streams.** `inference_utils._enable_group_offload` **(owned)** already
   has `use_stream` plumbing; A/B `use_stream=True` and `num_blocks_per_group` 1 vs 2.
5. **8 GB fallback.** Only if group offload OOMs on the RTX 4060: try block-swap from
   `seethrough-src/inference/scripts/inference_psd_blockswap.py` on the head pass.

## 7. GPU A/B matrix

Noise floor from 5 runs of the same config is +/-9% (`reports/SPEEDUP-SEETHROUGH.md`), so
each cell needs 2-3 repeats or a >15% delta. Baseline command:

```
env-seethrough\Scripts\python.exe scripts\run_decompose.py --input inputs\knight_operator.png ^
  --char-id knight_operator --out-full outputs\_ab\full --out-head outputs\_ab\head ^
  --resolution 1024 --steps 18 --head-steps 14 --depth-resolution 512 --depth-steps 1 ^
  --group-offload --tblr-split --seed 42 --metrics-out outputs\_ab\metrics.json
```

| # | Experiment | Variants | What it measures | Pass gate |
|---|---|---|---|---|
| B1 | Skip head group in full pass + merge head layers | baseline vs `enable_head_detail` merge path | full-phase sec, peak alloc, per-tag SSIM/IoU vs baseline layers, `scripts/visual_qa.py`, k2d-live | >15% wall drop, no layer regression, rig gate pass |
| B2 | Skip body group in head pass (precomputed bbox) | baseline vs `head_bbox=` path | head-phase sec, head-tag SSIM/IoU, chin/face metrics | >15% wall drop, chin_mae not worse |
| B3 | NF4 weights | fp16 + group offload vs NF4 + `--no_group_offload` | peak VRAM, sec per phase, PSNR/SSIM of layers vs fp16 | fits 12 GB without offload, net faster, PSNR >= ~28 dB |
| B4 | Group-offload tuning | `use_stream` off/on, blocks/group 1 vs 2 | LayerDiff phase sec, peak reserved | >5% faster, no OOM |
| B5 | Block-swap on 8 GB | head pass group-offload vs blockswap on 4060 | sec, peak VRAM, completion | completes without OOM and faster than offload |
| B6 | Depth resolution | 512 vs 720 vs 1024 | depth-extract sec, depth map MAE vs 1024, final layer quality | no visible depth regression |
| B7 | VAE tiling / attention slicing at 1536 | off vs on | peak VRAM, sec, completion | fits and completes |
| B8 | Auto-fill (quality, not speed) | 1 run vs up to 5 runs | missing-layer count, mean similarity, PSD layer count | fewer missing layers at acceptable cost |

Modeled expectations (not measurements): B1 ~-209 s and B2 ~-174 s on the 821.7 s
reference, ~1.87x stacked; B3 is the only lever that can remove group offload
(~1.3-1.5x). Every row should be written back to `reports/ITERATIONS.md` with the GPU,
repeats and quality verdict.

## 8. Clone log (for reproduction)

```
C:\Users\hzknight\AppData\Local\Temp\repo-eval\
  ComfyUI-See-through               jtydhr88/ComfyUI-See-through               98d754b
  ComfyUI-See-through-Optimized     veko-supreme/ComfyUI-See-through-Optimized  496c8c3
  tk_seethrough                    tackcrypto1031/tk_seethrough               265d7ac
  see-through-forge                z2devil/see-through-forge                  1e97c39
  ComfyUI-See-through-cosmic       theCosmicCrafter/ComfyUI-See-through        13ff2a2
  see-through-highres              coa2duo/see-through-highres                0e19fa2
```

The two dirs `ComfyUI-Distributed` and `PachiPakuGen` in the same folder belong to
another session and were left untouched.
