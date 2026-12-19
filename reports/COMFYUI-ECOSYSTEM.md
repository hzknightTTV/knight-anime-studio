# COMFYUI-ECOSYSTEM - What exists, what is missing, and how to make ComfyUI the unified inference backend

Date: 2026-12-19. Scope: HZKNIGHT `D:\ChatGPT-Work\knight\knight-2d-lab`.
Read-only inventory; no GPU jobs, no commits, ComfyUI server untouched.

Read for this report: `comfy-src/` (checkout, `comfyui_version.py`, `custom_nodes/`,
`extra_model_paths.yaml`, `main.py`/`comfy/cli_args.py`), `workflows/*.json`,
`scripts/comfy_client.py`, `scripts/run_decompose.py`, `scripts/setup_comfy.ps1`,
`scripts/matte_birefnet.py`, `scripts/matte_rembg.py`, `studio/router_config.json`,
`reports/SPEEDUP-COMFY.md`, `reports/HANDOFF-2026-12-19E.md`, `BUILD.md`,
`D:\ChatGPT-Work\KNIGHT-INFRA-WT-Main\config\hydra\{providers,model-registry,gpu-inventory}.json`,
`G:\LocalLLM\comfy-models`, `G:\LocalLLM\huggingface-cache\hub`, `G:\LocalLLM\models\checkpoints`.

---

## 0. Executive summary

- **ComfyUI is already a capable unified backend on this box.** The running instance is
  ComfyUI **0.49.0** (master commit `3345662d`, 2026-12-18) with **1160 registered node
  classes** and most of the 2026 feature set built in: SDXL loaders, `ConditioningSetArea/Mask`,
  SD 4x upscale conditioning, `UpscaleModelLoader`, BiRefNet background removal, SAM3,
  Depth Anything 3, MoGe, Marigold V2 post-processing, the native `LAYERS` layer document and
  the layer editor/compositor.
- **The custom-node shelf is empty.** `comfy-src/custom_nodes/` contains only
  `example_node.py.example` and `websocket_image_save.py`. ComfyUI-Manager is not
  installed (`comfyui_manager==4.6` is declared in `manager_requirements.txt`) and is not
  enabled in the server argv.
- **The model cache is rich in SDXL/segmentation assets and poor in depth/upscale assets.**
  LayerDiff 3D (8.1 GB), BiRefNet, SAM2-Hiera-Large, AnimeSeg, IP-Adapter and the OpenPose
  SDXL ControlNet are cached. **Marigold depth weights are NOT on HZKNIGHT** (2.43 GB
  download), and there are **no upscale models** (ESRGAN/etc.) anywhere in the caches.
- **We should build our own See-through and Marigold nodes** instead of installing the
  community ones: we own a pinned, patched `seethrough-src` and a warm worker, while the
  community packs bundle their own unpatched copy of See-through and pull heavy
  dependencies (bitsandbytes, peft, matplotlib) into ComfyUI's environment.
- **The regional-refine speed problem is overhead, not diffusion** (`SPEEDUP-COMFY.md`:
  135 s measured vs ~14 s of UNet work at 0.42 MP). Fixing that is worth more than any
  new node.

---

## 1. Inventory

### 1.1 ComfyUI installation and runtime

| Item | Value | Source |
|---|---|---|
| Version | **0.49.0** (`comfyui_version.py`) | `comfy-src/comfyui_version.py` |
| Checkout | master commit `3345662d7ab15b79fad722a618152b8d3d4dc7a7`, 2026-12-18 ("Fix lora training issues... #18576") | `git -C comfy-src log -1` |
| Frontend / templates | frontend 1.62.3, workflow templates 0.11.142 | `/system_stats` |
| Runtime | Python 3.12.12, torch 2.9.1+rocm7.13.0, ROCm 7.13 | `/system_stats`, `env-comfy` |
| GPU | AMD Radeon RX 6700 XT, gfx1031, 12.87 GB VRAM total (5.39 GB free at query time) | `/system_stats`, `gpu-inventory.json` |
| Running argv | `main.py --listen 127.0.0.1 --port 8188 --use-quad-cross-attention --fp16-vae` | Win32_Process + `/system_stats` |
| Process | PID 31616 is the uv venv trampoline; the real process is PID 42376 (`D:\LocalAI\t33\bolmo\py\cpython-3.12.12...\python.exe`), both started 2026-12-19 10:46:45 | Win32_Process |
| Environment | `MIOPEN_FIND_MODE=FAST`, `PYTHONUNBUFFERED=1`, MIOpen cache preserved (`~/.miopen`) | `scripts/comfy_client.py:64-69` |
| Node classes | **1160** | `/object_info` |
| Custom nodes | **none installed** - `example_node.py.example`, `websocket_image_save.py` only | `comfy-src/custom_nodes/` |
| Manager | **not installed, not enabled** (no `--enable-manager`; no `comfyui_manager` in site-packages) | argv, `env-comfy` site-packages |

### 1.2 Python environments

| Package | env-comfy | env-seethrough |
|---|---|---|
| Python | 3.12.12 | 3.12.12 |
| torch | 2.9.1+rocm7.13.0 | 2.9.1+rocm7.13.0 |
| torchvision | 0.24.0+rocm7.13.0 | 0.24.0+rocm7.13.0 |
| transformers | 5.27.1 | 5.0.0 |
| diffusers | **absent** | 0.37.0 |
| accelerate | **absent** | 1.13.0 |
| opencv | **absent** | opencv-python-headless 5.1.0.95 |
| scikit-learn | **absent** | 1.10.0 |
| onnxruntime | **absent** | 1.32.0 |
| rembg | **absent** | 2.0.94 |
| psd-tools | **absent** | 1.14.2 |
| timm | **absent** | 1.0.32 |
| numpy | 2.4.4 | 2.5.5 |
| kornia | 0.9.2 | 0.8.2 |
| pip | **absent** (uv-managed venv) | absent |

The See-through inference code imports `diffusers`, `accelerate` and `opencv` - so *any*
ComfyUI node that hosts it needs those packages added to `env-comfy` (see section 4).

### 1.3 Model inventory (what the caches actually contain)

Locations: `G:\LocalLLM\huggingface-cache\hub` (HF cache, `HF_HOME` for the lab),
`G:\LocalLLM\comfy-models` (hardlinks exposed to ComfyUI), `G:\LocalLLM\models\checkpoints`,
`comfy-src/models/`.

| Family | Assets present | Size | Usable by |
|---|---|---|---|
| **Checkpoints (SDXL)** | Illustrious-XL-v2.0; Animagine XL 4.0 (full + diffusers components); crystalClearXL; DreamShaperXL Lightning (fp16 + fp32 components); SDXL base 1.0 (fp16 components); SDXL refiner 1.0 (5.79 GB + 8.62 GB unet) | 5.8-9.8 GB each | ComfyUI now (checkpoints paths already wired) |
| **VAE** | madebyollin/sdxl-vae-fp16-fix | 319 MB | ComfyUI now |
| **ControlNet** | xinsir OpenPose SDXL 1.0 (2.39 GB) | 2.39 GB | ComfyUI now (`comfy-src/models/controlnet/`) |
| **IP-Adapter** | ViT-H image encoder (2.4/3.5 GB) + SDXL plus / plus-face / base adapters (666-808 MB) | ~8 GB | needs an IPAdapter node |
| **Segmentation** | SAM2 Hiera Large (856 MB, two formats); AnimeSeg mask2former v4 826 MB / v3 412 MB, DINOv2 v2 1.21 GB, bg remover 195 MB; BiRefNet 424 MB; DINO ViT-B/16 | ~4 GB | BiRefNet: core node; AnimeSeg: no node yet; SAM2: no node |
| **LayerDiff / See-through** | layerdifforg/seethroughv0.0.2_layerdiff3d: UNet 7.77 GB, TE1 235 MB, TE2 1.33 GB, trans-VAE 201 MB, VAE 160 MB | 8.1 GB (10.2 GB on disk) | our `seethrough-src` only |
| **Depth** | **none** - no Marigold, no Depth Anything 3, no MoGe | - | **missing** |
| **Upscale** | **none** - no ESRGAN/AnimeSharp/etc. | - | **missing** |
| **Face parsing** | **none** - no BiSeNet | - | **missing** |
| **3D / other** | TripoSR 1.6 GB; faster-whisper tiny/base/small; fastembed; DINO ViT-B/16 | - | not relevant here |

`comfy-src/models/` otherwise contains only empty `put_*_here` placeholders - `checkpoints`,
`vae`, `loras`, `upscale_models`, `sam2`, `background_removal`, `depth`, etc. are all empty.
`G:\LocalLLM\comfy-models` holds only `dreamshaper-xl-lightning.safetensors` and
`sdxl-vae-fp16-fix.safetensors`; `G:\LocalLLM\models\checkpoints` holds `sd_xl_base_1.0`,
`sd_xl_refiner_1.0`, `crystalClearXL`.

`extra_model_paths.yaml` currently exposes only **checkpoints** and **vae** (from the HF
snapshot dirs and comfy-models). Segmentation, LayerDiff and depth assets are cached but
**invisible to ComfyUI** until paths are added.

### 1.4 What the lab already has (code we own)

- `seethrough-src/` - pinned `fc4440d` (2026-11-14, merge of PR #51) with the KNIGHT fp16 /
  channels-last / text-encoder-unload / VAE-tiling patches (`scripts/patch_seethrough_fp16.py`,
  backup `.bak` kept). `apply_layerdiff`, `apply_marigold`, `further_extr` live in
  `seethrough-src/common/utils/inference_utils.py`.
- `scripts/run_decompose.py` - dual-scale harness (full body pass -> face-anchored head crop ->
  Marigold depth -> part extraction/PSD), with `--serve` warm worker, VRAM pre-flight,
  idle-unload and per-job env/result JSON.
- ComfyUI client + workflows - `scripts/comfy_client.py` (start/status/run/import),
  16 workflow JSONs (hires, pose, img2img, inpaint, LoRA, upscale, refiner, evolve,
  DreamShaper Lightning).
- Region/QA tooling - `scripts/evolve.py` (region crop -> upscale -> refine -> paste),
  `face_refine.py`, `hair_mask.py`, `layer_semantics.py`, `visual_qa.py`,
  `matte_birefnet.py`, `matte_rembg.py`, `image_router.py`, `gpu_scheduler.py`,
  `asset_cache.py`.

---

## 2. Ecosystem research (state as of 2026-12-19)

Activity = GitHub `pushed_at` from the API unless noted.

### 2.1 (a) See-through / LayerDiff transparent-layer decomposition

| Repo | Activity | What it needs | Offline with what we have? |
|---|---|---|---|
| [shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through) (upstream, Apache-2.0) | 6.3k stars, pushed **2026-11-14** | torch, diffusers, the two HF models | Yes for LayerDiff; Marigold weights missing |
| [jtydhr88/ComfyUI-See-through](https://github.com/jtydhr88/ComfyUI-See-through) (official integration, 992 stars) | created 2026-03-31, pushed **2026-08-20**, v0.5.0 | diffusers, peft, accelerate, opencv, scikit-learn, **bitsandbytes**, matplotlib; bundles its own `see-through/` copy | Only after adding those deps to `env-comfy`; bitsandbytes is a ROCm risk |
| [tackcrypto1031/tk_seethrough](https://github.com/tackcrypto1031/tk_seethrough) (fork) | 17 stars, pushed **2026-10-12** | same as above | same caveat; adds `enable_head_detail` (~50% time cut) and `auto_fill` |
| [guanzhong2007/ComfyUI-Live2D-Layers](https://github.com/guanzhong2007/ComfyUI-Live2D-Layers) | created 2026-12-05, 2 commits | external See-through portable venv, PSD editing, Live2D preview | immature, extra venv |
| [huchenlei/ComfyUI-layerdiffuse](https://github.com/huchenlei/ComfyUI-layerdiffuse) (classic LayerDiffuse, not See-through) | 1.8k stars, last push **2025-02-25**, release 1.0.4 (2025-01-05) | diffusers, LayerDiff SDXL weights | stale; open PRs since 2026 report breakage with current ComfyUI (`JoinImageWithAlpha`) |

Note: the jtydhr88 README's own VRAM table (1280 px: 7.95 GB allocated / 13.69 GB reserved,
138 s; 2048 px: 382 s, ~16/24 GB minimum) means a 12 GB card needs `group_offload`
(2-3x slower) or a lower resolution - our harness already handles this with group offload.

**Verdict:** our `seethrough-src` + warm worker is the best asset we have; wrap it ourselves.
Install a community pack only if we need its PSD/Spine UI.

### 2.2 (b) Marigold depth estimation

| Repo | Activity | What it needs | Offline? |
|---|---|---|---|
| [kijai/ComfyUI-Marigold](https://github.com/kijai/ComfyUI-Marigold) | 574 stars, last push **2025-05-16** | diffusers >= 0.28, standard Marigold models (auto-download to `models/diffusers`) | No - weights missing |
| ComfyUI core: `MarigoldV2PostProcess` (`comfy_extras/nodes_marigold.py`) + official Marigold V2 template | in 0.49.0 | Qwen-Image Edit 2509 base + 3 Marigold V2 LoRA/VAE/conditioning files (multi-GB, not cached) | No |
| [prs-eth/Marigold](https://github.com/prs-eth/Marigold) (research) | upstream | - | - |

Our anime-fine-tuned depth model is `layerdifforg/seethroughv0.0.1_marigold`
(`24yearsold/...` redirects): diffusers `MarigoldDepthPipeline`, 1.21 B params,
**2.43 GB safetensors (3.27 GB storage), not cached on HZKNIGHT**.
kijai's nodes only load stock Marigold pipelines - they cannot load our fine-tune's
`UNetFrameConditionModel` - so a custom wrapper is required either way.

**Verdict:** build `KnightMarigoldDepth` on the existing `apply_marigold` pipeline;
download the 2.43 GB fine-tune. Skip kijai's stale pack.

### 2.3 (c) Semantic segmentation / anime part segmentation

| Repo | Activity | What it needs | Offline? |
|---|---|---|---|
| ComfyUI core background removal (`LoadBackgroundRemovalModel` + `RemoveBackground`) | in 0.49.0 | a BiRefNet state dict in `models/background_removal` | **Yes** - ZhengPeng7/BiRefNet 424 MB already cached |
| [suzukimain/AnimeSeg](https://github.com/suzukimain/AnimeSeg) (pip `anime_seg` 0.3.8) | pushed **2026-05-06** | transformers, timm, Mask2Former pipeline | **Yes** - all four checkpoints cached; no ComfyUI node exists |
| [Fannovel16/comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) (Anime Face Segmentor) | 4.3k stars, pushed **2026-12-17** | controlnet_aux requirements + model downloads | partial (needs downloads) |
| [dchatel/comfyui_facetools](https://github.com/dchatel/comfyui_facetools) (BiSeNet Mask) | pushed **2025-10-08** | BiSeNet `79999_iter.pth` (53 MB) | No - weights missing |
| [Ryuukeisyou/comfyui_face_parsing](https://github.com/Ryuukeisyou/comfyui_face_parsing) | old (2023-12) | face-parsing model + yolov8 face | No |
| [kijai/ComfyUI-segment-anything-2](https://github.com/kijai/ComfyUI-segment-anything-2) | 1.2k stars, last push **2025-09-28**; open issue #91 "project appears dead" | sam2 safetensors in `models/sam2` | Weights exist (facebook/sam2-hiera-large) but in original format |
| ComfyUI core SAM3 nodes (`SAM3_Detect`, `SAM3_VideoTrack`, ...) | in 0.49.0 | SAM3 checkpoint | No - SAM3 weights missing |
| [ltdrdata/ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) `SAMLoader` | pushed **2026-12-16** (v9.6.0) | SAM3 models | No |

**Verdict:** wire BiRefNet first (zero downloads); write a small AnimeSeg node next
(best anime body-part labels, all weights cached); add face parsing only when needed.

### 2.4 (d) Regional refinement / detailer

| Repo | Activity | Notes |
|---|---|---|
| [pamparamm/ComfyUI-ppm](https://github.com/pamparamm/ComfyUI-ppm) | 299 stars, pushed **2026-12-13**, AGPL-3.0 | Attention Couple for SDXL (+Anima) and NegPiP - the cleanest regional-attention install |
| [asagi4/comfyui-prompt-control](https://github.com/asagi4/comfyui-prompt-control) | 447 stars, pushed **2026-10-13** | `COUPLE` prompt syntax on ComfyUI hooks, scheduling, LoRA control |
| [laksjdjf/cgem156-ComfyUI](https://github.com/laksjdjf/cgem156-ComfyUI) | 95 stars, pushed **2026-07-04** | original Attention Couple V3 node (autogrow cond/mask) |
| [ltdrdata/ComfyUI-Impact-Pack](https://github.com/ltdrdata/ComfyUI-Impact-Pack) | 3.4k stars, pushed **2026-12-16** | FaceDetailer/SEGS detailers, RegionalSampler; heavy dependency set |
| [ssitu/ComfyUI_UltimateSDUpscale](https://github.com/ssitu/ComfyUI_UltimateSDUpscale) | 1.6k stars, pushed **2026-06-22** | tiled img2img upscale; core only has `SD_4XUpscale_Conditioning` |
| Built-in | - | `ConditioningSetArea/Percentage/Strength/Mask`, `UpscaleModelLoader`, `ImageUpscaleWithModel`, `UNetCrossAttentionMultiply` |

**Verdict:** for the immediate face-refine need, our existing img2img workflow +
`KnightRegionalRefine` beats installing anything. For multi-character or per-part
generation, install **ComfyUI-ppm** (attention couple) rather than Impact Pack; add
Impact Pack only when we need detector-driven detailers.

### 2.5 (e) Character sheet / layer split workflows

| Repo | Activity | Notes |
|---|---|---|
| [JGRFW/ComfyUI-CharacterCardStudio](https://github.com/JGRFW/ComfyUI-CharacterCardStudio) | v1.2.1, 2026-10 | one-click character sheet generation, slicing and layout for **Qwen-Image 2.1** - needs that model, not local |
| [Jalen-Brunson/ComfyUI-H3-Character-Sheets](https://github.com/Jalen-Brunson/ComfyUI-H3-Character-Sheets) | 2026 | MiniMax H3 based sheet generation |
| [Comfy core template "Character Sheet"](https://comfy.org/learning/animations/character-sheet) | 0.11.142 | GPT Image 2 partner node (cloud) |
| [Layer Decomposition: Seedream 5.0 Pro](https://comfy.org/hub/workflows/layer-decomposition-seedream-5-0-pro) | template | cloud partner node, not local |
| [Qwen-Image-Layered](https://github.com/QwenLM/Qwen-Image-Layered) | upstream | general layer decomposition model; ComfyUI template exists; not cached, large |

The sheet generators are *generation* tools for new views; the layer splitters are cloud
models. **There is no maintained local "character sheet -> separated layers" ComfyUI
workflow in 2026** - our own studio pipeline (`expression_sheet.py`, `layer_semantics.py`,
`further_extr` PSD export) is ahead of the community here.

**Verdict:** build the workflow in `knight_nodes`, do not install a sheet pack.

---

## 3. Capability matrix - where ComfyUI stands today

| Capability | Best node/repo | Availability 2026-12-19 | Install effort | Verdict |
|---|---|---|---|---|
| Anime layer decomposition (LayerDiff + depth + parts) | jtydhr88/ComfyUI-See-through; tk_seethrough fork | Active (2026-08/10) | Medium-high: adds diffusers, peft, accelerate, opencv, sklearn, bitsandbytes, matplotlib; 2-3x slower on 12 GB with group offload | **Build our own thin node** around `seethrough-src` |
| Marigold depth (anime fine-tune) | kijai/ComfyUI-Marigold | Stale (2025-05) | Medium: diffusers, model download | **Build `KnightMarigoldDepth`**; 2.43 GB download |
| Anime body-part segmentation | suzukimain/AnimeSeg | Active (2026-05), pip package | Low: small node + existing transformers/timm | **Build a 4th node `KnightAnimeSeg`** |
| Character matte | ComfyUI core BiRefNet | Built in | None (add model path) | **Use now** |
| Face parsing | dchatel/comfyui_facetools | 2025-10 | Low (53 MB weights) | Later |
| SAM2 mask refinement | kijai/ComfyUI-segment-anything-2 | Stale/dead | Medium | Defer; core has SAM3 if we ever get its weights |
| Regional attention | pamparamm/ComfyUI-ppm or asagi4/comfyui-prompt-control | Active | Low | Install when multi-region needed |
| Face detailer / SEGS | ComfyUI-Impact-Pack | Active | High (many deps) | Defer |
| Tiled upscale | ComfyUI_UltimateSDUpscale | Active-ish | Low | Optional; we have img2img upscale |
| Character sheet | none local | - | - | Build in studio pipeline |

---

## 4. Build ourselves vs install - node design sketches

Custom node package: `comfy-src/custom_nodes/knight_nodes/` (V3 `io.ComfyNode` API, matching
this ComfyUI's style). All nodes import from `seethrough-src/common` via a path shim, never
copy the model code.

### 4.1 `KnightLayerDiffDecompose`

Wraps `apply_layerdiff` from `seethrough-src/common/utils/inference_utils.py`.

| Direction | Name | Type | Notes |
|---|---|---|---|
| in | `image` | IMAGE | RGBA preferred; RGB is alpha-composited on white |
| in | `layerdiff_model` | KNIGHT_LAYERDIFF_MODEL | from `KnightLayerDiffLoader` (or a combo of cached repo ids) |
| in | `resolution` | INT (1024, 512-2048, step 64) | square-pad working resolution |
| in | `steps` / `head_steps` | INT (18 / 14) | body pass / head pass |
| in | `seed` | INT | 42 default |
| in | `groups` | COMBO [`both`, `body`, `head`] | maps to `groups=(0,1)/(0,)/(1,)` |
| in | `group_offload` | BOOLEAN | false on ALONSO/16 GB, true on 12 GB local |
| in | `tblr_split` | BOOLEAN | true -> `further_extr` LR/hair split |
| in | `head_crop` | IMAGE (optional) | supply when `groups=head` and no body pass |
| in | `head_xy` | STRING (optional) | `"x,y"` source coords for `head_crop` |
| in | `execution` | COMBO [`worker`, `in_process`] | `worker` submits to `run_decompose.py --serve` job dir; `in_process` imports the pipeline |
| out | `layers` | LAYERS | native layer document (name, RGBA image, x/y, opacity, blend, z-order) |
| out | `preview` | IMAGE | `reconstruction.png` |
| out | `parts` | KNIGHT_PARTS | JSON: tag -> {xyxy, depth_median, file} |

Implementation notes: run the existing dual-scale harness into a temp job dir, then convert
the tag PNGs into `io.Layers.LayerItem` entries with z-order from `depth_median`. `worker`
mode keeps the 8-10 GB pipeline out of ComfyUI's process (and out of its smart-memory
manager), which is the safer default on the 12 GB card.

### 4.2 `KnightMarigoldDepth`

Wraps `apply_marigold` (same file). Model: `layerdifforg/seethroughv0.0.1_marigold`.

| Direction | Name | Type | Notes |
|---|---|---|---|
| in | `image` | IMAGE | or `layers` |
| in | `layers` | LAYERS (optional) | when wired, depth per layer + ordering |
| in | `depth_model` | COMBO | cached repo id; errors clearly if absent |
| in | `resolution` | INT (512, 256-1024, step 32) | processing resolution |
| in | `steps` | INT (1, 1-10) | LCM-style fine-tune converges in 1 |
| in | `seed` | INT | 42 |
| in | `normalize` | BOOLEAN | false keeps raw 0-1 depth |
| out | `depth` | IMAGE | grayscale depth (near = bright after normalization option) |
| out | `depth_info` | KNIGHT_DEPTH | JSON: per-part median depth, draw order |
| out | `ordered_layers` | LAYERS | layers sorted far -> near by median depth |

Implementation notes: reuse the existing pipeline object; convert IMAGE tensors to the
RGBA PNG layout `apply_marigold` expects (`src_img.png` + tag PNGs) in a temp dir.

### 4.3 `KnightRegionalRefine`

Reuses the `knight_sdxl_img2img_api.json` graph (CheckpointLoader -> 2x CLIPTextEncode ->
LoadImage -> VAEEncode -> KSampler -> VAEDecode -> SaveImage) with the same overrides
`evolve.py` already applies (nodes 2/3/4/6), plus the crop/paste from `evolve.py:206-249`.

| Direction | Name | Type | Notes |
|---|---|---|---|
| in | `image` | IMAGE | full canvas |
| in | `mask` | MASK | region to refine (face preset, hair mask, SAM2 mask...) |
| in | `model` | MODEL | SDXL checkpoint |
| in | `clip` | CLIP | |
| in | `vae` | VAE | |
| in | `positive` / `negative` | CONDITIONING | region prompt |
| in | `seed` | INT | |
| in | `steps` | INT (12, 4-50) | 28 -> 12 is 2.3x forwards |
| in | `cfg` | FLOAT (5.5) | |
| in | `sampler_name` / `scheduler` | COMBO | dpmpp_2m / karras |
| in | `denoise` | FLOAT (0.38) | selects the sigma window, does not reduce steps |
| in | `region_upscale` | FLOAT (2.0, 1.0-4.0) | 1.5 = 1.7x fewer pixels |
| in | `feather` | INT (16) | paste-back feather |
| out | `image` | IMAGE | refined composite |
| out | `region_preview` | IMAGE | crop before paste (debug/QA) |

Implementation notes: crop with padding -> `common_upscale` -> `VAEEncode` -> `comfy.sample.sample`
with the KSampler settings -> `VAEDecode` -> alpha-feathered paste. This is the same math
as the workflow, but as one node it can be queued from `comfy_client.py` with `--set`
overrides like today, and it can return the crop for `visual_qa.py`.

Optional 4th node: `KnightAnimeSeg` (IMAGE -> MASK per part using suzukimain/AnimeSeg
Mask2Former from the cache) - all weights already local.

---

## 5. Prioritized plan

### P0 - no downloads (do first)

1. **Attribute the 120 s overhead** in the regional refine (`SPEEDUP-COMFY.md` A1) - read
   `outputs/comfy.log` vs `tree.json`, dedicate :8188, warm-up run per crop shape.
   This is the largest measured win available.
2. **A/B `--steps 28 -> 12` and `--region-upscale 2.0 -> 1.5`** on the V4 face region with
   `--qa` + `visual_qa.py` (2.3x and 1.7x fewer UNet forwards).
3. **Wire cached models into ComfyUI** by extending `extra_model_paths.yaml` (BiRefNet ->
   `background_removal`, AnimeSeg/SAM2 dirs) - config only, no downloads.
4. **Create `knight_nodes`** with `KnightLayerDiffDecompose` (worker mode) and
   `KnightRegionalRefine`; register a `knight_decompose_api.json` workflow.
5. **Add the four See-through deps to `env-comfy`** pinned to env-seethrough versions
   (`diffusers==0.37.0`, `accelerate==1.13.0`, `opencv-python-headless`, `scikit-learn`)
   via `uv pip install --python env-comfy\Scripts\python.exe`. Do **not** add bitsandbytes
   on ROCm.

### P1 - small downloads

6. **Marigold depth weights** (`layerdifforg/seethroughv0.0.1_marigold`, 2.43 GB) into
   `G:\LocalLLM\huggingface-cache` -> enables `KnightMarigoldDepth` and full offline
   decomposition with depth ordering.
7. **4x-AnimeSharp** (63.9 MB, OpenModelDB) -> `upscale_models` -> ESRGAN + low-denoise
   polish (best quality-preserving speedup per `SPEEDUP-COMFY.md` B3).
8. **SDXL-Lightning 8-step LoRA** (or Hyper-SDXL 8-step CFG LoRA) -> 3-7x fewer forwards.

### P2 - optional ecosystem installs

9. **ComfyUI-ppm** (attention couple) when multi-region prompting is needed;
   **ComfyUI-Manager 4.6** only if we want in-UI installs (`--enable-manager`).
10. **Face parsing** (BiSeNet, 53 MB) or **Impact Pack** detailers when the face pipeline
    needs part masks that See-through does not provide.
11. Revisit SAM2/SAM3 only if a maintained node and weights align; the core SAM3 nodes
    are present but we have no SAM3 weights.

### Target architecture

```mermaid
flowchart LR
  A[studio.py / evolve.py] --> B[comfy_client.py]
  B --> C[ComfyUI :8188 0.49.0]
  C --> D[knight_nodes]
  D -->|worker job dir| E[run_decompose --serve warm worker]
  E --> F[LayerDiff UNet + Marigold]
  D -->|in-process| G[SDXL checkpoint / KSampler]
  C --> H[extra_model_paths.yaml]
  H --> I[G: HF cache + comfy-models]
```

---

## 6. Sources

Local: `comfy-src/` (0.49.0, `3345662d`), `comfy-src/custom_nodes/`, `comfy-src/extra_model_paths.yaml`,
`comfy-src/comfy_extras/{nodes_bg_removal,nodes_sam3,nodes_depth_anything_3,nodes_marigold,nodes_sdupscale}.py`,
`comfy-src/comfy/bg_removal_model.py`, `scripts/{comfy_client,run_decompose,setup_comfy,matte_birefnet,matte_rembg}.py`,
`workflows/*.json`, `studio/router_config.json`, `reports/{SPEEDUP-COMFY,HANDOFF-2026-12-19E}.md`, `BUILD.md`,
`G:\LocalLLM\{comfy-models,huggingface-cache\hub,models\checkpoints}`,
`KNIGHT-INFRA-WT-Main/config/hydra/{providers,model-registry,gpu-inventory}.json`.

Web (activity dates via GitHub API 2026-12-19):
- https://github.com/shitagaki-lab/see-through
- https://github.com/jtydhr88/ComfyUI-See-through
- https://github.com/tackcrypto1031/tk_seethrough
- https://github.com/guanzhong2007/ComfyUI-Live2D-Layers
- https://github.com/huchenlei/ComfyUI-layerdiffuse
- https://github.com/fappaz/ComfyUI-LayerDiffusePlus
- https://huggingface.co/layerdifforg/seethroughv0.0.2_layerdiff3d
- https://huggingface.co/layerdifforg/seethroughv0.0.1_marigold
- https://github.com/kijai/ComfyUI-Marigold
- https://github.com/prs-eth/Marigold
- https://docs.comfy.org/tutorials/utility/marigold-v2
- https://github.com/kijai/ComfyUI-segment-anything-2
- https://github.com/suzukimain/AnimeSeg
- https://pypi.org/project/anime-seg
- https://github.com/Fannovel16/comfyui_controlnet_aux
- https://github.com/dchatel/comfyui_facetools
- https://github.com/Ryuukeisyou/comfyui_face_parsing
- https://github.com/pamparamm/ComfyUI-ppm
- https://github.com/asagi4/comfyui-prompt-control
- https://github.com/laksjdjf/cgem156-ComfyUI
- https://github.com/ltdrdata/ComfyUI-Impact-Pack
- https://github.com/ssitu/ComfyUI_UltimateSDUpscale
- https://github.com/JGRFW/ComfyUI-CharacterCardStudio
- https://github.com/Jalen-Brunson/ComfyUI-H3-Character-Sheets
- https://github.com/QwenLM/Qwen-Image-Layered
- https://docs.comfy.org/manager/install
- https://docs.comfy.org/development/comfyui-server/startup-flags
