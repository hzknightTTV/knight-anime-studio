# SDXL creative stack (Base + Refiner + DreamShaper XL Lightning)

Date: 2026-12-19. Constraint: the RX 6700 XT stays out of service; generation compute
runs on ALONSO (RTX 2060 12GB / RTX 4060 8GB, CUDA).

## 1. Checkpoints (official)

| Model | Source | Local cache |
|---|---|---|
| SDXL 1.0 Base | `stabilityai/stable-diffusion-xl-base-1.0` (fp16) | `G:\LocalLLM\huggingface-cache` |
| SDXL 1.0 Refiner | `stabilityai/stable-diffusion-xl-refiner-1.0` | `G:\LocalLLM\huggingface-cache` |
| DreamShaper XL Lightning | `Lykon/dreamshaper-xl-lightning` | `G:\LocalLLM\huggingface-cache` |
| Crystal Clear XL | `ckpt/crystalclear-xl` (6.46GB, OpenRAIL++-M + addendum) | `G:\LocalLLM\huggingface-cache` |
| SDXL fp16-fix VAE | `madebyollin/sdxl-vae-fp16-fix` | `G:\LocalLLM\huggingface-cache` |
| SAM 2 | `facebook/sam2-hiera-large` (1.67GB) | `G:\LocalLLM\huggingface-cache` |
| IP-Adapter (SDXL + image encoder) | `h94/IP-Adapter` | `G:\LocalLLM\huggingface-cache` |
| AnimeSeg | `suzukimain/AnimeSeg` (2.58GB, 12-class part segmentation) | `G:\LocalLLM\huggingface-cache` |
| BiRefNet | `ZhengPeng7/BiRefNet` | `G:\LocalLLM\huggingface-cache` |
| ControlNet OpenPose SDXL | `xinsir/controlnet-openpose-sdxl-1.0` | `G:\LocalLLM\huggingface-cache` |

Licenses: CreativeML OpenRAIL++-M (SDXL), DreamShaper XL is OpenRAIL++-M derivative
(check its model card before redistribution).

## 2. ComfyUI workflows (tracked in workflows/)

| Workflow | Purpose |
|---|---|
| `sdxl_base_refiner_api.json` | 2-stage base (KSamplerAdvanced, 24/30 steps) -> refiner (6 steps) |
| `dreamshaper_lightning_api.json` | 6 steps, cfg 2, dpmpp_sde+karras - fast concept pass |
| `sdxl_lora_api.json` | LoraLoader slot for SDXL LoRAs |
| `sdxl_inpaint_api.json` | VAEEncodeForInpaint from an alpha-masked source |
| `sdxl_hires_img2img_api.json` | pixel-space hires fix (decode -> Lanczos -> encode -> low denoise) |

Model file names expected by ComfyUI (put them under `comfy-src/models/checkpoints/` or
map them via `extra_model_paths.yaml`):
`sd_xl_base_1.0.safetensors`, `sd_xl_refiner_1.0.safetensors`,
`dreamshaper-xl-lightning.safetensors`.

## 3. Router / HYDRA integration

`studio/router_config.json` (`scripts/image_router.py`) holds a model registry with
capabilities, quality priors and artistic strengths per model. Selection is
strength-aware (`--category gothic_horror|dark_fantasy|architecture|environment|
creature|character_concept`): the category strength of the best model on a provider is
added to that provider's score, so routing follows artistic strength, quality, latency
and free-quota availability - not model age.

HYDRA contract: free-only, no paid fallback (same rule as `config/model-routing.json`
in knight-infrastructure). Cloud providers (Cloudflare Workers AI, NVIDIA NIM,
Hugging Face) are registered but gated on credentials present in the environment;
none exist on HZKNIGHT today (HYDRA's own registry documents the same).

## 4. NightCafe recovery

The KNIGHT Art Archive (`D:\ChatGPT-Work\KNIGHT-Art-Archive`) is the NightCafe
collection store, but no export has been imported yet: `imports/_extracted` is empty,
`catalog/catalog.json` does not exist yet, and no NightCafe prompt/seed data was found
in the workspace. Recovery path (from the archive's own README):

1. creator.nightcafe.studio -> My Creations -> Bulk Download (500 per export) and
   Account settings -> Download Your Data.
2. Drop the files into `KNIGHT-Art-Archive/imports/`.
3. `python tools/ingest.py; python tools/catalog.py; python tools/embed.py`
4. Then prompts/seeds/settings are queryable per item and can be replayed here.

## 5. Benchmark (ALONSO RTX 2060, 832x1216, seed 42, 28 steps)

First run - 3 models x 6 categories (`outputs/bench_3model/results.json`,
gallery in `outputs/bench_report/`):

| model | mean s/img | peak VRAM | notes |
|---|---|---|---|
| DreamShaper XL Lightning | 14.6 (warm ~10) | 5.58GB | 6 steps, cfg 2; fastest and visually strongest cathedral |
| Illustrious XL v2.0 | 25.9 | 5.58GB | anime specialist |
| SDXL 1.0 Base+Refiner | 28.5 | 5.58GB | 24 base + 6 refiner steps |

- Peak VRAM is identical across models because CPU offload keeps only one component
  resident (5.58GB UNet bound): under offload, VRAM is not a differentiator - time and
  quality are.
- Category speed winners: DreamShaper Lightning in 5/6 (SDXL won gothic_horror only
  because DreamShaper's first image paid a 38.5s cold-start).
- RAM usage was not recorded (psutil absent on ALONSO) - honest gap.
- Extended run (Crystal Clear XL, Animagine XL4, Pony v6, NoobAI XL, Real Cartoon XL v4
  plus the 5-75% denoise ladder) is running in the background; results land in
  `outputs/bench2` on ALONSO.

FLUX and Qwen-Image-Edit are not feasible on 12GB CUDA (23GB and ~40GB weights); they
are documented, not downloaded.
