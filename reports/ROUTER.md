# Image-generation router (free-only)

> Note (2026-12-19): the RX 6700 XT is back in service and ComfyUI on ROCm is the
> primary image engine. `sd.cpp` Vulkan is the compatibility fallback, and a
> `local_cuda` provider auto-enables when an NVIDIA card + CUDA runtime appear.

`scripts/image_router.py` routes image jobs across every legitimate free provider
available to the lab and picks one automatically from quality, capabilities,
latency, availability and remaining free quota. The policy mirrors HYDRA MAX /
`config/model-routing.json` in `knight-infrastructure`: **no paid inference and no
paid fallback** - a provider without a verified free tier is never eligible.

## Providers (live state 2026-12-19)

| id | kind | status | capabilities | notes |
|---|---|---|---|---|
| `comfyui` | local | available | txt2img, pose, hires, img2img | Illustrious XL v2.0 on the RX 6700 XT; pose ControlNet (`xinsir-openpose-sdxl`) + latent hires; fp16-fix VAE; sub-quadratic attention (split-cross fallback); `--fp16-vae` |
| `sdcpp_vulkan` | local | available | txt2img, img2img, sdxl | stable-diffusion.cpp on the 6700 XT via `scripts/sdcpp.py`; Vulkan buffer-cap/flash-attention/direct-VAE workarounds applied automatically; compatibility fallback |
| `local_cuda` | local | hardware_missing | txt2img, img2img, sdxl | Auto-discovered NVIDIA worker (the incoming RTX 2060 on HZKNIGHT). Shows `runtime_missing` when the card is present but no CUDA torch env exists, `available` once one does - no config edit needed |
| `illustrious` | local | available | txt2img | direct diffusers fallback when the ComfyUI server is down |
| `ai_horde` | cloud-free | quota-dependent | txt2img, img2img, controlnet | anonymous key `0000000000`; the anonymous pool can be saturated (HTTP 429) - the router records a 30 min cooldown |
| `cloudflare` | cloud-free | credentials_missing | txt2img | Workers AI free daily neurons; needs `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` |
| `nvidia_nim` | cloud-free | credentials_missing | txt2img | needs `NVIDIA_API_KEY` (not present in this environment) |
| `huggingface` | cloud-free | credentials_missing | txt2img | needs `HF_TOKEN` for the Inference API |

`python scripts/image_router.py providers` prints the live matrix. A provider whose
credentials are missing is reported as `credentials_missing` and skipped - never
silently replaced by a paid path.

## Commands

```powershell
$py = env-seethrough\Scripts\python.exe
& $py scripts\image_router.py providers
& $py scripts\image_router.py select --capabilities txt2img,pose,hires
& $py scripts\image_router.py generate --prompt "..." --pose outputs\pose_standing.png --out outputs\router\c1.png
& $py scripts\image_router.py candidates --prompt "..." --n 4 --dir outputs\router\batch --workers 2
& $py scripts\image_router.py bench
```

`candidates` fans out across worker threads (ComfyUI queues them; Horde runs them
concurrently); each run appends to the benchmark ledger
`outputs/router/bench.jsonl` (provider, ok, seconds, resolution, seed, pose/reference
flags). `bench` aggregates it.

## Scoring

`score = 0.50*quality + 0.20*(1-latency) + 0.15*quota + 0.15*reliability`

- quality: configured per provider in `studio/router_config.json` (a curation
  rating, not a measured metric - benchmarks in the ledger are measured).
- latency: configured estimate in seconds.
- quota: 1.0 for local compute, remaining fraction for metered free tiers.
- reliability: measured success rate from the ledger (0.6 prior when unmeasured).

Weights live in the tracked config and can be changed without code edits.

## Hardware profiles (HYDRA)

`studio/router_config.json` carries two separate profiles - AMD ROCm and NVIDIA
CUDA are never merged:

- `amd_comfyui_gfx1031` - RX 6700 XT, ROCm 7.13, sub-quadratic attention
  (split fallback), fp16 VAE (fp32 fallback), MIOpen cache preserved, persistent
  ComfyUI with default graph caching.
- `nvidia_cuda` - the incoming RTX 2060 12GB. Enabled automatically when
  `gpu_discovery` finds both the card and a CUDA torch runtime.

`scripts/gpu_discovery.py --write` refreshes `studio/hardware.json` (nvidia-smi,
torch, WMI). Model paths are shared, not duplicated: ComfyUI reads
`G:\LocalLLM\comfy-models` (hardlinks) and `G:\LocalLLM\models\checkpoints` via
`comfy-src/extra_model_paths.yaml`, and the HYDRA-side tools read the same files
through `studio/sdcpp_models.json`.

## NATS / distributed fabric

Heavy jobs can be dispatched to fleet workers over NATS instead of running locally:

```powershell
# server config carries a token; nats_jobs reads NATS_URL / NATS_TOKEN from the env
& $py_nats scripts\nats_jobs.py submit --cmd "decompose knight_operator --profile balanced --device alonso --psd"
& $py_nats scripts\nats_jobs.py worker --once        # on any host with the lab checkout
& $py_nats scripts\nats_jobs.py results --count 1
```

Verified 2026-12-19: submit -> worker executed `status` (rc=0) -> result delivered.
