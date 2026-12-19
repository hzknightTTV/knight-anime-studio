# Image-generation router (free-only)

> Note (end of 2026-12-19 session): the RX 6700 XT was taken out of service by the owner,
> so the `comfyui` provider reports `offline` until that host is used again. Everything
> else in this document still applies.

`scripts/image_router.py` routes image jobs across every legitimate free provider
available to the lab and picks one automatically from quality, capabilities,
latency, availability and remaining free quota. The policy mirrors HYDRA MAX /
`config/model-routing.json` in `knight-infrastructure`: **no paid inference and no
paid fallback** - a provider without a verified free tier is never eligible.

## Providers (live state 2026-12-19)

| id | kind | status | capabilities | notes |
|---|---|---|---|---|
| `comfyui` | local | available | txt2img, pose, hires, img2img | Illustrious XL v2.0 on the RX 6700 XT; pose ControlNet (`xinsir-openpose-sdxl`) + latent hires; fp16-fix VAE; PyTorch SDPA attention |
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

## NATS / distributed fabric

Heavy jobs can be dispatched to fleet workers over NATS instead of running locally:

```powershell
# server config carries a token; nats_jobs reads NATS_URL / NATS_TOKEN from the env
& $py_nats scripts\nats_jobs.py submit --cmd "decompose knight_operator --profile balanced --device alonso --psd"
& $py_nats scripts\nats_jobs.py worker --once        # on any host with the lab checkout
& $py_nats scripts\nats_jobs.py results --count 1
```

Verified 2026-12-19: submit -> worker executed `status` (rc=0) -> result delivered.
