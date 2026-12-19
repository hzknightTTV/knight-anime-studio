# Cloud image endpoints - free generation and editing (live-tested 2026-12-19)

Subagent task: discover and live-test free cloud image-generation and image-EDITING
endpoints, using existing HYDRA credentials where they exist. No GPU jobs. Latencies
and HTTP facts were measured from this machine on 2026-12-19; Cloudflare figures are
quoted from official docs with their page dates and marked as such, and my arithmetic
on their published rates is labelled as calculated. Scores are my subjective
single-sample ratings after opening each image.

## Result

- **Keyless generation works today on 2 families:** Pollinations Classic (sana) and
  public Hugging Face Spaces (FLUX.1-schnell, Kolors).
- **Keyless EDITING works** on the public FLUX.1-Kontext-Dev Space (img2img +
  instruction edits via Gradio).
- **AI Horde** is reachable but its anonymous pool is saturated (HTTP 429,
  808/500 anonymous requests). It needs a free account key for priority.
- **Cloudflare Workers AI is the best unblock** - verified 2026-12-19: 10,000 free
  neurons/day shared by all models, and Klein 4B is a cheap reference-edit model - but it
  is **BLOCKED here**: no `CLOUDFLARE_API_TOKEN` / `CLOUDFLARE_ACCOUNT_ID`. The adapter and
  the quota guard are implemented in `scripts/cloud_image.py`.
- **Everything else is BLOCKED** in this environment: no credential exists for
  HF Inference, OpenRouter, Pollinations gen/edit or Zhipu, and NVIDIA's image
  endpoint has been retired even though a key authenticates.
- **HF Spaces have a small anonymous GPU quota**: after ~50 s of GPU use the same
  Spaces started refusing instantly with `event: error / data: null`.

## Scoreboard

| Endpoint | Auth needed (name only) | Free limits | Measured latency | t2i score | Edit score | Verdict |
|---|---|---|---|---|---|---|
| Pollinations Classic `image.pollinations.ai/prompt/{p}` | none (optional `POLLINATIONS_API_KEY`) | 1 image / 45 s / IP; output fits 768x768 area; model `sana` only | 5.8 s cold, 0.7 s cache hit | 7.5/10 | n/a - kontext returns 403 "isn't part of the Classic API" | **WORKING** |
| HF Space `black-forest-labs/FLUX.1-schnell` (`/infer`) | none | shared ZeroGPU queue; anonymous quota (~50 s GPU) | 3.9 s | 8.5/10 | - | **WORKING** (quota-limited) |
| HF Space `black-forest-labs/FLUX.1-Kontext-Dev` (`/lambda` + `/infer`) | none | shared ZeroGPU queue | 33.8 s edit (35.9 s incl. upload) | - | 8/10 | **WORKING** (quota-limited) |
| HF Space `Kwai-Kolors/Kolors` (`/infer`) | none | shared ZeroGPU queue | 7.1 s | 8.5/10 | - | **WORKING** (quota-limited) |
| AI Horde anonymous | optional `AIHORDE_API_KEY` | no daily cap; anonymous = lowest priority | 429 in ~0.5 s | - | - | **BLOCKED** - anonymous pool saturated (808/500) |
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | 10,000 neurons/day shared, resets 00:00 UTC; t2i 720 rpm; Klein 4B ~104 neurons per 1024x1024 image (~95/day), ~109.6 per edit with one input (~91/day) | not tested | - | - | **BLOCKED** - no credential; adapter + quota guard implemented |
| NVIDIA NIM | `NVIDIA_API_KEY`, `NGC_API_KEY` (the present `KNIGHT_VOICE_CLOUD_KEY` authenticates) | developer trial credits | - | - | - | **BLOCKED** - image endpoint retired 2026-12-06 (HTTP 410); catalog has no image model |
| HF Inference Providers | `HF_TOKEN` | free monthly credits retired | - | - | - | **BLOCKED** - no credential |
| OpenRouter (image models) | `OPENROUTER_API_KEY` | `:free` ids, 20 rpm / 50 rpd | - | - | - | **BLOCKED** - no credential |
| Pollinations gen API (flux, kontext edits) | `POLLINATIONS_API_KEY` | Quest pollen; 20 rpm / 2,000 rpd account-wide | keyless cached read only | - | - | **BLOCKED** - no credential |
| Zhipu BigModel CogView-3-Flash | `ZHIPUAI_API_KEY` | free image model per 2026 research | not tested | - | - | **BLOCKED** - no credential |

## What worked - measured details

### 1. Pollinations Classic (txt2img, keyless)
- `GET https://image.pollinations.ai/prompt/<prompt>?width=768&height=768&seed=42&nologo=true`
- HTTP 200, `image/jpeg`, 84,337 bytes, **768x768**. First request 5.8 s; an identical
  prompt+seed later returned the cached bytes in 0.7 s.
- `/models` returns `["sana"]` - the keyless Classic API is sana-only in 2026. Asking for
  `model=kontext` gives HTTP 403: *"kontext isn't part of the Classic API."*
- Honest quality note: well-composed painterly fox in a snowy forest, correct anatomy,
  soft depth of field. A **pollinations.ai watermark logo is burned in bottom-right even
  with `nologo=true`**. 768x768 is the hard cap.
- Evidence: `outputs/cloud/pollinations/t2i_42.jpg`

### 2. HF Space FLUX.1-schnell (txt2img, keyless)
- `POST /gradio_api/call/infer` then `GET /gradio_api/call/infer/<event_id>` on
  `black-forest-labs-flux-1-schnell.hf.space`.
- 3.9 s end-to-end, 768x768 WEBP (width/height are free parameters).
- Quality: sharpest of the three t2i results - detailed forest, good fur, but it
  hallucinated a fake signature/watermark text in the bottom-left corner.
- Evidence: `outputs/cloud/hfspaces/schnell_t2i.png`

### 3. HF Space FLUX.1-Kontext-Dev (EDIT, keyless)
- Upload via `POST /gradio_api/upload`, preprocess via `/lambda`, edit via `/infer`
  with `[image, prompt, seed, randomize, guidance, steps]`.
- 33.8 s for the edit (35.9 s including upload + preprocess), 1024x1024 WEBP.
- Quality: replaced the flat background with a sunset city skyline while preserving the
  character's pose and silhouette. Honest defects: hair edges show fringing/dark rim
  artifacts. This is the only keyless instruction-editing endpoint found.
- Evidence: `outputs/cloud/hfspaces/kontext_edit.png`

### 4. HF Space Kolors (txt2img, keyless)
- 7.1 s, 768x768 WEBP. Quality: crisp close-up fox with strong brush texture and clean
  background. Optional IP-adapter reference image is exposed by the Space.
- Evidence: `outputs/cloud/hfspaces/kolors_t2i.webp`

### Quota finding for HF Spaces
The first ~4 requests succeeded, then all three Spaces began returning
`event: error / data: null` within ~1 s. ~50 s of GPU had been consumed, which matches
an anonymous ZeroGPU quota or per-IP rate limit rather than a code change - the same
payloads succeeded minutes earlier. It resets on HF's schedule; an `HF_TOKEN` (absent
here) would raise the limit. FLUX.2-dev failed anonymously from the start (same error
event), so it is not in the registry.

## Blocked endpoints - and what unlocks them

Existing HYDRA credentials: the secret store
(`KNIGHT-INFRA-WT-Main/data/hydra/state/secrets.json`) is empty, and the only relevant
process env var is `KNIGHT_VOICE_CLOUD_KEY`. It **does authenticate** against
`https://integrate.api.nvidia.com/v1/models` (HTTP 200, 33 text/embedding models
listed), but there is no image model in that catalog and
`https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell` returns
**HTTP 410 - retired 2026-12-06**. So NVIDIA image generation is blocked by
retirement, not by the credential.

| Provider | Env var that unlocks it | Notes |
|---|---|---|
| Cloudflare Workers AI | `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` | best free quota: 10k neurons/day, adapter + quota guard now in `scripts/cloud_image.py` (facts below) |
| HF Inference | `HF_TOKEN` | also raises HF Spaces quota |
| OpenRouter | `OPENROUTER_API_KEY` | `:free` model ids only |
| Pollinations gen + edits | `POLLINATIONS_API_KEY` | unlocks flux/kontext and `/v1/images/edits` |
| Zhipu CogView-3-Flash | `ZHIPUAI_API_KEY` | free image model, OpenAI-compatible base |
| AI Horde priority | `AIHORDE_API_KEY` | free account key, raises queue priority |

Never commit values - put them in the HYDRA secret store or the process environment.

**No existing HYDRA credential unlocks a blocked image endpoint today.** The only
present credential (`KNIGHT_VOICE_CLOUD_KEY`) works on NVIDIA's text API, where no
image model exists, and the secret store is empty - so every row above needs a new key.

## Cloudflare Workers AI - verified facts (checked 2026-12-19)

Sources (official Cloudflare docs, fetched 2026-12-19):

| Fact | Value | Source (page date) |
|---|---|---|
| Free daily allowance | **10,000 Neurons/day** on both Workers Free and Workers Paid; shared by every Workers AI model; resets **00:00 UTC** | [pricing page](https://developers.cloudflare.com/workers-ai/platform/pricing/) (updated 2026-12-14) |
| Overage | Workers Paid only: $0.011 per 1,000 Neurons | same |
| Rate limit, Text-to-Image | **720 requests/minute** per task type (`@cf/runwayml/stable-diffusion-v1-5-img2img`: 1500 rpm) | [limits page](https://developers.cloudflare.com/workers-ai/platform/limits/) (updated 2026-12-11) |
| Image models in catalog, Dec 2026 | `@cf/black-forest-labs/flux-1-schnell`, `flux-2-dev`, `flux-2-klein-4b`, `flux-2-klein-9b`, `@cf/leonardo/lucid-origin`, `@cf/leonardo/phoenix-1.0` | [models catalog](https://developers.cloudflare.com/workers-ai/models/) |
| On the free allocation? | All image models draw from the same 10,000-neuron pool. No image model appears on the "requires a paid billing method" list (that list names only text models, checked 2026-12-19). | pricing page |
| Klein 4B image input | **Yes - generation AND editing in one model**: up to 4 input images named `input_image_0`..`input_image_3`, all input images must be **smaller than 512x512**, fixed 4 steps, multipart form data, output `result.image` base64 | [changelog 2026-01-15](https://developers.cloudflare.com/changelog/post/2026-01-15-flux-2-klein-4b-workers-ai/), [model page](https://developers.cloudflare.com/workers-ai/models/flux-2-klein-4b/) |
| Klein 4B parameters | `prompt` (required), `input_image_0..3`, `guidance`, `width` (256-1920, default 1024), `height` (256-1920, default 768), `seed` | changelog |
| FLUX.1 schnell parameters | JSON body; `prompt`, `steps` (max 8, default 4), `seed`; output `result.image` base64 | [model page](https://developers.cloudflare.com/workers-ai/models/flux-1-schnell/) |

Per-model Neuron rates (official) and calculated examples - the arithmetic is mine,
from the published rates, not measured spend:

| Model | Official rate | Example call | Neurons | Free calls/day |
|---|---|---|---|---|
| FLUX.1 schnell | 4.80/tile + 9.60/step | 1024x1024, 4 steps | 57.6 | ~173 |
| FLUX.2 Klein 4B | 5.37/input tile + 26.05/output tile | 1024x1024 t2i | 104.2 | ~95 |
| FLUX.2 Klein 4B | same | 1024x1024 + 1 reference | 109.57 | ~91 |
| FLUX.2 Klein 4B | same | 512x512 t2i | 26.05 | ~383 |
| FLUX.2 Klein 9B | 1,363.64 first MP + 181.82/next MP + 181.82/input MP | 1024x1024 | 1,363.64 | ~7 |
| FLUX.2 dev | 18.75/input tile/step + 37.50/output tile/step | 1024x1024, 25 steps | 3,750 | ~2.6 |
| Leonardo lucid-origin | 636/tile + 12/step | rate only (default steps not documented here) | - | - |
| Leonardo phoenix-1.0 | 530/tile + 10/step | rate only | - | - |

Caveats, stated honestly: Cloudflare does not document how an image is rounded into
512x512 tiles; the client assumes `ceil(width/512) * ceil(height/512)` (1024x1024 = 4
tiles), the interpretation used by independent write-ups. Workers AI responses carry
**no neuron usage field** (the dashboard is the only usage view), so every local number
is an estimate, never a measurement.

## Quota-aware routing design

Priority is free-first, then cheapest documented cost, then keyless fallbacks. "Cost
signal" is what the router can know before spending: the documented neuron formula for
Cloudflare, and rate-limit/queue state for the keyless providers.

### (a) Text-to-image

| Rank | Provider / model | Cost signal | Notes |
|---|---|---|---|
| 1 | Cloudflare `flux-1-schnell` | 57.6 neurons per 1024x1024 @ 4 steps (~173/day) | cheapest per image; needs `CLOUDFLARE_API_TOKEN` + `CLOUDFLARE_ACCOUNT_ID` |
| 2 | Cloudflare `flux-2-klein-4b` | 104.2 neurons per 1024x1024 (~95/day) | better quality for ~2x cost |
| 3 | Pollinations Classic | no neurons; 1 image/45 s per IP, 768 cap | keyless today; `sana` only |
| 4 | HF Space FLUX.1-schnell | no neurons; anonymous ZeroGPU quota | keyless today, quota ran out after ~50 s GPU |
| 5 | HF Space Kolors | no neurons; anonymous ZeroGPU quota | keyless today |
| 6 | AI Horde | queue position | anonymous pool saturated (429); `AIHORDE_API_KEY` raises priority |

### (b) Reference-based refinement / edit

| Rank | Provider / model | Cost signal | Notes |
|---|---|---|---|
| 1 | Cloudflare `flux-2-klein-4b` | 26.05/output tile + 5.37/input tile: 109.57 per 1024x1024 edit with one reference (~91/day) | prefers this model in `cloud_image.py`; inputs auto-resized below 512x512; up to 4 references |
| 2 | HF Space FLUX.1-Kontext-Dev | anonymous ZeroGPU quota | keyless today, 33.8 s/edit; quota exhausted after ~50 s GPU |
| 3 | Pollinations `/v1/images/edits` (kontext-pro) | Quest pollen; 20 rpm / 2,000 rpd | needs `POLLINATIONS_API_KEY` |
| 4 | AI Horde img2img | queue position | needs `AIHORDE_API_KEY` while the anonymous pool is saturated |
| 5 | Cloudflare `flux-2-klein-9b` / `flux-2-dev` | 1,363.64/MP; 37.50 per output tile/step | only when quality justifies 10x+ the cost |

### (c) High-res

| Rank | Provider / model | Cost signal | Notes |
|---|---|---|---|
| 1 | Cloudflare `flux-2-klein-4b` | 26.05 per output tile: 1920x1920 = 16 tiles = 416.8 neurons (~24/day) | width/height 256-1920 documented; tile rounding is an assumption |
| 2 | Cloudflare `flux-2-klein-9b` | 1,363.64 first MP + 181.82/next MP | per-megapixel pricing suits >1 MP |
| 3 | HF Space FLUX.1-Kontext-Dev | free, 1024x1024 native | cannot exceed 1024 |
| 4 | Pollinations Classic | free, hard 768x768 cap | cannot exceed 768 |

Guard behaviour in `scripts/cloud_image.py`: before each Cloudflare call it estimates the
cost, reads `outputs/cloud/quota.json` (reset on UTC date change) and refuses when the
estimate would push the day past the local budget (default 9,000 of 10,000, leaving
headroom). After the call it appends an entry with the estimate and `api_usage: null`,
because the API reports no neuron usage; `unknown` stays `true`. If a response ever
carries usage metadata (checked fields/headers: `neurons`, `neuron_usage`,
`usage.neurons`, `cf-ai-neurons`, `cf-ai-usage`), it is recorded as `api_usage` and
`unknown` becomes `false`.

Required env var names to unlock: `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`
(Cloudflare); `HF_TOKEN` (HF Inference + higher Spaces quota); `POLLINATIONS_API_KEY`;
`AIHORDE_API_KEY`; `OPENROUTER_API_KEY`; `ZHIPUAI_API_KEY`; `NVIDIA_API_KEY` or
`NGC_API_KEY` (NVIDIA - image endpoint retired regardless).

## Client

`scripts/cloud_image.py` (stdlib + requests + PIL, no torch) wraps the working
endpoints:

```
python scripts/cloud_image.py list
python scripts/cloud_image.py models --provider cloudflare
python scripts/cloud_image.py test --provider pollinations,hf-schnell,hf-kontext,hf-kolors
python scripts/cloud_image.py generate --provider pollinations --prompt "red fox"
python scripts/cloud_image.py edit --provider hf-kontext --image outputs/studio/knight_operator_v4/rgba.png --prompt "sunset background"
```

Cloudflare (once the two env vars exist):

```
python scripts/cloud_image.py generate --provider cloudflare --model flux-2-klein-4b --prompt "red fox" --width 1024 --height 1024
python scripts/cloud_image.py edit --provider cloudflare --image outputs/studio/knight_operator_v4/rgba.png --prompt "sunset background" --width 1024 --height 1024
```

It resolves credentials by env-var NAME only, saves real decoded images under
`outputs/cloud/<provider>/` (gitignored), rejects non-image responses instead of
claiming success, and appends every run to `outputs/cloud/bench.jsonl`.

## Technical section - reproduce and verify

Measured command lines (PowerShell, from `D:\ChatGPT-Work\knight\knight-2d-lab`):

```
python scripts/cloud_image.py test --provider pollinations,hf-schnell,hf-kontext,hf-kolors --max-wait 180
python scripts/cloud_image.py test --provider ai_horde --max-wait 120
python scripts/cloud_image.py edit --provider pollinations --image outputs/studio/knight_operator_v4/rgba.png --prompt "sunset background"
```

Observed HTTP facts:

| Request | Status | Body |
|---|---|---|
| `GET image.pollinations.ai/prompt/...` (sana) | 200 | image/jpeg 768x768 |
| `GET image.pollinations.ai/models` | 200 | `["sana"]` |
| `GET image.pollinations.ai/` | 402 | Payment Required |
| `GET .../prompt/...?model=kontext&image=...` | 403 | kontext isn't part of the Classic API |
| `GET gen.pollinations.ai/image/a cat?model=flux.1-schnell` (no key) | 200 | cached image only; new prompts need a key |
| `POST aihorde.net/api/v2/generate/async` (anon) | 429 | Too many anonymous requests (808/500) |
| `GET aihorde.net/api/v2/status/heartbeat` (with apikey + Client-Agent) | 200 | `{"message":"OK","version":"6.0.3","queue":0,...}` |
| `GET integrate.api.nvidia.com/v1/models` (KNIGHT_VOICE_CLOUD_KEY) | 200 | 33 models, none image |
| `POST ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell` | 410 | endpoint end-of-life 2026-12-06 |
| `POST api.cloudflare.com/.../ai/run/@cf/...` | not called | no `CLOUDFLARE_API_TOKEN` / `CLOUDFLARE_ACCOUNT_ID`; the client reports `BLOCKED: needs ...` |

Quota-guard verification (offline, not a live call): with a simulated ledger at 8,950
estimated neurons, a 104.2-neuron call is refused against the 9,000 budget and a
40-neuron call is allowed; the throwaway ledger was deleted afterwards.

Artifacts: `outputs/cloud/{pollinations,hfspaces,nvidia,horde}/` and the ledger
`outputs/cloud/bench.jsonl`. The repo has unrelated uncommitted work from other
sessions; nothing was committed or pushed.
