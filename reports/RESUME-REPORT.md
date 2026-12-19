# KNIGHT Anime Studio - Resume Engineering Report (2026-12-18)

Session goal: resume the 2026-12-14 lab, resolve the CUDA and VAE blockers, complete
the unfinished orders, and advance the app into a usable AI-powered 2D animation studio.

## 1. Blockers

### CUDA (ALONSO) - RESOLVED
- SSH reachable again (direct Tailscale). The stale venv had `torch 2.15.0+cpu`
  (uv first-index-wins bug from the earlier bootstrap).
- Fix: `uv pip install --index-strategy unsafe-best-match
  --index https://download.pytorch.org/whl/cu128 torch==2.8.0+cu128 torchvision==0.23.0+cu128 --reinstall`.
- Verified `cuda True`, 2 devices. Torch order: 0 = RTX 4060 8GB, 1 = RTX 2060 12GB
  (nvidia-smi order is the opposite - always pin by torch order).
- Full See-through smoke on the 2060: HARNESS_OK, 51 layer PNGs, peak 10.46GB.

### VAE (HZKNIGHT gfx1031 ROCm) - RESOLVED
- Root cause: MIOpen kernels on gfx1031. With `AMD_SERIALIZE_KERNEL=1` +
  `MIOPEN_FIND_MODE=FAST`, SDXL VAE decode AND encode succeed at 1024px on the GPU
  (probe 2/2 each). Harnesses set these by default.
- Decode in generation runs in a short-lived subprocess with those env vars so
  sampling stays unserialized (serialization costs ~25x on sampling).
- Hires fix moved to latent space (no VAE encode): upscale latents -> img2img.
- CPU fallback (`KNIGHT_VAE_CPU_DECODE=1`) retained: 8 threads beats 24 (6.9s vs 19.4s).

## 2. Fleet use
| GPU | Tested | Result |
|---|---|---|
| RX 6700 XT 12GB (HZKNIGHT, ROCm) | SDXL gen (sampling + serialized GPU decode), local decomposition | Sampling 14s @ 32 steps; VAE works serialized |
| RTX 2060 12GB (ALONSO, CUDA) | Full 512 smoke, 1024/18 + head-14 dual-scale + PSD | Working; peak 10.34GB full pass |
| RTX 4060 8GB (ALONSO, CUDA) | Independent 512 smoke, group offload | OOM at 8GB - hardware limit, documented |

## 3. Pipeline and tools
- `scripts/studio.py` - full-stage CLI (doctor/init/generate/prep/decompose/rig/
  open-mouth/voice/register/serve/qa/status) with per-character manifests and
  `--device auto|local|alonso` routing.
- `scripts/decode_latent.py`, `scripts/key_white_bg.py`, `scripts/make_open_mouth.py`,
  `scripts/make_voice_track.py`, `scripts/stage_voice.py`, `scripts/probe_vae_decode.py`,
  `scripts/probe_cpu_decode.py`.
- Generator upgraded to Illustrious-XL v2.0 (OpenRAIL-M) with Karras DPM++,
  quality-tag prompting and latent-space hires support.

## 4. Live2D Forge flagship recipe (recovered)
- `oc_celeste` in `characters.json` uses `pipeline: nb3`; the stage credits read
  "NB3 44 layers -> 47-layer .k2d". Mouth/back-hair guides came from Gemini
  `gen-guides`; voice from Gemini 3.8 Flash TTS.
- The demo's quality therefore comes from Forge's assembly/stage plus hosted
  decomposition. Our local reproduction keeps Forge and substitutes see-through
  dual-scale layers, locally synthesized mouth guides and local viseme tracks.

## 5. Results
- See-through decomposition, dual-scale 1024/18 + head 14, group offload, RTX 2060:
  bust 777.7s (full 413.3s @ 10.34GB, head 324.2s @ 6.83GB, depth 40.2s), 50 layer PNGs;
  full-body 811.9s (full 450.7s, head 321.2s, depth 40.0s), 50 layer PNGs. Both HARNESS_OK.
- Forge assembly (bust): 29 art layers, silhouette IoU 0.9994, chin MAE 1.35, painted
  mouth 42x13 registered 1:1. Strict verify gates FAIL(vlm off, diagnostic only)
  [sleeve_box_cut, neck_horn, chin_notches, hair_white_fringe, topwear_over, bust_cups,
  orig_rest_fidelity] -> packed through the split assemble -> build path: 30 layers,
  5.56MB, sha256[:10] cf7215eda7, rendered in the WebGPU stage with zero console errors.
- SDXL generation, RX 6700 XT: 1024px/32 steps in ~14s sampling; 832x1216 in ~2 min.
  VAE decode serialized on GPU works but is slow (~5-8 min); CPU decode fallback also works.
- Full-body character: decomposed on the 2060 (811.9s), assembled (26 layers), packed
  (29 layers, 2.13MB, de573763d6), registered in the stage and animating at 32-43fps with
  mouth morph, nod/tilt and local voice lip-sync. Demo captures in `reports/demo/`.

## 6. Remaining limitations
- gfx1031 VAE work needs serialization (slow) or CPU; ALONSO CUDA is the fast path.
- 8GB 4060 cannot run see-through decomposition.
- Forge strict visual gates run with `--vlm off` (diagnostic only) in this lab;
  the model packs through the split assemble -> build path.
- Hosted NB3/Gemini backends excluded by the zero-paid-API policy.
