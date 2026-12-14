# KNIGHT ANIME STUDIO — Build Record (how this was made)

Local character decomposition, rigging & animation laboratory on HZKNIGHT + ALONSO.
Research/implementation session: 2026-12-14. All processing local; zero paid APIs used
(FORGE `--backend nb3` / hosted VLM intentionally excluded; `--vlm off` everywhere).

## 1. Hardware (live-verified)
- HZKNIGHT: Intel i9-14900F, 32GB RAM, AMD RX 6700 XT 12GB (gfx1031, driver 32.0.21045.29003),
  Windows 10 Pro 19045, Node v24.13.0, Python 3.11.9 system + uv 0.9.29, Chrome/Edge present.
  C: only ~38GB free → all lab installs on D:, models in canonical `G:\LocalLLM\models` /
  `G:\LocalLLM\huggingface-cache`.
- ALONSO (Tailscale 100.70.231.35, direct LAN ~6ms): i7-14700F, 31.9GB RAM,
  RTX 2060 12GB + RTX 4060 8GB, Windows user `1`, Python 3.13.17.
  Source: `KNIGHT-Network/Shared/manifests/ALONSO-capabilities.json` (2026-12-13, read-only SSH inventory).
- Aggregate 32GB VRAM = three independent workers (12+12+8), never one fused device.

## 2. Pinned sources
| Project | Pin | License |
|---|---|---|
| pengx17/live2d-forge | `5981d0426cc4af6451266b1426f61302fc00c9e2` (v0.1.0 release `bbef5ba` has NO windows binary) | MIT |
| AFK-surf/pion toolchain | `075b10fa86721fb678843f6823f3f08596abb56f` (forge `toolchain.toml`) | MIT |
| shitagaki-lab/see-through | `fc4440d` (Merge PR #51) | Apache-2.0 (paper CC BY-NC-SA) |
| LayerDiff model | `layerdifforg/seethroughv0.0.2_layerdiff3d` (HF rev `4477e6ce…`) | model card |
| Marigold depth | `24yearsold/seethroughv0.0.1_marigold` | model card |
| Animagine XL 4.0 | `cagliostrolab/animagine-xl-4.0` (snapshot `2b7c1b39…`, unet fp16 4897MB) | CreativeML OpenRAIL++-M |
| LLVM-MinGW | `20261202-ucrt-x86_64` (clang 23.1.7; upstream tested 20.1.5) | — |

## 3. Phase A — Forge runtime (VERIFIED WORKING)
Forge at this revision is a native Pion CLI — document commands are binary subcommands,
not Node scripts (brief corrections recorded in `reports/research-notes.md`).
```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab\forge-src
# toolchain: scripts/bootstrap-windows.sh (Git Bash, MinGW on PATH) -> pionc+qbe+libpionrt.a (D:\...\toolchain\pion-toolchain)
# build: pionc doctor --json; pionc test   (272 passed, 0 failed)
#        pionc build --release -o live2d-forge.exe
.\live2d-forge.exe fetch-stage-extras        # MediaPipe WASM -> pages_dist/stage/mediapipe (webcam modules present, NOT auto-enabled)
.\live2d-forge.exe site sync                 # PASS
.\live2d-forge.exe site qa                   # PASS: [k2d-live] oc_celeste (WebGPU amd rdna-2, runtime errors=0), Laws 8-15, en-audits PASS
.\live2d-forge.exe site serve 8798           # http://127.0.0.1:8798/stage/
```
Demo bundle manually fetched + hash-verified (same URL `fetch-stage-extras --models` uses):
`https://live2d-forge.pages.dev/stage/oc_celeste.k2d` → `stage/oc_celeste.k2d`,
sha256[:10] = `364eccf292` (matches `stage/manifest.json`). Renders in Chromium WebGPU
(1585×1143 canvas). Voice MP3s 404 (excluded from Git upstream; non-blocking).
Build script preserved: `scripts/build-forge.sh`.

## 4. AMD PyTorch ROCm (gfx1031) — environment verified, VAE decode faults
No official AMD path exists for gfx1031 (Windows matrix: RDNA3/4 only; pytorch.org ROCm = Linux only).
Community-verified TheRock multi-arch wheels used (markb-1/rx6700xt-local-ai):
```powershell
uv venv --python 3.12 D:\ChatGPT-Work\knight\knight-2d-lab\env-seethrough   # CPython 3.12.12 (uv cache redirected to D:)
uv pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ `
  "torch==2.9.1+rocm7.13.0" "amd-torch-device-gfx1031==2.9.1+rocm7.13.0" `
  "torchvision==0.24.0+rocm7.13.0" "amd-torchvision-device-gfx1031==0.24.0+rocm7.13.0"
# + inference stack: diffusers==0.37.0 transformers==5.0.0 accelerate==1.13.0 safetensors==0.7.0
#   einops omegaconf kornia==0.8.2 psd-tools[composite]==1.14.2 opencv-python-headless
#   scikit-image scipy huggingface_hub timm pycocotools matplotlib pandas scikit-learn
```
Probe (`scripts/probe_torch.py`, EVENT-timed): torch 2.9.1+rocm7.13.0, HIP 7.13.99004, device OK.
4096² GEMM FP16 8.39ms (~16 TFLOPS) vs BF16 26.84ms (~5 TFLOPS, emulated) → FP16 mandatory on RDNA2.
Conv/SDPA probes pass standalone (`probe_conv.py`, `probe_conv2.py`, `probe_conv3.py`:
biased/strided/depthwise/channels-last/batch-4 decoder shapes all OK).

## 5. See-through patches (preserved, reproducible via `scripts/patch_seethrough_fp16.py`)
Applied to a local clone (`seethrough-src/`, gitignored; backup `inference_utils.py.bak` kept):
1. Forge-colab FP16 load patch: fp16 `low_cpu_mem_usage`, UNet `channels_last`, text encoders
   dropped after `cache_tag_embeds()` + `empty_cache()`, `release_pipelines()` helper.
   (Upstream hardcodes BF16; RDNA2 BF16 is ~3.2× slower and group-offload crashes — see §6.)
2. `vae.enable_tiling()` after load.
3. Per-frame VAE decode in `modules/layerdiffuse/vae.py` (`latent[i:i+1]` loop; batched decode
   suspected under memory pressure — batch was actually 1 in the v3 path, kept as harmless).
Harness `scripts/run_decompose.py` replicates Forge's dual-scale flow (full → face-anchored
2× head crop → Marigold depth → `further_extr`), sets `torch.backends.cudnn.benchmark=False`
(heuristic MIOpen kernels: sampling 8 steps 6:08 → 1:33 at 512px), measures per-phase
time + peak VRAM, writes `metrics.json`. Patched FP16 is the lab standard on both hosts.

## 6. Decomposition results on HZKNIGHT (all local, seed 42, upstream `test_image.png`)
| Run | Config | Result |
|---|---|---|
| BF16 + group_offload | 512px/8 steps | CRASH VAE-encode conv1 `HIP unspecified launch failure` |
| FP16 + group_offload | 512px/8 | CRASH same encode point |
| FP16 no-offload, autotune on | 512px/8 | Sampling 8/8 OK (6:08), CRASH VAE-decode up-block conv |
| FP16 no-offload + benchmark off + tiling | 512px/8 | Sampling 8/8 OK (1:33), CRASH decode upsampler conv |
| FP16 no-offload + per-frame decode | 512px/8 | CRASH decode resnet conv1 (batch was 1) |
| FP16 + `AMD_SERIALIZE_KERNEL=3` | 512px/4 | Invalid value on this build (only 0/1); run killed by pivot |
SDXL generation (`gen_characters.py`, Animagine, 1024²/28 steps) shows the same pattern:
sampling completes fast (36s serialized-cache run at 1.3s/it), VAE decode faults.
Conclusion: ROCm gfx1031 VAE-decode convolutions fault in-pipeline (memory/autotune context)
while identical standalone convs pass. NOT claimed fixed. AMD research stopped by owner
instruction 2026-12-14; patches/findings preserved here. `forge-src`/`seethrough-src` clones,
toolchains, venvs and outputs remain on HZKNIGHT disk (gitignored, not in this repo).

## 7. ALONSO CUDA track (prepared, execution blocked at stop-time)
- Verified by manifest + one live probe (2026-12-14): SSH `1@100.70.231.35` worked briefly
  (RTX 2060: 100% util, 945MiB free — busy; RTX 4060: 5654MiB free, 5% util), then repeated
  `Connection reset` during userauth (verbose: resets after `service_accept ssh-userauth`,
  server-side; Tailscale pings OK 6ms direct; Tailscale SSH not enabled; OpenCode worker :4096 timeout).
- Payload synced via Syncthing: `KNIGHT-Network/Shared/jobs/knight-anime-studio/` (README-JOB.md +
  `scripts/alonso-bootstrap.ps1`, `alonso-launcher.ps1`, `run_decompose.py`,
  `patch_seethrough_fp16.py`, `gen_characters.py`) — also copied to ALONSO
  `C:\Users\1\knight-anime-studio\scripts\` over SSH before resets resumed.
- Bootstrap (synchronous SSH run reached smoke-start): creates uv venv (py3.12), torch cu128,
  stack, clones see-through@fc4440d, patches, smoke 512px/8 group-offload on RTX 4060 (`CUDA_VISIBLE_DEVICES=1`).
  BUGS FOUND (bootstrap run reached smoke then `BOOTSTRAP_FAILED_NO_METRICS`), fix in script, rerun pending:
  (1) uv first-index-wins: `torch==2.8.0+cu128` step failed (`torch was found on https://pypi.org/simple` —
  uv ignores later indexes for a package unless `--index-strategy unsafe-best-match`); stack step then
  installed `torch 2.15.0+cpu` (`torchcheck cuda False`), smoke died on CPU torch.
  Fix: merged cu128+PyPI indexes (applied) AND use `--index-strategy unsafe-best-match` (or install
  torch from the cu128 index alone first). (2) Detached `Start-Process` launcher died silently (no log)
  → run bootstrap synchronously over SSH, or on-ALONSO when idle:
  `powershell -ExecutionPolicy Bypass -File .\scripts\alonso-bootstrap.ps1`
- Routing design + Creator-Lab phases: `reports/distributed-compute.md`,
  `reports/cuda-validation-job.md`, `reports/research-notes.md`.

## 8. Character generation (Animagine XL 4.0, `scripts/gen_characters.py`)
Prompts (tag-order, seed 42, 1024², 28 steps, CFG 5, FP16 + `madebyollin/sdxl-vae-fp16-fix`):
- `knight_operator`: futuristic female AI operator, long dark hair + scarlet streak, blue eyes,
  graphite/scarlet uniform, headset — full tag string in the script.
- `second_char`: silver-haired male engineer, amber eyes, teal/orange flight jacket.
Status at stop: HZKNIGHT ROCm runs fault at VAE decode (§6); no PNGs yet in `inputs/`.
Generate on ALONSO RTX 4060 (script staged) or retry HZKNIGHT with `AMD_SERIALIZE_KERNEL=1`
(corrected value; run was in flight at stop-time, result unknown).

## 9. Resume checklist (in order)
1. ALONSO (idle check first): rerun fixed bootstrap synchronously; confirm
   `outputs/smoke_cuda4060/metrics.json` + layer PNGs; scp/Syncthing outputs back.
2. Generate both characters (ALONSO 4060 preferred; HZKNIGHT serialized as fallback).
3. Forge prep each (`live2d-forge.exe prep <img> -o clean.png --vlm off`), then balanced
   dual-scale decomposition on ALONSO RTX 2060 (1024px/18 steps, head steps−4, depth 512/1,
   group offload CUDA-native), then Forge rig:
   `live2d-forge.exe run clean.png -o avatar.k2d --backend seethrough --skip-prep
    --seethrough-dir <full> --seethrough-head-dir <head> --vlm off`
   Register via `scripts/register_stage_char.py`, `site sync`, verify at
   `http://127.0.0.1:8798/stage/?char=<id>` + `site qa`.
4. Second character (generalization), Qwen-Image-Layered experiment (ComfyUI GGUF Q3_K_M
   640px — recipe in research-notes; NOT RUN), screenshots/video, benchmark report.
5. Creator Lab (Illustrious-XL-v2.0 first — OpenRAIL-M; Animagine-Opt second; NoobAI
   non-commercial only), identity LoRA training on RTX 2060 (kohya, dim32, ~11.5GB class).

## 10. Layout
`scripts/` harness+patches+bootstrap · `reports/` research/distributed/job notes ·
`inputs|outputs/` generated artifacts (gitignored) · `forge-src/`, `seethrough-src/`,
`toolchain/`, `env-seethrough/` local clones/caches (gitignored, pinned in §2).
Original task prompt: `PROMPT.md`.
