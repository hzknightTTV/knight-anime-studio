# ALONSO CUDA validation job — KNIGHT ANIME STUDIO (drop-in for Shared/jobs)

Status: PREPARED on HZKNIGHT 2026-12-14. SSH to ALONSO currently resets (port 22);
this job spec is the no-SSH delivery path via Syncthing Shared. Run only when ALONSO
is idle (no gaming/streaming/coding session active). Read-only inventory first.

## Goal
Validate upstream See-through decomposition on ALONSO RTX 2060 12GB (CUDA) as the
parallel/fallback backend while HZKNIGHT RX 6700 XT ROCm decode faults are diagnosed.

## Steps (worker on ALONSO)
1. Inventory: `nvidia-smi` (both GPUs), `python --version`, free disk on C:/D:.
   Refresh manifest: run `KNIGHT-Network/Manifest/Collect-Capabilities.ps1`, file syncs back.
2. Isolated env (never touch system Python): Python 3.12 venv `knight-anime-studio\env-cuda`:
   `pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128`
   then See-through inference stack (diffusers==0.37.0, transformers==5.0.0, accelerate,
   safetensors, einops, omegaconf, kornia==0.8.2, psd-tools[composite], opencv-python-headless,
   scikit-image, scipy, huggingface_hub, timm, pycocotools, matplotlib, pandas, scikit-learn).
3. Clone pinned sources: see-through @fc4440d, live2d-forge @5981d04 (depth 1).
   Apply `scripts/patch_seethrough_fp16.py` from the synced lab (FP16 + tiling + per-frame decode).
4. Smoke (upstream sample): harness equivalent —
   `python scripts/run_decompose.py --input <see-through>/common/assets/test_image.png
    --char-id smoke --out-full outputs/smoke_cuda/full --skip-head
    --resolution 512 --steps 8 --depth-resolution 512 --depth-steps 1
    --metrics-out outputs/smoke_cuda/metrics.json`
   Record: success/fail, layer PNG count, peak VRAM (harness metrics), wall time.
5. If smoke passes: repeat BF16 unpatched? No — patched FP16 is the lab standard now.
   Balanced next: 1024 res, 18 steps, head steps 14 (dual-scale, needs harness head pass),
   then report metrics. Do NOT auto-start long jobs without a fresh idle check.
6. Report back: drop `STATUS.md` + metrics.json into this folder (Syncthing syncs to HZKNIGHT).

## Routing note
RTX 2060 12GB = CUDA decomposition + future LoRA training primary.
RTX 4060 8GB = inference/validation secondary. Aggregate 20GB is TWO independent
12GB/8GB workers — never assume one fused 20GB device.

## Execution (payload already synced in scripts/)
No SSH needed if sshd is throttling: on ALONSO, from this folder run ONCE when idle:
  powershell -ExecutionPolicy Bypass -File .\scripts\alonso-launcher.ps1
It creates C:\Users\1\knight-anime-studio, installs CUDA torch + stack in an isolated
venv, clones see-through @fc4440d, applies the FP16 patch, and runs the 512px smoke on
the RTX 4060 (group offload). Progress: knight-anime-studio\bootstrap.log.
HZKNIGHT will collect outputs\smoke_cuda4060\metrics.json from this folder.
