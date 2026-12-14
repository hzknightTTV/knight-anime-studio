# KNIGHT 2D Lab — Research Notes (2026-12-14, HZKNIGHT)

Hardware (live-verified): i9-14900F, 32GB RAM (~12GB free at start), RX 6700 XT 12GB
(driver 32.0.21045.29003), Windows 10 Pro 19045, Node v24.13.0, Python 3.11.9 system +
uv 0.9.29 (3.12.12 available). C: only 38GB free — all lab installs on D:.
GPU dedicated mem at baseline: 4.36GB used (desktop/Studio/fleet idle) — budget accordingly.
WSL2 distro responds (Python 3.12.3, no gcc/node, ~5.9GB RAM cap) — not used as build host.

## Forge (pengx17/live2d-forge @5981d04, MIT)
- CLI is native Pion binary; subcommands fetch-stage-extras/site sync|qa|serve/probe/prep/run/build.
  Task-brief Node scripts (site.mjs/fetch_stage_extras.mjs) do not exist at this revision.
- v0.1.0 release has NO windows-x86_64 binary (darwin/linux only) -> source build required.
  Windows path: LLVM-MinGW + Git Bash bootstrap-windows.sh (pinned Pion 075b10f).
- nb3 backend = paid Gemini API (excluded). seethrough backend = local GPU, $0.
  --vlm auto may attach logged-in codex/claude CLIs -> use --vlm off for local runs.
- Demo: Celeste oc_celeste.k2d from live2d-forge.pages.dev (hash-verified). Stage runs on
  WebGPU (verified natively in in-app Chromium: 1585x1143 canvas, gpu+webgl2 true).
- MediaPipe face-track = self-hosted WASM (fetch to pages_dist/stage/mediapipe).

## See-through (shitagaki-lab/see-through @fc4440d, Apache-2.0)
- Python 3.12, SDXL LayerDiff3D (layerdifforg/seethroughv0.0.2_layerdiff3d) + Marigold depth
  (24yearsold/seethroughv0.0.1_marigold). CLI inference_psd.py: --resolution 1280 default,
  depth 768, steps 30, --group_offload, --save_to_psd, --tblr_split.
- VRAM claims @1280 (dev-reported, CUDA): BF16 12-16GB, group-offload ~10GB, NF4 ~8GB.
- AMD: no official gfx1031 PyTorch support. Community-verified path: TheRock multi-arch
  index torch 2.9.1+rocm7.13.0 + amd-torch-device-gfx1031 (markb-1/rx6700xt-local-ai).
  BF16 emulated (~6 TFLOPS) vs FP16 21.1 TFLOPS -> FP16 variant likely required for speed.
  NF4 needs ROCm 7.14 bitsandbytes (gfx1031 listed at 7.14 only). Group offload sync path
  works on ROCm (slow). ComfyUI plugin jtydhr88/ComfyUI-See-through wraps same pipeline.
- Forge colab runner patches upstream to FP16 + cache_tag_embeds + dual-scale head crop.

## Qwen-Image-Layered (Apache-2.0)
- GGUF Q3_K_M 9.01GB (rev 4bb0a560) + qwen_2.5_vl_7b_fp8_scaled 9.38GB + VAE 254MB.
- Buckets 640/1024, layers+1 latents, 50 steps CFG4. Community-estimated ~8-11GB VRAM @640.
- No semantic layer naming; outputs RGBA, hidden-region reconstruction intended not guaranteed.
- ComfyUI v0.48 + city96 GGUF loader; gfx1031 caveats: uninstall comfy_kitchen (gfx1030-only),
  --disable-async-offload mandatory (rinsei), fp16 not bf16.

## Alternatives
- LangCore Studio: WebGL2 player, code AGPL-3.0, mascot art CC BY-NC-ND (do NOT use art).
- StretchyStudio: mesh editor downstream of decomposition (MIT), no decomposer.
- image2live2d: PSD/ZIP -> .moc3/.inp, flat-image path NVIDIA-only; possible .moc3 exporter later.
