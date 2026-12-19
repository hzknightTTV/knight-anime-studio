# RX 6700 XT local-AI research - digested for KNIGHT Anime Studio

Source: <https://github.com/markb-1/rx6700xt-local-ai> (MIT). Measured by that author
on Windows 11; our host is HZKNIGHT, **Windows 10 Pro 22H2 (build 19045)**, RX 6700 XT
(RDNA2, `gfx1031`), i9-14900F, 32GB RAM.

Only findings that change something in this lab are kept. No new research campaign
was run; the entries below are either the source's measurements or our own local
verification.

## Windows 10 compatibility

The source repo measured on Windows 11; nothing in its stack is Windows-11-only.
Verified locally on Windows 10 22H2:

- `torch 2.9.1+rocm7.13.0` sees the 6700 XT as `gfx1031`, 12272 MB, fp16 GEMM works.
- ComfyUI 0.38-style checkout runs SDXL generations on this stack (32 s for
  832x1216, 28 steps, Illustrious XL v2.0).
- `sd-cli` Vulkan backend enumerates `Vulkan0 AMD Radeon RX 6700 XT`, warp 32,
  `matrix cores: none` (expected for RDNA2).

Conclusion: **compatible in practice on Windows 10 22H2**. Re-check AMD's official
support matrix before any driver or wheel upgrade; do not assume Windows 11
documentation applies silently.

## What the source measured, and what we do with it

| Topic | Source finding | KNIGHT action |
|---|---|---|
| Vulkan buffer limit | AMD's Windows Vulkan driver caps a single buffer at 2 GiB. Above ~768x768 SD's attention matrix (2.6 GB) and VAE im2col tensor (2.7 GB) cross it and sd.cpp silently runs them on CPU (290 s vs 25 s). Fixes: `--diffusion-fa --vae-conv-direct` (6.6x) or `GGML_VK_FORCE_MAX_BUFFER_SIZE=3221225472` + `GGML_VK_FORCE_MAX_ALLOCATION_SIZE` (10.7x). | Implemented in `scripts/sdcpp.py` (`--buffer-cap auto/on/off`, FA and direct-VAE policies). Local A/B at 832x1216 SDXL, 6 steps, FA+direct-VAE already on: **177.7 s without the cap vs 173.5 s with it** - no gain, because FA+direct-VAE already avoid the oversized tensors. VAE decode did improve (4.14 s -> 2.63 s). The env var is redundant when FA+VDC are on; keep it for as-shipped configs. |
| Flash attention | Loss on Vulkan (40% slower at 512), win on ROCm/HIP (+24% at 512, +54% at 768). | `sdcpp.py`: flash off on Vulkan below 768, on for ROCm, on for Vulkan >= 768. |
| Direct VAE convolution | Vulkan high-res fix; a trap on ROCm (decode 1.6 s -> 17.9 s). | `sdcpp.py`: only Vulkan and only >= 768. |
| Persistent model loading | Weights stay resident per process (`sd-server`; whisper pays the load once). | `sdcpp.py serve` launches `sd-server --weight-residency-ttl -1`; ComfyUI already keeps models resident between prompts. |
| ROCm gfx1031 on Windows | AMD ROCm 7.14 Pillow wheels + `gfx1031` kernel package give working HIP without the HIP SDK or a driver change. PyTorch 2.9.1+rocm7.13.0: fp16 GEMM 21.1 TFLOPS (80% of card peak), bf16 only 6.0 (no bf16 hardware), ComfyUI 2x sd.cpp-HIP. | Already our environment: `env-comfy` has exactly torch 2.9.1+rocm7.13.0, amd-torch-device-gfx1031 2.9.1+rocm7.13.0, torchvision 0.24.0+rocm7.13.0, amd-torchvision-device-gfx1031 0.24.0+rocm7.13.0. **Nothing reinstalled.** Pins preserved in `constraints/rocm-gfx1031.txt`. |
| ComfyUI attention | On ROCm, ComfyUI's default attention beat `--use-pytorch-cross-attention` (23% faster at 512, 2x at 768). `--fp16-vae` is a free win. | Launcher defaults to sub-quadratic attention (`--use-quad-cross-attention` is the sub-quadratic option in this build), `--fp16-vae`, split-cross retained as fallback. Startup log confirmed: "Using sub quadratic optimization for attention". |
| Precision | RDNA2 has no bf16 matrix hardware. | Prefer fp16; no bf16 flags. |

## Not adopted

- llama.cpp / whisper.cpp numbers (LLM and ASR, not this studio). The whisper
  Vulkan finding is noted for voice work: large-v3 is 4.2x faster on GPU than CPU
  once loaded.
- Linux `HSA_OVERRIDE_GFX_VERSION=10.3.0` paths: Windows ROCm works natively here.

## Current backend policy (2026-12-19)

1. **ComfyUI on ROCm** - primary image generation/refinement engine (32 s at
   832x1216 vs 218 s on sd.cpp Vulkan).
2. **sd.cpp Vulkan** - compatibility fallback only; tuned with `scripts/sdcpp.py`.
3. **ALONSO RTX 2060 (CUDA)** - decomposition/benchmark worker; `local_cuda`
   provider auto-enables when a CUDA runtime is discovered on HZKNIGHT.
