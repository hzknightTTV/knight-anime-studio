# Monday hardware integration plan - local RTX 2060 on HZKNIGHT

Status: **planned, not installed.** Nothing in this repository assumes the card
exists, and no hardware-dependent configuration was changed. This document is
the resume plan for once the card is physically installed and verified.

## Current compute

| Machine | GPU | Role |
|---|---|---|
| HZKNIGHT (local) | AMD RX 6700 XT 12 GB (gfx1031, ROCm) | ComfyUI, SR, diffusion polishing, interactive work. **See-through decomposition stays off it** (owner policy). |
| ALONSO (`1@100.70.231.35`) | RTX 2060 12 GB + RTX 4060 8 GB (CUDA 12.8) | heavy See-through decomposition, head pass, CUDA diffusion. Connectivity recovered 2026-12-20. |

Expected Monday: an **RTX 2060 12 GB** is added to HZKNIGHT alongside the RX
6700 XT.

## Non-negotiable constraints

1. **One process per GPU.** PyTorch is built either for ROCm or CUDA; a single
   process cannot use both cards. The local fleet becomes two environments and
   two services, not one fused device.
2. **Do not put See-through decomposition on the RX 6700 XT.** A local 2060 is a
   legitimate decomposition target; the AMD card is not.
3. **ALONSO stays part of the fleet.** Its connectivity and worker setup are
   preserved; the local card adds capacity, it does not replace the remote one.
4. **No premature configuration.** `gpu_scheduler`, HYDRA inventory and ComfyUI
   ports change only after the card is physically verified.

## Verification and integration steps

### A. Physical and driver check (user present)
1. Card seated, power connected, monitor/display path unchanged or verified.
2. `nvidia-smi` shows the RTX 2060, its driver and CUDA version; the AMD driver
   still reports the RX 6700 XT.
3. Record the PCIe link width/gen and idle temperature in the hardware doc.
4. Do not upgrade either driver unless the user asks.

### B. CUDA environment
1. Create a local CUDA env (e.g. `env-cuda-local`) with the **same torch family
   as ALONSO** (`torch 2.8.0+cu128`, `torchvision 0.23.0+cu128`) for parity,
   using `uv` and the existing wheel cache.
2. Run `python scripts/probe_torch.py` in that env. Expect one CUDA device
   (RTX 2060), fp16 GEMM working, and no visibility of the AMD card.
3. Record the torch device index; on a mixed machine never assume index order.

### C. ComfyUI
1. Keep the existing ROCm instance on `:8188` for the RX 6700 XT.
2. Start a second CUDA instance from the same `comfy-src` checkout on `:8189`
   with `CUDA_VISIBLE_DEVICES` pinned to the 2060 and **separate**
   input/output/temp directories (`--input-directory`, `--output-directory`,
   `--temp-directory`) while sharing the read-only model paths.
3. Verify both instances answer `/system_stats` and report the correct device.
4. Add the second URL to `workflows/pipeline_registry.json` only after both are
   verified.

### D. Scheduler, HYDRA and DIFFUSION FORGE
1. Extend `gpu_discovery`/`gpu_scheduler` with a `local-nvidia` device
   (12 GB) when `nvidia-smi` is present; keep `local-amd` separate.
2. Add `local-nvidia` to HYDRA's `gpu-inventory.json` with its provider and
   capabilities. Leases remain per machine (`local-amd`, `local-nvidia`,
   ALONSO).
3. Owner policy update: full decomposition may run on the local 2060; the RX
   6700 XT remains excluded from See-through. Other compatible workloads may
   still use AMD through the scheduler.
4. DIFFUSION FORGE needs no new weights: the shared model storage on `G:` is
   already visible to both envs.

### E. Decomposition worker
1. Start a local persistent worker on the 2060
   (`run_decompose.py --serve`, `CUDA_VISIBLE_DEVICES` pinned), via a scheduled
   task so it survives sessions.
2. Measure one controlled decomposition (same character/profile) locally and
   compare wall time, peak VRAM and layer output against the ALONSO 2060 run
   (Claymore front: 509.1 s, peak 10.34 GB).
3. Only if it passes, change `--device auto` to prefer the local 2060 for full
   passes and ALONSO for overflow.

### F. Validation gates
- `python -m pytest scripts -q` (full regression suite) after any config edit.
- ComfyUI DreamShaper 6-step smoke on both devices; compare time.
- One decomposition smoke with the visual gate and `k2d-live` QA.
- HYDRA `lease` status and a single leased job; no rival GPU process.

### G. Documentation
Record measured numbers in `reports/ITERATIONS.md`, `reports/HYDRA-INTERFACE.md`
and this file; update the registry stage fields from `documented_only` to
executed once the measurements exist.

## Rollback

If the card misbehaves (driver conflict, thermals, OOM), stop the CUDA
ComfyUI instance and local worker and keep ALONSO as the heavy-GPU path. No
production data depends on the new card.
