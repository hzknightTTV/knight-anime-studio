# KNIGHT ANIME STUDIO — Distributed Compute Notes (verified 2026-12-14)

## Worker inventory (capability manifests, Syncthing-synced)

| Worker | CPU | RAM | GPUs | Network | Notes |
|---|---|---|---|---|---|
| HZKNIGHT | i9-14900F 24c/32t | 32GB | RX 6700 XT 12GB (ROCm gfx1031) | Tailscale 100.100.107.71 | This lab's host; Forge + See-through FP16 |
| ALONSO | i7-14700F 20c/28t | 31.9GB | RTX 2060 12GB + RTX 4060 8GB (CUDA) | Tailscale 100.70.231.35 | Manifest 2026-12-13: 2060 12061MiB free, 4060 6187MiB free, both 0% util at collection |
| LILLith (linux) | — | — | — (systemd service host) | 100.97.151.100, direct-active | KNIGHT-OS/MNEMOSYNE tunnels terminate here via ALONSO forwards |

ALONSO source: `KNIGHT-Network/Shared/manifests/ALONSO-capabilities.json` (generated 2026-12-13,
collected read-only via SSH inventory: nvidia-smi/CIM/tailscale/listeners, nothing started/stopped).
ALONSO Windows account is literally `1` (`C:\Users\1\...`); SSH verified working 2026-12-13 as
`1@100.70.231.35`. OpenCode worker installed on ALONSO (task KNIGHT-OpenCodeWorker,
100.70.231.35:4096, poc-workspace `C:\Users\1\knight-poc-workspace`).

## Live re-probe status (2026-12-14)
- `ssh hzknight@alonso` → Permission denied (wrong username; correct user is `1`).
- `ssh 1@alonso` → Connection reset by peer on port 22 (all attempts). sshd/firewall/session state
  on ALONSO presumably changed since 2026-12-13 (gaming/session protection or service stopped).
  NOT retried further — respect active sessions. Refresh path: Alonso re-runs
  `Manifest/Collect-Capabilities.ps1` (read-only) → Syncthing syncs to Shared/manifests/, or
  re-authorizes SSH key (`SSH/Register-PeerKey.ps1`) when idle. No workaround attempted.

## Routing design (aggregate 32GB ≠ single 32GB GPU)
- Each GPU is an independent worker slot; jobs pinned per-GPU, never striped across cards
  unless the framework natively supports device-map sharding (diffusers device_map /
  ComfyUI multi-GPU nodes), and then only for inference, benchmarked first.
- Capability classes:
  - CUDA-required training (kohya LoRA on SDXL derivatives): RTX 2060 12GB primary
    (~11.5GB peak at dim32, Adafactor, cached latents — community-measured class), RTX 4060 8GB
    fallback at dim 16 (official guidance: dim 4-8 at 8GB; OOM-prone).
  - ROCm inference (Forge stage QA, See-through FP16, SDXL/Animagine gen): RX 6700 XT.
  - CUDA inference (See-through BF16 upstream, Qwen GGUF, future 3D stacks
    StdGEN/SkinTokens/UniRig/Hunyuan3D/TRELLIS): ALONSO 2060/4060 by VRAM.
  - CPU-only (Forge CLI prep/build/verify, PSD assembly): either host, whoever is idle.
- Scheduling: existing Jobs pattern (`KNIGHT-Network/Jobs/<id>/run-remote.ps1`: ssh mkdir → scp
  job → ssh run → scp outputs) + Syncthing Shared/manifests refresh. Fleet registry
  (`knight-fleet-optimizer/fleet_resource_manager.py`) is the future broker; 2D lab does not
  modify it in this phase.
- Session protection: inventory-only probes; heavy jobs announced via Shared/jobs/<id>/STATUS.md;
  never preempt gaming/streaming on either machine.

## Character Creator Lab — phased plan (research-backed)
0. Canonical character on HZKNIGHT (Animagine XL 4.0 FP16; OpenRAIL++-M license-cleanest).
   NoobAI-XL is FAIPL + commercial prohibition — excluded from any publishable path.
   Illustrious v2.0 (OpenRAIL-M) viable; v0.1 FAIPL restricts monetized derivatives.
1. No-training variations: IP-Adapter Plus-Face (identity) + DWPose ControlNet (pose) +
   masked inpaint/IP-Adapter outfit swaps + img2img denoise 0.35-0.55 recolors.
2. Rig template once (Forge See-through decomposition at balanced/quality). RGB-only outfit
   repaints reuse the rig untouched; silhouette-changing variants re-decompose affected layers
   only (partial rebuild), face-proportion changes re-decompose face layers.
3. Identity LoRA on ALONSO RTX 2060 (kohya sd-scripts, UNet-only, dim32/alpha16, lr 1e-4,
   15-30+ captioned images, ~1-1.5h class). 4060 = validation/backup. 6700 XT ROCm training
   EXPERIMENTAL only (fp16, no bitsandbytes/8-bit optimizers, SDPA quirks) — never critical path.
4. Variant production: LoRA txt2img identity + inpaint outfits + Forge partial/full rebuild
   per silhouette rule → animated avatar export (.k2d). Human artistic approval preserved;
   nothing auto-published into Mech Onslaught.
