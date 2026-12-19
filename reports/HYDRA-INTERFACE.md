# HYDRA <-> Anime Studio interface

Date: 2026-12-19. Purpose: keep one owner per concern while two development
sessions run in parallel. HYDRA owns shared-resource scheduling; Anime Studio
consumes it and owns character production.

## Ownership

| Concern | Owner | Where |
|---|---|---|
| Fleet GPU inventory + provider registry + routing policy | HYDRA | `D:\ChatGPT-Work\KNIGHT-INFRA-WT-Main\config\hydra\` |
| GPU ranking / heartbeat for dispatch | HYDRA (`gpu_scheduler.py` in the lab is the consumer-side client) | `scripts/gpu_scheduler.py` -> `config/hydra/gpu-inventory.json` |
| Secrets / provider credentials | HYDRA secret store (never in repos) | `data/hydra/state/secrets.json` |
| Decomposition worker + job queue | Anime Studio | ALONSO `C:\Users\1\knight-anime-studio`, job dir `studio\_worker\jobs` |
| Character pipeline (prep, decompose, rig, register, QA) | Anime Studio | `scripts/studio.py`, `outputs/studio/<id>` |
| NATS backbone | KNIGHT infrastructure | `nats://<host>:4222`, token in per-machine `.knight/nats.token` |

## What Anime Studio consumes from HYDRA

1. **GPU inventory** - `gpu_scheduler.merge_inventory()` reads
   `config/hydra/gpu-inventory.json` and merges it with live probes
   (ComfyUI `/system_stats`, `nvidia-smi` over SSH). `studio.py decompose
   --device auto` ranks through `gpu_scheduler.rank_devices()` and then applies
   the owner policy (see below). `--dry-run` prints the decision without
   running anything.
2. **Provider registry + quota metadata** - `config/hydra/providers.json` holds
   each provider's `authEnv` (names only) and, as of 2026-12-19, Cloudflare
   Workers AI's verified `neuronQuota` (10,000/day, shared, 00:00 UTC reset,
   no usage field in API responses) and `imageModels` (Klein 4B preferred for
   editing, reference images < 512x512). `scripts/cloud_image.py` reads the
   same facts for its quota guard (`outputs/cloud/quota.json`).
3. **Heartbeat** - `gpu_scheduler.write_heartbeat()` writes the fleet snapshot
   HYDRA's dispatch loop can read; no second scheduler is built in the lab.

## Hard owner policy (enforced in `studio.py`)

- The local **RX 6700 XT is reserved** for interactive/other work: automatic
  decomposition dispatch never selects it; only an explicit
  `--device local` may.
- Heavy decomposition runs on **ALONSO RTX 2060 12 GB**; the **RTX 4060 8 GB**
  only takes workloads whose measured peak fits (< 8 GB: head pass, depth,
  refinement) - a full pass reserves ~12 GB and is vetoed by total VRAM.
- Mixed ROCm + CUDA in one process is impossible: the fleet is one process per
  GPU/host, coordinated through the queue (NATS + job dir), not tensor
  parallelism.

## Job fabric

```
HYDRA / PROMETHEUS
   |  NATS  knight.anime.decompose.jobs
   v
nats_bridge.py (ALONSO)  -->  studio\_worker\jobs\<id>.job.json
                                   |
                                   v
                     run_decompose.py --serve  (Windows scheduled task)
                                   |
                                   v
                          <id>.result.json
                                   |
nats_bridge.py  --NATS-->  knight.anime.decompose.results
```

- The worker is launched by the scheduled task `KnightDecomposeWorker`, so its
  lifetime does not depend on an open SSH session (measured failure mode:
  `Start-Process` children die with the session).
- `scripts/nats_bridge.py submit --spec job.json --wait` is the client side.
- The filesystem job dir remains the durable queue; NATS is the transport.

## Change protocol

- HYDRA config changes are additive and validated (`python -c "json.load(...)"`).
- Anime Studio never edits HYDRA's routing policy; it reads it.
- Any measurement that changes the policy (e.g. a new VRAM peak) is recorded in
  `reports/ITERATIONS.md` here first, then raised to HYDRA.
