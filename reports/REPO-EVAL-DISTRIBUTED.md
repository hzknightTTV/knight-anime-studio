# REPO-EVAL - robertvoy/ComfyUI-Distributed

Date: 2026-12-19. Scope: evaluate `https://github.com/robertvoy/ComfyUI-Distributed`
for the KNIGHT Anime Studio multi-GPU setup (hzknight RX 6700 XT ROCm + ALONSO
RTX 2060 12 GB / RTX 4060 8 GB CUDA), and integrate what is useful - without
running GPU jobs or starting/stopping servers.

Evaluated checkout: `ca25988` (merge PR #114), version 1.7.2, Apache-2.0.
Clone: `C:\Users\hzknight\AppData\Local\Temp\repo-eval\ComfyUI-Distributed`.

Context read first: `reports/SPEEDUP-SEETHROUGH.md`, `reports/SPEEDUP-COMFY.md`,
`scripts/gpu_scheduler.py`, `scripts/comfy_client.py`,
`D:\ChatGPT-Work\KNIGHT-INFRA-WT-Main\config\hydra\gpu-inventory.json`.

---

## Verdict up front

**Adoptable for ComfyUI-hosted work, not for the See-through decomposition.**

- It distributes **whole ComfyUI workflow executions** across ComfyUI instances
  (one workflow per worker, results collected on the master). It does **not**
  split one diffusion pass across GPUs and does not pool VRAM.
- The heavy job in this lab - the See-through LayerDiff decomposition
  (`scripts/run_decompose.py` -> `seethrough-src`, diffusers in
  `env-seethrough`) - is **not a ComfyUI workflow**, so this extension cannot
  distribute it. That path keeps the existing dispatcher: `gpu_scheduler.py` for
  placement + the ALONSO warm worker + `comfy_client.py` for the local ComfyUI.
- For the ComfyUI-hosted work (regional face refinement, upscales), it adds a
  real master/worker queue across the fleet, with an HTTP API
  (`POST /distributed/queue`) that accepts an explicit worker list - which is
  exactly where `gpu_scheduler.rank_devices()` can enforce the GPU policy.
- Mixed ROCm + CUDA is **fine across instances** (each ComfyUI process has its
  own torch build; the extension talks HTTP/WebSocket between them). It is not
  tensor-parallel, so no shared torch build is needed.
- Two sibling repos were evaluated too (section 8): neither is better for us -
  the "MixedGPUs" fork has no mixed-vendor code and is an older snapshot, and
  the JS dispatcher is a client-side router, not a ComfyUI extension.
- Blocker for fleet use today: ALONSO has no ComfyUI install
  (`C:\Users\1\knight-anime-studio` holds `env-cuda`, `seethrough-src`,
  `scripts`, `studio`, `outputs` - no `comfy-src`), so remote workers cannot
  join until ComfyUI + the Illustrious checkpoint + this node are installed
  there.

---

## 1. What the repo actually distributes

Evidence: `README.md`, `docs/worker-setup-guides.md`,
`docs/comfyui-distributed-api.md`, `api/orchestration/*.py`,
`nodes/v3.py`, `workers/process/*.py`.

- **Workflow-level fan-out.** The master ComfyUI orchestrates; each worker is a
  separate ComfyUI instance that executes a *pruned full copy* of the workflow
  (`api/orchestration/prompt_transform.py:334` `prune_prompt_for_worker`) with
  its own seed / per-worker values (`Distributed Seed`, `Distributed Value`).
- **Result collection.** `Distributed Collector` on the master waits for
  worker results posted to `POST /distributed/job_complete`
  (`api/worker_routes.py`, `nodes/collector.py`).
- **Queue sharding / load balancing.** `Distributed Collector` with
  `load_balance=true` routes each queued run to one free participant
  (`docs/comfyui-distributed-api.md:25`). The image-list nodes
  (`Distributed Image List Start/End`) turn an image list into one job per
  image, scheduled to the next free worker.
- **Intra-workflow parallelism only for Ultimate SD Upscale tiles**
  (`UltimateSDUpscaleDistributed`, `upscale/`).
- **No model placement / layer splitting.** FAQ: "Does it combine VRAM of
  multiple GPUs? No." "Does it speed up the generation of a single image? No."
- Worker types: local (extra GPUs on the same box, launched as child ComfyUI
  processes), remote (separate ComfyUI over the network), cloud (tunnel),
  serverless (Runpod endpoints - `serverless_bridge/`, out of scope).

This is a **job dispatcher for independent ComfyUI workflows**, i.e. exactly a
"one queue, many workers" topology - not a model-parallel engine.

## 2. Requirements

| Item | Evidence | Our side |
|---|---|---|
| ComfyUI with `comfy_api.v0_0_2` (no V1 fallback) | `__init__.py:2`, `docs/v3-migration.md:3-5` | comfy-src is 0.49.0 and ships `comfy_api/v0_0_2` (`comfy-src/comfy_api/version_list.py`) - OK |
| Python 3.11+ | `asyncio.timeout` in `api/orchestration/dispatch.py:58` | env-comfy 3.12.12, ALONSO env-cuda 3.12.16 - OK |
| aiohttp, psutil, torch | imports in `utils/network.py`, `utils/process.py` | already ComfyUI deps - OK |
| Own pip deps | `pyproject.toml` `dependencies = []` | none to install |
| NVIDIA GPUs | `README.md:60` | Not strictly enforced in code: remote workers only need a reachable ComfyUI; `torch.cuda` calls work on ROCm. `nvidia-smi` is only probed when `CUDA_VISIBLE_DEVICES` is set (`api/worker_routes.py:256-293`) |
| Windows | `workers/process/launch_builder.py:70-89`, `lifecycle.py` tasklist/kill logic | Both hosts are Windows - OK |

Install size: ~3 MB, 260 files (152 vendored after excluding `.git`, `tests/`,
`web/tests`, `conftest.py` per upstream `.comfyignore`). Web UI is plain JS - no
build step.

## 3. Compatibility with our setup

**Two ComfyUI instances / headless workers - yes, that is the design.**
A worker is a normal ComfyUI started with `--listen --enable-cors-header`
(`docs/worker-setup-guides.md:50-58`); no browser or UI session is needed.
The master can run **orchestrator-only** (`master_delegate_only`), in which case
its prompt keeps only the Collector and downstream nodes
(`api/orchestration/prompt_transform.py:402` `prepare_delegate_master_prompt`) -
the master GPU does no diffusion work. That matches the policy "RX 6700 XT must
stay free from heavy decomposition".

**Same torch build on all workers - not required.** Every instance is its own
process with its own torch build; the master ROCm instance only exchanges HTTP
JSON, WebSocket messages and PNG/tensor payloads with CUDA workers. A shared
torch build would only matter for true tensor-parallel, which this project does
not do. The one place a single torch build matters is local workers on one box
(`workers/process/lifecycle.py:174` sets `CUDA_VISIBLE_DEVICES` for the child) -
on hzknight there is only one GPU so there are no local workers; on ALONSO both
GPUs share the CUDA env.

**ROCm specifics.** `torch.cuda.*` is the HIP device under ROCm, so the master's
device detection works. Local-worker `CUDA_VISIBLE_DEVICES` pinning is a CUDA
convention; on a multi-GPU ROCm box use `HIP_VISIBLE_DEVICES`/`ROCR_VISIBLE_DEVICES`
instead - not needed here (single AMD GPU).

**Master reachability.** Workers must reach the master for
`/distributed/job_complete`, so the master must listen on the Tailscale
interface (`--listen`), not only 127.0.0.1 as `scripts/comfy_client.py:78`
does today. That is a launch-flag change for a future restart, not a code
change to ComfyUI.

**Worker prerequisites.** Each worker needs the same models and custom nodes as
the workflow it executes (docs, `worker-setup-guides.md:129-134`). ALONSO has no
ComfyUI today, so this is a real installation cost before any ALONSO worker
can join.

**Import context.** The package reads `server.PromptServer.instance` at import
time (`utils/async_helpers.py:57`, `nodes/collector.py:22`), so it only imports
inside a ComfyUI process (normal for custom nodes). Verified below with a
minimal PromptServer stub, no server and no GPU.

## 4. Install and verification (done this session)

- Vendored (new files only, existing comfy-src files untouched):
  `comfy-src/custom_nodes/knight_distributed/` - 152 files, upstream v1.7.2 at
  `ca25988`, LICENSE included.
- The running ComfyUI process is untouched: custom nodes are only scanned at
  startup, so the folder takes effect at the next restart.
- Import check with `env-comfy\Scripts\python.exe` 3.12.12 in CPU mode
  (`sys.argv --cpu`, `CUDA_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`/
  `ROCR_VISIBLE_DEVICES` empty, stubbed `PromptServer.instance`, no listener):
  see section 4.1.

### 4.1 Import result

`IMPORT-OK WEB_DIRECTORY= ./web nodes= 12`

Node IDs registered: `AudioBatchDivider`, `DistributedCollector`,
`DistributedEmptyImage`, `DistributedImageListEnd`,
`DistributedImageListGetValue`, `DistributedImageListStart`,
`DistributedModelName`, `DistributedSeed`, `DistributedValue`,
`DistributedWorkerSink`, `ImageBatchDivider`, `UltimateSDUpscaleDistributed`.

Caveats, stated honestly: this proves the package imports and its V3 schemas
build against ComfyUI 0.49.0's `comfy_api.v0_0_2`. It does not prove execution:
no workflow was run, no worker was connected, and the ComfyUI server was not
started. Full acceptance needs the next approved ComfyUI restart.

Import side effect: loading the package creates its own runtime config
`gpu_config.json` in the node directory (`CloudflareTunnelManager.__init__`
normalizes tunnel state and persists it, `utils/cloudflare/tunnel.py:68-122`).
It writes nothing outside that directory; the file and the `__pycache__` dirs
were removed after verification, leaving 152 pristine upstream files.

## 5. Topology it enables for Anime Studio

One master queue on hzknight, workers on ALONSO; the master is orchestrator-only
for heavy batches so the RX 6700 XT stays free, and `gpu_scheduler.py` decides
which workers a job may use by mapping its ranked GPUs to worker IDs.

```mermaid
flowchart LR
  subgraph HZ["hzknight - RX 6700 XT 12GB (ROCm 7.13)"]
    M["ComfyUI master :8188<br/>orchestrator-only for heavy jobs<br/>participates for interactive/light jobs"]
    Q["/distributed/queue<br/>one queue"]
    S["gpu_scheduler.py<br/>probe_fleet + rank_devices"]
  end
  subgraph AL["ALONSO - 1@100.70.231.35 (CUDA)"]
    W1["worker alonso-2060 :8188<br/>RTX 2060 12GB<br/>decomposition / full pass"]
    W2["worker alonso-4060 :8189<br/>RTX 4060 8GB<br/>head pass / depth / refine"]
  end
  subgraph LAB["Anime Studio scripts"]
    C["comfy_client.py"]
    D["run_decompose.py warm worker<br/>(not ComfyUI - separate path)"]
  end
  S -- "enabled_worker_ids<br/>(policy filter)" --> Q
  C --> Q
  Q -- "dispatch pruned workflow" --> W1
  Q -- "dispatch pruned workflow" --> W2
  W1 -- "POST /distributed/job_complete" --> M
  W2 -- "POST /distributed/job_complete" --> M
  D -- "ssh job.json / pull results" --> W1
```

Notes:
- The `run_decompose.py` warm worker is drawn to show it stays the right path
  for the See-through decomposition; it is not a ComfyUI worker and cannot be
  scheduled by this extension.
- Worker IDs are master-side config; `gpu_scheduler` knows GPUs, so a thin
  mapping (node+device -> worker id) is the only glue needed.

## 6. What a real multi-GPU benchmark would measure

Nothing below was run (no GPU jobs this session). A meaningful benchmark:

| Metric | How | Why it matters |
|---|---|---|
| Throughput (jobs/hour) at N workers | 8 identical refine jobs on 1 vs 2 vs 3 participants | fan-out scaling; the only thing this extension improves |
| Single-job latency | one job, 1 vs N workers | should stay flat - proves it does not slow a job down |
| Scaling efficiency | speedup / N | worker imbalance (2060 vs 4060 vs 6700 XT) shows up here |
| Transfer overhead | per-job PNG round trip over Tailscale; compare `job_complete` time to GPU time | results and inputs cross the network |
| Queue wait vs GPU busy | ComfyUI logs per worker | detects idle gaps from dispatch |
| VRAM peak per worker | 8 GB 4060 is the constraint for SDXL refine | which workflows fit |
| Quality parity | same seed/prompt, compare outputs across workers | different GPUs can differ in numerics |
| Decomposition wall time | sequential 821.7 s baseline vs full(2060) || head(4060) pipelined, 2-3 repeats | +/-9% noise means one run proves nothing |

For the decomposition path the benchmark of record is already defined in
`reports/SPEEDUP-SEETHROUGH.md` (#14: concurrent full+head on ALONSO, up to
1.6x, gated by quality checks).

## 7. Minimal custom dispatcher (the alternative, for decomposition)

Because the extension cannot dispatch the diffusers decomposition, the minimal
dispatcher for that path is preferred and is mostly already built:

1. `gpu_scheduler.probe_fleet()` + `rank_devices({"vram_gb": 10, "prefer": ["alonso"]})`
   decides placement; a job that would rank the RX 6700 XT first is re-queued.
2. The ALONSO warm worker (`run_decompose.py --serve`, submitted by
   `studio.py:193`) already accepts job JSON and returns artifacts - it is the
   queue's execution endpoint on the 2060.
3. `comfy_client.py` remains the local ComfyUI endpoint for refinement.
4. Missing piece: a queue that can submit the **full pass to the 2060 and the
   head pass to the 4060 concurrently** (speculative head crop from the input
   matte, per `SPEEDUP-SEETHROUGH.md` #14) and merges results.

That reuses the probed scheduler, the warm worker and the ComfyUI API with no
new dependencies.

## 8. Sibling repos evaluated

Both were cloned `--depth 1` into the same temp dir and read the same way.
Neither changes the verdict or the topology.

### 8.1 HexerPsy/ComfyUI-Distributed-MixedGPUs

Checkout: `dd55ff7`, version **1.4.1**, 130 files - an older fork of robertvoy's
project (`README.md` is upstream's, unchanged; `distributed.py` is the V1
entrypoint; `__init__.py` registers `NODE_CLASS_MAPPINGS`, no
`comfy_api.v0_0_2`).

**"MixedGPUs" is not backed by code.** A grep for
`mixed|HIP_VISIBLE|ROCR_VISIBLE|rocm|ROCm|amd|AMD|gfx` across the whole checkout
finds only `cloudflared-*-amd64` binary names. The local-worker launcher still
sets `CUDA_VISIBLE_DEVICES` (`workers/process/lifecycle.py:33`) and the README
still requires "Multiple NVIDIA GPUs". What mixed AMD/NVIDIA support exists is
the same as upstream: separate instances, each with its own torch build.

- Mixed AMD/NVIDIA: only via independent instances (nothing added).
- Windows: same Windows process code as the older upstream snapshot.
- ComfyUI 0.49.0: V1 node registration still loads, but this predates the V3
  API migration, the image-list queue and the serverless work - no tests
  against 0.49.0.
- ALONSO two CUDA GPUs: the local-worker mechanism exists (as upstream).
- **Verdict: not adoptable.** It is a strictly older snapshot; upstream
  robertvoy main is newer, V3-native and has the HTTP API we integrate.

### 8.2 davemanster/comfyui-multi-gpu-dispatch

Checkout: one 475-line file `comfyui-dispatch.js` (MIT), examples, README. No
Python, no ComfyUI custom node - nothing to install into `comfy-src`.

It is a browser/Node client library: you declare named ComfyUI servers, map
workflow types to servers, submit API-format prompts to `/prompt`, poll
`/history`, extract outputs from `/view`. `runParallel()` is
`Promise.allSettled` over `run()` - there is no persistent queue, no retry, no
scheduling beyond `getServerLoad()` in-flight counters. Extras: result caching
(exact or Levenshtein <= 3), a fluent `WorkflowBuilder`, `/view` URL
compression.

- Mixed AMD/NVIDIA: agnostic - it only speaks HTTP; each server keeps its own
  torch build.
- Windows: platform-agnostic (browser, or Node 18+).
- ComfyUI version: uses the stable `/prompt`, `/history`, `/view`,
  `/upload/image` endpoints - version-tolerant.
- ALONSO two CUDA GPUs / ROCm+CUDA across hosts: yes, provided the ComfyUI
  instances already exist - it does no process management.
- **Verdict: not an integration target.** Our `scripts/comfy_client.py` +
  `scripts/gpu_scheduler.py` already implement this pattern in Python (route a
  workflow to a chosen ComfyUI, poll history) with GPU policy the JS library
  lacks. The only novel ideas are client-side caching and URL compression,
  neither needed here.

### 8.3 Comparison

| | robertvoy/ComfyUI-Distributed | HexerPsy MixedGPUs | davemanster dispatch |
|---|---|---|---|
| Kind | ComfyUI custom node (V3) | ComfyUI custom node (V1 fork) | JS client library |
| Version | 1.7.2 | 1.4.1 | n/a |
| Dispatch model | master/worker workflow fan-out, image-list queue, USDU tiles | same, older | static type -> server route |
| Mixed AMD/NVIDIA | separate instances only | no code for it | agnostic |
| Windows | yes | yes | yes (browser/Node) |
| ComfyUI 0.49.0 | `comfy_api.v0_0_2` present | V1 registration | stable HTTP API |
| Two CUDA GPUs on ALONSO | yes (local worker or two instances) | yes (older) | yes if two instances run |
| ROCm+CUDA across hosts | yes | yes | yes |
| For KNIGHT | **adopt** (installed) | reject | reject |

