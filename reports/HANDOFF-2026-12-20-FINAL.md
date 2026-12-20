# FINAL HANDOFF - KNIGHT Anime Studio / Project POLISH (2026-12-20)

Repo: `https://github.com/hzknightTTV/knight-anime-studio` (main)
Lab: `D:\ChatGPT-Work\knight\knight-2d-lab`
Integration checkpoint: **`ec1a608`** (pushed). The closeout documentation
commit is the tip (`git log -1`); local `main` and `origin/main` are
synchronized (0 ahead / 0 behind).

## 1. Repository integration status

- Branches: only `main` locally, tracking `origin/main`.
- Worktrees: one (`D:\ChatGPT-Work\knight\knight-2d-lab`).
- Stashes: none. Working tree: clean.
- Concurrent-session work is integrated: commits `90c7687` (multiview SR
  ingestion, mask-guided texture restore, semantic facial layers) and
  `4a58c30` (workflow registry, verified master alignment, Claymore crown
  reconstruction, PSD2Live 4.0.0 MCP integration), plus this session's
  `ad539c6` (semantic hair correction) and `ec1a608` (unified workspace).
- `forge-src/` stays gitignored; its state, patch, archived probes and restore
  script are tracked under `forge/` (verified from a fresh clone).

## 2. Verified capabilities

| Capability | Entry point | Evidence |
|---|---|---|
| Full/partial hair reconstruction, harmonic flow, LIC, deartifact, palette cohesion | `scripts/hair_polish.py` | V6 + Claymore promotions; `hair_polish_test` |
| Read-only hair diagnosis (target, flow quiver, semantic audit) | `hair_polish.py --id <id> --inspect` | registered as `enhance.hair_inspect` |
| Universal component polish (skin/eye/mouth/cloth/hair/generic) | `scripts/component_polish.py` | `component_polish_test` |
| Tiled, alpha-preserving super-resolution | `scripts/super_resolve.py` | RealESRGAN anime 6B, `super_resolve_test` |
| Sequence/model benchmarks | `scripts/polish_bench.py`, `hair_gen_compare.py` | DreamShaper@0.65 selected; SDXL Base+Refiner measured slower |
| Mesh-aware mouth-interior reconstruction | `scripts/mouth_interior.py` | P2L sampled detail 5.56 -> 15.88 |
| Speech verification + viseme matrix | `scripts/speech_verify.py` | V6 aperture corr 0.985 |
| Unified workspace + character library | `scripts/workspace_server.py` :8801 | 9 characters, version previews, rollback |
| Workflow registry (executable) | `workflows/pipeline_registry.json`, `scripts/workflow_registry.py` | 22 stages, 9 recipes, `--check` passes |
| Multiview ingestion + adaptive SR | `scripts/multiview_*.py` | Claymore master 2x, `reports/MULTIVIEW-INGESTION.md` |
| PSD2Live 4.0.0 | MCP server | `reports/PSD2LIVE-EVALUATION.md` |

Regression suite: **211 passed, 5 subtests passed** (`python -m pytest scripts -q`).

## 3. Production recipes

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab

# diagnose then reconstruct one hairstyle
python scripts\hair_polish.py --id claymore --inspect
python scripts\hair_polish.py --id claymore --stage --no-diffusion
python scripts\hair_polish.py --id claymore --stage --mode full-hybrid --max-side 1440 --model dreamshaper-lightning
python scripts\hair_polish.py --id claymore --apply --reuse-staged <staged.k2d>

# component polish
python scripts\component_polish.py --id claymore --stage --layer "full/face.png"

# super-resolution (keeps size, restores detail)
python scripts\super_resolve.py --image <rgba.png> --keep-size --out <out.png> --json

# compare models / denoise strengths on an isolated component
python scripts\hair_gen_compare.py --id claymore --component "後頭部" --models dreamshaper-lightning,sdxl-base-refiner --denoise 0.5,0.65

# unified workspace and library
python scripts\workspace_server.py --port 8801
# http://127.0.0.1:8801/  (library)   http://127.0.0.1:8801/workspace/claymore

# workflow registry
python scripts\workflow_registry.py --check
python scripts\workflow_registry.py --render

# ALONSO (canonical)
ssh -o BatchMode=yes 1@100.70.231.35 "echo OK"
```

## 4. Known defects / unfinished

- Claymore crown: lock duplication and a hard silver hairline remain; needs a
  mask-driven lock split, not more diffusion. Forge still reports
  `hair_white_fringe` and `bust_cups`. `auto_qa` render-space geometry checks
  disagree with the live stage and the rig gate.
- Claymore face-band MAE is 11.86; eye/mouth expression depth is below Celeste.
- V6 face-band baseline is pending human review (the band contains
  deliberately repainted hair); floors pass and face skin A/B diff is 0.002.
- Hair detail after polish is still below the intact donor in places;
  HYDRA-vision semantic QA still flags a flat lower third.
- SDXL Base+Refiner is much slower than DreamShaper Lightning for hair and is
  kept only as an escalation path.
- SUPIR/DiffBIR weights are not installed. Vercel cloud image inference is
  blocked by HTTP 402. Krita is 5.3.5 because Krita 6.x is not available, so
  AI Diffusion is 1.52.1.

## 5. Recommended next priorities

1. Claymore crown lock split + hairline masking; clear Forge hair gates.
2. Celeste-quality facial layers: painted blink, separate pupil/highlight,
   under-jaw, then driver-curve tuning.
3. Reconcile `auto_qa` render-space checks with the 2048 bundle + new layers.
4. Generalize the hair production tool across the fleet (V1-V5) and verify the
   unified workspace on every character.
5. When the local RTX 2060 arrives, follow `reports/HARDWARE-UPGRADE-2026-12-23.md`.

## 6. Monday hardware upgrade

See `reports/HARDWARE-UPGRADE-2026-12-23.md`. Summary: the local RTX 2060 needs a
separate CUDA environment and a second ComfyUI/decomposition process; mixed
ROCm/CUDA in one process is impossible. See-through stays off the RX 6700 XT.
Nothing was configured for it yet; ALONSO remains the verified heavy-GPU path.

## 7. Services and resume instructions

| Service | Endpoint | Start |
|---|---|---|
| ComfyUI (ROCm) | http://127.0.0.1:8188 | `python scripts\comfy_client.py start` |
| Forge stage | http://127.0.0.1:8798/stage/ | `forge-src\live2d-forge.exe site serve 8798` |
| Workspace API | http://127.0.0.1:8801 | `python scripts\workspace_server.py --port 8801` |
| InvokeAI | http://127.0.0.1:9090 | `toolchain\invokeai-venv\Scripts\invokeai-web.exe --root toolchain\invokeai-root` |
| NATS | `nats://127.0.0.1:4222` | existing service; token from the per-machine token file |
| ALONSO | `1@100.70.231.35` | existing OpenSSH identity |

Credentials stay in local restricted files (`toolchain/invokeai-root/`,
`~/.config/opencode/`), never in the repository.

## 8. Checkpoints and recovery

- Git tag `polish-2026-12-20` marks this closeout.
- V6 and Claymore k2d backups remain in `outputs/studio/<id>/`; indices:
  `reports/polish/2026-12-20/RECOVERY.md` and each character manifest.
- Curated comparison evidence: `reports/polish/2026-12-20/`,
  `reports/claymore/2026-12-20/`.
- Forge overlay: `forge/` + `forge/restore_forge.ps1`.

## 9. Documentation map

- `reports/HYBRID-ENGINE.md` - living playbook (hair/material/facial)
- `reports/ITERATIONS.md` - chronological log
- `reports/WORKFLOW.md` - generated registry documentation
- `reports/WORKSPACE-UNIFIED.md` - unified production app
- `reports/CLAYMORE-POLISH-2026-12-20.md` - Claymore phase
- `reports/CELESTE-BENCHMARK.md` - facial benchmark
- `reports/ALONSO-ACCESS.md` - verified SSH method
- `reports/HARDWARE-UPGRADE-2026-12-23.md` - Monday plan
- MNEMOSYNE: `11-Agent-Summaries/2026-12-20-handoff-knight-anime-studio-*` and
  `05-Milestones/2026-12-20-knight-anime-studio-*`

## 10. Post-closeout synchronization correction

The reported "workspace shows outdated V5 textures" was traced: production
bundle, stage bundle, stage manifest and `sheets/data.json` all agree on
`8e98119b2e`, and all 31 workspace layer textures are byte-identical to the
active bundle. The real causes were (a) ambiguous titles where internal
`knight_operator_v5` (display V4) and `knight_operator_v6` (display V5) both
read as "V5", and (b) missing HTTP cache policy.

Fixed: canonical display labels from `visual-baselines.json#version_map`;
`no-store` for HTML/JSON and `no-cache` for images; thumbnail invalidation by
source mtime; a recorded `workspace_sync_state` with an **in sync / STALE**
indicator and a sheet-regeneration action. The whole library was regenerated
and verified fresh for Claymore, Operator V1, V3, V4, V5 and V6. Historical
version previews render their own stored bundles and were verified to differ
from the current preview. Details: `reports/WORKSPACE-UNIFIED.md`.

## 11. Post-closeout extension - Celeste reference + universal comparison

- Celeste is now inspectable in the unified workspace: `forge_demo_workspace.py`
  registers an inspection-only entry from her own Forge bundle (flat composite
  derived, bundle hardlinked, inferred/unavailable fields explicitly listed).
- Universal comparison: semantic component matching across characters and
  versions, persistent A/B pair, synchronized zoom/pan viewer with side,
  overlay, diff, isolate and checkerboard modes, recovered rig-field diff, and
  live A/B stage iframes driven by a postMessage bridge (mouth, eyes, gaze,
  brow, head yaw/pitch/roll, pause).
- Verified: Celeste vs V6 = 48 vs 31 layers, 18 matched semantic categories;
  both live iframes received identical sync state and pause.
- Registry stage `publish.character_compare` added; `reports/WORKFLOW.md`
  regenerated.
- Celeste is a benchmark, not a style template. Differences are recorded as
  research; nothing of hers is regenerated or claimed as KNIGHT production
  metadata.
- Full suite after this extension: 220 passed, 5 subtests passed.

## 12. Naming standardization (2026-12-20)

The V5/V6 confusion is now resolved as three separate dimensions:

| Dimension | Example |
|---|---|
| identity (family) | `knight_operator` |
| artwork version | `v5` (display V5) |
| production revision | `rev6` / directory `knight_operator_v6` |

So the flagship is `knight_operator_v6` = production revision 6 = artwork v5
= display **V5**; `knight_operator_v5` is a different build = revision 5 =
artwork v4 = display **V4**. `v6` never means artwork v6.

- Source pictures migrated to canonical names (`knight_operator_art_v1..v5.png`,
  `claymore_master_multiview.png`) with the old filenames kept as **hardlink
  aliases** (same bytes, no copies). Mapping: `naming/MIGRATION-2026-12-20.json`.
- 9 studio manifests gained a `naming` block; stage entries kept their ids,
  labels and k2d paths and gained the same fields; `reports/visual-baselines.json`
  kept its legacy `version_map` and gained a structured `naming` block.
- Workspace routes resolve aliases (`/workspace/V5` -> the flagship), while an
  exact production id always wins (`knight_operator_v5` stays itself).
- Unresolved and untouched: `v5.png`, `face_master.png`, `female-angels.webp`
  (no manifest reference).
- No rig was rebuilt and no texture regenerated. Standard and audit:
  `reports/NAMING.md`, `naming/character_registry.json`.
