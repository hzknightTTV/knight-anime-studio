# V1 Pipeline Regression Investigation — Lilith & Vesper

**Date:** 2026-12-21  
**Primary Reference Commit:** `3061ace` (2026-12-18 — *Standalone full-body KNIGHT Operator: final rig, clean lip-sync, demo captures*)  
**Current Branch HEAD at Investigation Start:** `145ff65`  
**Isolated V1 Worktree:** `D:\ChatGPT-Work\knight\knight-2d-lab-v1-3061ace` (detached HEAD `3061ace`)

---

## 1. Verified Original V1 Baseline Bundle

| Property | Value |
|---|---|
| Path | `outputs/studio/knight_operator/history/2026-12-19_v1/knight_operator.k2d` |
| Expected SHA-256 | `D91A24AAB2219DE97FAED514ABC504A0B3CDBF3BC3A03A6FC3946C3FAFB42AA1` |
| Actual SHA-256 | `D91A24AAB2219DE97FAED514ABC504A0B3CDBF3BC3A03A6FC3946C3FAFB42AA1` (**MATCH**) |
| Canvas Size | `2048 × 2048` |
| Packaged Layers | `31` |
| `physics` entries | **`1`** |
| `voices` entries | `0` (loaded separately by stage director JSON) |

---

## 2. Historical Commit Range & Scope Growth

Key December 14–18 commits verified:
- `6fad0c2` (Dec 14): Initial KNIGHT Anime Studio checkpoint (17 files).
- `7da726a` (Dec 18): CUDA/VAE blockers resolved, `studio.py` CLI, Illustrious XL v2.0, fleet routing.
- `751ff68` (Dec 18): First rigged & animated full-body KNIGHT Operator (811.9 s decompose, 26 art layers, 29 packaged layers, `de573763d6`).
- `3061ace` (Dec 18): **Final original KNIGHT Operator V1** (935.1 s decompose, 26 art layers, 31 packaged layers, `d91a24aab2`).

Between `3061ace` and `145ff65`, the 4 core V1 scripts grew by **+1,263 / -97 lines**:
- `scripts/studio.py`: **+878 lines**
- `scripts/run_decompose.py`: **+416 lines**
- `scripts/make_open_mouth.py`: **+38 lines**
- `scripts/matte_rembg.py`: **+28 lines**

In addition, **120+ post-V1 scripts** were added under `scripts/` (`face_reconstruct.py`, `hair_polish.py`, `hair_semantic_cut.py`, `hair_mask_refine.py`, `rebuild_clean_back_hair.py`, `fix_face_alignment.py`, `clip_layers_to_source.py`, `repair_layers.py`, etc.).

---

## 3. Concrete Bundle Regressions Found Immediately

| Bundle | Canvas Size | Layers | `physics` | `voices` | Notes |
|---|---:|---:|---:|---:|---|
| Archived V1 `knight_operator.k2d` (`3061ace`) | `2048 × 2048` | `31` | **`1`** | `0` | Reference working baseline |
| Current `vesper.k2d` | `2048 × 2048` | `37` | **`0`** | `0` | Missing `physics` entry + post-V1 face/hair overwrites |
| Current `lilith.k2d` | **`1024 × 1024`** | `36` | **`0`** | `0` | **Half canvas resolution** + missing `physics` entry + post-V1 face/hair overwrites |

**Finding on `voices`:** Zero `voices` entries inside `.k2d` is expected architecture (stage loads `expressions/<id>.json` / voice track JSON separately).  
**Finding on `physics`:** Zero `physics` entries in current Vesper and Lilith **is a genuine regression** compared to archived V1 (`physics=1`).

---

## 4. Original Source Artwork & Backups

All current production assets and original uploads were backed up before running any baseline jobs to `outputs/v1_regression_backups_20261221/` (manifest: `backup_manifest.json`).

| Character | Original File | Format / Mode | Dimensions | Alpha Extrema | Bytes | SHA-256 |
|---|---|---|---|---|---:|---|
| Lilith | `inputs/Lillith` | `WEBP` / `RGBA` | `768 × 1376` | `[0, 255]` | `92,106` | `72EBF24888906BED4080FA556096B2430831A698C61330923D74A42D8FB3C6E2` |
| Vesper | `inputs/Vesper.png` | `WEBP` / `RGBA` | `768 × 1376` | `[0, 255]` | `134,346` | `E78AC854B9096C76918EEC3DBC7DBB5C3919BE99D147C49AE20385D7BFC1D7C8` |

Both originals already have valid RGBA transparency (`[0, 255]`) and were padded aspect-preservingly (never stretched) into `1024 × 1024` canvases for the isolated V1 baseline runs.

---

## 5. Exact Historical V1 Workflow Executed

Isolated identities created:
- `lilith_v1_baseline`
- `vesper_v1_baseline`

Remote decomposition harness: exact unmodified `scripts/run_decompose.py` from commit `3061ace`, shipped to ALONSO as `scripts/run_decompose_v1_3061ace.py`.  
Before launch, idle ComfyUI (PID `21372`) was stopped so ALONSO's RTX 2060 12GB reported **`12061 MiB free / 0 MiB used`**.

```cmd
set KNIGHT_LAB_ROOT=C:\Users\1\knight-anime-studio
set CUDA_VISIBLE_DEVICES=1
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
set PYTHONUNBUFFERED=1
env-cuda\Scripts\python.exe scripts\run_decompose_v1_3061ace.py ^
  --input studio\<id>\in\<id>.png ^
  --char-id <id> ^
  --out-full studio\<id>\out\full ^
  --out-head studio\<id>\out\head ^
  --resolution 1024 --steps 18 --head-steps 14 ^
  --depth-resolution 512 --depth-steps 1 ^
  --group-offload --psd ^
  --metrics-out studio\<id>\out\metrics.json
```

Status: **Running sequentially on ALONSO RTX 2060** (full log: `C:\Users\1\knight-anime-studio\studio\decompose_v1_baseline.log`).

---

## 6. Reusable Legacy V1 Preset & Comparison View

- **Preset script:** `scripts/legacy_v1_pipeline.py`
- **Registry entry:** `legacy_v1_original_dec18` in `workflows/pipeline_registry.json` (`post_v1_enhancements: false`)
- **Local side-by-side comparison page:** `http://127.0.0.1:8798/stage/compare_v1.html`
  - Source file: `forge-src/stage/compare_v1.html` (synced to `pages_dist/stage/compare_v1.html`)
  - Lossless source PNG views: `forge-src/stage/compare_assets/lilith_source.png`, `vesper_source.png`
  - Supports Checker / Black / White backgrounds, Full Body / Head / Eyes+Hair zoom, and switching between Lilith, Vesper, and All 7 Targets.

---

## 7. Fresh V1 Baseline Results (Pending Completion)

_To be populated automatically once `task-274` completes on ALONSO RTX 2060, followed by original Forge assembly, split PSD→K2D packaging, immutable copies, and stage registration._
