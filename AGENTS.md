# KNIGHT Anime Studio — Agent Instructions

This repository (`knight-2d-lab`, remote `knight-anime-studio`) builds the
Live2D Forge / KNIGHT Anime Studio character production pipeline.

Read [reports/HANDOFF-LATEST.md](reports/HANDOFF-LATEST.md) at the start of every
session to recover current commit state, running services, workspace freshness,
validated recipes, and open work. Use `python scripts/capability_index.py --query "<task>"`
before re-implementing tools or presets; validated recipes live in
[workflows/pipeline_registry.json](workflows/pipeline_registry.json).

## Permanent Requirement: Branch Hygiene, Merge & GitHub Sync Before Closeout

Every development session **must** follow this policy before concluding:

1. **Merge all validated work into `main`** — Never leave completed, validated work
   stranded on a feature branch, detached `HEAD`, or secondary worktree.
2. **Preserve development history** — Do not force-push, squash away meaningful
   history, or delete historical `pre_*` bundle backups or character versions.
3. **Reconcile worktrees and branches** — Check `git worktree list` and
   `git branch -a`. Merge or clean up reconciled worktrees/branches so the repo
   state is unambiguous for the next session.
4. **Verify local and remote synchronization** — Run `git fetch origin`, confirm
   `git rev-list --left-right --count main...origin/main` reports `0	0`, and push
   `main` to `origin`.
5. **Unfinished or unsafe-to-merge work** — If any work cannot safely be merged
   into `main`, commit it on a clearly named branch, push that branch to `origin`,
   and record explicit recovery instructions (branch name, commit SHA, blocker,
   and exact next step) in [reports/HANDOFF-LATEST.md](reports/HANDOFF-LATEST.md).
6. **Refresh the handoff report** — Before the final commit/push, regenerate
   `reports/HANDOFF-LATEST.md` via:
   ```powershell
   python scripts\handoff_report.py --out reports\HANDOFF-LATEST.md --plan reports\CONTINUATION-2026-12-21.md
   ```
   (Use the active continuation plan file if a newer one exists.)

## Core Project Rules

- **Character assets**: Never delete `pre_*` `.k2d` backups or historical
  character versions. Rollback must remain non-destructive.
- **Validation**: Numerical QA gates (`render_qa.py`, `separation_qa.py`,
  `pytest`) plus visual A/B inspection (and live stage animation check where
  applicable) are required before promoting candidate bundles.
- **GPU routing**: Always verify live GPU routing via `scripts/gpu_router.py`
  and `workflows/gpu_policy.json` (DreamShaper hair passes -> ALONSO RTX 2060).
- **Live endpoints**:
  - Live Stage: `http://127.0.0.1:8798/stage/`
  - Review Workspace & Parity Dashboard: `http://127.0.0.1:8801/`
  - Parity JSON API: `http://127.0.0.1:8801/api/parity`

## Standing rule: refresh the live previews after every change

After ANY bundle, manifest, sheet or workspace change, immediately:
1. regenerate the affected workspaces (`python scripts\production_sheets.py --id <id>`),
2. reload the live tabs (Stage `:8798`, Workspace `:8801`),
and only then report. The user must never have to ask to see the latest version.

## Canonical Default Workflow: V1 FIRST → SAVE BASELINE → VERIFY → OPTIONAL NON-DESTRUCTIVE REFINEMENTS

All **new** KNIGHT 2D Lab character models MUST start with the recovered **December 18 V1 (`3061ace`)** workflow (`default_preset: legacy_v1_original_dec18` in [workflows/pipeline_registry.json](workflows/pipeline_registry.json)):

1. **V1 FIRST (`scripts/legacy_v1_pipeline.py`)** — Lossless PNG conversion, aspect-preserving `1024×1024` square padding (never stretch), dual-scale See-through decomposition (`1024/18` full, `14` head, `512` depth, `--group-offload --psd`) on ALONSO RTX 2060 via `run_decompose_v1_3061ace.py`, original open-mouth guide, original Forge assembly, and split PSD→K2D build (`--quality 94`). **Zero** post-V1 repair, polish, or face-reconstruction stages run during baseline creation.
2. **SAVE BASELINE** — Immutable copies saved under `outputs/studio/<id>/immutable_v1/` (`<id>.assembled.psd`, `<id>.packaged.k2d`, `v1_package_record.json`). Never overwrite the V1 baseline.
3. **VERIFY** — Inspect in Live2D Forge (`http://127.0.0.1:8798/stage/compare_v1.html`) and KNIGHT Anime Studio (`http://127.0.0.1:8801/`).
4. **OPTIONAL NON-DESTRUCTIVE REFINEMENTS** — Post-V1 stages (`hair_polish`, `hair_semantic_cut`, `face_reconstruct`, `rebuild_clean_back_hair`, `fix_face_alignment`) are strictly **optional**, MUST stage isolated candidate bundles via `scripts/promotion_guard.py`, and require explicit SHA-matched approval before replacing any active bundle.

Immutable quality references (never overwrite or delete):
- `outputs/studio/knight_operator/history/2026-12-19_v1/knight_operator.k2d` (`D91A24AAB2...`)
- `outputs/studio/lilith_v1_baseline/immutable_v1/lilith_v1_baseline.packaged.k2d` (`C6ED01FA89...`)
- `outputs/studio/vesper_v1_baseline/immutable_v1/vesper_v1_baseline.packaged.k2d` (`928FE7EAB8...`)
