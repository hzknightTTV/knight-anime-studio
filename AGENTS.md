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
