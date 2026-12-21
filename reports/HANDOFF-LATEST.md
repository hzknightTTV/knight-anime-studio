# KNIGHT Anime Studio - development handoff

Generated: 2026-12-21 08:22:52

## Repository

- Branch: `main` at **`55de47f`**
- Remote: https://github.com/hzknightTTV/knight-anime-studio.git
- Working tree: DIRTY
- Local vs origin/main: synchronized

### Closeout & sync policy (permanent)

- Merge all validated work into `main` and push to `origin` before concluding any session (see [AGENTS.md](../AGENTS.md)).
- Reconcile all worktrees and branches; never leave completed work stranded in feature branches.
- Preserve development history and all `pre_*` character bundle backups.
- If unfinished work cannot safely be merged, push it separately with explicit recovery instructions here.

### Branches

- `* main`
- `remotes/origin/HEAD -> origin/main`
- `remotes/origin/main`

### Worktrees

- `D:/ChatGPT-Work/knight/knight-2d-lab 55de47f [main]`

Recent commits:

- `55de47f Contour masking: Livewire/Viterbi edge-guided refiner + V3 thigh curves (629e18d2ea)`
- `067d210 Masking & V3 thighs: CC-safe lowerwear repair (0 comb, 0 stray), add semantic_alpha_audit.py (05126fd216)`
- `a714b81 V3 thighs: solidify 36,502 semi-transparent armor holes in 下装 (79bb8195a2)`
- `5832cb7 Universal upgrade: hair_mask_refine across all 6 chars, V3 thigh armor restore (+7860px), registry recipes`
- `cded13a Claymore & Pipeline: sync WebGPU model.curves (fix 315px brow + 11px eyeL drift), add generalized facial_landmarks.py (29a9651e49)`

## Services

| Service | Port | State |
|---|---|---|
| ComfyUI | 8188 | UP |
| Forge stage | 8798 | UP |
| Workspace API | 8801 | UP |
| InvokeAI | 9090 | UP |

## ALONSO

- 1@100.70.231.35: reachable (OK)

## Workspace freshness

| Character | Workspace fresh | Current bundle | Sheets bundle |
|---|---|---|---|
| claymore | yes | `d6c3beb123` | `d6c3beb123` |
| knight_operator | yes | `153d08907d` | `153d08907d` |
| knight_operator_v3 | yes | `34f36860b0` | `34f36860b0` |
| knight_operator_v4 | yes | `e1f259b9e1` | `e1f259b9e1` |
| knight_operator_v5 | yes | `24b0c680e9` | `24b0c680e9` |
| knight_operator_v5legacy | no active bundle | - | - |
| knight_operator_v6 | yes | `a2b896102b` | `a2b896102b` |
| oc_celeste | yes | `364eccf292` | `364eccf292` |
| second_char | no active bundle | - | - |

## Resume

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
python scripts\workspace_server.py --port 8801
python scripts\comfy_client.py start
python -m pytest scripts -q
```

Workspace: http://127.0.0.1:8801/  · Stage: http://127.0.0.1:8798/stage/
