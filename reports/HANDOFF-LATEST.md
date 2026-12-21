# KNIGHT Anime Studio - development handoff

Generated: 2026-12-21 09:04:08

## Repository

- Branch: `main` at **`21e6d3f`**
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

- `D:/ChatGPT-Work/knight/knight-2d-lab 21e6d3f [main]`

Recent commits:

- `21e6d3f Lilith eyes: remove circular baked skin rings from irises (f6840e7453), tighten sclera & fix manifest labels`
- `66de6f5 Rename character display names: Seraphine, Morrigan, Eve, Lilith`
- `819a5db Add Lilith end-to-end character (1024x1024 square-padded fix, sil_iou=0.9849, 551a9c3c1a)`
- `d3e40f1 Crisp-edge standard (V1 parity): dehalo+AA on V3 (cb366a966a), sync all 7 previews & handoff`
- `2c7d249 Inner-thigh gap & contamination audit: remove baked hair wedge on V3 (e1f259b9e1)`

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
| knight_operator_v4 | yes | `cb366a966a` | `cb366a966a` |
| knight_operator_v5 | yes | `24b0c680e9` | `24b0c680e9` |
| knight_operator_v5legacy | no active bundle | - | - |
| knight_operator_v6 | yes | `a2b896102b` | `a2b896102b` |
| lilith | yes | `f6840e7453` | `f6840e7453` |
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
