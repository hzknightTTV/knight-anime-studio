# Unified Anime Studio production workspace

Date: 2026-12-20. One application instead of one page per character.

## Entry points

| URL | What |
|---|---|
| `http://127.0.0.1:8801/` | character library: thumbnails, display version, internal id, version count, current sha |
| `http://127.0.0.1:8801/workspace/<id>` | the full review workspace for one character |
| `http://127.0.0.1:8798/stage/?char=<id>` | live WebGPU stage (Celeste, Claymore, Operator...) |

The library is generated from live data, so a new character or version
appears without UI work: `studio/*/character.json`,
`outputs/studio/*/sheets/index.html` and the Forge demo bundles are scanned on
every request.

## Header (present on every workspace page)

- **Character selector** - every studio character plus Celeste (Forge demo;
  selecting her opens the stage because she has no studio workspace).
- **Thumbnail** - cached artwork thumbnail (`/api/thumbnail`), rendered from
  the k2d for demo characters.
- **Version selector** - current bundle plus every `*.pre_*` backup and staged
  bundle from `version_history`. Choosing one opens a side-by-side preview
  (current vs that version, rendered on demand through `render_k2d` and cached
  under `outputs/_version_previews/`) with a non-destructive **restore**
  button. Restore backs up the current bundle first, updates the manifest sha
  and registers the character.
- Selecting a character navigates to its workspace, so every panel
  (Overview, Master, Components, Facial, Hair, Rig, Defects, Evolution,
  Polish, Workflow, Motion, Cinematic, Performance) reflects the new
  character/version state.

## Panels and scope

- **Polish tab**: status KPIs, per-component hair quality, speech verification,
  version history with rollback, recipes, jobs, editor actions (Krita /
  InvokeAI), regenerate and approve.
- **Workflow tab**: the global registry (`workflows/pipeline_registry.json`) is
  editable with validation and a timestamped backup; a separate per-character
  override JSON is stored with the character, so global policy and local
  exceptions are kept apart.
- **Components tab**: isolating a bundle layer now offers targeted actions -
  open the isolated texture in Krita, send it to InvokeAI, run hair inspection,
  or repair hair through the full-hybrid engine. These are the reusable hair
  capabilities surfaced where the defect is seen.
- **Hair/Facial/Defects/...**: the generated sheets are unchanged and remain
  the visual evidence for each panel.

## Server API (workspace_server, :8801)

| Endpoint | Purpose |
|---|---|
| `GET /` | unified library page |
| `GET /workspace/<id>` | generated workspace |
| `GET /api/library` | characters, versions, thumbnails, current sha |
| `GET /api/status?id=` | editors, hair report, speech, bench, versions, recipes, jobs |
| `GET /api/versions?id=` | current + backups + manifest history |
| `GET /api/version_preview?id=&version=` | rendered version PNG (cached) |
| `GET /api/thumbnail?id=` | cached character thumbnail |
| `GET /api/workflow?id=` | registry + per-character override + executed stages |
| `POST /api/workflow/save` | validated global registry save (backup kept) |
| `POST /api/workflow/override` | validated per-character override |
| `POST /api/rollback` | restore a version with a safety backup |
| `POST /api/open` | open a component in Krita or upload to InvokeAI |
| `POST /api/regenerate` | background hair / inspect / component job |
| `POST /api/approve` | approve a staged bundle through the hair gate |
| `GET /api/jobs`, `GET /api/recipes` | job and recipe history |

## Reuse, not duplication

The application composes existing pieces: `production_sheets.py` (sheets and
tabs), `workspace_server.py` (API and history), `editors.py` (Krita /
InvokeAI), `hair_polish.py` (reconstruction, inspection, gate),
`component_polish.py`, `super_resolve.py`, `workflow_registry.py` and
`gpu_lease.py`. No second review application or second scheduler was added.

## Run

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
python scripts\workspace_server.py --port 8801
python scripts\production_sheets.py --all
```

The server is also launched detached from `toolchain\run_workspace.cmd` so it
survives agent sessions.

## Verified

- Library discovers 9 entries (Operator V1-V6, Claymore, Silver Engineer,
  Celeste) with thumbnails.
- Header switches characters and versions; version preview renders a stored
  backup (`200`, ~1.5 MB) and rollback was unit-tested with a safety backup.
- Workspace server tests: 10 passed (versions, rollback path safety, recipes,
  jobs, library discovery, thumbnail cache, library HTML).
- Hair tests: 21 passed (`hair_polish_test`, `hair_recipe_test`).

## Limits

- Character switching is a page navigation, not an in-page SPA: it reloads the
  whole workspace, which is the reliable way to reset every canvas and viewer.
- Version previews show the rest pose only; motion is verified in the stage.
- Celeste is a Forge demo without a studio manifest, so she links to the stage
  rather than a decomposed workspace.
