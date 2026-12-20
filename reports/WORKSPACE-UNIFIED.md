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

## Synchronization correction (2026-12-20)

Reported discrepancy: the live stage showed the improved V5 hair while the
workspace appeared to show older textures.

Traced evidence:

| Source | Bundle sha |
|---|---|
| `studio/knight_operator_v6/character.json` rig | `8e98119b2e` |
| stage `manifest.json` entry (`label: KNIGHT Operator V5`) | `8e98119b2e` |
| `forge-src/stage/knight_operator_v6.k2d` | `8e98119b2e` |
| `outputs/studio/knight_operator_v6/knight_operator_v6.k2d` | `8e98119b2e` |
| `sheets/data.json` manifest rig | `8e98119b2e` |

All 31 layer textures in `sheets/layers/` were compared byte-for-byte with the
active bundle: **31/31 identical**. The on-disk workspace was not stale. Two
real causes made it *look* stale:

1. **Version-alias ambiguity.** The library showed raw titles only, so
   `knight_operator_v5` (display V4) and `knight_operator_v6` (display V5) both
   read as "KNIGHT Operator V5". The display map from
   `reports/visual-baselines.json#version_map` is now applied everywhere:
   "V4 KNIGHT Operator V5" vs "V5 knight_operator_v6".
2. **Browser caching.** The workspace server sent no cache policy. HTML/JSON
   are now `no-store`, images `no-cache`; thumbnails regenerate when their
   source is newer.

New guards:

- `sheets/data.json` records the active bundle and sha; `workspace_sync_state`
  compares it with the manifest and the Polish tab shows **in sync** or
  **STALE** with a "regenerate workspace sheets" action (a sheet rebuild, not a
  texture regeneration).
- The version selector renders stored k2d backups on demand; current and
  historical previews were verified to differ, while the current workspace
  matches the active bundle exactly.
- Whole library regenerated: claymore, knight_operator, V3, V4, V5 and V6 are
  all `fresh=true` (second_char/v5legacy have no active rig).

## Celeste reference integration (2026-12-20)

Celeste is inspectable as a first-class reference without pretending she is a
KNIGHT production character:

- `scripts/forge_demo_workspace.py` renders a flat composite from her own
  `forge-src/stage/oc_celeste.k2d`, hardlinks the bundle (same bytes, no copy)
  and writes an inspection manifest that explicitly lists what is inferred and
  what is unavailable.
- `outputs/studio/oc_celeste/sheets/index.html` exposes her 48 packed layers,
  facial parts, hair parts, rig boxes and audit through the normal panels.
- Directly recovered: layer names, boxes, hidden flags, blend modes, mesh
  vertex/triangle counts, parameters, curves, physics ids, hair clumps,
  painted-blink/face flags, eye tuning, tune values.
- Inferred: flat composite, semantic layer categories, pairing across
  characters.
- Unavailable (reported, never invented): See-through decomposition layers and
  metrics, PSD source, hybrid-engine reports, motion storyboard, studio
  production history.

## Universal comparison mode (2026-12-20)

- A persistent pair (character A/version A, character B/version B) is stored
  in `localStorage` and survives navigation between panels and pages.
- `character_compare.py` builds a semantic catalog of every bundle layer,
  classifies by meaning (name first, path only when the name is generic), and
  pairs components inside a category by aspect, alpha coverage, hidden state,
  side (R/L) and mean colour. Categories present on one side only are reported
  as `a-only`/`b-only`, never silently paired.
- Comparisons work across characters and across historical versions of the
  same character (stored k2d bundles are read directly).
- The Compare tab shows bundle shas, layer counts, matched categories and a
  recovered rig-field diff (parameters, curves, physics, hair clumps, flags,
  tune/eye tuning, P2L mesh topology, blend modes).
- Clicking any matched component opens a synchronized viewer with shared
  zoom/pan and side, overlay, difference, isolate-A/B and checkerboard modes.
- Live A/B embeds two stage instances and drives both through a postMessage
  bridge added to the stage: mouth, eyes, gaze, brow, head yaw/pitch/roll and
  body angle, plus pause for frame-by-frame inspection. Verified in both
  iframes (`__knightSyncState` identical, pause propagated).

Celeste is a quality benchmark, not an artistic template: style differences
are recorded as research, not defects.

