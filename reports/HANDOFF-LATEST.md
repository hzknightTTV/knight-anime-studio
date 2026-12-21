# KNIGHT Anime Studio - development handoff

Generated: 2026-12-21 04:13:27

## Repository

- Branch: `main` at **`0432a0c`**
- Remote: https://github.com/hzknightTTV/knight-anime-studio.git
- Working tree: clean
- Local vs origin/main: synchronized

Recent commits:

- `0432a0c Separation workflow: crown split, artist correction, Krita plugin, separation QA, master benchmark, remote Comfy routing`
- `630cb89 Docs: handoff snapshot at 1ead87c (services up, ALONSO reachable, workspaces fresh)`
- `1ead87c Research: demo anatomy, Claymore technique plan, reusable handoff generator`
- `f33f7d5 Naming: identity/artwork/production scheme, source aliases, registry and recoverable migration`
- `8b5076b Workspace: Celeste reference inspection + universal semantic comparison with synchronized live A/B`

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
| claymore | STALE | `40bd8fd314` | `6f1a26d78a` |
| knight_operator | yes | `89d993d55d` | `89d993d55d` |
| knight_operator_v3 | yes | `e7716e7ea9` | `e7716e7ea9` |
| knight_operator_v4 | yes | `97a46ac4ec` | `97a46ac4ec` |
| knight_operator_v5 | yes | `afcb3f82b9` | `afcb3f82b9` |
| knight_operator_v5legacy | no active bundle | - | - |
| knight_operator_v6 | yes | `8e98119b2e` | `8e98119b2e` |
| oc_celeste | yes | `364eccf292` | `364eccf292` |
| second_char | no active bundle | - | - |

## Current plan

# Claymore fix plan - built on the demonstrated techniques

Date: 2026-12-20. Every phase reuses a technique that already produced measured
results in this lab; no new engine is required.

## Baseline (measured)

- Claymore bundle `3470b87988`; workspace sync `fresh=true`.
- Rest render: IoU .9808, face band MAE 11.86, legs .995.
- Hair after the corrected generative pass: back head 19.8 -> 20.5,
  right 13.1 -> 20.1, left 13.7 -> 20.7 detail; material W1 23.9/16.5/16.5 ->
  12.0/2.0/1.9.
- Known defects: crown lock duplication/ghosting, hard silver hairline,
  Forge `hair_white_fringe` and `bust_cups`, `auto_qa` render-space mismatch,
  eye/mouth expression depth below Celeste.

## Best demonstrated techniques (reuse map)

| Technique | Proven on | Tool |
|---|---|---|
| Multiview extract + adaptive SR + enhanced master | Claymore master 2x | `multiview_*.py` |
| Mask-guided texture restore from the enhanced master | Claymore face/eye, detail gain 5.21x | `bundle_texture_restore.py` |
| Semantic hair defect masks + face protection + detail-preserving LIC | Claymore/V6 hair | `hair_polish.py` |
| One fast DreamShaper pass, only if it beats procedural, then deartifact | V6/Claymore hair | `hair_polish.py`, `hair_gen_compare.py` |
| Mesh-aware atlas reconstruction | V6/Claymore mouth | `mouth_interior.py` |
| Semantic facial layer generation | Claymore pupil/highlight/blink/under-jaw | `facial_layers.py` |
| Side-by-side + live A/B against Celeste | workspace | `workspace_server.py`, Compare tab |
| Registry-driven recipe selection | hair model/denoise | `workflow_registry.py` |

## Phase 1 - Crown lock split (highest visual impact)

Problem: the crown has two overlapping copies of the same lock and a hard
transition. Flow-LIC alone cannot separate identical structures.

Method:
1. In the back-head texture, estimate the flow field and its divergence.
   Duplicated locks show two parallel flow bands with opposite shading and a
   ridge between them.
2. Build a self-similarity map (normalised cross-correlation of rotated/
   mirrored patches) to find the duplicate pair and their offset.
3. Choose the better copy per region (higher detail, closer to the shared
   palette, less contamination) and mask the other.
4. Reconstruct the masked copy with `hair_polish` full mode, donors restricted
   to the kept copy and intact strands, face protected.
5. Optional single DreamShaper pass at adaptive denoise; keep only if the
   component gate improves.

Acceptance: no double ridge at the crown in a zoomed sheet; detail not lower
than the kept copy; flat fraction <= 0.02; semantic audit unchanged.
Rollback: `claymore.k2d.pre_crownsplit_<stamp>`.

## Phase 2 - Hairline softening

Method: derive the hairline curve from the enhanced master and the face layer,
build a feathered transition band, reconstruct only that band with the flow
engine using neighbouring hair as donor, and blend with a Laplacian composite.
No global repaint.

Acceptance: no hard 1-px silver line at 2x zoom; face skin A/B diff < 1;
bundle IoU unchanged.

## Phase 3 - Facial parts to Celeste level

Order: pupil -> highlight -> closed lid -> under-jaw.

- Pupil: lift the dark centre from the iris, patch the iris base to avoid
  double darkening, verify the pupil follows gaze independently.
- Highlight: lift the glint, keep an alpha envelope tied to lid aperture.
- Closed lid: paint from the upper-lid skin + lash curve; test blink at
  0 / 0.5 / 1 in the stage; set `paintedBlink` only after the A/B passes.
- Under-jaw: reconstruct skin/shadow from neck/face; test chin-up + mouth-open.
- Optional generative polish on each isolated part at low denoise, gated by
  semantic QA; do not force a pass when procedural is better.

Acceptance: blink contact sheet has three distinct natural states; no
detached parts; Celeste/Claymore comparison sheet reviewed.

## Phase 4 - Mouth interior upgrade

Method: rebuild the P2L atlas sampled region from the enhanced master where
available, keep the mesh-aware mapping, add teeth/tongue structure, verify the
mouth aperture numbers across the voice track.

Acceptance: sampled-region detail >= 15, visible teeth/tongue at mouth 1,
aperture track still passes (`speech_verify.py`).

## Phase 5 - Animation tuning

After the layers exist: blink anticipation/settle, saccades, brow-cheek-mouth
coordination, jaw/viseme smoothing. Use the live A/B bridge to compare
Claymore and Celeste under identical parameters.

Acceptance: side-by-side motion sheet; no parameter popping; head turn stays
inside the measured envelope.

## Phase 6 - QA and registry

- Add the crown/hairline/eye checks to `auto_qa` where they are render-space
  correct; record the known `auto_qa` mismatch rather than hiding it.
- Promote successful recipes to `workflows/pipeline_registry.json` with
  `status: verified` only after measurements.
- Update the workspace Compare tab and MNEMOSYNE.

## Order of work

1. Phase 1 (crown) and Phase 2 (hairline) - the visible hair defects.
2. Phase 3 (eyes/blink/under-jaw) - the Celeste gap.
3. Phase 4 (mouth) - already improved; finish after the eyes.
4. Phase 5/6 - only after the parts exist.

Each phase is non-destructive, gated, and leaves a `pre_*` bundle backup.

## Resume

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
python scripts\workspace_server.py --port 8801
python scripts\comfy_client.py start
python -m pytest scripts -q
```

Workspace: http://127.0.0.1:8801/  · Stage: http://127.0.0.1:8798/stage/
