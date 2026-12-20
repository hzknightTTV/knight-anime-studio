# HYBRID-ENGINE - adaptive component production, what we learned

Living playbook for the hybrid component engine and the review workspace.
Companion to `ITERATIONS.md` (chronological) and to MNEMOSYNE
(`knowledge/11-Agent-Summaries/2026-12-20-anime-studio-hybrid-engine.md`).
Update this file whenever a new measured finding changes how the pipeline works.

## 1. Where things are

| What | Path |
|---|---|
| Engine | `scripts/hybrid_engine.py` (CLI `studio.py hybrid <id> [--stage] [--apply]`) |
| Engine tests | `scripts/hybrid_engine_test.py` |
| Review workspace generator | `scripts/production_sheets.py` (per character `--id`, fleet `--all`) |
| Motion capture server | `scripts/motion_capture.py` (stage page POSTs real frames) |
| Regression gate | `scripts/visual_regression.py` + `reports/visual-baselines.json` (floors, statuses) |
| Workspaces (generated) | `outputs/studio/<id>/sheets/index.html` |
| Baselines | `reports/visual-baselines.json` |
| Chronological log | `reports/ITERATIONS.md` |

Reproduce:

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
python scripts\visual_regression.py --all --gate
python scripts\hybrid_engine.py --id <id>                    # audit + select (no writes)
python scripts\hybrid_engine.py --id <id> --stage            # staging rig + gate
python scripts\hybrid_engine.py --id <id> --stage --apply    # promote if the gate passes
python scripts\production_sheets.py --id <id>                # review workspace
```

## 2. Pipeline model

Per component (layer file in `full/` or `head/`), never per character:

```
candidates -> score vs own source -> pick winner -> stage -> rig -> gate -> promote
```

- **Candidates**: as-is, recolor, alpha-fix, occlusion-recolor, gap-fill,
  leg-source, cross-dir, alonso-legacy, (optional) evolve-refine.
- **Scoring** (deterministic, no VLM): 0.42 coverage of the consensus region +
  0.28 (1 - MAE/30 on visible pixels) + 0.12 solidity/255 + 0.08 (1 - spill) +
  0.10 centroid agreement.
- **Winner rules**: safe techniques (same alpha footprint) may win by 0.005;
  rescue techniques need a defective as-is component AND a 0.08 margin (0.03
  for a fresh ALONSO decomposition); cross-dir wins only on feature layers.
- **Gate**: V3-derived floors + bundle-model audit + "must measurably improve".
- **Promote**: layer backups `*.pre_hybrid_<ts>`, k2d backup, re-rig via
  `studio.py rig`, bundle patch, manifest sha resync, register (+`site sync`).

## 3. Technique catalogue (what each is for, with evidence)

| Technique | Fixes | Evidence |
|---|---|---|
| alpha-fix (solidify) | translucent features wash out in the rig | V5 brow/eye/iris/lash median alpha 36-107 vs V3 128-234 |
| alpha-fix (eyewhite clip) | eyewhite bled to the chest, broke eye assembly | V5 Law9 eye group 237x183 px |
| occlusion-recolor | layers carrying foreign pixels under occluders | V4 back hair 51%, V5 74% of hidden alpha copied (MAE < 4 vs source) |
| leg-source | empty legwear/bottomwear -> missing thighs | V4: gap y495..574 owned by no layer |
| gap-fill | holes in contour layers (face/head/topwear) | restricted to contour slots adjacent to existing alpha |
| cross-dir | head-dir layer in the wrong space or under-resolved | V5 head/face as-is 0.59 vs cross-dir 0.94 |
| source-restore | contour rescues only | never a default winner (trivially MAE 0) |
| alonso-legacy | another decomposition of the same art joins candidacy | V5legacy: legacy head layers clean |
| bundle source patch | Forge strand/contour rebuild offsets textures | V4 bundle .827 vs layer composite .974 -> .9777 |

## 4. Defect classes: detect, prevent, repair

Rule (from the V5 session): every defect class gets (a) a measured root cause,
(b) a guard, (c) a line here.

| Defect class | Detector | Guard / repair |
|---|---|---|
| Missing body region (thighs) | `audit_bundle`: 下装 top below 上衣 bottom; floors legs coverage | leg-source rescue; can no longer be accepted as a baseline |
| Contaminated hair strands | `audit_bundle`: strand hidden MAE vs source < 4 | occlusion-recolor (inpaint from own colors) |
| Corrupted face contour | `audit_bundle`: contour coverage vs filled visible-skin shape | contour rebuild from source oval; bundle patch |
| Translucent face/features | `tech_alpha_fix`; mouth stage refusing | solidify alpha > 24 |
| Defective output as baseline | floors + `status: defective` | `--accept` refuses floor failures (exit 2) |
| Stale stage after promotion | bundle sha vs served bytes | `register` runs `site sync` |
| Wrong GPU selected | torch probe order != nvidia-smi order | `studio.alonso_cuda_index()` probes torch |
| Remote harness import error | run fails instantly with no harness output | scp every imported module (`head_layers.py`) |
| Head-dir space mismatch | cross-dir candidate scores | rebase in run_decompose + hybrid cross-dir |

## 5. Measured production results

Rest composite vs own source artwork (silhouette IoU / face MAE / legs coverage):

| Character | Before | After | What won |
|---|---|---|---|
| V4 | .8274 / 6.9 / .8776 | **.9777 / 1.6 / .9949** | leg-source thighs, 22 bundle textures |
| V5 | .9686 / 15.3 / .9988 | **.9890 / 1.5 / .999** | alpha-fix, cross-dir head, contour rebuild, 18 bundle textures |
| V6 | .9623 / 19.7 / .999 | **.9882 / 2.2 / .999** | bundle patch (21) on its first pass |
| V3 (benchmark) | .9901 / 5.2 | untouched | passes floors - engine does not churn it |
| V1 (benchmark) | .9851 / 6.5 | untouched | passes floors |

Production rule: **repair what fails the floors, never churn what passes.**
Acceptance is a floor, not approval - a passing baseline can still be replaced
by a better reviewed candidate.

## 6. Infrastructure gotchas (each cost real debugging time)

- The stage server serves `pages_dist/`, not `stage/`: after any bundle or voice
  change run `site sync` (registration now does it).
- ALONSO: nvidia-smi index order differs from CUDA order (CUDA 1 = RTX 2060).
  Never hardcode a device index.
- ALONSO SSH decompose needs every module `run_decompose.py` imports.
- The persistent worker needs a scheduled task (SSH children die with the session).
- `outputs/` is gitignored: workspaces and motion frames are local artifacts;
  the generators and reports are tracked.
- Browser file:// pages are cached: reload with cache bypass or open a new tab
  when a regenerated workspace looks stale.

## 7. Character naming, selector and archives (final state)

- **Display versions are sequential over the five completed characters**; the
  current flagship is the highest:
  V1=`knight_operator`, V2=`knight_operator_v3`, V3=`knight_operator_v4`,
  V4=`knight_operator_v5`, **V5=`knight_operator_v6` (flagship, `default: true`)**.
- Internal ids never change: manifests, benchmark history
  (`visual-baselines.json` keeps its keys, with `display` added) and artifacts
  stay keyed by the original ids. The mapping lives in
  `visual-baselines.json#version_map` and in each manifest entry
  (`displayVersion`, `internalId`).
- There is **no separate V2 character**: the pre-V3 experiment
  (`operator-v2` artwork, `second_char`) has no usable rig (never decomposed,
  `rig: {}`), so it does not occupy a display slot.
- Experimental probes (V4 probe..probe4) are removed from the selector and kept
  in `forge-src/stage/dev-archive/` (bundles byte-identical + `probes.json`
  with their original manifest entries). The selector is a scrollable strip, so
  future characters scale without layout work.
- `register_stage_char.py` merges in place and never clobbers presentation
  fields, so re-registering a character cannot undo the naming scheme.

## 8. Open items / next optimizations

- V5 live face: residual shading artifacts around the mouth under the bangs
  (rest metrics are strong; needs a live-frame defect sheet + regional refine).
- Speech storyboard frames are captured but not yet numerically verified
  (mouth aperture deltas per frame) - add a check to production_sheets.
- V1 has no motion storyboard yet (capture for all characters when the stage
  is next driven).
- `--gpu-refine` (evolve-refine candidate) is implemented but untested with a
  real GPU provider; needs a measured round-trip on ALONSO.
- Two-GPU parallel head pass: code path exists; the 4060 could not host the head
  pass (8 GB). Re-test if the 4060 is freed or the head pass shrinks.
- Benchmark library: characters are covered; external reference assets should
  only be added where licensing permits (owner's NightCafe archive is eligible).
- The review workspace could gain a viseme/expression matrix panel from the
  voice track JSON and an inline "regional regenerate" button wired to
  `studio.py hybrid --apply`.
