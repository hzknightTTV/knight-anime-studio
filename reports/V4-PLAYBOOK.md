# V4 Operator Playbook - the proven 2D pipeline, distilled

For the new KNIGHT Operator V4 character. Every number below is a measured value
from `reports/ITERATIONS.md`, `reports/HANDOFF-2026-12-19C/D.md`, `BUILD.md`,
`reports/CELESTE-FLAGSHIP-COMPARISON.md`, `reports/layer_semantics_v3.json`,
`scripts/studio.py` or `scripts/visual_qa.py`. No estimates.

Work dir: `D:\ChatGPT-Work\knight\knight-2d-lab` (HZKNIGHT, Windows).
Manifest: `studio/<id>/character.json`. Artifacts: `outputs/studio/<id>/`.

## 1. Stage sequence and exact command

1. **init / art manifest** - `python scripts/studio.py init <id> --title "KNIGHT Operator V4" --prompt "<tags>"`
   (or import art and record `art.file` + sha in the manifest). Art path:
   `python scripts/studio.py generate <id>` - runs `gen_characters.py` then the
   composition gate (`validate_composition.py --expect full-body`); cropped art is
   rejected unless `--allow-cropped`.
2. **prep** - `python scripts/studio.py prep <id>` (Forge `prep <art> -o rgba.png --vlm off`; rembg isnet-anime matte + `--defringe`).
3. **decompose** - `python scripts/studio.py decompose <id> --profile balanced --device alonso --psd`
   (ALONSO RTX 2060, `CUDA_VISIBLE_DEVICES=1`, group offload; pulls layers + PSDs back over scp).
4. **repair** - `python scripts/studio.py repair <id>` (recolor from source, then clip to source silhouette + dehalo).
5. **layer_semantics** - `python scripts/layer_semantics.py --id <id> --strict --json-out reports/layer_semantics_<id>.json`
6. **open-mouth** - `python scripts/studio.py open-mouth <id>` (`make_open_mouth.py` from the full-dir mouth layer -> `open_mouth.png`).
7. **expression_sheet** - `python scripts/expression_sheet.py --layers outputs/studio/<id>/head/<id> --open-mouth outputs/studio/<id>/open_mouth.png --out outputs/studio/<id>/expressions`
8. **rig** - `python scripts/studio.py rig <id>`
   (Forge `run rgba.png -o <id>.k2d --backend seethrough --skip-prep --seethrough-dir full --seethrough-head-dir head --open-mouth open_mouth.png --vlm off`; on strict-verify failure it packs the assembled PSD via `build <psd> -o <id>.k2d --orig rgba.png --quality 94`; then `k2d_bundle.py <k2d> --fix-mouth`).
9. **register** - `python scripts/studio.py register <id>` (preserves tuned zoom/offsetY/voiceId), then `.\forge-src\live2d-forge.exe site sync`.
10. **voice** - `python scripts/studio.py voice <id> --text "<line>" --lang en` (Kokoro af_heart + LPC visemes; SAPI only as fallback).
11. **k2d-live gate** - `.\forge-src\live2d-forge.exe site qa` (gate on registered chars), or the full gate:
    `.\forge-src\live2d-forge.exe site release-gate --char <id> --orig <aligned.png>`
12. **visual_qa** - `python scripts/visual_qa.py --id <id> [--live-shot shot.png] [--out-json report.json] [--out-sheet sheet.png]` (exit 1 on FAIL).
13. **compare** - `python scripts/studio.py compare <id>` (stage comparison sheet + `fidelity_composite.py` face crop `--crop 0.35 0.02 0.65 0.22`).

Stage preview: `python scripts/studio.py serve` -> `http://127.0.0.1:8798/stage/?char=<id>`.

## 2. Proven best setting per stage, and the measured traps

| Stage | Proven setting | Measured trap |
|---|---|---|
| prep | pad-square **transparent**, rembg isnet-anime, `--defringe` before rig | opaque-white pad: sil_iou 0.20, alpha lost (NEVER) |
| decompose | balanced 1024/18, head 14, depth 512/1, group offload, RTX 2060 | 50 layers, ~790-860 s, 10.34 GB peak; RTX 4060 8 GB is NOT feasible (CUDA OOM). ALONSO SSH is flaky (resets after key exchange, host went offline mid-run, scp copy-back failed once) - remote layers at `C:\Users\1\knight-anime-studio\studio\<id>\out\...` stay until `scp -r` succeeds |
| repair | recolor from source + clip/dehalo, always | V3: 31 layers recolored, 562k out-of-silhouette px cut, 25k halo px repainted |
| layer_semantics | run before any refinement or rig | naming is NOT trustworthy: head-dir `face.png` is ARMOR, the painted face is `head.png`. Normalized mapping is valid only for FULL-canvas layers; head-dir layers are cropped (`head_crop_meta.json`) |
| open-mouth | cavity strictly INSIDE the lips, dark core painted last, >= 80 dark px | cavity 29x13 vs lips 19x9, 3.5 px low -> oversized/offset mesh, mouth pinched vertically; fixed to cavity 9x3. Refined face: mouth=(494,123,513,132), cavity=(503,127,9,4), 542 dark px. At full-body scale raise cavity minimums to 16x12 |
| expression_sheet | `--scale 2.0`, map the mouth through `head_crop_meta.json`, prefer `head.png` as face base | v2 sheet pasted armor/collar over the mouth (full-canvas guide vs head-crop bbox) - v2 discarded. V3 produced 5 variants |
| rig | transparent matte as `--orig` | GOOD sil_iou 0.9875 / chin_mae 3.6; BAD opaque white 0.20 / 9.5. First 2048 PSD: 0.9994 / 1.35. `--no-hair-finish` is a no-op for this art. STALE PSD: rig packed an old forge_work PSD and silently shipped the previous build - guard moves it aside (`.psd.stale`). PSD assembly can drop the empty closed-mouth layer -> `curves.mouth.Y` flat at canvas centre (empty-mask centroid = image centre); `k2d_bundle.py --fix-mouth` rebuilds from the lip crease after every build. IDENTICAL k2d sha = silent no-op (head-only face refine gave the same sha; only after updating the full-canvas face layer did it become 0b8100d535) |
| voice | Kokoro af_heart + LPC visemes | SAPI is robotic (fallback only). V3: 4.9 s, 147 frames, mouth active 21/24 sampled frames, peak 0.775 |
| k2d-live | PASS = Laws 8-15, runtime errors=0 | envelope yaw ±13.3°, pitch +8.5/-12.3°; featureGlue FAILS > 1 px at rest or > 2 px while turning (measured 0.00). The ±2.8° yaw collapse came from a rest-pose quirk vetoing all turning - fixed in `solveSafeEnvelope`; patch tracked in `patches/2026-12-19-head-feature-glue-and-envelope.patch` |
| visual_qa | all checks PASS | thresholds: mouth_aspect_max 0.75, mouth_eye_width 0.20-0.85, mouth_off_center 0.18, cavity_over_mouth_bottom 2 px, cavity_height_ratio 1.2, halo_bright_frac 0.05, sliver_px 40, composite_mae 6.0, composite_ssim 0.985, eye_center_shift 0.15 |
| compare | source-preserving composite | the harness `reconstruction.png` is NOT a fidelity reference: MAE 21.57, SSIM 0.9185 (face blanked - built from low-res full layers). Layer stack only: 5.45 / 0.9903. Source-preserving: MAE 0.0 (visible px exact) / SSIM 0.9973 |

## 3. Quality bar checklist

A GOOD result looks like:

- **Decomposition**: `HARNESS_OK`, 50 full + 50 head layers, body + head PSDs + depth PSD + `metrics.json` (V3: 850.3 s, 10.34 GB peak). Head dir is the 2x face crop the rig actually uses.
- **Semantics**: `layer_semantics --strict` reports 0 content mismatches; painted face identified by content, not by name.
- **Composite fidelity**: source-preserving composite MAE <= 6.0 and SSIM >= 0.985 (visual_qa thresholds); the repo's best measured is MAE 0.0 / SSIM 0.9973.
- **Mouth**: cavity inside the lips, mouth centered under the eyes, >= 80 dark px for the Forge detector (measured 542 on the refined face).
- **Rig**: sil_iou ~0.9875 (never 0.20), chin_mae 3.6 (never 9.5), hair strands present (V3: 30 layers, 8 back + 7 front strands), and a CHANGED k2d sha vs the previous build.
- **k2d-live**: PASS (Laws 8-15), runtime errors = 0, non-zero safe envelope (yaw ±13.3°, pitch +8.5/-12.3°), featureGlue 0.00 px.
- **visual_qa**: every check PASS. Known documented warns (not blockers): `chin_notches` (7 px), `bust_cups` (radii 23.2/22.0 - needs a VLM), `hair_dedup_iou` 0.24-0.37, `hair_white_fringe` (2.4k soft-edge px).
- **Stage**: registered as its own character, lip sync verified in a real browser.

## 4. Five riskiest steps for V4

1. **ALONSO decomposition + retrieve.** SSH resets and copy-back failures have lost work before. Mitigation: check reachability first (`studio.py doctor`), run `--device alonso --psd`, never delete remote outputs until `metrics.json` and 50+50 layers are local and verified.
2. **Layer naming / crop mapping.** A refinement applied to `face.png` (armor) or a head-crop layer with full-canvas coordinates looks plausible until the expression sheet exposes it. Mitigation: `layer_semantics --strict` first; refine full-canvas layers only; use `head_crop_meta.json` for head-dir work.
3. **Open-mouth cavity.** Cavity larger than the lips (or < 80 dark px) silently breaks the mouth morph. Mitigation: keep the cavity inside the lips, paint the dark core last (self-checked), raise minimums to 16x12 at full-body scale, and run `visual_qa` after repair and after rig.
4. **Stale PSD / identical-sha no-op.** A rebuild that did nothing still exits 0. Mitigation: record the k2d sha before and after every rig; expect a change; if it is identical, find which input did not change instead of registering.
5. **k2d-live gate.** "Ran with zero console errors" is not PASS; the gate fails on mouth-center disagreement, rest-chin alignment, yaw envelope and feature glue. Mitigation: run `site qa` / `site release-gate` on the registered bundle, require PASS + envelope numbers, and keep the feature-glue/envelope patch applied in `forge-src`.
