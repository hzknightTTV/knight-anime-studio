# REPO EVAL - PachiPakuGen (kazuya-bros)

Date: 2026-12-19. Scope: evaluate
https://github.com/kazuya-bros/PachiPakuGen for automatic expression generation and
integrate the useful subset into the V4 head-layer pipeline
(`D:\ChatGPT-Work\knight\knight-2d-lab`).

**Method:** shallow clone into `C:\Users\hzknight\AppData\Local\Temp\repo-eval\PachiPakuGen`,
read file by file (README claims not trusted), then ran the reusable pieces on CPU only -
no GPU jobs, no ComfyUI calls, no edits to existing lab scripts, no commits.

## 1. Verdict

**ADAPT.** PachiPakuGen is not an expression generator and does not replace
`expression_sheet.py`, but three of its mechanisms are directly useful and one exposed a
real defect in our blink variants. Its Tauri GUI and SpriTalk motion format are out of
scope for a headless Live2D lab.

| Aspect | Finding |
|---|---|
| What it is | Windows desktop app (Tauri 2: React 19/TS frontend, Rust backend, Python 3.12 helper scripts) that turns one illustration into SpriTalk expression/motion materials through a 7-STEP workspace |
| Automatic expression generation | **No.** Its 7 expression materials (`eyes-closed`, `mouth-closed`, `mouth-a/i/u/e/o`) are authored *outside* the app (Codex ImageGen, another image AI, or by hand); the app only writes the prompt, composites returned parts back, decomposes them with See-Through and interpolates frames with RIFE |
| Smile / angry / surprised | Not a concept in the repo at all - scope is blink + lip-sync ("pachi paku") and body/head motion effects |
| Models / APIs | See-Through official implementation (Apache-2.0, downloaded at first setup, pinned `e4cb250`), Practical-RIFE v4.9.2 ONNX (MIT, bundled, DirectML or CPU), Codex ImageGen (external, online, optional); no SAM3 in v0.4.x |
| Offline | RIFE, the motion lab and the live view run offline once installed; See-Through needs its one-time model download (this lab already runs See-Through); Codex is an external service |
| License | Own code MIT; See-Through Apache-2.0; Practical-RIFE MIT (hzwer); third-party notices are complete and hash-pinned |
| Last activity | HEAD `629e634` 2026-09-22 07:20 +0900, v0.4.1 (CHANGELOG 2026-09-21) |
| Dependencies | Node >= 20.19, Rust stable, Tauri 2, React 19, Vite 7; Python 3.12 with cv2/numpy for helpers, torch/onnx only for the RIFE exporter |

Why ADAPT rather than ADOPT or REJECT:

- **Not ADOPT** - it is a GUI app that produces SpriTalk frame materials, not a headless
  step in our Live2D pipeline; its expression inputs must come from an image AI we do not
  run locally, and its See-Through setup duplicates what our lab already has.
- **Not REJECT** - the RIFE ONNX model + exporter, the mask-based part composite and the
  vowel material taxonomy are real, local, reusable engineering.

## 2. What was integrated

New file only: `scripts/expression_gen.py` (no existing script edited). It imports
`expression_sheet.py` for the shared primitives (layer loading, alpha compositing, mouth
mapping through `head_crop_meta.json`) and adds:

| Variant group | Names | Adapted from |
|---|---|---|
| Vowel mouths | `mouth_a` `mouth_i` `mouth_u` `mouth_e` `mouth_o` | PachiPakuGen's fixed 7-material set - it matches the A/I/U/E/O viseme weights our stage voice track already carries (`voice_<id>.json`) but the sheet never had art for |
| Mask composite | `mouth_open` | `scripts/codex_expression_job.py`: `infer_edit_mask` -> `keep_nearby_components` -> boundary colour match -> composite inside mask. Replaces the rectangular paste (visible chin/neck seam) |
| RIFE in-betweens | `eyes_blink_25/50/75`, `mouth_open_50` | `src-tauri/models/rife.onnx` (Practical-RIFE v4.9.2, dynamic ONNX) run through onnxruntime **CPUExecutionProvider** |
| Two-eye blink | `eyes_half`, `eyes_closed` | Fixes a measured `expression_sheet.lid_variant` defect: it takes the **largest eyewhite component only**, so only one eye ever got a lid. `expression_gen` paints one lid per component, samples lid skin from the cheek band (sampling beside the eye rows picked up eyeliner and painted a dark bar) and draws a tapered lash curve instead of the whole eyelash bbox squashed into a band |
| Brow compositions | `surprised`, `angry` | Translate-only brow moves + mouth/eye combinations, all from the character's own layers (no hallucinated art) |

Output layout matches `expression_sheet.py` (`<out>/<name>.png`) plus a manifest:

```
python scripts\expression_gen.py --layers outputs\studio\knight_operator_v4\head\knight_operator_v4 ^
    --open-mouth outputs\studio\knight_operator_v4\open_mouth.png ^
    --out outputs\studio\knight_operator_v4\expressions_gen --id knight_operator_v4 --scale 2.0 ^
    --rife-model <PachiPakuGen>\src-tauri\models\rife.onnx
```

15 variants are written to `outputs/studio/knight_operator_v4/expressions_gen/`
(individual PNGs, `expression_sheet_gen.png`, `manifest.json` with one entry per variant:
method, parameters, source box, mask pixel count, RIFE timings). Without
`--rife-model` the script still produces 11 variants; onnxruntime is imported lazily.
`studio.py register` does not consume the manifest yet - that would be a change to an
existing script, out of scope here.

## 3. Quality comparison (honest)

The committed `outputs/studio/knight_operator_v4/expressions` sheet predates the latest
face refinement, so it was regenerated from the current layers into a temp dir for a fair
method comparison (`expression_sheet.py` vs `expression_gen.py`, same inputs).

| Variant | Old (`expression_sheet.py`) | New (`expression_gen.py`) | Verdict |
|---|---|---|---|
| `eyes_half` | Lid painted on the right eye only; left eye fully open; dark bar | Both eyes lidded with feathered skin-toned patches, lower iris kept | New is symmetric and readable; still a flat patch, no true lid crease |
| `eyes_closed` | Same one-eye defect; dark bar with a pink iris sliver below | Both eyes closed, no iris sliver, tapered lash curve | Clearly better, still slightly rectangular at the patch sides |
| `mouth_open` | Full rectangular guide paste - fuller lower-lip shift but a visible seam across chin/neck (`head_crop_meta` mapping is correct; the seam is the paste edge) | Mask-composited: no seam, cavity + teeth + tongue kept; mask threshold tuned (78th pct, dilate 5) so the lower-lip edit is not clipped | New wins on seam; opening slightly smaller than the raw paste |
| `mouth_smile` | Widened neutral mouth - weak, reads as a wider resting mouth | Not regenerated: PachiPakuGen has no smile concept and nothing here improved it | Unchanged; smile remains the weakest expression |
| Vowels `a/i/u/e/o` | Did not exist | Geometric openings warped from the painted cavity (`i` flat-wide, `u` small, `e` medium, `o` round; `a` = the painted open mouth) | New capability; approximations, not painted art |
| `surprised` | Did not exist | Brows raised 10 px + round mouth | Plausible but subtle |
| `angry` | Did not exist | Brows lowered 8 px + 6 px inward, eyes at 45% | Reads "serious" more than angry - subtle |
| `eyes_blink_25/50/75` | Did not exist | RIFE v4.9.2 interpolation open -> closed | Good after the two-eye endpoints; 50% reads as a natural half blink |

Residual limitations, stated plainly: the lids are flat skin patches (no eyelid shading or
crease), the vowel mouths are warps of one painted cavity rather than five painted
shapes, the brow compositions are translation-only, and RIFE output has no alpha
reasoning - the script keeps the alpha from the endpoints, which is valid here because the
face silhouette is identical in each pair.

## 4. Technical details

- Repo HEAD `629e634` (shallow clone), v0.4.1; cloned at
  `C:\Users\hzknight\AppData\Local\Temp\repo-eval\PachiPakuGen`.
- Bundled RIFE model: `src-tauri/models/rife.onnx`, 21,457,925 bytes, SHA-256
  `0f9f5d969d5221db40a30cc1c4ca9e66d34a408d8bdf146256121ed0304a25a6` (matches the
  repo's THIRD_PARTY_NOTICES). Inputs `img0 [1,3,H,W]`, `img1 [1,3,H,W]`,
  `timestep [1]`, float32, RGB 0-1, H/W dynamic and internally padded to multiples of
  64; output `[1,3,H,W]`. `timestep` 0 = img0, 1 = img1 (verified by MAE against the
  endpoints: blink_25 is closest to open, blink_75 to closed).
- CPU cost measured in this session: 0.1-0.6 s per 320x320 face crop with
  onnxruntime 1.32.0 `CPUExecutionProvider`; 4-frame batch 5.0 s idle and 59.0 s while
  other benchmarks saturated the CPU. No VRAM used; weight file is 21 MB, negligible next
  to See-Through (our measured peak 10.34 GB / 821.7 s on RTX 2060).
- The RIFE model is **not vendored** into the lab (21 MB binary): pass `--rife-model`.
  Copying it into `toolchain/` is a decision for the parent session.
- V4 head layers: `outputs/studio/knight_operator_v4/head/knight_operator_v4`
  (`head.png` is the painted face, `face.png` is armor; `head_crop_meta.json`
  box `[314, 0, 674, 360]`).
- Verified commands (CPU only):
  `env-seethrough\Scripts\python.exe scripts\expression_gen.py ...` (15 variants,
  compile clean, onnxruntime CPU provider only).
- No commits or pushes; only new files were created (`scripts/expression_gen.py`,
  this report, and the `expressions_gen/` outputs).
