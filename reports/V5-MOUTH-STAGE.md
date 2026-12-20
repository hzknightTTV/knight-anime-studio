# V5 mouth stage - RESOLVED (2026-12-19)

`studio.py rig knight_operator_v5` originally failed with

```
[decompose] seethrough error: [knight_operator_v5] open_mouth_png did not produce any mouth layers
```

## Root cause (measured with a debug-instrumented Forge build)

Two independent V5-specific problems stacked:

1. **Translucent face layer** - See-through emitted the V5 face with median alpha 56
   (V4: 255). Forge erodes `face.alpha > 200` by 13 px for its mouth guard; only 235 px
   survived and none reached the mouth. `repair_layers.py` now makes a measurably soft
   face opaque where alpha > 24 (reconstruction MAE vs source 6.01 -> 2.76; V4 untouched).
2. **Head layers in the wrong space** - after the head pass, Forge printed
   `mouth_bbox=499,45,508,51` while the real mouth is at 494,129-517,143. The split
   head pass composites its layers on the FULL canvas at `head_xy`, but the PSD
   assembly (`decode_head_part_raw`) reads head-dir layers as a head-crop square,
   so it resized the full-canvas mouth to the 360 px crop and pasted it at the crop
   origin. The legacy non-split path wrote crop space, which is why V4 rigged fine.

## Fix

- `scripts/run_decompose.py`: `rebase_head_layers(head_dir, box)` crops the nine head
  parts the assembly reads (ears, earwear, eyebrow, eyelash, irides, eyewhite, eyewear,
  nose, mouth) to the head box and rescales them to 1024 right before `merge_groups`.
- `scripts/repair_layers.py`: `normalize_face_alpha()` (see above).

## Verification after the fix

```
[dbg_mouth] face_bbox=464,47,539,153 mouth_bbox=494,129,518,144
[dbg_mouth] face_in_px=2959 m_px=261
[dbg_mouth] cav_comps=6 best_area=182
[painted_mouth] cav=(20x12) reg_shift=(0,0) (1:1 artist-registered)
[dbg_mouth] layers closed=0 up=302 low=128 oral=303
```

The rig completed, the strict VLM gates were skipped as documented, the assembled PSD
was packed directly (`build --quality 94`) and `k2d_bundle.py --fix-mouth` ran.
`closed=0` means the painted closed-mouth duplicate is absent (the rest mouth comes
from the face layer); the mouth group carries upper lip, lower lip and oral cavity.

## Notes

- A third layer defect was found afterwards: V5's eyewhite covered 166x223 px down to the
  chest (V4: 56x9). The eye assembly produced a 237x183 px right eye group, failing k2d-live
  Law9. `repair_layers.py::clip_eyewhite()` clips it to the irides-anchored box; V5 then
  passes k2d-live and en-audit.
- Visual follow-up: the face texture itself carried a gray "mask" over the eyes and a pale
  oval at the mouth. Replacing the eye area with source skin (punched to the eye layers) and
  pasting the source into the lower face removed the mask and the sticker look. A rig after
  a face change can reproduce the previous sha - `studio.py rig` now warns on that
  (identical-sha guard) instead of shipping silently.
- The legacy non-split decomposition was tried for comparison but its head pass took 58 min;
  the job was stopped after it sat idle for 45 min following its PSD writes.
- forge-src is gitignored; the exe is built with `scripts/build-forge.sh` via Git Bash.
  Stop the stage server and any stray live2d-forge process first - Windows cannot
  replace a running exe.
- Backups: `forge-src/live2d-forge.exe.bak-20261219` (pre-rebuild original).
- The temporary `[dbg_mouth]` prints were removed before the final build.
