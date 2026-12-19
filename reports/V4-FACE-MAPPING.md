# V4 face-layer mapping - resolved

Character: `knight_operator_v4` (lab `D:\ChatGPT-Work\knight\knight-2d-lab`).
Shipped bundle: `outputs/studio/knight_operator_v4/knight_operator_v4.k2d`
sha256 `BDD24651294F58E08868238FA6749B542921D5F64A13EB9E170E174C3DE6F01E`.

## 1. Answers

- **Which See-through layer feeds the 顔 slot:** `full/knight_operator_v4/face.png`
  (full-canvas See-through part `face`). It is packed into the assembled PSD layer
  `顔` and becomes the k2d texture `輪郭ベース` in group `頭/顔/輪郭`.
- `head/knight_operator_v4/face.png` is a **secondary** contributor only: at the 2x
  pack it refines the jaw rim of `顔` (`apply_face_2k_refinements`). It does change
  the final k2d (measured below), but it is not the face texture.
- `full/head.png` and `head/head.png` are **dead inputs** - nothing in the
  See-through PSD assembly ever reads them.
- **Does the refined n005 artwork reach the bundle: NO.**
  `head/head.png` is byte-identical to `n005.png`
  (sha256 prefix `F94BD77AF1CD56DF`), and the assembled PSD rebuilt *after* that
  paste is byte-identical (`EBCA2036...`) to the PSD built *before* it. The k2d
  therefore did not change.

## 2. Mapping chain (V4 uses the See-through path, not the nb3 split path)

### 2.1 Actual V4 chain

```
outputs/studio/knight_operator_v4/full/knight_operator_v4/face.png   (See-through part "face", 1024x1024)
  -> psd_pipeline stage1: st.layers["face"]
       forge-src/packages/psd_pipeline/src/stages_a.pion:575-597  ("face","face",true)
  -> pack_rgba_2048("顔", face)  +  apply_face_2k_refinements
       forge-src/packages/psd_pipeline/src/pack_psd.pion:140,352
       forge-src/packages/psd_pipeline/src/pack_helpers.pion:1131,1574-1576,1700
       (2x because --seethrough-head-dir is set: pack_helpers.pion:523)
       (jaw rim blend reads head/knight_operator_v4/face.png: pack_helpers.pion:1798-1810)
  -> assembled PSD layer "顔" in group "顔"   (2048x2048)
       forge-src/packages/psd_pipeline/src/pack_psd.pion:382-387
       measured bbox (913,94,1067,295)
  -> k2d builder (non-nb3 path, detected by the layer name 顔)
       forge-src/packages/k2d/src/builder.pion:467-471 (nb3 = false when "顔" is present)
       face_up = get_up_or("顔")            builder.pion:515
       emit_layer("輪郭ベース","頭/顔/輪郭", face_up)   builder.pion:919
  -> k2d bundle layer [10] "輪郭ベース" path "頭/顔/輪郭"
       box (915,94,157,202), mime image/webp (VP8L lossless), len 25664
```

Same PSD slot also produces `頬` (from `頬紅`), `鼻`, the eye layers and the
mouth/P2L layers; `輪郭ベース` is the face texture itself.

The rig command is `scripts/studio.py:490-539`: `forge run rgba.png --backend
seethrough --seethrough-dir full --seethrough-head-dir head ...`; when verify
fails it re-packs the assembled PSD with `forge build <psd> -o <k2d> --orig
rgba.png --quality 94` and then runs `k2d_bundle.py --fix-mouth`. The build
manifest (`forge_work/knight_operator_v4.build_manifest.json`) confirms
`seethrough_dir=full`, `seethrough_head_dir=head`, `dual_scale_active=true`,
`output_scale=2`, and a 25-layer PSD containing `顔`.

### 2.2 The nb3 split chain (what the handoff suggested) - not used by V4

For completeness, if the nb3 backend had been used:

```
split_layers/head_base_layer_00.png
  task "head_base" (sem "face", layer_specs[0] = face_skin_complete)
     forge-src/src/nb3_forge_plan.pion:2029-2054
  split_source(root,t,0) = root + "/split_layers/head_base_layer_00.png"
     forge-src/src/nb3_admission.pion:287-291
  instance renamed "face_complete" for head_base i==0
     forge-src/src/nb3_admission.pion:388-394
  PSD layer "face_complete"   (nb3_forge_asm.pion:1504-1535)
  k2d "輪郭ベース" inherits from "face_complete"
     forge-src/packages/k2d/src/nb3_builder.pion:3721
```

`split_task` (`nb3_admission.pion:257-259`) and `split_plan_coverage`
(`:261-275`) only validate that `head_base` exists when the `face` semantic has
pixels; the instance that matters is `head_base_layer_00` = `face_skin_complete`
-> `face_complete`. There is **no** layer named `顔` in the nb3 path and no
`head_base_layer_01` face slot. Both pipelines converge on the same k2d texture
name `輪郭ベース`.

## 3. Evidence

### 3.1 The shipped k2d embeds PSD 顔

- Decoded `輪郭ベース` from the bundle (`k2d_bundle.read_bundle`, payload slice
  off=1730654 len=25664): 157x202 webp, alpha>8 = 20940 px, mean RGB
  (159.35,137.97,136.66).
- PSD `顔` layer: bbox (913,94,1067,295), alpha>8 = 20938 px, mean RGB
  (159.32,137.95,136.62). Correlation 0.89, MAE 6.8 (remaining difference is
  `clean_eye_ink` + small rotation); alpha counts match within 2 px.
- Payload cross-check: rebuilding the k2d from the shipped assembled PSD in a
  temp copy reproduces the shipped bundle's texture payload **byte-for-byte**
  (all 30 layers); the model JSON is identical except `bustCups` (present in the
  shipped bundle) and JSON serialization order. The shipped PSD itself is
  reproduced byte-for-byte from the shipped inputs (`EBCA2036...`), so the temp
  experiments below are faithful.

### 3.2 顔 comes from full/face.png, not full/head.png

- Alpha-area at 2x against the embedded face (alpha>8): `full/face.png`
  19838 (embedded 19867, IoU 0.951) vs `full/head.png` 22435 (IoU 0.870).
  Using alpha>0 x4: face 21312, head 23968 - the handoff already measured these.
- Source: `stages_a.pion` loads only `face.png` for the `face` slot;
  `head.png` appears nowhere in `forge-src/packages/psd_pipeline`.
- Controlled re-assembly in a temp copy (no GPU, Forge CPU pipeline):
  - unchanged inputs -> PSD `顔` pixel-identical to the shipped PSD, and the
    whole PSD byte-identical to `EBCA2036...`;
  - pasting n005 into `full/face.png` (`paste_region`, head box
    `[314,0,674,360]`, feather 16) -> PSD `顔` bbox changed
    (913,94,1067,295 -> 913,94,1068,295), chin_mae 2.12 -> 2.92, a new
    `chin_notches` verify failure, and every k2d layer texture changed
    (`輪郭ベース` len 25664 -> 25804, mouth curves changed);
  - pasting n005 into `head/face.png` -> chin_mae 2.12 -> 1.99 and a different
    k2d (only the jaw rim derives from this file).

### 3.3 n005 is not in the bundle

- `head/head.png` == `outputs/evolve/operator_v4_face_head/images/n005.png`
  byte-for-byte (`F94BD77AF1CD56DF...`); `full/head.png` is the corresponding
  full-canvas paste (`37847EEA...`).
- `head.png` mtime 13:39:29. The PSD built at 13:39:45 is byte-identical
  (`EBCA2036...`) to the PSD from 13:08:11 (moved aside as
  `knight_operator_v4.psd.stale`), i.e. the paste changed nothing in the
  assembly. The k2d at 13:39:47 kept `BDD2465129` (manifest records the same
  sha for both rig entries; the `d73e26509a` quoted in the handoff is not the
  shipped bundle).
- Since `head.png` is never read, neither the head-space nor the full-canvas
  copy can reach `顔`.

## 4. Recommendation (executable)

Paste the refined artwork into **full/face.png** - the only full-canvas layer
that feeds the 顔 slot. Optionally also into **head/face.png** (jaw-rim
refinement at 2x). Do **not** spend any more effort on `head/head.png` or
`full/head.png`.

Back up first (`.orig` already exists from repair and is *older* than the
current files, so make a dedicated backup), then paste:

```powershell
$py = "D:\ChatGPT-Work\knight\knight-2d-lab\env-seethrough\Scripts\python.exe"
$code = @'
import sys, json, shutil
sys.path.insert(0, r'D:\ChatGPT-Work\knight\knight-2d-lab\scripts')
from pathlib import Path
from evolve import paste_region
lab = Path(r'D:\ChatGPT-Work\knight\knight-2d-lab')
d = lab / 'outputs/studio/knight_operator_v4'
n005 = lab / 'outputs/evolve/operator_v4_face_head/images/n005.png'
box = json.load(open(d / 'head/knight_operator_v4/head_crop_meta.json'))['box']  # [314,0,674,360]
targets = [
    (d / 'full/knight_operator_v4/face.png', box),          # REQUIRED: feeds PSD 顔 -> k2d 輪郭ベース
    (d / 'head/knight_operator_v4/face.png', (0, 0, 1024, 1024)),  # OPTIONAL: 2x jaw rim only
]
for tgt, b in targets:
    bak = tgt.with_name(tgt.name + '.pre_n005')
    if not bak.exists():
        shutil.copy2(tgt, bak)
    paste_region(tgt, n005, b, 16, tgt)
    print('pasted n005 ->', tgt, 'box', b)
'@
$code | & $py -
```

Then re-rig and verify:

```powershell
# 1. record the sha before (BDD2465129...)
(Get-FileHash "D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v4\knight_operator_v4.k2d" -Algorithm SHA256).Hash
# 2. rebuild (the stale-PSD guard moves the old PSD aside because face.png is newer)
& $py "D:\ChatGPT-Work\knight\knight-2d-lab\scripts\studio.py" rig knight_operator_v4
# 3. the k2d sha MUST differ from BDD2465129... ; then inspect the face texture
$code2 = @'
import sys
sys.path.insert(0, r'D:\ChatGPT-Work\knight\knight-2d-lab\scripts')
from pathlib import Path
from k2d_bundle import read_bundle
p = Path(r'D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v4\knight_operator_v4.k2d')
raw, jl, model = read_bundle(p)
pay = raw[8+jl:]
for L in model['layers']:
    if L['name'] == '輪郭ベース':
        print('輪郭ベース', L['x'], L['y'], L['w'], L['h'], 'len', L['len'])
'@
$code2 | & $py -
# 4. gates
& $py "D:\ChatGPT-Work\knight\knight-2d-lab\scripts\visual_qa.py" --id knight_operator_v4
& "D:\ChatGPT-Work\knight\knight-2d-lab\forge-src\live2d-forge.exe" site qa
```

Expected: `輪郭ベース` len changes from 25664 (and its decoded pixels differ);
the k2d sha changes. In the temp probe the same face paste changed every layer
texture and the mouth curves, so an identical sha means the paste did not land
(check the file mtime and that the stale-PSD guard printed "rebuilding").

Caveats measured in the probe: the 360-px downscale of n005 into the full
canvas raised chin_mae (2.12 -> 2.92) and triggered `chin_notches`; if the QA
regresses, use a face-tight mask (skin only) instead of the full head box, and
keep `head/face.png` for the jaw rim. The eye textures (`白目*`, `瞳ベース*`,
`上まつ毛*`) come from the separate `eyewhite`/`irides`/`eyelash` See-through
layers - a face paste does not refine the irises or lashes.

Rollback: `Copy-Item face.png.pre_n005 face.png -Force` (same for
`head/face.png`), then re-rig.
