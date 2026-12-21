# How the Celeste demo is made - frame by frame, and how we differ

Date: 2026-12-20. Sources inspected: `forge-src/stage/oc_celeste.k2d`,
`stage/k2d/engine.js`, `stage/modules/stage_app.js`,
`stage/k2d/head3d_k2d.js`, `stage/k2d/painted_expression.js`,
`stage/k2d/acting_director.js`, and Celeste's model JSON.

## 1. What the demo actually is

Celeste is a Forge demo built from a **hosted NB3-style decomposition**
(`"pipeline": "nb3"` in her bundle), then rigged and packed by Forge. Her
bundle is 48 layers and carries semantic parts our See-through decomposition
does not emit:

| Celeste | Operator V6 |
|---|---|
| 48 layers | 31 layers |
| `瞳孔R/L` (pupil), `ハイライト1R/L` (glint) | absent |
| `閉じ目R/L` (painted closed lid) | absent |
| `顎裏` (under-jaw) | absent |
| `paintedBlink: true`, `faceOutlineless: true`, `faceCenterUV` | absent |
| 2 earring pendulum physics | none |
| browAmp 15 | 8 |
| `後ろ髪` + `中髪` separate | `後髪右束/左束` + `後頭部` |

Her mouth is the same mesh system we have: four `p2lMouth` meshes
(`ArtMeshMouth3/2/MouthClose`, nv 175/198/198/396) with parameter grids,
opacity curves and bindings. The machinery is identical; the **artwork and
semantic parts feeding it** are what differ.

## 2. How one frame is made (exact flow)

1. **Frame loop** - `stage_app.js` `rafLoop()` (around line 908): compute
   `rawDt`, update drag physics, call `stepDirector(rawDt, null, false)`, then
   `player.draw()`.
2. **Direction / state** - `stepDirector` turns pointer, voice track,
   expressions and idle behaviour into the smoothed state `sm` (mouth open,
   vowels A/I/U/E/O, eye open, gaze, brow, cheek, head yaw/pitch/roll, body).
   Damping is applied per parameter (`sm.mouthOpen = damp(...)`) so motion is
   continuous rather than snapping.
3. **Live2D parameters** - `stage_app.js` around lines 840-870 writes the
   standard parameter names: `ParamMouthOpenY`, `ParamMouthForm`, `ParamA..O`,
   `ParamMouthFunnel`, `ParamMouthPuckerWiden`, `ParamMouthPressLipOpen`,
   `ParamJawOpen`, eye open/squint, gaze, brows, cheek, head angles.
4. **Engine update** - `player.update(dt)` resolves each layer through its
   deformer chain, updates physics (hair inertia, bow, bust, limbs, head 3D),
   evaluates the parameter table and builds the draw list.
5. **Draw list** - layers are walked in bundle order (`engine.js` around lines
   1811-1842). Special entries are inserted at the right place: corneal gloss,
   key-eye lash passes, `p2lMouth`, diff/expression layers, blush. Hair shell
   and back hair get their own ordering.
6. **Mouth meshes** - `p2lMouth.draw()` (`engine.js` 980-1050): for every mesh,
   reset vertices to `rest`, add grid-deformer offsets evaluated from the
   parameters (bilinear over two axes, linear over one), add explicit
   `bindings`, then apply the mouth group transform and upload. Opacity is
   evaluated from `opCh`; tint from `mulCh`/`mul`; draw through the GPU mesh
   with the P2L texture.
7. **Eyes** - `eyePart()` (`engine.js` 1151-1189): iris/pupil/highlight share
   the eye group but the pupil and glint get `innerEye`, lens glint offsets and
   an alpha envelope tied to lid aperture; the lash and lid are separate parts.
8. **Painted blink** - when `閉じ目` exists and `paintedBlink` is set, the
   closed lid is crossfaded by lid aperture instead of squashing the open eye
   (`engine.js` 1194+), with the lash curve `e.curY(x)` shaping the closure.
9. **Head 3D** - `head3d_k2d.js` `createHead3D()`: face rows from
   `model.curves.face`, a pivot below the chin, projection of every face/feature
   point with yaw/pitch/roll, plus neck and hair clump transforms.
10. **GPU** - the engine batches layers into WebGPU passes with mask passes for
    eye covers, then composites in draw order.

## 3. Where the naturalness comes from

- **Painted states, not just deformation**: Celeste has a finished closed lid,
  a separate pupil and a separate glint. At blink the engine can swap to
  painted art instead of compressing one open-eye texture.
- **Semantic layer inventory**: iris base / pupil / highlight / lash / lid are
  independent, so each can be moved with its own physics and alpha envelope.
- **Authored mouth atlas**: the P2L textures contain real lip, teeth and
  tongue paint, so the same mesh deformation yields a readable interior.
- **Expression guide**: `painted_expression.js` loads a JSON + cheek texture
  guide (`closed`, `poses[smile|curious|shy|wink|sigh]`, per-pose lid and lip
  landmark curves) and blends it with the base face.
- **Physics and secondary motion**: earring pendulums, hair inertia, bow and
  bust springs.
- **Face 3D fit**: `faceCenterUV` plus `faceOutlineless` keep features
  registered during head rotation.

## 4. What we already share

- Same WebGPU stage engine, same `p2lMouth` mesh format, same parameter names,
  same head-3D projection, same hair-clump flow-field concept.
- Claymore has already gained semantic facial layers (`facial_layers.py`:
  pupil, highlight, painted blink, under-jaw), a rebuilt mouth interior
  (`mouth_interior.py`) and a hair reconstruction pipeline.

## 5. What we still lack

1. The *quality* of the painted facial parts (ours are procedurally derived;
   Celeste's are illustrated).
2. A painted-expression guide (JSON + cheek texture) keyed to our characters.
3. Accessory physics on our rigs.
4. Semantic decomposition like NB3 that emits pupils/highlights/closed lids
   directly, instead of post-hoc layer generation.
5. A per-layer deformer/key audit: the `.k2d` model JSON stores only layer
   metadata; deformation is generated by the engine from parameters, so some
   Celeste behaviour is inferred from the engine code, not recovered from data.

## 6. Practical consequence

The fastest quality gain for Claymore is not a new engine: it is improving the
artwork and semantic completeness of the parts the existing engine already
animates (crown/hairline, eye parts, mouth atlas, blink), then validating in
the stage. The detailed plan is `reports/CLAYMORE-FIX-PLAN.md`.
