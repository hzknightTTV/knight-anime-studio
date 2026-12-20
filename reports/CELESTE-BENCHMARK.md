# Celeste as a facial-animation benchmark - what she has that we don't

Date: 2026-12-20.  Scope: Celeste (`oc_celeste`, Forge's NB3 demo bundle) vs
KNIGHT Operator V6 (`knight_operator_v6`).  Celeste is the quality benchmark,
not an artistic template: every finding below is about technique.

## 1. Bundle inventory (measured from the .k2d model JSON)

| | Celeste | Operator V6 |
|---|---|---|
| Layers | **48** | 31 |
| Face/eye/mouth layers | 26 | 19 |
| Closed-eye layers (`閉じ目`) | **2 (R/L)** | none |
| Pupil layers (`瞳孔`) | **2** | none |
| Eye highlight layers (`ハイライト1`) | **2** | none |
| Under-jaw layer (`顎裏`) | **1** | none |
| Separate middle/back hair | `後ろ髪`, `中髪` | `後頭部`, `後髪右束/左束` |
| Accessory physics | **2 pendulums (earrings)** | none |
| `paintedBlink` | **true** | absent |
| `faceOutlineless` | **true** | absent |
| `faceCenterUV` | **present** | absent |
| `pipeline` | `nb3` | absent (local See-through) |
| `browAmp` | **15** | 8 |
| Mouth meshes (`p2lMouth`) | 4 | 4 |

The decisive difference is not the layer count itself: Celeste has the
*semantic* parts a face needs for expression - a painted closed eyelid, a
separate pupil, a separate highlight, and an under-jaw piece. Those are the
layers the stage engine already knows how to animate (`閉じ目`, `瞳孔`,
`ハイライト`, painted blink logic in `stage/k2d/engine.js`), so her blink is a
crossfade between finished drawings instead of a geometric squash of one eye.

## 2. Model-level findings

- `paintedBlink: true` - blink swaps to the painted lid; ours deforms the open
  eye, which is why the eyelid can look pinched.
- Separate `瞳孔` and `ハイライト1` - the engine moves the pupil and glint
  independently of the iris (`innerEye`, lens glint logic), giving gaze life.
- `faceOutlineless: true` + `faceCenterUV` - the face is fitted without a hard
  outline and the UV centre is known, so head rotation keeps the features
  registered.
- `browAmp 15` vs 8 - Celeste's brows travel nearly twice as far per unit of
  expression.
- Earring physics - secondary motion sells the head turn even when the face
  itself is static.
- Celeste's `tune` envelope is *tighter* than V6's (yaw 14 vs 26, pitch
  9/13 vs 16/24, roll 10 vs 16). She looks better while moving less; V6 allows
  more rotation but is less controlled.

## 3. Mouth

- Celeste at `mouth=1` shows upper teeth, a tongue, a lip rim and a shaded
  interior. V6 was a flat black oval.
- The raw `口P2L_*` textures look vertically stretched in the review sheet by
  design: they are atlases, and the mesh maps a small UV region onto the mouth.
  The P2L layers are also marked `hidden` in the model JSON, but the
  `p2lMouth` meshes still sample them - so they are internal rig data, not dead
  layers.
- Decoding the mesh UVs: `ArtMeshMouth3` samples a 2109-texel region of
  `口P2L_0`; at rest that region maps to a 39 x 8 px mouth. The atlas region
  was one dark blob with no interior art.

**Fix implemented:** `scripts/mouth_interior.py` inverse-maps every sampled
texel through the mesh's own rest geometry and repaints an anatomical interior
(cavity depth, teeth band with separations, tongue, gums, gloss) only where the
mesh samples. Measured on the sampled texels: detail 5.56 -> 15.88, chroma
11.8 -> 15.4. The bundle was patched surgically, backed up and registered; the
live stage now shows a warm interior instead of pure black. It is an
improvement, not parity - Celeste's interior is real illustrated artwork.

## 4. Review-sheet fixes

- Atlas layers are now labelled `(mouth atlas)` and drawn dimmed with a
  `HIDDEN / INTERNAL` badge, so a stretched atlas is no longer mistaken for a
  final appearance.
- Labels use a CJK-capable font (Yu Gothic) and wrap; the previous default PIL
  font could not render the Japanese layer names.
- Component tiles are larger.

## 5. What remains (generalizable work)

1. **Painted blink / pupil / highlight layers for our characters.** The engine
   supports them, but our decomposition has no such layers. This needs either
   a re-decomposition with those semantics or a layer-generation pass (pupil
   and highlight can be extracted from the iris; a closed lid can be painted
   from the upper-lid/lash art). Highest expected gain for facial naturalness.
2. **Under-jaw layer** for open-mouth + head-up poses.
3. **Stage driver curves**: blink anticipation/settle, saccade gaze, brow and
   cheek coordination, jaw/viseme smoothing. These are code-only improvements
   and are the fast path.
4. **Physics on accessories** (pendulums already supported by the engine).
5. **Generalize** the mesh-aware atlas reconstruction to every P2L/lens/eye
   atlas, and add it to the workspace as a one-click polish.

## 6. Validation

Live captures were taken from the running stage at `mouth=0/0.6/1` for V6 and
Celeste.  Review sheets: `outputs/studio/knight_operator_v6/p2l_diag/`
(`celeste_face_open.png`, `stage_mouth_open_crop_after2.png`,
`P2L_0_painted_sampled.png`).
