# Live2D Forge flagship (oc_celeste) vs our pipeline - investigation

Date: 2026-12-19. Sources: local pinned checkout `forge-src` (pengx17/live2d-forge @5981d042),
upstream README, `characters.json`, the shipped flagship bundle `stage/oc_celeste.k2d`,
`stage/expressions/oc_celeste.json`, and the Forge CLI probes.

## 1. How the flagship was produced (evidence)

- `characters.json`: `oc_celeste` has `"pipeline": "nb3"` with `orig` under
  `work/oc_celeste/nb3_work/stage0/orig_2k.png` (work dirs are gitignored - not shipped).
- Upstream README: NB3 = hosted Nano Banana 3 decomposition (`GEMINI_API_KEY`),
  35-60 layers (perception maps, <=6-layer single-hop multi-scale splits, open-coat
  plackets, auto blink guide, z-order DAG). See-through = free GPU alternative,
  ~31-37 layers on a 24GB card.
- Showcase credits (recovered earlier): "NB3 44 layers -> 47-layer .k2d"; mouth/back-hair
  guides from Gemini `gen-guides`; voice from Gemini TTS.
- `stage/expressions/oc_celeste.json`: painted-expression profile with a cheek rect,
  5 lid samples (`closed`), and five poses (smile, curious, shy, wink, sigh) driving
  brow, gaze, blush, mouth form/width/funnel, lip and lid offsets. Paired with a PNG
  cheek layer of the same basename.
- Stage manifest: `zoom` 1.12, `offsetY` 44, `mouthScale` 0.86, expressionGuide loaded.

## 2. Structural comparison (live probes)

| | flagship oc_celeste | our knight_operator |
|---|---|---|
| probe | `layers=48 physics=2 p2lMouth=true pipeline=nb3 1.66MB` | `layers=29 physics=0 p2lMouth=true pipeline=seethrough 2.07MB` |
| decomposition | hosted NB3 (paid, excluded here) | local See-through dual-scale on RTX 2060 |
| guides | Gemini open-mouth + back-hair guides | local painted mouth guide, no back-hair guide |
| expressions | painted expression guide + cheek PNG | viseme/acting tracks only |
| voice | Gemini TTS | Kokoro-82M local |
| physics | 2 chains in bundle | 0 (procedural strands at runtime) |

## 3. Where the quality difference comes from

1. Layer count and separation: NB3 yields ~44-60 semantically separated layers (locks,
   coat panels, accessories) vs our ~23-29 assembled layers. More independently
   deformable parts = better hair/coat motion and less seam distortion.
2. Guides: the flagship's back-hair clean guide and open-mouth guide are generated
   images; ours are synthetic paintings from the mouth layer.
3. Painted expressions: the expression guide gives five authored moods; our stage
   animates tracks only.
4. Fidelity gates: the same Forge verifier applies to both; the flagship is shipped
   only after passing release gates with a VLM critic (hosted, excluded here).

## 4. What is reproducible locally and what is not

- Reproducible: Forge assembly/stage (same compiler for both backends), our
  See-through decomposition, local guides, Kokoro voice, source-fidelity repair.
- Not reproducible without paid/hosted services: NB3 decomposition itself, Gemini
  guides/TTS, hosted VLM critic. These stay excluded by the zero-paid-API policy.

## 5. Controlled comparison notes

A true identical-artwork A/B against NB3 is impossible in this lab (no
GEMINI_API_KEY, paid). Instead we compare our own pipeline variants on identical
source artwork and inspect the release-gate sheets (orig_vs_rest, dynamic_stress,
mouth_blink, micro_face, hair_stress) produced by `site release-gate`.

## 7. Fidelity audit (2026-12-19, second pass)

Measured against the source matte over the character region (215,642 px):

| Composite | MAE | SSIM |
|---|---|---|
| harness `reconstruction.png` | 21.57 | 0.9185 |
| layer stack only | 5.45 | 0.9903 |
| source-preserving composite | 0.0 (visible px exact) | 0.9973 |

Native-res face crop confirms it visually: the harness reconstruction blanks the
face; the source-preserving composite matches the original. Root cause: the
harness composite is built from the low-res FULL-dir layers only, where the head
is a tiny part of a 1024 image - the HEAD-dir layers (2x zoom) are what the rig
actually uses for the face. Action: `scripts/fidelity_composite.py` +
`studio.py compare` are now the standard fidelity check; the harness composite
is no longer used as a fidelity reference.

## 8. Improvements landed from this investigation

- Source-fidelity matte (transparent padding instead of opaque white): silhouette IoU
  0.20 -> 0.9875 against the source.
- Edge defringe + layer clipping to the source silhouette + soft-edge de-halo
  (`matte_rembg.py --defringe`, `clip_layers_to_source.py`, wired into `studio.py repair`).
- Layer color restoration from source art for all layers (earlier session step).
- `scripts/compare_stages.py`: labeled stage comparison sheets + Forge 1:1 diff-panel.
