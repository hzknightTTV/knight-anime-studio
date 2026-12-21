# Separation & Krita refinement — 2026-12-21 (Project POLISH continuation)

Baseline verified at start: `main@630cb89`, clean, 232 passed. All work below
is uncommitted until the closeout commit; bundle changes are in
`outputs/studio/claymore/claymore.k2d` with `pre_*` backups beside it.

## 1. Crown lock split + hairline softening (Phase 1/2) — APPLIED

New generalized stage `scripts/crown_split.py` (+ tests):

- Detection in the crown band (above per-column hairline from the face layer):
  cross-layer NCC **0.5951** (the two layers carry the same crown painting),
  mirror NCC lower 0.418 / upper 0.327, flow-divergence ridge measured.
- Copy scores: back-head **22.27** beats front hair 20.57 (detail median
  22.6 vs 19.7; palette distance worse but detail/coverage dominate).
  Front hair adopts the back-head painting in-band (15,921 px), skin-guarded
  (warmth + below-composite skin test), then a Laplacian hairline blend.
- Gate (all pass): bundle IoU 0.9876→0.9876, coverage unchanged, face-skin
  MAE **0.0**, no new skin in hair, adopted detail-mean retention 93–96%,
  flat 0.0, no new oversaturation. Applied sha **`6f1a26d78a`**,
  backup `claymore.k2d.pre_crownsplit_20261221_025103`.
- Visual: zoomed crown crops before/after — the doubled contour arcs are
  gone; single coherent flow. Two blend defects were found and fixed during
  development: binary-zone softening reverting adopted paint, and float
  overshoot >255 wrapping modulo-256 into saturated speckles (now clamped;
  an oversaturation regression gate guards it).

## 2. Under-jaw placement bug (Phase 3 defect found by QA) — APPLIED

`facial_layers.under_jaw()` returns a **face-texture-local** origin, but
`build()` used it as bundle canvas coordinates. The 顎裏 crescent rendered
as a detached pink blob at the canvas corner (27,189) and poisoned every
render-space metric. Fixed in `facial_layers.py` (`canvas_origin`,
`build()` offset, plus `fix_under_jaw_placement` for existing bundles,
backed up `pre_underjawfix_*`). Claymore layer moved to **(961,269)**;
blob gone in renders, crescent sits under the chin.

Blink/gaze/mouth validation (live stage, knight-sync captures in
`outputs/studio/claymore/live_validation/`): eyeOpen 0 / 0.5 / 1 give three
distinct states (painted closed lid at 0, geometric half-lid at 0.5);
gaze + head turn + brow move together; mouthOpen 1 shows a dark interior
with teeth/tongue present but low contrast (see §6).

## 3. render_qa render-space fix (Phase 6) — VERIFIED PASS

`scripts/render_qa.py` had three render-space bugs:

1. `normalize()` stretched bbox crops to a square, distorting source and
   render by different factors → IoU crushed to **0.300**.
2. Silhouette metrics used the full mask, so the detached under-jaw blob
   expanded the bbox and poisoned coverage (0.24–0.45).
3. `layer_alignment` mapped bundle→source by scaling from the canvas
   origin and judged layers by bounding-box fill (legitimately empty
   between limbs/strands).

Fixed: aspect-preserving fit, main-component silhouettes for IoU/coverage/
profile (detached detection still sees the full mask), bbox-affine mapping
(bundle↔render is identity; render bbox↔source bbox), and a
pixel-inside-dilated-silhouette metric. Claymore now **PASS: IoU 0.9657,
coverage 0.974–0.995, profile corr 0.9989, no detached/misaligned layers**
(`outputs/studio/claymore/render_qa_after.json`). Remaining `auto_qa`
defects are decomposition layer-space checks on the outputs head/full PNG
working state (face/mouth PNGs renamed aside during facial recon), not
the shipped bundle — render-level classes are gone from auto_qa output.

## 4. Krita integration (registered plugin, headless jobs) — VERIFIED

Krita 5.3.5 is installed; its CLI has **no** `--python` flag, and passing a
`.py` file as an argument makes Krita error "unsupported file format"
(wrong integration path, corrected). The supported path is a registered
pykrita extension:

- `scripts/krita_plugin/knight_polish/` — `__init__.py` mirrors Krita's own
  `krita_script_starter` (`Scripter.addExtension(...)` with loader-injected
  globals) plus a `.desktop` service registration.
- Enablement (discovered in Krita's own `plugin_importer`):
  `[python] enable_knight_polish=true` in kritarc — installer backs up
  kritarc before writing.
- `scripts/krita_refine.py` installs the plugin and runs jobs:
  `krita.com --nosplash` with **no file arguments**, job JSON via
  `KNIGHT_KRITA_JOB` env var; the extension executes at startup (QTimer),
  writes a result JSON, and quits. The host polls the result file (the
  krita.com launcher exits before the job finishes).
- API findings (introspected on 5.3.5, all costly to learn by hang):
  `createNode(name, type)` takes exactly 2 args; creating a mask via
  createNode+addChildNode corrupts the document (save hangs);
  `Document.createTransparencyMask(name)` on the active node +
  Grayscale8 `setPixelData` works and saves; an ARGB payload to a mask
  also hangs save. `Selection.select` is rect-only in this binding —
  selections are provided as editable selection-mask nodes instead.
- Verified end-to-end (ok=true, .kra saved, exports correct):
  probe jobs (document/group/layer/mask/export), **Claymore validation
  doc** (13 layers: hair originals, gate-rejected candidate with
  transparency mask, face context incl. pupil/highlight/closed-lid/
  under-jaw parts, selection mask) at
  `outputs/studio/claymore/krita_refine_claymore/claymore_polish_validation.kra`,
  and **V6 validation doc** (6 layers) via the same generic
  `build_validation_job` — no character-specific coordinates anywhere.

Krita AI Diffusion is present as a user plugin in the pykrita dir but is
**not** driven headless by knight_polish: registered as manual/GUI-only
(`refine.krita_manual`), per-component gated like everything else.

## 5. Host-side cleanup ops — measured, NOT promoted (conditional)

`krita_refine.refine_layer` (purge / decontaminate / AA / split_locks):
on Claymore front hair the aggressive settings speckled strand tips
(AA islands + purge holes); conservative settings still purge warm
*shadow strands* — on this artwork warmth is not a safe skin proxy
(25% of the back-head texture is "warm" because it contains the face).
Visual gate rejected all variants vs the accepted texture. The ops ship
with conservative defaults (interior-only purge, den>0.25 edge support,
AA opt-in) and a `protect_mask` for face-containing layers, but promotion
requires separation_qa + enlarged visual review per component.
Lock splitting by eroded-seed CC yields **1 lock** for the front-hair
mass (bridges survive 5px erosion) — true lock separation needs
flow-watershed or manual Krita selection work (manual stage above).

## 6. Master-source benchmark (BiRefNet) — measured, NOT promoted

`scripts/component_benchmark.py` (generalized; reproduces these exact
numbers from a fresh CLI run) + `scripts/separation_qa.py`:

| candidate | detail_mean | transition | halo_sat | skin_frac | speckles |
|---|---|---|---|---|---|
| current bundle front hair | 27.18 | 1.877 | 2.94 | 0.0171 | 0 |
| M1 master-RGB (current alpha) | 27.45 | 1.877 | 2.78 | 0.0180 | 0 |
| M2 + BiRefNet alpha | 34.36 | 0.381 | 5.80 | 0.0259 | 0 |

M1 is parity (no localized win → not promoted). M2 is sharper (+26%
detail, crisp boundary) but halo saturation nearly doubles and the
silhouette expands into background wisps — needs artist mask work in
Krita, not automatic promotion. Tool availability measured: BiRefNet
weights cached + runnable via env-comfy (torch ROCm; required adding
`pip`-less `timm` via uv). ViTMatte/SAM2/LaMa: code present in env-comfy
but **no weights on disk** — registered conditional, not adopted.
Potrace: not installed.

Generalization: `separation_qa` baselines run on V6 hair unchanged
(V6 front hair detail_mean 8.2, flat 0.059 — the known V6 hair gap);
the generic Krita builder executed on V6 above. The capability is
registered as verified only for the plugin/benchmark/QA procedures;
promotion recipes remain gated per component.

## 7. Mouth (Phase 4) status

Current atlas detail 12.39 (plan proxy ≥15). A smooth-shading variant
(per-tooth steps, tongue groove, vignette) measured **lower** (11.14)
and was visually indistinguishable in atlas A/B — rejected and reverted;
the change is documented in `mouth_interior.py`. Live mouth-open capture
shows teeth/tongue structure present but low contrast. Remaining defect,
next priority: sharper anatomical boundaries (separation lines, tooth
edge darkening) rather than smooth gradients.

## 8. Animation (Phase 5)

The shared Forge director already provides blink anticipation curves
(fast close / hold / settle, double-blink), saccades, idle head drift,
lid-gaze coupling and hair inertia — Claymore benefits automatically
(verified in live captures this session: gaze+head+brow+browAmp 15,
hair follows head turn). No engine rebuild was needed or done; bundle
tuning already carries Celeste-level `browAmp: 15`, `paintedBlink`.

## 9. Visually-directed artist correction + DreamShaper 0.65 on ALONSO (continued)

**Krita correction workflow.** High-magnification inspection (300%) of the
front-hair texture on checkerboard/black found: detached dash above the crown,
dark/bright contamination along the crown silhouette, pink skin/ear residual in
the right side strands, fuzzy left silhouette, skin-tinted fringe under the
hairline tufts. The tuft "holes" were judged legitimate shadowed baby hairs
(the face layer covers them in composite) and kept. Corrections are recorded as
explicit traced polygons in `workflows/corrections/claymore_front_hair_v6.json`
and executed by `scripts/artist_correction.py` (operations: component removal,
eraser polygons, enclosed-hole fill, warm-pixel erasure, flow-snapped edge
rebuild, targeted alpha contrast, strand-flow fill). Strand-flow ops reuse
`polish_core` orientation_field / propagate_orientation / trace_field - the
same engine as the crown-split flow analysis. No global
erosion/dilation/feathering/threshold passes are used.

Measured (separation_qa) after v6: skin contamination 0.0171 -> 0.0112, halo
2.94 -> 2.57, transition width 1.877 -> 1.646, detail ratio 1.017, flat 0.0.
Composite A/B at 2x and patch zoom 4x show the residual removed with clean
silver hair behind it and no hole. Promoted sha `3acbfc3478`
(backup `claymore.k2d.pre_artistcorr_20261221_033337`).

**Flow-LIC full procedural repaint (V5 recipe, hair only).**
`hair_polish.py --mode full-procedural --no-diffusion`: 4 textures, detail
e.g. back head 25.4 -> 26.1, but the bundle gate did not keep it (material W1
worsened). Rejected, as the adaptive rule says.

**DreamShaper XL Lightning @ 0.65 on ALONSO's RTX 2060** (V5's preferred
denoise; Claymore's earlier pass used 0.50). Deployment: ComfyUI copied to
`C:\Users\1\knight-anime-studio\comfy-src`, deps into the existing `env-cuda`
(torch 2.8.0+cu128 untouched), DreamShaper checkpoint and SDXL VAE copied,
server pinned with `CUDA_VISIBLE_DEVICES=<2060 uuid>` and reached through an
ssh tunnel (COMFY_HOST=http://127.0.0.1:8189). `system_stats` confirmed the
device is the RTX 2060. Inputs are uploaded via `/upload/image` (new
`comfy_client.upload_image`), because the local input dir is invisible to a
remote server.

Result: 4 textures diffused at 6-8 s each; all four improved detail AND
material W1 vs the previously accepted bundle (back head 20.5 -> 32.5 detail,
12.3 -> 10.3 W1; right strand 20.1 -> 24.4, 3.3 -> 1.5; left 20.7 -> 26.4,
3.5 -> 2.0; front 30.6 -> 30.9, 28.8 -> 27.4). Bundle IoU unchanged 0.9876;
composite head A/B visually crisper with the face intact; live stage head turn
and painted blink verified. Promoted with backup
`claymore.k2d.pre_hairpolish_20261221_040722`.

## Remaining defects / next priorities

1. Crown centre wisps: the grey baby-hair tufts at the centre hairline
   exist in both source paintings; softening them needs master-guided
   repaint (Krita manual session), not another automatic pass.
2. Mouth interior contrast (see §7).
3. V6 still lacks semantic facial layers (known bypass finding) —
   `facial_layers.py` now contains the canvas-origin fix; backport
   when V6 hair/face work is scheduled.
4. auto_qa layer-space checks on decomposition PNG working state.
5. Lock separation for connected hair masses (flow watershed or manual).
