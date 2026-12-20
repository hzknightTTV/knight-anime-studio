# POLISH evidence pack - 2026-12-20

Curated copies of the comparison results from the KNIGHT Anime Studio POLISH
session, tracked in git so they survive outside this machine. The full runs
and every intermediate texture stay in `outputs/studio/knight_operator_v6/`
(gitignored).

## hair-gen/

| File | What it shows |
|---|---|
| `compare_denoise_models_right.png` | full procedural vs DreamShaper @.50/.65 vs SDXL Base+Refiner @.50/.65 on the right back-hair strand |
| `compare_0..30_*.png` | DreamShaper @.65 on 後頭部 / 右束 / 左束 / 前髪 |
| `compare_all_dreamshaper65.json` | metrics, timings and per-component selection for that run |
| `final_right_strand.png`, `final_front_hair.png` | the two components that passed the gate and were promoted (after deartifact) |

Selection: **DreamShaper XL Lightning @0.65** (14.1 s) over SDXL
Base+Refiner (90-117 s); SDXL @.65 had a long unnatural strand artifact.

## bench/

`sequence_matrix.png` / `.json` - seven processing sequences on identical
assets. Best measured combination: DreamShaper + super-resolution (detail
14.56, material W1 2.42, 19.2 s); procedural + SR was 14.11 / 4.39 in 4.7 s.

## mouth/

| File | What it shows |
|---|---|
| `P2L_0_painted_sampled.png` | the reconstructed mouth-interior texels only |
| `p2l_mesh0_*_coverage/sampled.png` | which atlas texels the mouth mesh actually samples (UV inverse-map) |
| `stage_mouth_open_crop_after2.png` | V6 mouth open in the live stage after the repair |
| `celeste_face_open.png` | Celeste, the facial-animation benchmark |

P2L_0 is internal rig data (hidden layer still sampled by the `p2lMouth`
meshes), not a decomposition defect. Mesh-aware repaint: sampled-region detail
5.56 -> 15.88, chroma 11.8 -> 15.4.

## sheets/

Current review sheets for V6: `master.png`, `hair.png`, `facial.png`
(facial sheet labels are CJK-readable and hidden/atlas layers are badged).

## RECOVERY.md

Index of every V6 rollback bundle, the tracked manifest history and the local
experimental run directories. Binary bundles can be rebuilt from the tracked
layers + scripts; the Forge stage overlay is tracked in `forge/`.

## Related reports

- `reports/HYBRID-ENGINE.md` - living playbook (sections 9-10)
- `reports/ITERATIONS.md` - chronological log
- `reports/CELESTE-BENCHMARK.md` - facial comparison
- `reports/HANDOFF-2026-12-20-POLISH.md` - session closeout and next plan
