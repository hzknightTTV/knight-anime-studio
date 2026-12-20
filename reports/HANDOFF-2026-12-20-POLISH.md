# HANDOFF - KNIGHT Anime Studio, Project POLISH (2026-12-20)

Repo: `https://github.com/hzknightTTV/knight-anime-studio` (main)
Lab: `D:\ChatGPT-Work\knight\knight-2d-lab`
Head at closeout: see `git log -1`; the POLISH work is commits `71b4cb5`,
`3aec0a4`, `37edd4d`, `9f1256a` and the closeout commit.

## 1. What this session delivered

| Area | State |
|---|---|
| Hair reconstruction | `hair_polish.py`: partial and full modes, harmonic flow, LIC synthesis, generative refine, palette cohesion, deartifact, bundle gate/promotion |
| Component polishing | `component_polish.py`: skin, eye, mouth, cloth, hair, generic profiles |
| Super-resolution | `super_resolve.py`: tiled, alpha-preserving RealESRGAN via ComfyUI; anime 6B preferred |
| Benchmarks | `polish_bench.py` (7 sequences), `hair_gen_compare.py` (models x denoise) |
| Editors | Krita 5.3.5 + AI Diffusion 1.52.1 (ComfyUI client), InvokeAI 7.0.1 API |
| Workspace | `workspace_server.py` :8801 + Polish tab in `outputs/studio/<id>/sheets/index.html` |
| Facial | `mouth_interior.py` mesh-aware atlas reconstruction; Celeste benchmark |
| Semantic QA | `semantic_qa.py` via HYDRA vision (GOAT provider) |
| Coordination | `gpu_lease.py` (HYDRA-compatible leases) |
| Forge recovery | `forge/` tracked overlay + `restore_forge.ps1` (verified from a fresh clone) |

## 2. Production state

- Flagship: V5 display = `knight_operator_v6`, current rig sha `8e98119b2e`.
- Bundle metrics after hair polish: IoU .9882, torso MAE 1.9, legs 1.35,
  face-band MAE 7.21 (the band contains hair; rendered face skin A/B diff
  0.002, p99 0.02).
- `reports/visual-baselines.json` still holds the old V6 face MAE 2.18: the
  regression gate refuses an automatic accept for a deliberate hair repaint.
  The floors still pass (8.82). This needs a human review decision, not a
  silent override.
- Hair quality on the promoted components (before -> after):
  right strand detail 4.0 -> 12.2, material W1 7.5 -> 1.7; front hair
  8.8 -> 11.3, material W1 9.2 -> 5.8. Flat fraction on back hair 31-43% -> 0.
- Mouth interior: sampled-region detail 5.56 -> 15.88, chroma 11.8 -> 15.4.

## 3. Recipes (exact)

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab

# hair reconstruction (procedural only / hybrid / full)
python scripts\hair_polish.py --id knight_operator_v6 --stage --no-diffusion
python scripts\hair_polish.py --id knight_operator_v6 --stage --mode full-hybrid --max-side 1440
python scripts\hair_polish.py --id knight_operator_v6 --apply --reuse-staged <bundle.k2d>

# generative comparison (models x denoise)
python scripts\hair_gen_compare.py --id knight_operator_v6 --component "後髪右束" `
  --models dreamshaper-lightning,sdxl-base-refiner --denoise 0.5,0.65 --max-side 1024

# sequence benchmark
python scripts\polish_bench.py --id knight_operator_v6 --component "後髪右束" --max-side 1440

# super-resolution only
python scripts\super_resolve.py --image <rgba.png> --keep-size --out <out.png> --json

# mouth interior atlas
python scripts\mouth_interior.py --id knight_operator_v6 --audit
python scripts\mouth_interior.py --id knight_operator_v6 --apply

# semantic QA through HYDRA vision
python scripts\semantic_qa.py --image <component.png> --json

# speech verification / viseme matrix
python scripts\speech_verify.py --id knight_operator_v6 --write --json

# workspace (serves the review page over HTTP + actions)
python scripts\workspace_server.py --port 8801
# open http://127.0.0.1:8801/workspace/knight_operator_v6

# editors
python scripts\editors.py status --json
python scripts\editors.py open-krita --file <psd-or-png>
python scripts\editors.py upload-invokeai --file <png>

# GPU lease around ComfyUI work
python scripts\gpu_lease.py acquire --owner anime-studio:job --ttl 3600
python scripts\gpu_lease.py release --owner anime-studio:job

# Forge overlay
python scripts\forge_capture.py
python scripts\forge_capture.py --verify
powershell -File forge\restore_forge.ps1 -ForgeDir <fresh-dir>
```

## 4. Models and measured timings (RX 6700 XT, ROCm)

| Model | Use | Measured |
|---|---|---|
| DreamShaper XL Lightning | fast polish, primary | 6 steps 768x1440 = 32.2 s; 544x1024 = 8-26 s |
| Illustrious XL v2.0 | anime detail | 24 steps 768x1440 = 54.5-118.8 s |
| SDXL Base 1.0 | comparison | 24 steps = 26.3 s |
| SDXL Base + Refiner | comparison | 72-117 s |
| Crystal Clear XL | registered, not yet benchmarked | - |
| RealESRGAN anime 6B | line-art SR | 4.7 s for a 354x666 strand |
| RealESRGAN x4plus | generic SR | ~38 s for the same strand |

DIFFUSION FORGE registry (HYDRA `adaf742`): HZKNIGHT 84 weight files /
181.8 GB, ALONSO 80 / 221.8 GB (403.5 GB fleet total, hardlinks counted once).
Operational families include DreamShaper XL Lightning, Illustrious XL v2,
FLUX.1 schnell Q4, Qwen-Image 2.1 Turbo Q4 and RealESRGAN x4plus/anime.
**No acquisition is requested for this phase.** If the next eye/mouth phase
needs a dedicated anime inpaint checkpoint (NoobAI class), the exact
production requirement will be filed rather than downloading a redundant
edition.

SDXL Base+Refiner black output was root-caused to the checkpoint VAE; use
`sdxl-vae-fp16-fix` for encode and decode. The workflow is
`workflows/sdxl_base_refiner_masked_api.json`.

## 5. Services at closeout

| Service | Endpoint | Persistence |
|---|---|---|
| ComfyUI | http://127.0.0.1:8188 | detached process (survives session) |
| InvokeAI | http://127.0.0.1:9090 | detached process (session-independent; scheduled-task creation was access-denied here) |
| Workspace API | http://127.0.0.1:8801 | detached process (session-independent) |
| Forge stage | http://127.0.0.1:8798/stage/ | pre-existing persistent server |
| HYDRA media | http://127.0.0.1:8099 | owned by HYDRA session |

Credentials are local only: `toolchain/invokeai-root/.workspace-auth.json`,
`.workspace-token`, `~/.config/opencode/hydra-proxy.token`. Never committed.

## 6. Verified deficiencies (not hidden)

- Hair detail is still below the intact donor (~12 vs ~18); the lower third of
  the back strands is the weakest region. HYDRA vision still rejects it.
- Front/back/side material consistency: max pairwise W1 4.12.
- Facial animation is not Celeste-quality. Celeste has painted blink, separate
  pupil/highlight, under-jaw and physics; our decomposition lacks those layers.
- The mouth interior is improved but not illustrated at Celeste's level.
- The face-band baseline for V6 is pending human review (section 2).
- No ALONSO GPU work in this session (SSH unreachable): the two-GPU head pass
  and CUDA DreamShaper timing could not be rerun.
- Vercel cloud image inference is blocked by HTTP 402 (no AI Gateway credit).

## 7. Next session plan (do not start yet)

Goal: Celeste-quality facial animation while keeping V6's identity.

1. **Eye-component reconstruction.** Split each eye into the semantic parts the
   engine already animates: iris base, pupil, highlight, upper/lower lash,
   upper-lid skin, closed lid, eyewhite. Source them from the intact artwork and
   the head decomposition; never invent colour where the source is visible.
2. **Generative eye polishing.** One fast DreamShaper pass per eye component at
   low denoise on an isolated atlas, then palette match to the iris; escalate to
   Illustrious only if the fast pass fails. Reuse the content-hash cache.
3. **Painted blink layers.** Build `閉じ目R/L` from the upper lid + lash curve,
   with a skin-toned lid and a lash line; set `paintedBlink` only after the
   stage A/B passes at 0/0.5/1 blink.
4. **Separate pupils and highlights.** Extract the dark pupil and the specular
   glints from the iris; patch the iris to avoid double-darkening; verify the
   gaze follows the pupil, not the whole eye.
5. **Under-jaw reconstruction.** Derive `顎裏` skin/shadow from the neck and
   face layers; verify chin-up + mouth-open does not show a gap.
6. **Re-rig and gate.** Build through Forge, compare bundle metrics, face skin
   A/B (target mean diff <= 0.5), mouth aperture numbers, blink coverage, and
   Celeste/V6 side-by-side sheets.
7. **Driver curves.** Only after the layers exist: blink anticipation/settle,
   saccades, brow-cheek-mouth coordination, jaw/viseme smoothing. Keep the
   current envelope limits until a measured turn test passes.
8. **Generalize.** Run the same pipeline on V1-V4; add the atlas/mesh QA to
   `auto_qa.py` and the workspace; record every result in MNEMOSYNE.

Definition of done for the next phase: equivalent mouth/eye/blink/head-turn
expressions look at least as natural as Celeste in side-by-side motion sheets,
with V6's face identity preserved and every gate recorded.

## 8. Handoff locations

- This handoff: `reports/HANDOFF-2026-12-20-POLISH.md`
- Living playbook: `reports/HYBRID-ENGINE.md` (sections 9-10)
- Chronological log: `reports/ITERATIONS.md`
- Celeste analysis: `reports/CELESTE-BENCHMARK.md`
- Curated evidence: `reports/polish/2026-12-20/` (`INDEX.md`, `RECOVERY.md`,
  comparison sheets, final textures, mouth atlas work)
- MNEMOSYNE: `11-Agent-Summaries/2026-12-20-project-polish-*` plus the
  closeout handoff summary.
- Workspace: `outputs/studio/knight_operator_v6/sheets/index.html` (served at
  `http://127.0.0.1:8801/workspace/knight_operator_v6`)
