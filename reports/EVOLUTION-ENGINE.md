# NightCafe-style evolution engine

Date: 2026-12-19. NightCafe's weighting internals are closed-source, so the mapping
below is a set of explicit **hypotheses** to be benchmarked, not assumed equivalence.

## Recovered historical settings (from the archive notes)

- independently weighted positive phrases (e.g. 1.2 and 0.7)
- negative prompt weights (e.g. -0.3 and -1.1)
- low noise weights 5-15% to evolve existing artwork
- refiner weights 20-50%
- overall prompt weight 5-100%
- K_DPM++_2M sampling
- start images + successive evolution chains
- concise stylistic and long descriptive prompts
- negatives for anatomy, deformation, blur, oversaturation, poor detail

## Mapping hypotheses

| NightCafe parameter | Our equivalent | Hypothesis |
|---|---|---|
| noise weight 5-15% | img2img `denoise`/`strength` 0.05-0.15 | same semantics: fraction of the diffusion trajectory re-run from noise |
| refiner weight 20-50% | base `denoising_end = 1 - r`, refiner `denoising_start = 1 - r` | the refiner owns the final r of the step schedule |
| overall prompt weight 5-100% | `cfg_eff = 1 + w * (cfg - 1)` | prompt influence acts like a CFG interpolation between uncond and cond |
| phrase weight `(x:1.2)` | embedding interpolation `E = E_base + (w-1) * E_phrase` (diffusers) / native A1111 weights (ComfyUI) | linear approximation in embedding space |
| negative weight `(x:-0.3)` | same interpolation on the negative embedding | negative weights push away from the phrase |
| K_DPM++_2M | `dpmpp_2m` (ComfyUI) / `DPMSolverMultistep` (diffusers) | same solver |

## Implementation

`scripts/evolve.py` - branchable evolution DAG (`tree.json`), weighted-prompt
parsing, parameter sweeps (denoise/refiner/seed axes), seed locking, side-by-side
comparison sheets, rollback (head pointer only, nothing deleted), recipe retention
(`studio/recipes/*.json`), and a generated `tree.html` visual workspace.

`scripts/evolve_gen_alonso.py` - ALONSO executor (env-cuda, RTX 2060): loads SDXL
Base+Refiner, DreamShaper XL Lightning, Crystal Clear XL or Illustrious; img2img at
low noise; refiner step share; weighted prompts via embedding interpolation; records
load/generation seconds and peak VRAM.

Providers: `alonso` (CUDA via SSH) and `comfyui` (local native weights, when the
6700 XT returns - it stays out of service in this session).

## Usage

```powershell
$py = env-seethrough\Scripts\python.exe
& $py scripts\evolve.py init --project knight_operator_evo --image outputs\studio\knight_operator\art.png
& $py scripts\evolve.py evolve --project knight_operator_evo --prompt "(intricate armor:1.2), (soft shading:0.7)" --negative "(blurry:-1.1), (deformed anatomy:-0.3)" --denoise 0.10 --refiner 0.30 --seed 42
& $py scripts\evolve.py sweep --project knight_operator_evo --axis denoise --values 0.05,0.10,0.15
& $py scripts\evolve.py compare --project knight_operator_evo --nodes n001,n002,n003 --out sheet.png
& $py scripts\evolve.py rollback --project knight_operator_evo --to n001
& $py scripts\evolve.py save-recipe --project knight_operator_evo --node n004 --name "armor polish v1"
```

## Status

- Engine logic verified locally: init, tree (+HTML), rollback, compare, recipes.
- Generation runs on ALONSO after the SDXL benchmark releases the 2060.
- Weight-mapping benchmark: pending actual runs (compare embedding-interpolated
  weights vs ComfyUI native weights on the same source and seed).
