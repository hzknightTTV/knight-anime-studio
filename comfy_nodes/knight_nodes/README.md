# knight_nodes - KNIGHT Anime Studio nodes

Two nodes, no extra dependencies beyond what ComfyUI already ships:

- **KnightLayerDiffDecompose (warm worker)** - submits a decomposition job to
  the ALONSO warm worker (`scripts/run_decompose.py --serve`, job dir
  `outputs/studio/_worker/jobs` or `KNIGHT_DECOMPOSE_JOBS`) and returns the
  face composite as IMAGE plus the layer directory as STRING. The heavy
  See-through pipeline keeps one residency outside ComfyUI - ComfyUI does not
  need diffusers/accelerate installed for it.
- **KNIGHT Regional Refine** - crop a normalized box, upscale, refine with the
  connected MODEL/CLIP/VAE, feathered paste back. Same recipe as
  `scripts/evolve.py` (the proven regional face refinement).

Workflow template: `workflows/knight_regional_refine_api.json`.

The worker must be running (`studio.py` on ALONSO, or the scheduled task). The
node waits for the job's `*.result.json` with a timeout.
