# V4 face refinement recipe (prepared, not executed)

Character: `knight_operator_v4`. Sources: `scripts/evolve.py`, `scripts/comfy_client.py`,
`workflows/extra_model_paths.knight.yaml`, `workflows/knight_sdxl_img2img_api.json`, `reports/ITERATIONS.md`,
`studio/router_config.json`, `outputs/evolve/operator_face_region/tree.json`.

V4 has NO decomposition yet: `studio/knight_operator_v4/character.json` has `"decompose": {}`
and `outputs/studio/knight_operator_v4` holds only `art.png` (832x1248), `prep.json`,
`rgba.png` (1024x1024). `head_crop_meta.json` does not exist, so the box is a placeholder.

## 1. Command (run after the V4 decomposition)

From `D:\ChatGPT-Work\knight\knight-2d-lab`, with `$py = env-seethrough\Scripts\python.exe`:

```powershell
$box = & $py -c "import json; from PIL import Image; b=json.load(open(r'outputs/studio/knight_operator_v4/head/knight_operator_v4/head_crop_meta.json'))['box']; W,H=Image.open(r'outputs/studio/knight_operator_v4/art.png').size; s=min(1024/W,1024/H); ox,oy=(1024-round(W*s))//2,(1024-round(H*s))//2; print(','.join(str(round((v-o)/s)) for v,o in zip(b,(ox,oy,ox,oy))))"

& $py scripts\evolve.py init --project knight_operator_v4_face --image outputs\studio\knight_operator_v4\art.png

& $py scripts\evolve.py evolve --project knight_operator_v4_face --provider comfyui `
  --region-box $box --region-upscale 2.0 --region-feather 16 `
  --denoise 0.38 --refiner 0.3 --cfg 5.5 --steps 28 --seed 42 --qa `
  --prompt "masterpiece, best quality, very aesthetic, absurdres, detailed face, beautiful detailed eyes, heterochromia, blue left eye, red right eye, long eyelashes, sharp anime facial features, soft shading" `
  --negative "lowres, bad anatomy, blurry, asymmetric eyes, deformed face, crooked mouth, extra eyes, watermark"
```

Box derivation: `run_decompose.py` writes `head_crop_meta.json` as `{"box": [x0,y0,x1,y1]}`
in the coordinates of the 1024x1024 white-padded square it feeds to See-through (lines 157-163).
`head_crop()` (lines 78-93) makes it a square `span = clamp(max(face_w, face_h) * 2.55, 360, 560)`
centred at `fcx = (x0+x1)/2`, `fcy = y0 + 0.52*span`; `art.png` enters that square thumbnailed
(832x1248 -> 683x1024) and centred at (170,0), so the snippet inverts `square = art*s + offset`.
The exact face extent is not recorded (span is clamped), so the head square is the honest bound;
a face-tight box can be centred on `(fcx, fcy)`. The measured 135.1s run used the equivalent of
`--region face` (preset 30-70% x, 6-22% y); its box (217,42,614,306) is the preset + 32px paste pad.

## 2. Checkpoint for anime face quality

- `workflows/knight_sdxl_img2img_api.json` node 1 loads `Illustrious-XL-v2.0.safetensors`.
  For `--provider comfyui`, `--model`/`--refiner` are recorded only: `run_comfyui()` overrides
  prompt, negative, image, seed, steps, cfg, denoise - never `ckpt_name`.
- Exact file (6.94 GB):
  `G:\LocalLLM\huggingface-cache\hub\models--OnomaAIResearch--Illustrious-XL-v2.0\snapshots\69459c1fe6f46db41ab31e6114f05acc0e06bcaa\Illustrious-XL-v2.0.safetensors`
  registered as a checkpoint dir in `workflows/extra_model_paths.knight.yaml` (`knight_hf`) and
  `comfy-src/extra_model_paths.yaml`; the running ComfyUI lists it.
- VAE node 13 loads `diffusion_pytorch_model.bin` from
  `G:\LocalLLM\huggingface-cache\hub\models--madebyollin--sdxl-vae-fp16-fix\snapshots\207b116dae70ace3637169f1ddd2434b91b3a8cd\`
  (never the baked checkpoint VAE: gfx1031 HIP failure, ITERATIONS).
- `studio/router_config.json`: `illustrious_xl_v2` = comfyui, quality 9.0, anime strength 10
  (highest anime strength in the registry).

## 3. QA acceptance (after feathered paste-back) and rollback

- `evolve --qa` -> `image_qa()`: sharpness >= 8.0, contrast >= 12.0, drift (SSIM vs parent)
  < 0.999 and sharpness >= 75% of the parent's. Operator recipe PASSed: sharpness 954.4,
  contrast 62.68, drift 0.9866.
- `visual_qa.py` thresholds (`THRESH`): composite MAE <= 6.0 and SSIM >= 0.985; facial geometry
  (mouth aspect <= 0.75, mouth/eye width 0.20-0.85, mouth below eyes and off-centre <= 0.18 of
  face width, nose above mouth); mouth cavity <= 2 px below lips and <= 1.2x mouth height;
  alpha hygiene (<= 40 border px, bright halo <= 5% of soft edges).
  `& $py scripts\visual_qa.py --id knight_operator_v4 --out-json outputs\studio\knight_operator_v4\qa_face.json --out-sheet outputs\studio\knight_operator_v4\qa_face.png`
- Rollback (nothing is deleted):
  `& $py scripts\evolve.py rollback --project knight_operator_v4_face --to n001`
  Layer writes keep `<layer>.orig` on the first write (`face_refine.py`, `repair_layers.py`,
  `clip_layers_to_source.py`); restore with `Copy-Item <layer>.orig <layer> -Force`.

## 4. Preconditions

| Check | Command | Current |
|---|---|---|
| ComfyUI up | `env-comfy\Scripts\python.exe scripts\comfy_client.py status` | UP (0.49.0, RX 6700 XT; argv `--use-quad-cross-attention --fp16-vae`) |
| Checkpoint present | `Test-Path G:\LocalLLM\huggingface-cache\hub\models--OnomaAIResearch--Illustrious-XL-v2.0\snapshots\69459c1fe6f46db41ab31e6114f05acc0e06bcaa\Illustrious-XL-v2.0.safetensors` | True |
| VAE present | `Test-Path G:\LocalLLM\huggingface-cache\hub\models--madebyollin--sdxl-vae-fp16-fix\snapshots\207b116dae70ace3637169f1ddd2434b91b3a8cd\diffusion_pytorch_model.bin` | True |
| evolve python | `Test-Path env-seethrough\Scripts\python.exe` | True |
| V4 decomposition | `Test-Path outputs\studio\knight_operator_v4\head\knight_operator_v4\head_crop_meta.json` | MISSING - run the V4 decompose first |
| V4 art | `Test-Path outputs\studio\knight_operator_v4\art.png` | True (832x1248) |

- Do not use the default `--provider alonso` (it SSHes to `1@100.70.231.35`); pass `--provider comfyui`.
- ITERATIONS: split-cross is the clean path (`comfy_client.py start --attention split`); server uses quad-cross.
- Refine full-canvas layers only (head layers are cropped; normalized mapping misaligns, ITERATIONS).
