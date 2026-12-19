# KNIGHT Anime Studio

One CLI (`scripts/studio.py`) drives the whole local 2D-animation pipeline:

```
art (Animagine / Illustrious XL)
  -> prep        (Forge: cutout + normalize, VLM off)
  -> decompose   (see-through dual-scale: body + 2x head crop + depth + PSD)
  -> rig         (Forge assembly: eyes/mouth/hair meshes, physics, .k2d)
  -> register    (Forge WebGPU stage manifest)
  -> stage       (interactive browser player: gaze, blink, mouth, hair physics,
                  face tracking, lip-sync, PBR relighting)
```

## Quick start

```powershell
$py = D:\ChatGPT-Work\knight\knight-2d-lab\env-seethrough\Scripts\python.exe
$py scripts\studio.py doctor          # GPUs, Forge, models, ALONSO reachability
$py scripts\studio.py init my_char --title "My Character"
$py scripts\studio.py generate my_char
$py scripts\studio.py prep my_char
$py scripts\studio.py decompose my_char --profile balanced --device auto --psd
$py scripts\studio.py rig my_char
$py scripts\studio.py register my_char
$py scripts\studio.py serve           # http://127.0.0.1:8798/stage/?char=my_char
$py scripts\studio.py status
```

## Character manifests

`studio/<id>/character.json` (small, version-controlled) records the prompt,
generator settings and the provenance of every stage (file hashes, profile,
device, timings). Heavy artifacts stay in `outputs/studio/<id>/` (gitignored).

## Compute routing

| Device | Role |
|---|---|
| HZKNIGHT RX 6700 XT 12GB (ROCm gfx1031) | Sampling (fast). VAE decode runs on CPU (`KNIGHT_VAE_CPU_DECODE=1`, 8 threads) because gfx1031 faults in VAE encode/decode on GPU. |
| ALONSO RTX 2060 12GB (CUDA) | Full decomposition (fast native CUDA), VAE decode offload. |
| ALONSO RTX 4060 8GB (CUDA) | Secondary 512px decomposition / validation with group offload. |
| ALONSO CPU | Cross-host VAE decode for generations sampled on HZKNIGHT (`--decode alonso`). |

`decompose --device auto` picks ALONSO when its 2060 has >=9GB free, otherwise local.

## Profiles

| Profile | Resolution | Steps | Head steps | Depth |
|---|---|---|---|---|
| fast | 512 | 8 | 4 | 512 |
| balanced | 1024 | 18 | 14 | 512 |
| quality | 1280 | 30 | 26 | 768 |

## Supporting tools

- `scripts/make_open_mouth.py` - local open-mouth guide (Forge `--open-mouth`).
- `scripts/make_voice_track.py` - audio -> stage viseme/blink track JSON.
- `scripts/stage_voice.py` - SAPI TTS -> viseme track -> stage character voice.
- `scripts/decode_latent.py` - decode an SDXL latent on any host.
- `scripts/probe_vae_decode.py` / `probe_cpu_decode.py` - bounded hardware probes.
