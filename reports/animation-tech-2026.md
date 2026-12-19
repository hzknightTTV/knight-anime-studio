# 2D Animation Technology Survey - December 2026 (KNIGHT resume session)

Scope: open-source 2D animation, decomposition, rigging, generation, pose/motion,
lip-sync and video tools relevant to KNIGHT Anime Studio. Findings decide what we
integrate versus what we deliberately leave out (zero-paid-API constraint).

## Character decomposition (image -> layers)
| Project | Role | Decision |
|---|---|---|
| [see-through](https://github.com/shitagaki-lab/see-through) (Apache-2.0) | SDXL LayerDiff3D + Marigold depth, per-body-part layers | **Integrated** (core decomposer). |
| [ComfyUI-See-through](https://github.com/jtydhr88/ComfyUI-See-through) | ComfyUI wrapper of the same model | Not integrated - no ComfyUI on HZKNIGHT; the diffusers path already works and is scriptable. |
| [Qwen-Image-Layered](https://github.com/QwenLM/Qwen-Image-Layered) (Apache-2.0) | General-purpose layer split | Not yet run - planned as a general-asset experiment (needs the GGUF + ComfyUI). |

## Rigging / puppeteering
| Project | Role | Decision |
|---|---|---|
| [live2d-forge](https://github.com/pengx17/live2d-forge) (MIT) | PSD assembly, auto-rig, `.k2d` pack, WebGPU stage, QA | **Integrated** (core rigger/renderer). |
| [iki](https://github.com/zeikar/iki) (MIT) | Web puppet engine with AI auto-rigging | Reference for mesh/auto-rig ideas; Forge stage already covers playback. |
| [kinurig](https://github.com/qso/kinurig) | Illustration -> Live2D workflow + review studio | Reference only. |
| [ayatsuri_2d](https://github.com/Ayatsuri2D/ayatsuri_2d) | Open Cubism alternative with `.moc3` v3-v5.3 export | Future export route for VTube Studio compatibility. |
| [image2live2d](https://github.com/Wzhang3912/image2live2d) | Layers -> nijilive `.inp` + Live2D `.moc3` | Future moc3 export path. |
| [Mochi2D](https://github.com/waifucave/Mochi2D) | TS runtime for `.moc3` models | Alternative runtime; not needed now. |

## Image generation
| Model | License | Decision |
|---|---|---|
| Animagine XL 4.0 | OpenRAIL++-M | Working baseline (cached). |
| Illustrious-XL v2.0 | OpenRAIL-M | Preferred aesthetic checkpoint (downloaded); drop-in via `--model`. |
| NoobAI-XL | FAIPL (non-commercial) | Excluded from any publishable path. |

## Pose / motion / face
| Project | Role | Decision |
|---|---|---|
| MediaPipe (Apache-2.0) | Face/pose landmark tracking in browser | Already shipped as self-hosted WASM in the Forge stage (`fetch-stage-extras`); webcam use is opt-in only. |
| [video2live2d](https://github.com/FMsongX2/video2live2d) | Video -> Live2D `motion3.json` retargeting | Candidate for motion transfer; not integrated this session. |
| DWPose / ControlNet | Pose-conditioned generation | Candidate; needs ControlNet weights + ComfyUI or diffusers ControlNet. |

## Lip-sync
| Project | Role | Decision |
|---|---|---|
| [lipsync-2d](https://github.com/Lumonopolis/lipsync-2d) (Apache-2.0) | 6.5MB ONNX viseme model, 7 languages | Strong candidate (needs onnxruntime); our formant analyzer is the working zero-dep baseline. |
| [OpenFaceFX](https://github.com/OpenFaceFX/OpenFaceFX) | Audio + transcript -> viseme curves, Live2D export | Reference for motion3.json export. |
| KNIGHT `make_voice_track.py` (this repo) | RMS + LPC formants -> stage viseme JSON | **Integrated** now - works with any audio, no models. |

## Video generation / animation output
| Project | Role | Decision |
|---|---|---|
| Forge stage WebGPU player + voice tracks | Real-time animated playback | **Integrated** - the demo surface. |
| ffmpeg (local) | Frame sequences -> MP4/WebM, audio mux | Integrated for demo capture. |

## How the Live2D Forge flagship was made (recovered)
- `characters.json`: `oc_celeste` uses `pipeline: nb3`, `mouth_mode: painted`,
  source `work/oc_celeste/nb3_work/stage0/orig_2k.png` (not published in the repo).
- The stage credits say **NB3 44 layers -> 47-layer .k2d**, i.e. the demo's
  decomposition came from the hosted Nano Banana 3 backend (GEMINI_API_KEY), not
  from see-through. Mouth/back-hair guides came from `gen-guides` (Gemini image).
- Voice acting: Gemini 3.8 Flash TTS; live chat: Gemini 4 Live.
- We reproduce the same Forge assembly/stage quality locally: see-through
  dual-scale decomposition + locally synthesized mouth guide + local formant
  lip-sync tracks. The paid hosted pieces stay out by instruction.
