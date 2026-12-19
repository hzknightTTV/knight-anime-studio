"""Generate original test characters locally, FP16 ROCm/CUDA.

Supports diffusers directories and single-file SDXL checkpoints (Illustrious,
Animagine, ...), optional LoRAs, a hires-fix second pass and Karras samplers.

On ROCm gfx1031 the VAE decode faults on GPU, so the decode runs in fp32 on
the CPU (KNIGHT_VAE_CPU_DECODE=1, default on ROCm) while sampling stays on GPU.

Usage:
  <env python> scripts/gen_characters.py --only knight_operator
  <env python> scripts/gen_characters.py --prompt "..." --out outputs/x.png \
      --model OnomaAIResearch/Illustrious-XL-v2.0 --hires 1.5
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HOME", r"G:\LocalLLM\huggingface-cache")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
# gfx1031: MIOpen's exhaustive search is both slow and fault-prone here; FAST is
# the verified-working mode for all conv work (probe_vae_decode.py).
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch

torch.backends.cudnn.benchmark = False  # ROCm/MIOpen heuristic kernels (see run_decompose.py)

from diffusers import AutoPipelineForText2Image, AutoPipelineForImage2Image, AutoencoderKL
from diffusers.schedulers import DPMSolverMultistepScheduler, EulerAncestralDiscreteScheduler
from PIL import Image

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", Path(__file__).resolve().parent.parent))
ALONSO = "1@100.70.231.35"
ALONSO_LAB = r"C:\Users\1\knight-anime-studio"

PROMPTS = {
    "knight_operator": (
        "1girl, original character, masterpiece, best quality, very aesthetic, absurdres, "
        "upper body, portrait, front facing, facing viewer, neutral expression, "
        "long dark hair, scarlet hair streak, blue eyes, detailed eyes, futuristic uniform, "
        "graphite black jacket, red accents, high collar, headset, microphone, glowing accessories, "
        "clean lineart, cel shading, white background, simple background"
    ),
    "second_char": (
        "1boy, original character, masterpiece, best quality, very aesthetic, absurdres, "
        "upper body, portrait, front facing, facing viewer, calm expression, "
        "short silver hair, amber eyes, teal flight jacket, orange scarf, "
        "clean lineart, cel shading, white background, simple background"
    ),
}
NEG = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, "
    "cropped, worst quality, low quality, blurry, multiple people, side view, looking away, "
    "flat color, plain shading, jpeg artifacts, signature, watermark, "
    "score_1, score_2, score_3"
)

# extra tags that push toward rich, professional anime illustration
QUALITY_TAGS = (
    "masterpiece, best quality, very aesthetic, absurdres, intricate details, "
    "beautiful lighting, soft shading, detailed hair strands, expressive eyes, "
    "professional illustration, depth of field"
)


def load_pipe(model: str, device: str, dtype):
    if Path(model).is_file() or model.endswith((".safetensors", ".ckpt")):
        from diffusers import StableDiffusionXLPipeline
        pipe = StableDiffusionXLPipeline.from_single_file(model, torch_dtype=dtype, use_safetensors=True)
    else:
        pipe = AutoPipelineForText2Image.from_pretrained(model, torch_dtype=dtype, use_safetensors=True)
    return pipe


def alonso_reachable() -> bool:
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6", ALONSO, "echo OK"],
                           capture_output=True, text=True, timeout=20)
        return "OK" in r.stdout
    except Exception:
        return False


def remote_decode_alonso(latents) -> Image.Image:
    """Decode latents on ALONSO's RTX 2060 (CUDA) and return the PIL image.

    gfx1031 ROCm both faults and crawls in the VAE decode, so the RX 6700 XT
    keeps the fast sampling and the 2060 does the decode in seconds.
    """
    tmp = Path(tempfile.mkdtemp(prefix="knight_dec_"))
    np.save(tmp / "latent.npy", latents.float().cpu().numpy())
    rdir = ALONSO_LAB + r"\\studio\\_decode"
    subprocess.run(["ssh", ALONSO, f"mkdir {rdir} 2>nul & exit 0"], timeout=60)
    subprocess.run(["scp", "-q", str(tmp / "latent.npy"), f"{ALONSO}:{rdir.replace(chr(92), '/')}/latent.npy"], timeout=120)
    subprocess.run(["scp", "-q", str(LAB / "scripts" / "decode_latent.py"),
                    f"{ALONSO}:{rdir.replace(chr(92), '/')}/decode_latent.py"], timeout=120)
    script = (
        f"Set-Location '{ALONSO_LAB}'\n"
        f"& env-cuda\\Scripts\\python.exe '{rdir}\\decode_latent.py' --latent '{rdir}\\latent.npy' --out '{rdir}\\decoded.png'\n"
        "Write-Output \"REMOTE_DECODE_EXIT=$LASTEXITCODE\"\n"
    )
    r = subprocess.run(["ssh", ALONSO, "powershell -NoProfile -Command -"],
                       input=script, capture_output=True, text=True, timeout=900)
    if "REMOTE_DECODE_EXIT=0" not in (r.stdout or ""):
        raise RuntimeError(f"remote decode failed: {(r.stdout or '')[-800:]} {(r.stderr or '')[-400:]}")
    out = tmp / "decoded.png"
    subprocess.run(["scp", "-q", f"{ALONSO}:{rdir.replace(chr(92), '/')}/decoded.png", str(out)], timeout=120)
    return Image.open(out).convert("RGB")


def decode_latents(pipe, latents, mode: str) -> Image.Image:
    if mode == "alonso":
        return remote_decode_alonso(latents)
    vae = pipe.vae
    if mode == "cpu":
        vae = vae.to(device="cpu", dtype=torch.float32)
        latents = latents.to(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        image = vae.decode(latents / vae.config.scaling_factor).sample
    image = (image * 0.5 + 0.5).clamp(0, 1)
    arr = (image[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(arr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cagliostrolab/animagine-xl-4.0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="")
    ap.add_argument("--prompt", default="", help="custom prompt (with --out)")
    ap.add_argument("--negative", default="")
    ap.add_argument("--out", default="", help="custom output path (with --prompt)")
    ap.add_argument("--lora", default="", help="LoRA safetensors to load")
    ap.add_argument("--lora-scale", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--scheduler", default="dpmpp_2m_karras",
                    choices=["dpmpp_2m_karras", "euler_a", "default"])
    ap.add_argument("--hires", type=float, default=0.0, help="hires-fix scale (e.g. 1.5), 0 = off")
    ap.add_argument("--hires-denoise", type=float, default=0.4)
    ap.add_argument("--hires-steps", type=int, default=18)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--init-image", default="", help="img2img from this image (refinement)")
    ap.add_argument("--init-denoise", type=float, default=0.35)
    ap.add_argument("--no-quality-tags", action="store_true")
    ap.add_argument("--decode", default="auto", choices=["auto", "gpu", "cpu", "alonso"],
                    help="VAE decode host: auto = alonso on ROCm when reachable, else gpu/cpu")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    is_rocm = device == "cuda" and bool(getattr(torch.version, "hip", None))
    decode_mode = args.decode
    if decode_mode == "auto":
        decode_mode = "gpu" if device == "cuda" else "cpu"
    print(f"[gen] device={device} dtype={dtype} decode={decode_mode} model={args.model}", flush=True)
    pipe = load_pipe(args.model, device, dtype)
    pipe.vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)
    if args.scheduler == "dpmpp_2m_karras":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas=True, algorithm_type="dpmsolver++")
    elif args.scheduler == "euler_a":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    if decode_mode == "cpu":
        # 8 threads beats 24 on this CPU (oversubscription) and tiling is
        # pathological in fp32 CPU decode; plenty of RAM here.
        torch.set_num_threads(min(8, os.cpu_count() or 8))
    else:
        pipe.vae.enable_tiling()
    if args.lora:
        pipe.load_lora_weights(args.lora)
        pipe.fuse_lora(lora_scale=args.lora_scale)
        print(f"[gen] lora {args.lora} @ {args.lora_scale}", flush=True)
    gen = torch.Generator(device=device).manual_seed(args.seed)

    out_dir = LAB / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = dict(PROMPTS)
    if args.prompt:
        if not args.out:
            ap.error("--prompt requires --out")
        jobs = {"__custom__": args.prompt}
    for name, prompt in jobs.items():
        if args.only and name != args.only:
            continue
        if not args.no_quality_tags:
            prompt = prompt + ", " + QUALITY_TAGS
        if args.init_image:
            # refinement / identity-preserving variation from an existing image
            init = Image.open(args.init_image).convert("RGB").resize(
                (args.width, args.height), Image.Resampling.LANCZOS)
            i2i = AutoPipelineForImage2Image.from_pipe(pipe)
            latent = i2i(
                prompt=prompt,
                negative_prompt=args.negative or NEG,
                image=init,
                strength=args.init_denoise,
                num_inference_steps=max(args.steps, int(args.steps / args.init_denoise)),
                guidance_scale=args.cfg,
                generator=gen,
                output_type="latent",
            ).images
        else:
            latent = pipe(
                prompt=prompt,
                negative_prompt=args.negative or NEG,
                width=args.width,
                height=args.height,
                num_inference_steps=args.steps,
                guidance_scale=args.cfg,
                generator=gen,
                output_type="latent",
            ).images
        if args.hires and args.hires > 1.0:
            hw = int(round(args.width * args.hires / 64) * 64)
            hh = int(round(args.height * args.hires / 64) * 64)
            lw = hw // 8
            lh = hh // 8
            # Latent-space hires: upscale pass-1 latents and re-denoise. Avoids the
            # VAE encode entirely (gfx1031 faults there at >1K) and saves a decode.
            up_lat = torch.nn.functional.interpolate(
                latent.float(), size=(lh, lw), mode="bilinear", align_corners=False
            ).to(dtype=latent.dtype)
            i2i = AutoPipelineForImage2Image.from_pipe(pipe)
            i2i.set_progress_bar_config(disable=False)
            print(f"[gen] hires fix -> {hw}px denoise={args.hires_denoise} (latent-space)", flush=True)
            latent = i2i(
                prompt=prompt,
                negative_prompt=args.negative or NEG,
                image=up_lat / pipe.vae.config.scaling_factor,
                strength=args.hires_denoise,
                num_inference_steps=max(args.hires_steps, int(args.hires_steps / args.hires_denoise)),
                guidance_scale=args.cfg,
                generator=gen,
                output_type="latent",
            ).images
        image = decode_latents(pipe, latent, decode_mode)
        path = Path(args.out) if name == "__custom__" else out_dir / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        print(f"[gen] saved {path}", flush=True)
    print("GEN_OK", flush=True)


if __name__ == "__main__":
    main()
