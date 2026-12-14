"""Generate original test characters locally with Animagine XL 4.0, FP16 ROCm/CUDA.

Animagine tag-order prompt syntax (score tags matter). SDXL VAE in FP16
black-images, so swap in madebyollin/sdxl-vae-fp16-fix.

Usage: <env python> scripts/gen_characters.py [--only knight_operator|second_char]
Outputs inputs/knight_operator.png and inputs/second_char.png (1024x1024, seed 42).
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"G:\LocalLLM\huggingface-cache")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

torch.backends.cudnn.benchmark = False  # ROCm/MIOpen heuristic kernels (see run_decompose.py)

from diffusers import AutoPipelineForText2Image, AutoencoderKL

LAB = Path(r"D:\ChatGPT-Work\knight\knight-2d-lab")

PROMPTS = {
    "knight_operator": (
        "1girl, original character, masterpiece, best quality, absurdres, score_9, score_8_up, "
        "upper body, portrait, front facing, facing viewer, neutral expression, "
        "long dark hair, scarlet hair streak, blue eyes, detailed eyes, futuristic uniform, "
        "graphite black jacket, red accents, high collar, headset, microphone, glowing accessories, "
        "clean lineart, cel shading, white background, simple background"
    ),
    "second_char": (
        "1boy, original character, masterpiece, best quality, absurdres, score_9, score_8_up, "
        "upper body, portrait, front facing, facing viewer, calm expression, "
        "short silver hair, amber eyes, teal flight jacket, orange scarf, "
        "clean lineart, cel shading, white background, simple background"
    ),
}
NEG = (
    "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, "
    "cropped, worst quality, low quality, blurry, multiple people, side view, looking away, "
    "score_1, score_2, score_3"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cagliostrolab/animagine-xl-4.0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[gen] device={device} dtype={dtype} model={args.model}", flush=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        args.model, torch_dtype=dtype, use_safetensors=True
    )
    pipe.vae = AutoencoderKL.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_tiling"):
        pipe.vae.enable_tiling()
    gen = torch.Generator(device=device).manual_seed(args.seed)

    out_dir = LAB / "inputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS.items():
        if args.only and name != args.only:
            continue
        img = pipe(
            prompt=prompt,
            negative_prompt=NEG,
            width=1024,
            height=1024,
            num_inference_steps=28,
            guidance_scale=5.0,
            generator=gen,
        ).images[0]
        path = out_dir / f"{name}.png"
        img.save(path)
        print(f"[gen] saved {path}", flush=True)
    print("GEN_OK", flush=True)


if __name__ == "__main__":
    main()
