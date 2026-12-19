"""Decode an SDXL latent tensor (.npy) to a PNG. Tiny worker used for
cross-host VAE decode: gfx1031 ROCm faults/slows in the VAE decode, so latents
are shipped to a CUDA worker (ALONSO) and decoded there in seconds.

Usage: python scripts/decode_latent.py --latent latent.npy --out out.png
"""
import argparse

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vae", default="madebyollin/sdxl-vae-fp16-fix")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    dtype = torch.float16 if device == "cuda" else torch.float32
    lat = torch.from_numpy(np.load(args.latent)).to(device=device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=dtype).to(device)
    vae.eval()
    with torch.no_grad():
        img = vae.decode(lat / vae.config.scaling_factor).sample
    img = (img * 0.5 + 0.5).clamp(0, 1)
    arr = (img[0].permute(1, 2, 0).float().cpu().numpy() * 255).round().astype("uint8")
    Image.fromarray(arr).save(args.out)
    print(f"DECODE_OK {args.out} {arr.shape[1]}x{arr.shape[0]} device={device}")


if __name__ == "__main__":
    main()
