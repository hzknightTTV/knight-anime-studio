"""Bounded gfx1031 VAE-decode experiment: does an isolated SDXL VAE decode work
on the RX 6700 XT under explicit serialization / MIOpen find-mode settings?

Run with a chosen env combination, e.g.:
  $env:AMD_SERIALIZE_KERNEL='1'; $env:MIOPEN_FIND_MODE='FAST'
  <env python> scripts/probe_vae_decode.py --repeat 3

Prints DECODE_OK only if every repeat decodes without a HIP fault.
"""
import argparse

import torch
from diffusers import AutoencoderKL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--size", type=int, default=64, help="latent size (64 -> 512px)")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    args = ap.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    print("torch", torch.__version__, "hip", getattr(torch.version, "hip", None))
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype).to("cuda")
    vae.eval()
    gen = torch.Generator(device="cuda").manual_seed(7)
    lat = torch.randn(1, 4, args.size, args.size, generator=gen, device="cuda", dtype=dtype)
    with torch.no_grad():
        for i in range(args.repeat):
            out = vae.decode(lat).sample
            torch.cuda.synchronize()
            print(f"decode {i}: {tuple(out.shape)} mean={float(out.abs().mean()):.4f}", flush=True)
        img = torch.rand(1, 3, args.size * 8, args.size * 8, generator=gen, device="cuda", dtype=dtype)
        for i in range(args.repeat):
            enc = vae.encode(img).latent_dist.sample()
            torch.cuda.synchronize()
            print(f"encode {i}: {tuple(enc.shape)} mean={float(enc.abs().mean()):.4f}", flush=True)
    print("DECODE_OK")


if __name__ == "__main__":
    main()
