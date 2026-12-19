"""Time one SDXL VAE decode on CPU with different torch thread counts."""
import time

import torch
from diffusers import AutoencoderKL

print("torch", torch.__version__, "threads default", torch.get_num_threads())
vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float32).to("cpu")
vae.eval()
lat = torch.randn(1, 4, 64, 64)
for n in (torch.get_num_threads(), 16, 8, 4):
    torch.set_num_threads(n)
    with torch.no_grad():
        t0 = time.perf_counter()
        out = vae.decode(lat).sample
        dt = time.perf_counter() - t0
    print(f"threads={n:2d}  decode512={dt:6.2f}s  mean={float(out.abs().mean()):.4f}", flush=True)
