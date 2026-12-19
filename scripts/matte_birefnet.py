"""Cut the character out of its illustration with BiRefNet (local, GPU).

Forge `prep`'s built-in cutout only punches small holes; anime illustrations
with painted backgrounds need a real matte. BiRefNet (MIT code, model card
license) is the strongest open matting model and the original KNIGHT brief
listed it. Writes an RGBA PNG with a feathered alpha.

Usage: python scripts/matte_birefnet.py --input art.png --out rgba.png
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", r"G:\LocalLLM\huggingface-cache")
os.environ.setdefault("AMD_SERIALIZE_KERNEL", "1")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageSegmentation


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="ZhengPeng7/BiRefNet")
    ap.add_argument("--size", type=int, default=1024)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForImageSegmentation.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=True)
    model.to(device).eval()

    im = Image.open(args.input).convert("RGB")
    W, H = im.size
    x = im.resize((args.size, args.size), Image.Resampling.LANCZOS)
    arr = np.asarray(x, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    arr = (arr - mean) / std
    t = torch.from_numpy(arr).permute(2, 0, 1)[None].to(device=device, dtype=dtype)
    with torch.no_grad():
        out = model(t)
    logits = out[-1] if isinstance(out, (list, tuple)) else getattr(out, "logits", out)
    if isinstance(logits, (list, tuple)):
        logits = logits[-1]
    prob = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
    prob = (prob - prob.min()) / max(1e-6, prob.max() - prob.min())
    alpha = Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR)

    rgba = im.convert("RGBA")
    rgba.putalpha(alpha)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rgba.save(args.out)
    print(f"[matte] {args.out} {W}x{H} coverage={float((np.asarray(alpha) > 24).mean()):.3f}")


if __name__ == "__main__":
    main()
