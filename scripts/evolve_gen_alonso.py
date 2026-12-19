"""ALONSO-side executor for evolve.py - img2img evolution with weighted prompts.

Runs under ALONSO's env-cuda (RTX 2060, CUDA_VISIBLE_DEVICES=1). Loads one of the
registered creative models, evolves the input image at low noise, optionally
sharing the final steps with the SDXL refiner, and applies A1111-style prompt
weights by embedding interpolation (documented approximation of NightCafe's
weighting - benchmarked against the ComfyUI native weighting).

  python evolve_gen_alonso.py --input in.png --out out.png \
      --params '{"prompt": "...", "negative": "...", "denoise": 0.1, "refiner": 0.3,
                  "cfg": 5.5, "seed": 42, "model": "sdxl_base_refiner", "steps": 24}'
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
from PIL import Image

W_RE = re.compile(r"\(([^()]+):\s*(-?\d+(?:\.\d+)?)\)")


def strip_weights(text: str) -> str:
    prev = None
    t = text or ""
    while prev != t:
        prev = t
        t = W_RE.sub(lambda m: m.group(1), t)
    return t


def parse_weights(text: str):
    return [(m.group(1).strip(), float(m.group(2))) for m in W_RE.finditer(text or "")]


def weighted_embed(pipe, prompt: str, device):
    """Approximate weighted prompt: base embedding plus (w-1) * phrase embedding."""
    base = strip_weights(prompt) or ""
    emb, _, pooled, _ = pipe.encode_prompt(
        base, device, 1, do_classifier_free_guidance=False)
    for phrase, w in parse_weights(prompt):
        if abs(w - 1.0) < 1e-3 or not phrase:
            continue
        e2, _, p2, _ = pipe.encode_prompt(phrase, device, 1, do_classifier_free_guidance=False)
        emb = emb + (w - 1.0) * e2
        pooled = pooled + (w - 1.0) * p2
    return emb, pooled


def load_single(repo: str):
    from huggingface_hub import snapshot_download
    from diffusers import StableDiffusionXLImg2ImgPipeline
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.txt"],
                          ignore_patterns=["*fp32*", "*.bin"])
    weights = [w for w in sorted(Path(d).glob("*.safetensors")) if w.stat().st_size > 1e9]
    if not weights:
        raise RuntimeError(f"no large safetensors in {d}")
    return StableDiffusionXLImg2ImgPipeline.from_single_file(
        str(weights[-1]), torch_dtype=torch.float16, use_safetensors=True), None


def load_pair():
    from diffusers import StableDiffusionXLImg2ImgPipeline
    base = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
        variant="fp16", use_safetensors=True)
    refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-refiner-1.0", torch_dtype=torch.float16,
        variant="fp16", use_safetensors=True)
    return base, refiner


MODELS = {
    "sdxl_base_refiner": load_pair,
    "dreamshaper_lightning": lambda: load_single("Lykon/dreamshaper-xl-lightning"),
    "crystal_clear_xl": lambda: load_single("ckpt/crystalclear-xl"),
    "illustrious": lambda: load_single("OnomaAIResearch/Illustrious-XL-v2.0"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", required=True)
    args = ap.parse_args()
    p = json.loads(args.params)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loader = MODELS[p.get("model", "sdxl_base_refiner")]
    pipe, refiner = loader()
    for x in (pipe, refiner):
        if x is not None:
            x.enable_model_cpu_offload()
            x.enable_vae_slicing()
    load_sec = time.perf_counter() - t0

    im = Image.open(args.input).convert("RGB")
    # keep SDXL-friendly sizes
    w = (im.width // 64) * 64 or im.width
    h = (im.height // 64) * 64 or im.height
    im = im.resize((w, h), Image.Resampling.LANCZOS)

    device = "cuda"
    gen = torch.Generator("cpu").manual_seed(int(p.get("seed", 42)))
    pos, ppool = weighted_embed(pipe, p.get("prompt", ""), device)
    neg, npool = weighted_embed(pipe, p.get("negative", ""), device)
    steps = int(p.get("steps", 24))
    denoise = float(p.get("denoise", 0.10))
    refiner_share = float(p.get("refiner", 0.0)) if refiner is not None else 0.0

    t1 = time.perf_counter()
    if refiner is not None and refiner_share > 0:
        lat = pipe(image=im, prompt_embeds=pos, pooled_prompt_embeds=ppool,
                   negative_prompt_embeds=neg, negative_pooled_prompt_embeds=npool,
                   num_inference_steps=steps, strength=denoise,
                   denoising_end=1.0 - refiner_share, output_type="latent",
                   guidance_scale=float(p.get("cfg", 5.5)), generator=gen).images
        img = refiner(image=lat, prompt_embeds=pos, pooled_prompt_embeds=ppool,
                      negative_prompt_embeds=neg, negative_pooled_prompt_embeds=npool,
                      num_inference_steps=steps, denoising_start=1.0 - refiner_share,
                      guidance_scale=float(p.get("cfg", 5.5)), generator=gen).images[0]
    else:
        img = pipe(image=im, prompt_embeds=pos, pooled_prompt_embeds=ppool,
                   negative_prompt_embeds=neg, negative_pooled_prompt_embeds=npool,
                   num_inference_steps=steps, strength=denoise,
                   guidance_scale=float(p.get("cfg", 5.5)), generator=gen).images[0]
    gen_sec = time.perf_counter() - t1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[evo-gen] model={p.get('model')} load={load_sec:.0f}s gen={gen_sec:.1f}s "
          f"peak_vram={peak:.2f}GB denoise={denoise} refiner={refiner_share} -> {out}", flush=True)


if __name__ == "__main__":
    main()
