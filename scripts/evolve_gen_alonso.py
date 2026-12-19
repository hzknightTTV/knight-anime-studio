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


def a1111_to_compel(text: str) -> str:
    """Translate A1111 '(phrase:w)' into Compel's '(phrase)w' syntax.

    Measured on compel 2.6: '(x:1.7)' is parsed as literal text 'x:1 . 7' and has
    NO conditioning effect, while '(x)1.7' is parsed as a weighted fragment.
    Negative weights cannot be represented - they are dropped WITH a warning.
    """
    def repl(m):
        phrase, w = m.group(1).strip(), float(m.group(2))
        if w < 0:
            print(f"[evo-gen] WARNING: negative weight ({phrase}:{w}) is not representable "
                  f"in Compel - phrase dropped from this prompt", flush=True)
            return ""
        if w == 0:
            w = 0.05
        return f"({phrase}){w}"
    prev = None
    t = text or ""
    while prev != t:
        prev = t
        t = W_RE.sub(repl, t)
    return t


def compel_embed(pipe, prompt: str, device):
    """A1111-style weighted prompt via Compel on SDXL's dual text encoders.

    Returns (prompt_embeds, pooled_embeds) and reports a conditioning signature
    so weighting can be VERIFIED (not just 'it ran').
    """
    from compel import Compel, ReturnedEmbeddingsType
    compel = Compel(
        tokenizer=[pipe.tokenizer, pipe.tokenizer_2],
        text_encoder=[pipe.text_encoder, pipe.text_encoder_2],
        returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED,
        requires_pooled=[False, True],
        truncate_long_prompts=True,
    )
    emb, pooled = compel(a1111_to_compel(prompt))
    sig = float(emb.float().abs().mean())
    print(f"[evo-gen] compel conditioning: emb_mean_abs={sig:.4f} "
          f"pooled_mean_abs={float(pooled.float().abs().mean()):.4f}", flush=True)
    return emb.to(device), pooled.to(device)


def _encode(pipe, text: str):
    """SDXL prompt encoding done explicitly (encode_prompt misbehaves on this stack).

    CLIP-L penultimate hidden state + CLIP-G penultimate hidden state concatenated,
    pooled embedding from CLIP-G - the standard SDXL recipe - entirely on CPU.
    """
    tok1, tok2 = pipe.tokenizer, pipe.tokenizer_2
    te1, te2 = pipe.text_encoder, pipe.text_encoder_2
    ids1 = tok1(text, padding="max_length", max_length=tok1.model_max_length,
                truncation=True, return_tensors="pt").input_ids
    ids2 = tok2(text, padding="max_length", max_length=tok2.model_max_length,
                truncation=True, return_tensors="pt").input_ids
    with torch.no_grad():
        e1 = te1(ids1, output_hidden_states=True).hidden_states[-2]
        o2 = te2(ids2, output_hidden_states=True)
        e2, pooled = o2.hidden_states[-2], o2[0]
    return torch.cat([e1, e2], dim=-1), pooled


def weighted_embed(pipe, prompt: str, device):
    """Approximate weighted prompt: base embedding plus (w-1) * phrase embedding.

    Encoding runs on CPU (text encoders live there in this stack), then the
    embeddings move to the generation device.
    """
    base = strip_weights(prompt) or ""
    emb, pooled = _encode(pipe, base)
    for phrase, w in parse_weights(prompt):
        if abs(w - 1.0) < 1e-3 or not phrase:
            continue
        e2, p2 = _encode(pipe, phrase)
        emb = emb + (w - 1.0) * e2
        pooled = pooled + (w - 1.0) * p2
    return emb.to(device), pooled.to(device)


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
    ap.add_argument("--params", default="", help="inline JSON")
    ap.add_argument("--params-file", default="", help="JSON file (avoids shell quoting)")
    args = ap.parse_args()
    p = json.loads(args.params) if args.params else json.loads(Path(args.params_file).read_text(encoding="utf-8"))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    loader = MODELS[p.get("model", "sdxl_base_refiner")]
    pipe, refiner = loader()
    load_sec = time.perf_counter() - t0

    im = Image.open(args.input).convert("RGB")
    # keep SDXL-friendly sizes
    w = (im.width // 64) * 64 or im.width
    h = (im.height // 64) * 64 or im.height
    im = im.resize((w, h), Image.Resampling.LANCZOS)

    # encode prompts BEFORE offloading: manual encode_prompt is not offload-aware
    device = "cuda"
    gen = torch.Generator("cpu").manual_seed(int(p.get("seed", 42)))
    weight_mode = p.get("weight_mode", "plain")
    if weight_mode == "compel":
        pos, ppool = compel_embed(pipe, p.get("prompt", ""), device)
        neg, npool = compel_embed(pipe, p.get("negative", ""), device)
        text_kwargs = {"prompt_embeds": pos, "pooled_prompt_embeds": ppool,
                       "negative_prompt_embeds": neg, "negative_pooled_prompt_embeds": npool}
    elif weight_mode == "embed":
        pos, ppool = weighted_embed(pipe, p.get("prompt", ""), device)
        neg, npool = weighted_embed(pipe, p.get("negative", ""), device)
        text_kwargs = {"prompt_embeds": pos, "pooled_prompt_embeds": ppool,
                       "negative_prompt_embeds": neg, "negative_pooled_prompt_embeds": npool}
    else:
        # plain strings: weights are stripped; diffusers has no native A1111 weighting
        text_kwargs = {"prompt": strip_weights(p.get("prompt", "")),
                       "negative_prompt": strip_weights(p.get("negative", ""))}
    for x in (pipe, refiner):
        if x is not None:
            x.enable_model_cpu_offload()
            x.enable_vae_slicing()
    steps = int(p.get("steps", 24))
    denoise = float(p.get("denoise", 0.10))
    refiner_share = float(p.get("refiner", 0.0)) if refiner is not None else 0.0

    t1 = time.perf_counter()
    if refiner is not None and refiner_share > 0:
        lat = pipe(image=im, **text_kwargs,
                   num_inference_steps=steps, strength=denoise,
                   denoising_end=1.0 - refiner_share, output_type="latent",
                   guidance_scale=float(p.get("cfg", 5.5)), generator=gen).images
        # the refiner pipeline on this stack rejects prompt_embeds - give it strings
        ref_kwargs = ({"prompt": strip_weights(p.get("prompt", "")),
                        "negative_prompt": strip_weights(p.get("negative", ""))}
                       if "prompt_embeds" in text_kwargs else text_kwargs)
        img = refiner(image=lat, **ref_kwargs,
                      num_inference_steps=steps, denoising_start=1.0 - refiner_share,
                      guidance_scale=float(p.get("cfg", 5.5)), generator=gen).images[0]
    else:
        img = pipe(image=im, **text_kwargs,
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
