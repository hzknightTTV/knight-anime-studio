"""Benchmark SDXL 1.0 base+refiner, DreamShaper XL Lightning and Illustrious XL.

Runs on ALONSO's CUDA host (env-cuda) - the 6700 XT stays out of service. Measures
wall time and peak VRAM per image across six art categories, saves PNGs and a
results JSON for the routing registry.

Usage (on ALONSO):
  python bench_image_models.py --models sdxl_base_refiner,dreamshaper_lightning,illustrious
      --out outputs/bench --steps 28 --width 832 --height 1216
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from PIL import Image

PROMPTS = {
    "gothic_horror": "gothic horror cathedral, twisted gargoyles, fog, moonlight through broken stained glass, dread atmosphere, masterpiece, highly detailed",
    "dark_fantasy": "dark fantasy knight armor on an altar, ember light, ornate filigree, cursed sword, dramatic chiaroscuro, masterpiece",
    "architecture": "grand gothic architecture exterior, flying buttresses, rose window, sunset rim light, intricate stonework, masterpiece",
    "environment": "misty dark forest path with ancient ruins, volumetric god rays, moody atmosphere, painterly, masterpiece",
    "creature": "dark fantasy creature, raven-winged chimera, glowing eyes, perched on ruins, detailed scales and feathers, masterpiece",
    "character_concept": "female knight operator in ornate futuristic armor, full body, standing, red and black accents, detailed face, concept art sheet, masterpiece",
}
NEG = "lowres, bad anatomy, bad hands, worst quality, low quality, blurry, watermark, signature, text"

MODELS = {
    "sdxl_base_refiner": {"kind": "sdxl_pipeline",
                           "base": "stabilityai/stable-diffusion-xl-base-1.0",
                           "refiner": "stabilityai/stable-diffusion-xl-refiner-1.0"},
    "dreamshaper_lightning": {"kind": "single_file", "repo": "Lykon/dreamshaper-xl-lightning",
                              "steps": 6, "cfg": 2.0, "sampler": "dpmpp_sde"},
    "illustrious": {"kind": "single_file", "repo": "OnomaAIResearch/Illustrious-XL-v2.0",
                    "steps": 28, "cfg": 5.5, "sampler": "dpmpp_2m"},
    "crystal_clear_xl": {"kind": "single_file", "repo": "ckpt/crystalclear-xl",
                         "steps": 28, "cfg": 6.0, "sampler": "dpmpp_2m"},
    "animagine_xl4": {"kind": "single_file", "repo": "cagliostrolab/animagine-xl-4.0",
                      "steps": 28, "cfg": 5.5, "sampler": "dpmpp_2m"},
    "pony_xl_v6": {"kind": "single_file", "repo": "AstraliteHeart/pony-diffusion-v6",
                   "steps": 28, "cfg": 6.5, "sampler": "dpmpp_2m"},
    # NoobAI is FAIPL (non-commercial): benchmark reference only, never production assets.
    "noobai_xl": {"kind": "single_file", "repo": "Laxhar/noobai-XL-1.1",
                  "steps": 28, "cfg": 5.0, "sampler": "dpmpp_2m", "license": "FAIPL non-commercial"},
    "real_cartoon_xl_v4": {"kind": "single_file", "repo": "frankjoshua/realcartoonXL_v4",
                           "steps": 28, "cfg": 6.0, "sampler": "dpmpp_2m"},
    # Not feasible on 12GB CUDA: documented instead of downloaded.
    # "flux_1_dev": ~23GB weights, needs >=16GB or NF4 offload,
    # "qwen_image_edit": 20B params (~40GB), needs >=24GB.
}


def peak_vram() -> dict:
    return {"peak_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 3)}


def load_single_file(repo: str):
    from huggingface_hub import snapshot_download
    from diffusers import StableDiffusionXLPipeline
    d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json", "*.txt"],
                          ignore_patterns=["*fp32*", "*.bin"])
    weights = sorted(Path(d).glob("*.safetensors"))
    weights = [w for w in weights if w.stat().st_size > 1e9]
    if not weights:
        raise RuntimeError(f"no large safetensors in {d}")
    print(f"[bench] {repo}: using {weights[-1].name} ({weights[-1].stat().st_size/1e9:.2f}GB)", flush=True)
    pipe = StableDiffusionXLPipeline.from_single_file(str(weights[-1]), torch_dtype=torch.float16,
                                                      use_safetensors=True)
    return pipe


def load_sdxl_pair(spec: dict):
    from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
    base = StableDiffusionXLPipeline.from_pretrained(spec["base"], torch_dtype=torch.float16,
                                                    variant="fp16", use_safetensors=True)
    # the refiner keeps its own text encoders: prompts are passed as strings below
    refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        spec["refiner"], torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    return base, refiner


def img_metrics(path: Path, ref: Path | None = None) -> dict:
    import cv2
    import numpy as np
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        return {}
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    m = {"sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
         "contrast": round(float(gray.std()), 2)}
    if ref is not None and Path(ref).exists():
        from skimage.metrics import structural_similarity as ssim
        a = cv2.cvtColor(cv2.imread(str(ref), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        if a.shape == gray.shape:
            m["drift"] = round(float(ssim(a, gray, data_range=255)), 4)
    return m


def run_evolution_ladder(pipe, img_path: Path, prompt: str, stages: list, out: Path,
                         seed: int) -> list:
    """Chain img2img stages at increasing noise; record per-stage metrics."""
    from diffusers import StableDiffusionXLImg2ImgPipeline
    i2i = StableDiffusionXLImg2ImgPipeline(**pipe.components)
    i2i.enable_model_cpu_offload()
    i2i.enable_vae_slicing()
    recs = []
    cur = Image.open(img_path).convert("RGB")
    prev = img_path
    for s in stages:
        gen = torch.Generator("cpu").manual_seed(seed)
        t0 = time.perf_counter()
        cur = i2i(prompt=prompt, negative_prompt=NEG, image=cur, strength=s,
                  num_inference_steps=24, guidance_scale=5.5, generator=gen).images[0]
        sec = round(time.perf_counter() - t0, 1)
        p = out / f"evolve_{img_path.stem}_d{str(s).replace('.', '')}.png"
        cur.save(p)
        recs.append({"stage_denoise": s, "sec": sec, "file": str(p), **img_metrics(p, prev)})
        prev = p
        print(f"[bench] evolve d={s}: {sec}s {recs[-1]}", flush=True)
    del i2i
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="sdxl_base_refiner,dreamshaper_lightning,illustrious")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=28)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=1216)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default="", help="comma-separated prompt ids")
    ap.add_argument("--evolve-stages", default="",
                    help="comma noise strengths to chain from the first image, e.g. 0.05,0.10,0.15")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = {k: v for k, v in PROMPTS.items()
               if not args.only or k in args.only.split(",")}
    results = []

    for mid in args.models.split(","):
        mid = mid.strip()
        if not mid:
            continue
        spec = MODELS[mid]
        print(f"\n[bench] === {mid} ===", flush=True)
        t_load = time.perf_counter()
        base = refiner = None
        if spec["kind"] == "sdxl_pipeline":
            base, refiner = load_sdxl_pair(spec)
            pair = [base, refiner]
        else:
            base = load_single_file(spec["repo"])
            pair = [base]
        for p in pair:
            p.enable_model_cpu_offload()
            p.enable_vae_slicing()
        load_sec = round(time.perf_counter() - t_load, 1)
        print(f"[bench] loaded in {load_sec}s", flush=True)

        for pid, prompt in prompts.items():
            torch.cuda.reset_peak_memory_stats()
            gen = torch.Generator("cpu").manual_seed(args.seed)
            t0 = time.perf_counter()
            kwargs = dict(prompt=prompt, negative_prompt=NEG, num_inference_steps=args.steps,
                          generator=gen, width=args.width, height=args.height)
            if spec["kind"] == "sdxl_pipeline":
                lat = base(prompt=prompt, negative_prompt=NEG, num_inference_steps=args.steps,
                           denoising_end=0.8, output_type="latent", generator=gen,
                           width=args.width, height=args.height).images
                img = refiner(prompt=prompt, negative_prompt=NEG, num_inference_steps=args.steps,
                              denoising_start=0.8, image=lat, generator=gen).images[0]
            else:
                img = base(prompt=prompt, negative_prompt=NEG,
                           num_inference_steps=spec.get("steps", args.steps),
                           guidance_scale=spec.get("cfg", 7.0),
                           generator=gen, width=args.width, height=args.height).images[0]
            sec = round(time.perf_counter() - t0, 1)
            f = out / f"{mid}_{pid}.png"
            img.save(f)
            rec = {"model": mid, "prompt_id": pid, "file": str(f), "sec": sec,
                   "width": args.width, "height": args.height, "seed": args.seed,
                   "steps": spec.get("steps", args.steps), **peak_vram()}
            try:
                import psutil
                rec["ram_gb"] = round(psutil.Process().memory_info().rss / 1e9, 2)
            except Exception:
                rec["ram_gb"] = None
            results.append(rec)
            print(f"[bench] {mid} {pid}: {sec}s {rec['peak_allocated_gb']}GB", flush=True)

        if args.evolve_stages and results:
            stages = [float(s) for s in args.evolve_stages.split(",") if s.strip()]
            first = next(r for r in results if r["model"] == mid)
            ladder = run_evolution_ladder(base, Path(first["file"]), prompts[first["prompt_id"]],
                                          stages, out, args.seed)
            results.append({"model": mid, "prompt_id": "evolve_ladder", "ladder": ladder})

        del base, refiner, pair
        gc.collect()
        torch.cuda.empty_cache()

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[bench] wrote {out / 'results.json'} ({len(results)} images)", flush=True)


if __name__ == "__main__":
    main()
