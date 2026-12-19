"""KNIGHT Anime Studio nodes for ComfyUI.

KnightLayerDiffDecompose is *worker-backed*: it submits a decomposition job to
the warm ALONSO worker (filesystem queue or NATS bridge) and returns the face
composite plus the layer directory. That keeps one model residency for the
heavy See-through pipeline instead of loading diffusers inside ComfyUI.

KnightRegionalRefine is a self-contained regional img2img: crop a normalized
box, upscale, refine with the connected model/clip/vae, then feathered paste.
It mirrors scripts/evolve.py's proven crop -> VAE -> sample -> paste path.
"""
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from PIL import Image

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", r"D:\ChatGPT-Work\knight\knight-2d-lab"))
WORKER_JOBS = Path(os.environ.get("KNIGHT_DECOMPOSE_JOBS", LAB / "outputs" / "studio" / "_worker" / "jobs"))
PROFILES = {"fast": 512, "balanced": 1024, "quality": 1280}


def _tensor_to_rgba(image: torch.Tensor) -> Image.Image:
    arr = (image[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    if arr.shape[-1] == 3:
        arr = np.dstack([arr, np.full(arr.shape[:2], 255, np.uint8)])
    return Image.fromarray(arr, "RGBA")


def _rgba_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


class KnightLayerDiffDecompose:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "profile": (list(PROFILES), {"default": "balanced"}),
            "psd": ("BOOLEAN", {"default": True}),
            "timeout": ("INT", {"default": 3600, "min": 60, "max": 86400}),
        }, "optional": {"char_id": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("face", "out_dir")
    FUNCTION = "run"
    CATEGORY = "KNIGHT"

    def run(self, image, profile, psd, timeout, char_id=""):
        cid = char_id.strip() or f"comfy_{uuid.uuid4().hex[:8]}"
        staging = LAB / "outputs" / "studio" / cid
        staging.mkdir(parents=True, exist_ok=True)
        rgba = staging / "rgba.png"
        _tensor_to_rgba(image).save(rgba)
        jid = f"{cid}-{int(time.time())}"
        args = ["--input", str(rgba), "--char-id", cid,
                "--out-full", str(staging / "full"), "--out-head", str(staging / "head"),
                "--resolution", PROFILES[profile], "--steps", 18 if profile == "balanced" else (8 if profile == "fast" else 30),
                "--head-steps", 14 if profile == "balanced" else (4 if profile == "fast" else 26),
                "--metrics-out", str(staging / "metrics.json")]
        if psd:
            args.append("--psd")
        WORKER_JOBS.mkdir(parents=True, exist_ok=True)
        jobp = WORKER_JOBS / f"{jid}.job.json"
        tmp = WORKER_JOBS / f"{jid}.job.json.tmp"
        tmp.write_text(json.dumps({"id": jid, "args": [str(a) for a in args], "min_vram_gb": 9.5}),
                       encoding="utf-8")
        tmp.replace(jobp)
        res = WORKER_JOBS / f"{jid}.result.json"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if res.exists():
                r = json.loads(res.read_text(encoding="utf-8"))
                if not r.get("ok"):
                    raise RuntimeError(f"decomposition failed: {r.get('error')}")
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"decomposition job {jid} timed out")
        face_p = staging / "full" / cid / "face.png"
        face = Image.open(face_p) if face_p.exists() else Image.new("RGBA", (1024, 1024))
        return (_rgba_to_tensor(face), str(staging / "full" / cid))


class KnightRegionalRefine:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "negative": ("STRING", {"multiline": True, "default": ""}),
            "x0": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
            "y0": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            "x1": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.01}),
            "y1": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 1.0, "step": 0.01}),
            "upscale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.1}),
            "steps": ("INT", {"default": 12, "min": 1, "max": 100}),
            "cfg": ("FLOAT", {"default": 5.5, "min": 0.0, "max": 20.0, "step": 0.1}),
            "denoise": ("FLOAT", {"default": 0.38, "min": 0.0, "max": 1.0, "step": 0.01}),
            "feather": ("INT", {"default": 16, "min": 0, "max": 128}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "KNIGHT"

    def run(self, image, model, clip, vae, prompt, negative, x0, y0, x1, y1,
            upscale, steps, cfg, denoise, feather, seed):
        import comfy.sample
        import comfy.utils
        base = _tensor_to_rgba(image)
        W, H = base.size
        bx = (int(x0 * W), int(y0 * H), max(2, int((x1 - x0) * W)), max(2, int((y1 - y0) * H)))
        pad = 32
        cx0 = max(0, bx[0] - pad); cy0 = max(0, bx[1] - pad)
        cx1 = min(W, bx[0] + bx[2] + pad); cy1 = min(H, bx[1] + bx[3] + pad)
        crop = base.crop((cx0, cy0, cx1, cy1))
        target = (max(8, int(crop.width * upscale) // 8 * 8), max(8, int(crop.height * upscale) // 8 * 8))
        crop = crop.resize(target, Image.LANCZOS)
        px = _rgba_to_tensor(crop)
        latent = vae.encode(px[:, :, :, :3])
        pos = clip.encode(prompt); neg = clip.encode(negative)
        batch_inds = torch.zeros((1,), dtype=torch.int64)
        noise = comfy.sample.prepare_noise(latent, seed, batch_inds)
        out = comfy.sample.sample(model, noise, steps, cfg, "dpmpp_2m", "karras",
                                 pos, neg, latent, denoise=denoise,
                                 noise_mask=None, callback=None, disable_pbar=True, seed=seed)
        refined = vae.decode(out)
        refined_img = _tensor_to_rgba(refined).resize((cx1 - cx0, cy1 - cy0), Image.LANCZOS)
        # feathered paste of the inner box only
        mask = Image.new("L", refined_img.size, 0)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(mask)
        draw.rectangle([bx[0] - cx0, bx[1] - cy0, bx[0] - cx0 + bx[2], bx[1] - cy0 + bx[3]], fill=255)
        from PIL import ImageFilter
        mask = mask.filter(ImageFilter.GaussianBlur(max(1, feather)))
        comp = base.copy()
        comp.paste(refined_img, (cx0, cy0), mask)
        return (_rgba_to_tensor(comp),)


NODE_CLASS_MAPPINGS = {
    "KnightLayerDiffDecompose": KnightLayerDiffDecompose,
    "KnightRegionalRefine": KnightRegionalRefine,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KnightLayerDiffDecompose": "KNIGHT LayerDiff Decompose (warm worker)",
    "KnightRegionalRefine": "KNIGHT Regional Refine",
}
