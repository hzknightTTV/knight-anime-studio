"""Apply Forge's FP16 ROCm/CUDA patch to seethrough inference_utils.py.

Mirrors forge-src/colab/run_seethrough_colab.sh replacements: fp16 loads with
low_cpu_mem_usage, channels_last UNet, text encoders dropped after
cache_tag_embeds, plus a release_pipelines() helper. Idempotent.
"""
import shutil
from pathlib import Path

import os

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", Path(__file__).resolve().parent.parent))
TARGET = LAB / "seethrough-src" / "common" / "utils" / "inference_utils.py"

REPLACEMENTS = [
    (
        """        trans_vae = TransparentVAE.from_pretrained(pretrained, subfolder='trans_vae')
        if unet_ckpt is None:
            unet = UNetFrameConditionModel.from_pretrained(pretrained, subfolder='unet')
        else:
            print(f'load unet from {unet_ckpt}')
            unet = UNetFrameConditionModel.from_pretrained(unet_ckpt)
        layerdiff_pipeline = KDiffusionStableDiffusionXLPipeline.from_pretrained(
            pretrained,
            trans_vae=trans_vae, unet=unet,
            scheduler=None
        )""",
        """        trans_vae = TransparentVAE.from_pretrained(
            pretrained, subfolder='trans_vae', torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(dtype=torch.float16, device='cuda')
        gc.collect()
        if unet_ckpt is None:
            unet = UNetFrameConditionModel.from_pretrained(
                pretrained, subfolder='unet', torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).to(dtype=torch.float16, device='cuda', memory_format=torch.channels_last)
        else:
            unet = UNetFrameConditionModel.from_pretrained(
                unet_ckpt, torch_dtype=torch.float16, low_cpu_mem_usage=True
            ).to(dtype=torch.float16, device='cuda', memory_format=torch.channels_last)
        gc.collect()
        layerdiff_pipeline = KDiffusionStableDiffusionXLPipeline.from_pretrained(
            pretrained,
            trans_vae=trans_vae, unet=unet,
            scheduler=None,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )""",
    ),
    (
        """        unet = UNetFrameConditionModel.from_pretrained(pretrained, subfolder='unet')
        marigold_pipeline = MarigoldDepthPipeline.from_pretrained(pretrained, unet=unet)""",
        """        unet = UNetFrameConditionModel.from_pretrained(
            pretrained, subfolder='unet', torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(dtype=torch.float16, device='cuda')
        gc.collect()
        marigold_pipeline = MarigoldDepthPipeline.from_pretrained(
            pretrained, unet=unet, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )""",
    ),
    (
        """    if cache_tag_embeds:
        pipeline.cache_tag_embeds()""",
        """    if cache_tag_embeds:
        pipeline.cache_tag_embeds()
        if hasattr(pipeline, 'text_encoder'):
            pipeline.text_encoder = None
        if hasattr(pipeline, 'text_encoder_2'):
            pipeline.text_encoder_2 = None
        gc.collect()
        torch.cuda.empty_cache()""",
    ),
]


def main() -> None:
    txt = TARGET.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "release_pipelines" in txt and "torch.float16, low_cpu_mem_usage=True" in txt:
        print("[patch] already applied, skipping")
        return
    backup = TARGET.with_suffix(".py.bak")
    if not backup.exists():
        shutil.copy2(TARGET, backup)
        print(f"[patch] backup -> {backup}")
    for old, new in REPLACEMENTS:
        assert old in txt, "expected block not found (upstream drift?)"
        txt = txt.replace(old, new)
    txt = txt.replace("torch.bfloat16", "torch.float16")
    anchor = "        layerdiff_pipeline.text_encoder_2.to(dtype=torch.float16, device='cuda')\n"
    if anchor in txt and "enable_tiling" not in txt:
        txt = txt.replace(
            anchor,
            anchor
            + "        try:\n"
            + "            layerdiff_pipeline.vae.enable_tiling()\n"
            + "        except Exception:\n"
            + "            pass\n",
        )
    txt += """

def release_pipelines():
    global layerdiff_pipeline, marigold_pipeline
    layerdiff_pipeline = None
    marigold_pipeline = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
"""
    # Per-frame VAE decode: batched decode faults on gfx1031 under memory pressure.
    vae_target = LAB / "seethrough-src" / "common" / "modules" / "layerdiffuse" / "vae.py"
    vtxt = vae_target.read_text(encoding="utf-8").replace("\r\n", "\n")
    if "sd_vae.decode(latent[i:i + 1])" not in vtxt:
        old = "        pixel = sd_vae.decode(latent).sample"
        assert old in vtxt, "vae decode line not found"
        new = (
            "        if latent.shape[0] > 1:\n"
            "            pixel = torch.cat(\n"
            "                [sd_vae.decode(latent[i:i + 1]).sample for i in range(int(latent.shape[0]))],\n"
            "                dim=0,\n"
            "            )\n"
            "        else:\n"
            "            pixel = sd_vae.decode(latent).sample"
        )
        vtxt = vtxt.replace(old, new)
        print("[patch] per-frame VAE decode applied")
    # gfx1031: VAE-decode convs fault on ROCm GPU -> optional CPU decode (env-gated).
    if "KNIGHT_VAE_CPU_DECODE" not in vtxt:
        old = "        pixel = (pixel * 0.5 + 0.5).to(self.dtype)\n        latent = latent.to(self.dtype)"
        assert old in vtxt, "vae decode tail not found"
        new = (
            "        # gfx1031 ROCm faults inside SDXL VAE-decode convolutions; decode on CPU\n"
            "        # instead (fp32) while keeping the transparency UNet on the GPU.\n"
            "        cpu_decode = os.environ.get(\"KNIGHT_VAE_CPU_DECODE\", \"0\") == \"1\"\n"
            "        if cpu_decode:\n"
            "            sd_vae = sd_vae.to(device=\"cpu\", dtype=torch.float32)\n"
            "            latent = latent.to(device=\"cpu\", dtype=torch.float32)\n"
            "        if latent.shape[0] > 1:\n"
            "            pixel = torch.cat(\n"
            "                [sd_vae.decode(latent[i:i + 1]).sample for i in range(int(latent.shape[0]))],\n"
            "                dim=0,\n"
            "            )\n"
            "        else:\n"
            "            pixel = sd_vae.decode(latent).sample\n"
            "        if cpu_decode:\n"
            "            dev = next(self.parameters()).device\n"
            "            pixel = pixel.to(device=dev)\n"
            "            latent = latent.to(device=dev)\n"
            "        pixel = (pixel * 0.5 + 0.5).to(self.dtype)\n"
            "        latent = latent.to(self.dtype)"
        )
        if "import os" not in vtxt:
            vtxt = "import os\n" + vtxt
        vtxt = vtxt.replace(old, new)
        print("[patch] CPU VAE decode option applied")
    vae_target.write_text(vtxt, encoding="utf-8")
    TARGET.write_text(txt, encoding="utf-8")
    print("[patch] FP16 patch applied OK")


if __name__ == "__main__":
    main()
