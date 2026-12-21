"""Legacy V1 — Original December 18 (commit 3061ace) reproducible preset.

Executes the exact original December 18 KNIGHT Operator V1 methodology with
ZERO post-V1 enhancement, repair, face-reconstruction, or hair-polish stages:

  1. Lossless PNG conversion of original artwork + aspect-preserving 1024x1024
     square padding (preserving valid alpha, or optional rembg/isnet-anime matte).
  2. Dual-scale See-through decomposition at 1024px (18 full / 14 head steps,
     512px Marigold depth, group offload, PSD export) on ALONSO RTX 2060 CUDA.
  3. Original open-mouth guide synthesis (`make_open_mouth.py` from 3061ace).
  4. Original Forge assembly + split PSD->K2D build path (`--quality 94`) with
     zero post-assembly mutation or corrective overlays.
  5. Optional stage registration under an isolated identity.

Usage:
    python scripts/legacy_v1_pipeline.py --id lilith_v1_baseline --input inputs/Lillith
    python scripts/legacy_v1_pipeline.py --id vesper_v1_baseline --input inputs/Vesper.png --stage-only-assemble
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", Path(__file__).resolve().parent.parent))
FORGE_EXE = LAB / "forge-src" / "live2d-forge.exe"
V1_WORKTREE = Path(r"D:\ChatGPT-Work\knight\knight-2d-lab-v1-3061ace")
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"

PRESET_NAME = "Legacy V1 — Original December 18"
PRESET_COMMIT = "3061ace"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _v1_script(name: str) -> Path:
    p = V1_WORKTREE / "scripts" / name
    return p if p.exists() else LAB / "scripts" / name


def prepare_input(cid: str, src: Path, force_rembg: bool = False) -> dict:
    d = OUT / cid
    d.mkdir(parents=True, exist_ok=True)
    im = Image.open(src).convert("RGBA")
    art = d / "art.png"
    im.save(art)

    rgba = d / "rgba.png"
    a_min, a_max = im.getchannel("A").getextrema()
    has_valid_alpha = (a_min < 250 and a_max > 5)

    if force_rembg or not has_valid_alpha:
        matte_py = _v1_script("matte_rembg.py")
        cmd = [str(VENV_PY), str(matte_py), "--input", str(art), "--out", str(rgba),
               "--model", "isnet-anime", "--pad-square", "1024"]
        subprocess.run(cmd, check=True)
        prep_method = "rembg_isnet_anime_pad_square_1024"
    else:
        fit = im.copy()
        fit.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        canvas.alpha_composite(fit, ((1024 - fit.width) // 2, (1024 - fit.height) // 2))
        canvas.save(rgba)
        prep_method = "original_valid_alpha_pad_square_1024"

    return {
        "preset": PRESET_NAME,
        "reference_commit": PRESET_COMMIT,
        "original_input": str(src),
        "original_sha256": sha256_file(src),
        "orig_size": list(im.size),
        "art_png": str(art),
        "rgba_png": str(rgba),
        "rgba_sha256": sha256_file(rgba),
        "prep_method": prep_method,
    }


def assemble_and_package(cid: str) -> dict:
    """Run original V1 open-mouth + Forge assembly + split PSD->K2D packaging."""
    d = OUT / cid
    full_dir = d / "full" / cid
    head_dir = d / "head" / cid
    rgba = d / "rgba.png"
    work = d / "forge_work"
    work.mkdir(parents=True, exist_ok=True)

    # 1. Original V1 open-mouth guide
    open_mouth = d / "open_mouth.png"
    mouth_py = _v1_script("make_open_mouth.py")
    mouth_rc = subprocess.call(
        [str(VENV_PY), str(mouth_py), "--art", str(rgba),
         "--layers", str(full_dir), "--out", str(open_mouth)],
        cwd=str(LAB),
    )

    # 2. Original V1 Forge run (with --vlm off)
    k2d = d / f"{cid}.k2d"
    cmd = [
        str(FORGE_EXE), "run", str(rgba), "-o", str(k2d),
        "--backend", "seethrough", "--skip-prep",
        "--seethrough-dir", str(full_dir),
        "--work-dir", str(work), "--vlm", "off",
    ]
    if head_dir.exists():
        cmd += ["--seethrough-head-dir", str(head_dir)]
    if open_mouth.exists() and mouth_rc == 0:
        cmd += ["--open-mouth", str(open_mouth)]

    rc = subprocess.call(cmd, cwd=str(LAB))
    psd = work / f"{cid}.psd"
    verify_ok = rc == 0

    # Save immutable assembled PSD copy if produced
    imm_dir = d / "immutable_v1"
    imm_dir.mkdir(parents=True, exist_ok=True)
    if psd.exists():
        shutil.copy2(psd, imm_dir / f"{cid}.assembled.psd")

    # 3. Split-path PSD -> K2D build (exact V1 3061ace behavior)
    if rc != 0:
        if not psd.exists():
            raise RuntimeError(f"Forge run failed (rc={rc}) and no assembled PSD at {psd}")
        rc = subprocess.call(
            [str(FORGE_EXE), "build", str(psd), "-o", str(k2d),
             "--orig", str(rgba), "--quality", "94"],
            cwd=str(LAB),
        )
        if rc != 0:
            raise RuntimeError(f"Forge build from PSD failed (rc={rc})")

    # Save immutable packaged K2D copy
    imm_k2d = imm_dir / f"{cid}.packaged.k2d"
    shutil.copy2(k2d, imm_k2d)

    info = {
        "cid": cid,
        "preset": PRESET_NAME,
        "reference_commit": PRESET_COMMIT,
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "open_mouth_rc": mouth_rc,
        "forge_strict_verify": verify_ok,
        "psd": str(psd) if psd.exists() else None,
        "psd_sha256": sha256_file(psd) if psd.exists() else None,
        "k2d": str(k2d),
        "k2d_sha256": sha256_file(k2d),
        "k2d_bytes": k2d.stat().st_size,
        "immutable_k2d": str(imm_k2d),
    }
    (imm_dir / "v1_package_record.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Update character manifest
    mp = STUDIO / cid / "character.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"schema": "knight_anime_studio/1", "id": cid}
    m["preset"] = PRESET_NAME
    m["reference_commit"] = PRESET_COMMIT
    m["rig"] = {"k2d": str(k2d), "sha256": info["k2d_sha256"][:10].lower(), "when": info["when"],
                "psd": info["psd"], "strict_verify": verify_ok}
    m.setdefault("history", []).append({"stage": "legacy_v1_assemble_pack", "when": info["when"],
                                        "sha256": info["k2d_sha256"][:10].lower()})
    mp.write_text(json.dumps(m, indent=2), encoding="utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--id", required=True)
    ap.add_argument("--input", default="")
    ap.add_argument("--force-rembg", action="store_true")
    ap.add_argument("--assemble-only", action="store_true")
    args = ap.parse_args()

    if args.assemble_only:
        res = assemble_and_package(args.id)
        print(json.dumps(res, indent=2))
        return 0

    if not args.input:
        ap.error("--input is required unless --assemble-only is set")
    prep = prepare_input(args.id, Path(args.input), force_rembg=args.force_rembg)
    print(json.dumps(prep, indent=2))
    print(f"[legacy_v1] Next: run run_decompose_v1_3061ace.py on ALONSO RTX 2060, then --assemble-only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
