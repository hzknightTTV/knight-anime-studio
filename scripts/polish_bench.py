"""Benchmark processing sequences for material reconstruction and polishing.

The same source component is run through every candidate sequence so the
comparison is honest:

  partial-proc       measured defects only, procedural
  full-proc          entire component, procedural flow synthesis
  full-gen-illu      entire component, Illustrious XL refinement
  full-ds            entire component, DreamShaper XL Lightning (fast)
  full-proc+sr       procedural then super-resolution
  full-proc+sr+ds    procedural, super-resolution, DreamShaper
  full-ds+sr         DreamShaper, then super-resolution

Each run records wall time, diffusion time, super-resolution report and the
structural/material metrics (detail, flat fraction, p5 detail, palette
distance).  Images and a labelled contact sheet are kept for visual review.
A GPU lease is taken for the duration so HYDRA and other agents do not collide.

Usage:
  python scripts/polish_bench.py --id knight_operator_v6 --component "後髪右束"
  python scripts/polish_bench.py --id knight_operator_v6 --component "後髪右束" --sequences full-proc,full-ds
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import cv2

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import hair_polish as hp  # noqa: E402
import polish_core as pc  # noqa: E402

OUT = LAB / "outputs" / "studio"

SEQUENCES = {
    "partial-proc": {"mode": "partial", "diffusion": False, "sr": False},
    "full-proc": {"mode": "full-procedural", "diffusion": False, "sr": False},
    "full-gen-illu": {"mode": "full-diffusion", "diffusion": True, "model": "illustrious-xl"},
    "full-ds": {"mode": "full-hybrid", "diffusion": True, "model": "dreamshaper-lightning"},
    "full-proc+sr": {"mode": "full-procedural", "diffusion": False, "sr": True},
    "full-proc+sr+ds": {"mode": "full-hybrid", "diffusion": True,
                        "model": "dreamshaper-lightning", "sr": True},
    "full-ds+sr": {"mode": "full-hybrid", "diffusion": True,
                   "model": "dreamshaper-lightning", "sr_post": True},
}


def _component(cid: str, name: str):
    k2d = OUT / cid / f"{cid}.k2d"
    for idx, (n, tex, box) in hp._hair_textures(k2d).items():
        if n == name:
            return idx, tex
    raise SystemExit(f"component {name!r} not found in {k2d}")


def _sheet(entries: list[tuple[str, Image.Image]], path: Path, cols: int = 4, tile: int = 320):
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * (tile + 8) + 8, rows * (tile + 26) + 8), (18, 18, 22, 255))
    dr = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(entries):
        im = im.convert("RGBA")
        im.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        x = 8 + (i % cols) * (tile + 8) + (tile - im.width) // 2
        y = 8 + (i // cols) * (tile + 26) + (tile - im.height) // 2
        sheet.alpha_composite(im, (x, y))
        dr.text((8 + (i % cols) * (tile + 8) + 4, 8 + (i // cols) * (tile + 26) + tile + 6),
                label[:48], fill=(220, 220, 228, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def run(cid: str, component: str, sequences: list[str], max_side: int = 1440,
        seed: int = 42, lease: bool = True) -> dict:
    idx, tex = _component(cid, component)
    k2d = OUT / cid / f"{cid}.k2d"
    protect = hp.face_protect_mask(k2d)
    # reference from the whole hairstyle, front hair weighted as the style anchor
    textures = hp._hair_textures(k2d)
    ordered = sorted(textures.items(), key=lambda kv: 0 if kv[1][0] == "前髪" else 1)
    ref = hp.build_reference([t for _, (_, t, _) in ordered],
                             weights=[2.0 if n == "前髪" else 1.0 for _, (n, _, _) in ordered])
    out_dir = OUT / cid / "polish_bench" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    lease_doc = None
    if lease:
        import gpu_lease
        lease_doc = gpu_lease.acquire("anime-studio:polish-bench", ttl=7200)
        if not lease_doc.get("acquired"):
            print(f"[bench] GPU busy: {lease_doc.get('held_by')}", flush=True)
    report = {"schema": "knight_polish_bench/1", "id": cid, "component": component,
              "index": idx, "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "max_side": max_side, "seed": seed, "lease": lease_doc, "runs": {}}
    entries = [("original", Image.fromarray(tex))]
    alpha = tex[..., 3] > 20
    sil = alpha.astype(np.uint8)
    edge = (sil - cv2.erode(sil, np.ones((7, 7), np.uint8))).astype(bool) if alpha.any() else alpha
    common_target = alpha & ~edge
    donor = alpha & (pc.detail_map(tex[..., :3].astype(np.float32)) > 5) & (tex[..., 3] > 180)
    report["original_common"] = hp.evaluate(tex, ref, common_target, donor)
    try:
        for name in sequences:
            spec = SEQUENCES[name]
            t0 = time.perf_counter()
            img, rep = hp.polish_texture(
                tex, ref, mode=spec["mode"], use_diffusion=spec["diffusion"],
                denoise=None, seed=seed,
                work_dir=out_dir, tag=f"{idx}_{name}", diff_max_side=max_side,
                protect=protect if component == "前髪" else None,
                model=spec.get("model", "illustrious-xl"),
                use_sr=bool(spec.get("sr")))
            sr_post = None
            if spec.get("sr_post"):
                import super_resolve as sr
                img, sr_post = sr.super_resolve(img, keep_size=True)
            secs = round(time.perf_counter() - t0, 1)
            fp = out_dir / f"{name.replace('+', '_')}.png"
            Image.fromarray(img).save(fp)
            run_doc = {"seconds": secs, "mode": spec["mode"],
                       "diffusion": rep.get("diffusion"), "sr": rep.get("sr") or sr_post,
                       "after": rep.get("after"), "path": str(fp),
                       "common": hp.evaluate(img, ref, common_target, donor)}
            report["runs"][name] = run_doc
            entries.append((f"{name} ({secs}s)", Image.fromarray(img)))
            print(f"[bench] {name:16s} {secs:7.1f}s detail={run_doc['after'].get('detail_defect')} "
                  f"flat={run_doc['after'].get('flat_frac_defect')} "
                  f"mat={run_doc['after'].get('material_w1')} "
                  f"common_detail={run_doc['common'].get('detail_defect')} "
                  f"diff={(run_doc['diffusion'] or {}).get('seconds')} "
                  f"sr={(run_doc['sr'] or {}).get('model')}", flush=True)
    finally:
        if lease and lease_doc and lease_doc.get("acquired"):
            import gpu_lease
            gpu_lease.release("anime-studio:polish-bench")
    _sheet(entries, out_dir / "contact_sheet.png")
    report["contact_sheet"] = str(out_dir / "contact_sheet.png")
    (out_dir / "bench.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    report["dir"] = str(out_dir)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--component", default="後髪右束")
    ap.add_argument("--sequences", default=",".join(SEQUENCES))
    ap.add_argument("--max-side", type=int, default=1440)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-lease", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    seqs = [s.strip() for s in a.sequences.split(",") if s.strip() in SEQUENCES]
    rep = run(a.id, a.component, seqs, max_side=a.max_side, seed=a.seed,
              lease=not a.no_lease)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f"[bench] {rep['component']} -> {rep['dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
