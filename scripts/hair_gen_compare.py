"""Compare generative polishing of isolated hair components.

Pipeline per component:

    full procedural reconstruction (flow-guided LIC)
        -> DreamShaper XL Lightning img2img at several denoise strengths
        -> SDXL Base + Refiner img2img at several denoise strengths
        -> side-by-side contact sheet + metrics + selection

The generative pass is only kept when it beats the procedural input on the
measured score and looks better in the sheet; the selection is written back
into the animation rig through the normal hair_polish gate.

Usage:
  python scripts/hair_gen_compare.py --id knight_operator_v6 --component "後髪右束"
  python scripts/hair_gen_compare.py --id knight_operator_v6 --all --apply-selected
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import hair_polish as hp  # noqa: E402
import polish_core as pc  # noqa: E402
from k2d_bundle import patch_bundle  # noqa: E402

OUT = LAB / "outputs" / "studio"
MODELS = ("dreamshaper-lightning", "sdxl-base-refiner")
DENOISES = (0.35, 0.5, 0.65)


def _ref(cid: str) -> hp.HairReference:
    textures = hp._hair_textures(OUT / cid / f"{cid}.k2d")
    ordered = sorted(textures.items(), key=lambda kv: 0 if kv[1][0] == "前髪" else 1)
    from k2d_bundle import read_bundle
    _, _, model = read_bundle(OUT / cid / f"{cid}.k2d")
    canvas = tuple(model.get("size") or [2048, 2048])
    excludes = [hp.face_skin_mask(cid, (t[2][3], t[2][2]), t[2], canvas)
                for _, t in ordered]
    return hp.build_reference([t for _, (_, t, _) in ordered],
                              weights=[2.0 if n == "前髪" else 1.0 for _, (n, _, _) in ordered],
                              exclude=excludes)


def _score(m: dict, semantic: dict | None = None) -> float:
    d = m.get("detail_defect") or 0.0
    flat = m.get("flat_frac_defect")
    mat = m.get("material_w1")
    s = float(d - 3.0 * (flat or 0) - 0.08 * (mat or 0))
    if semantic:
        s -= 12.0 * (semantic.get("skin_frac") or 0.0)
        s -= 2.0 * (semantic.get("off_palette_frac") or 0.0)
    return round(s, 3)


def _sheet(entries, path: Path, cols: int = 3, tile: int = 340) -> None:
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * (tile + 8) + 8, rows * (tile + 24) + 8), (16, 16, 20, 255))
    dr = ImageDraw.Draw(sheet)
    for i, (label, im) in enumerate(entries):
        im = im.convert("RGBA")
        im.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        x = 8 + (i % cols) * (tile + 8) + (tile - im.width) // 2
        y = 8 + (i // cols) * (tile + 24) + (tile - im.height) // 2
        sheet.alpha_composite(im, (x, y))
        dr.text((8 + (i % cols) * (tile + 8) + 4, 8 + (i // cols) * (tile + 24) + tile + 4),
                label[:56], fill=(222, 222, 230, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def compare_component(cid: str, idx: int, name: str, tex: np.ndarray,
                      ref: hp.HairReference, out_dir: Path,
                      models=MODELS, denoises=DENOISES,
                      max_side: int = 1024, seed: int = 42) -> dict:
    from k2d_bundle import read_bundle
    _, _, model = read_bundle(OUT / cid / f"{cid}.k2d")
    canvas = tuple(model.get("size") or [2048, 2048])
    box = hp._hair_textures(OUT / cid / f"{cid}.k2d")[idx][2]
    x, y, w, h = box
    # skin is protected in every hair component; the front hair also protects
    # the face oval. This is what stops a hair pass from repainting a face.
    protect = hp.face_skin_mask(cid, (h, w), box, canvas)
    face_oval = hp.face_protect_mask(OUT / cid / f"{cid}.k2d")
    if face_oval is not None and name == "前髪":
        protect = protect | face_oval[y:y + h, x:x + w]
    target = hp.reconstruction_target(tex, ref, "full-hybrid")
    target &= ~protect
    manifold = pc.lab_distance(pc.to_lab(tex[..., :3]), ref.med, ref.scale) < 3.5
    donor = ((tex[..., 3] > 180) & manifold
             & (pc.detail_map(tex[..., :3].astype(np.float32)) > 5) & ~protect)
    own_ref = pc.to_lab(tex[..., :3])[tex[..., 3] > 80] if name == "前髪" else None
    proc, prep = hp.polish_texture(tex, ref, mode="full-procedural", use_diffusion=False,
                                  seed=seed, protect=protect, material_ref=own_ref)
    entries = [("full procedural", Image.fromarray(proc))]
    results = {"full-procedural": {"score": _score(prep["after"]), "metrics": prep["after"],
                                   "semantic": prep.get("semantic_after"), "path": None}}
    prompt, negative = hp.hair_prompt(ref)
    for model_name in models:
        for dn in denoises:
            tag = f"{model_name}@{dn:.2f}"
            fp = out_dir / f"{idx}_{name}_{model_name}_{str(dn).replace('.', '')}.png"
            diff, timing = hp.diffusion_refine(
                proc, target, fp.with_suffix(".diffused.png"), None, denoise=dn,
                seed=seed, max_side=max_side, model=model_name,
                prompt=prompt, negative=negative)
            if diff is None:
                results[tag] = {"rejected": "diffusion unavailable"}
                continue
            refined = np.asarray(Image.open(diff).convert("RGB"))
            if refined.std() < 2.0:
                results[tag] = {"rejected": "degenerate output", "timing": timing}
                continue
            cand = hp.compose(tex, refined, target, ref, donor,
                              match_samples=own_ref or ref.lab_all)
            cand = hp.palette_match_full(cand, ref.lab_all, cand[..., 3] > 80)
            cand[protect] = tex[protect]
            m = hp.evaluate(cand, ref, target, donor)
            sem = hp.semantic_audit(cand, ref, target)
            sem_ok = hp.semantic_ok(prep.get("semantic_after") or {}, sem)
            Image.fromarray(cand).save(fp)
            results[tag] = {"score": _score(m, sem), "metrics": m, "semantic": sem,
                            "semantic_ok": sem_ok, "path": str(fp), "timing": timing}
            entries.append((f"{tag} ({timing.get('seconds')}s){'' if sem_ok else ' SEM-FAIL'}",
                            Image.fromarray(cand)))
    _sheet(entries, out_dir / f"compare_{idx}_{name}.png")
    best = max(results.items(), key=lambda kv: kv[1].get("score", -1e9))
    return {"component": name, "index": idx, "variants": results,
            "suggested": best[0], "sheet": str(out_dir / f"compare_{idx}_{name}.png")}


def select_and_apply(cid: str, selections: dict[int, Path], out_dir: Path) -> dict:
    """Patch selected textures into a staged bundle and promote through the gate."""
    k2d = OUT / cid / f"{cid}.k2d"
    staged = out_dir / f"{cid}.generative.k2d"
    patch_bundle(k2d, selections, staged)
    return hp.polish_bundle(cid, apply=True, use_diffusion=False, reuse_staged=str(staged))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--component", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--denoise", default=",".join(str(d) for d in DENOISES))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--apply-selected", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    k2d = OUT / a.id / f"{a.id}.k2d"
    textures = hp._hair_textures(k2d)
    wanted = {n for _, (n, _, _) in textures.items()}
    if a.component:
        wanted &= set(a.component)
    elif not a.all:
        wanted = {"後髪右束"}
    ref = _ref(a.id)
    out_dir = OUT / a.id / "hair_gen_compare" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    lease = None
    try:
        import gpu_lease
        lease = gpu_lease.acquire("anime-studio:hair-gen-compare", ttl=7200)
        if not lease.get("acquired"):
            print(f"[compare] GPU busy: {lease.get('held_by')}", flush=True)
    except Exception:
        lease = None
    models = tuple(m.strip() for m in a.models.split(",") if m.strip())
    denoises = tuple(float(d) for d in a.denoise.split(",") if d.strip())
    doc = {"schema": "knight_hair_gen_compare/1", "id": a.id, "models": models,
           "denoises": denoises, "max_side": a.max_side, "seed": a.seed,
           "components": {}, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    selected = {}
    for idx, (name, tex, box) in textures.items():
        if name not in wanted:
            continue
        print(f"[compare] {name}: procedural + {len(models)}x{len(denoises)} generative", flush=True)
        doc["components"][name] = compare_component(
            a.id, idx, name, tex, ref, out_dir, models, denoises,
            max_side=a.max_side, seed=a.seed)
        sug = doc["components"][name]["suggested"]
        variants = doc["components"][name]["variants"]
        path = variants.get(sug, {}).get("path")
        base = variants.get("full-procedural", {}).get("metrics") or {}
        cand = variants.get(sug, {}).get("metrics") or {}
        better = bool(path
                      and variants.get(sug, {}).get("semantic_ok", True)
                      and (cand.get("detail_defect") or 0) >= (base.get("detail_defect") or 0)
                      and (cand.get("flat_frac_defect") or 0) <= (base.get("flat_frac_defect") or 0))
        if better:
            selected[idx] = Path(path)
        else:
            doc.setdefault("skipped", {})[name] = {
                "suggested": sug, "reason": "generative did not beat procedural detail/flatness",
                "procedural": {k: base.get(k) for k in ("detail_defect", "flat_frac_defect")},
                "generative": {k: cand.get(k) for k in ("detail_defect", "flat_frac_defect")}}
        print(f"  suggested: {sug} -> {'selected' if better else 'kept procedural'} "
              f"(sheet {doc['components'][name]['sheet']})", flush=True)
    doc["selected"] = {textures[i][0]: str(p) for i, p in selected.items()}
    if a.apply_selected and selected:
        doc["applied"] = select_and_apply(a.id, selected, out_dir)
    if lease and lease.get("acquired"):
        import gpu_lease
        gpu_lease.release("anime-studio:hair-gen-compare")
    (out_dir / "compare.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    doc["dir"] = str(out_dir)
    if a.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(f"[compare] -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
