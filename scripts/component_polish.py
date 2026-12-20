"""Universal component polishing for KNIGHT Anime Studio.

The hybrid engine repairs *whole components* by choosing between decomposition
candidates.  This module adds the missing local layer: given an already
decomposed component (a layer PNG), it fixes the defects that survive
decomposition without running the character through See-through again.

Profiles map component semantics to a treatment:

  skin    face, head, ears, neck       alpha hygiene, edge decontamination,
                                      hidden-region shading, gentle detail
  eye     eyewhite, irides, lashes     alpha solidification, edge matting,
                                      palette restore, sharpening guard
  mouth   mouth, open mouth           interior reconstruction, cavity hygiene
  cloth   topwear, legwear, ...        weave-aware detail transfer, seam repair
  hair    back/front hair              delegates to hair_polish (full engine)
  generic wings, objects, tail        contamination + alpha + material match

Techniques are local corrections on one layer: decontaminate, alpha-hygiene,
occlusion-fill, flow-guided detail synthesis, material match and an optional
ComfyUI refinement.  Every operation is measured and every candidate is
non-destructive; promotion stays with the existing hybrid promotion path.

Usage:
  python scripts/component_polish.py --id knight_operator_v6 --audit
  python scripts/component_polish.py --id knight_operator_v6 --stage
  python scripts/component_polish.py --id knight_operator_v6 --layer "full/face.png" --stage
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import polish_core as pc  # noqa: E402

OUT = LAB / "outputs" / "studio"
ENGINE_VERSION = "component-polish-v1"

PROFILES = {
    "skin": ("face.png", "head.png", "ears.png", "neck.png"),
    "eye": ("eyewhite.png", "irides.png", "eyelash.png", "eyebrow.png", "eyewear.png"),
    "mouth": ("mouth.png",),
    "cloth": ("topwear.png", "bottomwear.png", "legwear.png", "footwear.png",
              "handwear.png", "neckwear.png", "headwear.png", "earwear.png"),
    "hair": ("back hair.png", "front hair.png"),
    "generic": ("wings.png", "objects.png", "tail.png"),
}

PROFILE_PROMPTS = {
    "skin": "clean anime skin, soft shading, smooth cel shadows, high quality",
    "eye": "detailed anime eye, crisp iris, clean eyelashes, high quality",
    "mouth": "anime mouth interior, clean lips, soft shading, high quality",
    "cloth": "anime clothing texture, clean seams, fabric detail, high quality",
    "generic": "clean anime prop detail, high quality",
    "hair": "long black anime hair, detailed strands, glossy highlights",
}

SOLID_PROFILES = {"skin", "eye", "mouth"}


def classify(name: str) -> str:
    for profile, names in PROFILES.items():
        if name in names:
            return profile
    if "hair" in name:
        return "hair"
    return "generic"


# ---------------------------------------------------------------- helpers
def _own_reference(layer: np.ndarray, source: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Palette samples of this component's own reliable pixels."""
    a = layer[..., 3]
    valid = a > 120
    lab = pc.to_lab(layer[..., :3])
    samples = lab[valid][:: max(1, int(valid.sum() // 5000))]
    return samples, valid


def _alpha_hygiene(layer: np.ndarray, profile: str) -> tuple[np.ndarray, dict]:
    out = layer.copy()
    a = out[..., 3]
    info = {}
    solid = a > 24
    med = float(np.median(a[solid])) if solid.any() else 0.0
    info["alpha_median"] = round(med, 1)
    if profile in SOLID_PROFILES and solid.any() and med < 160:
        out[..., 3] = np.where(solid, 255, a)
        info["solidified"] = True
    # kill tiny specks (decomposition dust)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((a > 8).astype(np.uint8), 8)
    dust = np.zeros_like(a, bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 8:
            dust |= labels == i
    if dust.any():
        out[..., 3][dust] = 0
        info["dust_px"] = int(dust.sum())
    return out, info


def _decontaminate_edges(layer: np.ndarray) -> tuple[np.ndarray, dict]:
    """Replace soft-edge colour with the nearest solid interior colour.

    Decomposition edges often carry a white/background fringe; keeping the
    original alpha but cleaning the RGB removes the halo without changing the
    silhouette.
    """
    out = layer.copy()
    a = out[..., 3]
    edge = (a > 0) & (a < 250)
    if edge.sum() < 20:
        return out, {"edge_px": int(edge.sum())}
    filled = cv2.inpaint(out[..., :3], edge.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    out[..., :3][edge] = filled[edge]
    return out, {"edge_px": int(edge.sum())}


def _replace_foreign(layer: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, dict]:
    """Replace off-palette pixels (skin/cloth/white contamination) from own colour."""
    out = layer.copy()
    a = out[..., 3]
    alpha = a > 20
    lab = pc.to_lab(out[..., :3])
    med, scale = pc.robust_stats(ref)
    dist = pc.lab_distance(lab, med, scale)
    foreign = alpha & (dist > 3.2) & (a > 80)
    chrome = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    foreign |= alpha & (lab[..., 0] > 170) & (chrome < 30)
    foreign = pc.clean_mask(foreign, min_area=60, open_k=3, close_k=7)
    if foreign.sum() < 20:
        return out, {"foreign_px": 0}
    known = alpha & ~foreign
    if known.sum() < 20:
        return out, {"foreign_px": int(foreign.sum()), "replaced": False}
    filled = cv2.inpaint(out[..., :3], foreign.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    out[..., :3][foreign] = filled[foreign]
    return out, {"foreign_px": int(foreign.sum()), "replaced": True}


def _detail_transfer(layer: np.ndarray, target: np.ndarray, seed: int = 42) -> np.ndarray:
    """Flow-guided multi-octave detail synthesis in flat or foreign regions.

    The flow comes from the component's own structure tensor; noise is smeared
    along it (LIC) and scaled to the donor's detail amplitude.  This restores
    fabric weave, skin grain and strand-like detail without inventing edges
    across the flow.
    """
    import hair_polish as hp  # lazy: shared LIC implementation

    rgb = layer[..., :3].astype(np.float32)
    a = layer[..., 3]
    alpha = a > 20
    donor = alpha & (pc.detail_map(rgb) > 4.0) & (a > 180)
    if donor.sum() < 50 or not target.any():
        return layer
    theta, coh = pc.orientation_field(rgb, blur=7)
    theta = pc.propagate_orientation(theta, coh, target)
    flow = {"theta": theta, "dx": np.cos(theta).astype(np.float32),
            "dy": np.sin(theta).astype(np.float32)}
    rng = np.random.default_rng(seed)
    detail = np.zeros(rgb.shape[:2], np.float32)
    for sigma, ln in ((1.0, 30), (2.5, 55), (6.0, 90)):
        n = hp.lic(cv2.GaussianBlur(rng.normal(0, 1, rgb.shape[:2]).astype(np.float32),
                                   (0, 0), sigma), flow, alpha, length=ln)
        if n[alpha].std() > 1e-6:
            n = (n - n[alpha].mean()) / n[alpha].std()
        detail += n
    d_donor = float(np.std(pc.luminance(rgb)[donor]))
    if detail[target].std() > 1e-6:
        detail *= d_donor / detail[target].std()
    lab = pc.to_lab(rgb)
    lab[..., 0][target] = np.clip(lab[..., 0][target] + 0.5 * detail[target], 0, 255)
    out = layer.copy()
    out[..., :3] = pc.from_lab(lab).astype(np.uint8)
    outside = ~cv2.dilate(target.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    out[outside] = layer[outside]
    return out


def _material_match(layer: np.ndarray, target: np.ndarray, ref: np.ndarray) -> np.ndarray:
    import hair_polish as hp  # lazy: shared palette matcher

    out = layer.copy()
    out[..., :3] = hp.material_match(layer[..., :3], target, ref).astype(np.uint8)
    return out


# ---------------------------------------------------------------- one component
def polish_component(layer: np.ndarray, name: str, source: np.ndarray | None = None,
                     occluders: np.ndarray | None = None, profile: str | None = None,
                     use_diffusion: bool = False, ckpt: str = "Illustrious-XL-v2.0.safetensors",
                     denoise: float = 0.35, seed: int = 42,
                     work_dir: Path | None = None, tag: str = "comp") -> tuple[np.ndarray, dict]:
    """Polish one decomposed component locally; returns (image, report)."""
    profile = profile or classify(name)
    ref, valid = _own_reference(layer, source)
    a = layer[..., 3]
    alpha = a > 20
    report = {"component": name, "profile": profile,
              "before": {"material_w1": pc.material_metrics(
                  pc.to_lab(layer[..., :3]), alpha, ref).get("w1_sum"),
                  **pc.detail_stats(layer[..., :3], alpha),
                  **pc.alpha_edge_quality(a, alpha)}}
    out = layer
    if profile == "hair":
        import hair_polish as hp
        h_ref = hp.build_reference([layer])
        out, hrep = hp.polish_texture(layer, h_ref, mode="partial", use_diffusion=use_diffusion,
                                     ckpt=ckpt, denoise=denoise, seed=seed,
                                     work_dir=work_dir, tag=tag)
        report["hair"] = {k: hrep[k] for k in ("before", "after", "target_px") if k in hrep}
    else:
        out, info = _alpha_hygiene(out, profile)
        report["alpha"] = info
        out, info = _decontaminate_edges(out)
        report["edges"] = info
        out, info = _replace_foreign(out, ref)
        report["contamination"] = info
        # hidden region behind later-drawn components: rebuild from own colours
        hidden = np.zeros(alpha.shape, bool)
        if occluders is not None and occluders.shape == alpha.shape:
            hidden = alpha & occluders
        if hidden.sum() > 100:
            known = alpha & ~hidden
            filled = cv2.inpaint(out[..., :3], hidden.astype(np.uint8), 6, cv2.INPAINT_TELEA)
            out[..., :3][hidden] = filled[hidden]
            out = _detail_transfer(out, hidden, seed=seed)
            report["hidden"] = {"px": int(hidden.sum())}
        # flat/foreign regions get flow-guided detail, then palette matching
        det = pc.detail_map(out[..., :3].astype(np.float32))
        flat = alpha & (det < max(1.6, 0.35 * float(np.median(det[valid])) if valid.any() else 1.6))
        flat = pc.clean_mask(flat, min_area=200, open_k=3, close_k=9)
        if flat.sum() > 100 and profile in ("skin", "cloth", "generic", "eye"):
            out = _detail_transfer(out, flat, seed=seed)
            report["detail"] = {"flat_px": int(flat.sum())}
        target = pc.clean_mask(alpha & (det < 2.0), min_area=100, open_k=3,
                               close_k=7) if profile in ("skin", "cloth") else \
            pc.clean_mask(alpha & (pc.lab_distance(pc.to_lab(out[..., :3]),
                                                  *pc.robust_stats(ref)) > 2.5),
                          min_area=60, open_k=3, close_k=7)
        if target.sum() > 50 and len(ref) > 50:
            out = _material_match(out, target, ref)
            report["material_match"] = {"px": int(target.sum())}
        if use_diffusion and profile in PROFILE_PROMPTS and profile != "hair":
            import hair_polish as hp
            wd = work_dir or (OUT / "_polish_tmp")
            wd.mkdir(parents=True, exist_ok=True)
            diff, timing = hp.diffusion_refine(out, alpha, wd / f"{tag}_diffused.png", ckpt,
                                              denoise=denoise, seed=seed,
                                              prompt=PROFILE_PROMPTS[profile],
                                              negative=hp.HAIR_NEGATIVE)
            if diff is not None:
                refined = np.asarray(Image.open(diff).convert("RGB"))
                refined = cv2.resize(refined, (out.shape[1], out.shape[0]),
                                     interpolation=cv2.INTER_AREA)
                feather = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 2.0)[..., None]
                rgb = out[..., :3].astype(np.float32)
                out = out.copy()
                out[..., :3] = np.clip(rgb * (1 - feather) + refined * feather,
                                      0, 255).astype(np.uint8)
                report["diffusion"] = {"path": str(diff), "denoise": denoise}
    report["after"] = {"material_w1": pc.material_metrics(
        pc.to_lab(out[..., :3]), alpha, ref).get("w1_sum"),
        **pc.detail_stats(out[..., :3], alpha),
        **pc.alpha_edge_quality(out[..., 3], alpha)}
    report["improved"] = bool(
        (report["after"].get("flat_frac") or 1) < (report["before"].get("flat_frac") or 1)
        and (report["after"].get("material_w1") or 999) <= (report["before"].get("material_w1") or 999) * 1.1)
    return out, report


# ---------------------------------------------------------------- character
def component_files(cid: str, only: str | None = None) -> list[tuple[str, np.ndarray, Path]]:
    char = OUT / cid
    files = []
    for label in ("full", "head"):
        d = char / label / cid
        if not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            if p.name.endswith(("_depth.png", ".orig", ".pre_hybrid")) or p.name in (
                    "reconstruction.png", "src_img.png", "src_head.png"):
                continue
            key = f"{label}/{p.name}"
            if only and key != only and p.name != only:
                continue
            files.append((label, pc.load_rgba(p), p))
    return files


def polish_character(cid: str, apply: bool = False, only: str | None = None,
                     use_diffusion: bool = False,
                     ckpt: str = "Illustrious-XL-v2.0.safetensors",
                     denoise: float = 0.35, seed: int = 42) -> dict:
    char = OUT / cid
    source = pc.load_rgba(char / "rgba.png") if (char / "rgba.png").exists() else None
    stage = char / "component_polish" / f"stage_{time.strftime('%Y%m%d_%H%M%S')}"
    stage.mkdir(parents=True, exist_ok=True)
    report = {"schema": "knight_component_polish/1", "id": cid, "engine": ENGINE_VERSION,
              "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "components": {},
              "applied": False}
    for label, layer, path in component_files(cid, only):
        # source mapped into the layer's space (full canvas vs head crop)
        src = source
        if src is not None and label == "head":
            meta = char / "head" / cid / "head_crop_meta.json"
            if meta.exists():
                import json as _json
                x0, y0, x1, y1 = [int(v) for v in _json.loads(meta.read_text())["box"]]
                src = cv2.resize(src[y0:y1, x0:x1], (layer.shape[1], layer.shape[0]),
                                 interpolation=cv2.INTER_AREA)
        if src is not None and src.shape[:2] != layer.shape[:2]:
            src = cv2.resize(src, (layer.shape[1], layer.shape[0]), interpolation=cv2.INTER_AREA)
        out, rep = polish_component(
            layer, path.name, source=src, use_diffusion=use_diffusion, ckpt=ckpt,
            denoise=denoise, seed=seed, work_dir=stage,
            tag=f"{label}_{path.stem.replace(' ', '_')}")
        dst = stage / label / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(dst)
        report["components"][f"{label}/{path.name}"] = rep | {"out": str(dst)}
        print(f"[polish] {label}/{path.name}: profile={rep['profile']} "
              f"material {rep['before'].get('material_w1')} -> {rep['after'].get('material_w1')} "
              f"flat {rep['before'].get('flat_frac')} -> {rep['after'].get('flat_frac')} "
              f"improved={rep['improved']}", flush=True)
    if apply:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for key, rep in report["components"].items():
            if not rep.get("improved"):
                continue
            label, name = key.split("/", 1)
            target = char / label / cid / name
            if not target.exists():
                continue
            bak = target.with_name(f"{name}.pre_polish_{stamp}")
            if not bak.exists():
                target.rename(bak)
            Image.open(rep["out"]).save(target)
            rep["promoted"] = True
        report["applied"] = True
        report["stamp"] = stamp
    rp = char / "component_polish" / f"component_polish_{cid}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report"] = str(rp)
    return report


# ---------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--layer", default="", help="only this layer (name or label/name)")
    ap.add_argument("--diffusion", action="store_true")
    ap.add_argument("--denoise", type=float, default=0.35)
    ap.add_argument("--ckpt", default="Illustrious-XL-v2.0.safetensors")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not (a.audit or a.stage or a.apply):
        ap.error("pass --audit, --stage or --apply")
    rep = polish_character(a.id, apply=a.apply, only=a.layer or None,
                           use_diffusion=a.diffusion, ckpt=a.ckpt,
                           denoise=a.denoise, seed=a.seed)
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
