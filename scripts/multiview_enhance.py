"""Adaptive source-resolution enhancement for multiview character sheets.

A three-view sheet spends its canvas on three characters, so each view is much
smaller than the sheet.  This module decides whether one master-sheet upscale is
worth it, compares the registered restoration models on the actual artwork,
and caches the result by content hash.  Extraction then runs on the enhanced
master, so all views share one transform (cross-view consistency) instead of
being upscaled independently with different decisions.

Policy (see ``choose_target_scale``)
------------------------------------
Target the view long side at ``1.6 x`` the downstream decomposition resolution:
enough real pixels for the 1024 full-body pass and the 2x head pass, without
paying for a 4x sheet that decomposition immediately downsamples.  The scale is
snapped to half steps, capped (2.5 by default) and skipped below 1.15x.

Model choice is measured, never assumed: Real-ESRGAN anime 6B and x4plus (plus
a classical edge-aware baseline) are scored on identity (masked SSIM, Lab MAE),
edge agreement and sharpness.  A model must pass identity limits before it can
be selected.  The chosen model is recorded with every metric.

Cache
-----
``<cache>/<source-pixel-sha>_<model>_x<scale>.png`` plus a JSON sidecar.  A hit
returns the exact previous bytes; changing the source, model, scale or tiling
invalidates it.  Nothing is overwritten by a different configuration.

Usage:
  python scripts/multiview_enhance.py --master inputs/Claymore.png \
      --views-json studio/claymore/views/views.json --identity Claymore \
      --out-dir studio/claymore/views/enhanced --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCHEMA = "knight_anime_studio/multiview-enhance/1"
POLICY_VERSION = "adaptive-multiview-sr-1"
DEFAULT_TILE = 768
DEFAULT_OVERLAP = 64


# --------------------------------------------------------------------- policy
def choose_target_scale(view_heights, decompose_resolution: int = 1024,
                        desired_factor: float = 1.6, min_scale: float = 1.0,
                        max_scale: float = 2.5) -> dict:
    """Pick a half-step upscale for the sheet from its native view heights."""
    hs = [float(h) for h in view_heights if h and h > 0]
    if not hs:
        raise ValueError("view_heights must contain at least one positive height")
    med = float(np.median(hs))
    desired = float(decompose_resolution) * float(desired_factor)
    raw = desired / max(1.0, med)
    if raw < 1.15:
        scale = 1.0
        reason = "native views already meet the downstream target; no upscale"
    else:
        scale = round(raw * 2.0) / 2.0
        scale = max(1.5, min(float(max_scale), scale))
        reason = ("native view height is below the downstream target; "
                  "upscale to the nearest half step")
    return {
        "policy": POLICY_VERSION,
        "median_view_height": round(med, 2),
        "desired_view_height": round(desired, 2),
        "raw_scale": round(raw, 4),
        "target_scale": float(scale),
        "skipped": scale <= 1.0,
        "reason": reason,
        "cost_factor_vs_native": round(float(scale) ** 2, 3),
        "decompose_resolution": int(decompose_resolution),
    }


# --------------------------------------------------------------------- pixels
def _sha_rgba(tex: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(tex.shape).encode("ascii"))
    h.update(np.ascontiguousarray(tex).tobytes())
    return h.hexdigest()


def _premul_resize(tex: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize RGBA in premultiplied space (no coloured fringe from transparent px)."""
    w, h = size
    a = tex[..., 3:4].astype(np.float32) / 255.0
    rgb = tex[..., :3].astype(np.float32) * a
    rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)
    al = cv2.resize(tex[..., 3], (w, h), interpolation=cv2.INTER_LANCZOS4)
    af = (al.astype(np.float32) / 255.0)[..., None]
    return np.dstack([np.clip(rgb / np.maximum(af, 1e-3), 0, 255), al]).astype(np.uint8)


def _on_white(tex: np.ndarray) -> np.ndarray:
    a = tex[..., 3:4].astype(np.float32) / 255.0
    return np.clip(tex[..., :3].astype(np.float32) * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)


def _ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    return ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2))


def compare_candidate(src: np.ndarray, cand: np.ndarray, scale: float) -> dict:
    """Identity + sharpness metrics for one upscaled RGBA candidate."""
    h, w = src.shape[:2]
    target = (int(round(w * scale)), int(round(h * scale)))
    if cand.shape[:2] != (target[1], target[0]):
        raise ValueError(f"candidate is {cand.shape[1]}x{cand.shape[0]}, expected {target[0]}x{target[1]}")
    mask = cv2.resize((src[..., 3] > 20).astype(np.uint8), target,
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    back = _premul_resize(cand, (w, h))
    g0 = cv2.cvtColor(_on_white(src), cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(_on_white(back), cv2.COLOR_RGB2GRAY)
    sm = _ssim_map(g0, g1)
    lab0 = cv2.cvtColor(src[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    lab1 = cv2.cvtColor(back[..., :3], cv2.COLOR_RGB2LAB).astype(np.float32)
    s0 = cv2.Sobel(g0, cv2.CV_32F, 1, 0, 3) ** 2 + cv2.Sobel(g0, cv2.CV_32F, 0, 1, 3) ** 2
    s1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, 3) ** 2 + cv2.Sobel(g1, cv2.CV_32F, 0, 1, 3) ** 2
    mask_native = src[..., 3] > 20
    edge_corr = float(np.corrcoef(np.sqrt(s0[mask_native]), np.sqrt(s1[mask_native]))[0, 1]) \
        if mask_native.sum() > 2 else 0.0
    sharp_ratio = float(np.sqrt(s1[mask_native]).mean() /
                        max(1e-6, np.sqrt(s0[mask_native]).mean()))
    a0 = cv2.resize(src[..., 3], target, interpolation=cv2.INTER_AREA) > 20
    a1 = cand[..., 3] > 20
    alpha_iou = float((a0 & a1).sum() / max(1, (a0 | a1).sum()))
    m = {
        "identity_ssim": round(float(sm[mask_native].mean()), 4),
        "identity_lab_mae": round(float(np.abs(lab0[mask_native] - lab1[mask_native]).mean()), 3),
        "edge_correlation": round(edge_corr, 4),
        "sharpness_ratio": round(sharp_ratio, 4),
        "alpha_iou": round(alpha_iou, 4),
    }
    m["identity_pass"] = bool(m["identity_ssim"] >= 0.85 and m["identity_lab_mae"] <= 7.0
                             and m["edge_correlation"] >= 0.93 and m["alpha_iou"] >= 0.98)
    # Deliberately prefers preserved structure over invented micro-texture.
    m["score"] = round(
        0.40 * m["identity_ssim"]
        + 0.20 * (1.0 - min(m["identity_lab_mae"] / 12.0, 1.0))
        + 0.25 * m["edge_correlation"]
        + 0.15 * min(m["sharpness_ratio"], 1.2) / 1.2, 4)
    return m


def classical_candidate(src: np.ndarray, scale: float) -> np.ndarray:
    """Lanczos + restrained unsharp; no detail invention, used as the floor."""
    target = (int(round(src.shape[1] * scale)), int(round(src.shape[0] * scale)))
    big = _premul_resize(src, target)
    rgb = big[..., :3].astype(np.float32)
    blur = cv2.GaussianBlur(rgb, (0, 0), 1.1)
    rgb = np.clip(rgb + 0.28 * (rgb - blur), 0, 255)
    out = big.copy()
    out[..., :3] = rgb.astype(np.uint8)
    return out


# --------------------------------------------------------------------- cache
def cache_key(pixel_sha: str, model: str, scale: float, tile: int, overlap: int) -> str:
    blob = json.dumps({"v": POLICY_VERSION, "sha": pixel_sha, "model": model,
                       "scale": round(float(scale), 3), "tile": tile,
                       "overlap": overlap}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:24]


def _read_cached(path: Path, meta_path: Path, key: str) -> tuple[np.ndarray, dict] | None:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("key") != key or not path.exists():
            return None
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta.get("output_sha256"):
            return None
        return np.array(Image.open(path).convert("RGBA")), meta
    except (OSError, ValueError):
        return None


def _write_cached(path: Path, meta_path: Path, tex: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tex, "RGBA").save(path, optimize=True)
    meta = dict(meta)
    meta["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def cached_upscale(src: np.ndarray, model: str, scale: float, cache_dir: Path,
                   runner=None, tile: int = DEFAULT_TILE, overlap: int = DEFAULT_OVERLAP,
                   force: bool = False) -> tuple[np.ndarray, dict]:
    """Upscale once per content/config; return (RGBA at target scale, cache report)."""
    cache_dir = Path(cache_dir)
    key = cache_key(_sha_rgba(src), model, scale, tile, overlap)
    png = cache_dir / f"{key}.png"
    meta_p = cache_dir / f"{key}.json"
    if not force:
        hit = _read_cached(png, meta_p, key)
        if hit:
            tex, meta = hit
            return tex, {"cache": "hit", "key": key, "path": str(png),
                         "meta": meta, "seconds": 0.0}
    if runner is None:
        import super_resolve as sr
        def runner(t):
            # registered models are x4; the target scale is a lossless downsample
            big, rep = sr.super_resolve(t, model=model, scale=4, keep_size=False,
                                        tile=tile, overlap=overlap)
            return big, rep
    t0 = time.perf_counter()
    big, run_report = runner(src)
    tex = _premul_resize(big, (int(round(src.shape[1] * scale)),
                              int(round(src.shape[0] * scale))))
    secs = round(time.perf_counter() - t0, 2)
    meta = {"key": key, "model": model, "scale": float(scale), "tile": tile,
            "overlap": overlap, "source_pixel_sha256": _sha_rgba(src),
            "source_size": [int(src.shape[1]), int(src.shape[0])],
            "output_size": [int(tex.shape[1]), int(tex.shape[0])],
            "seconds": secs, "runner_report": run_report}
    _write_cached(png, meta_p, tex, meta)
    return tex, {"cache": "miss", "key": key, "path": str(png),
                 "meta": meta, "seconds": secs}


# --------------------------------------------------------------------- orchestrate
def enhance_master(master_path, views_json, identity: str, out_dir: Path,
                   cache_dir: Path, models=None, target_scale=None,
                   decompose_resolution: int = 1024, max_scale: float = 2.5,
                   runner=None, force: bool = False, tile: int = DEFAULT_TILE,
                   overlap: int = DEFAULT_OVERLAP) -> dict:
    master_path = Path(master_path)
    out_dir = Path(out_dir)
    src = np.array(Image.open(master_path).convert("RGBA"))
    reg = json.loads(Path(views_json).read_text(encoding="utf-8"))
    heights = [v.get("height_px", 0) for v in (reg.get("views") or {}).values()]
    policy = choose_target_scale(heights, decompose_resolution=decompose_resolution,
                                 max_scale=max_scale)
    if target_scale:
        policy.update({"target_scale": float(target_scale), "skipped": float(target_scale) <= 1.0,
                       "reason": "explicit --scale", "cost_factor_vs_native": round(float(target_scale) ** 2, 3)})
    doc = {
        "schema": SCHEMA, "identity": identity, "master": str(master_path),
        "master_sha256": hashlib.sha256(master_path.read_bytes()).hexdigest(),
        "master_size": [int(src.shape[1]), int(src.shape[0])],
        "views_registry": str(views_json), "policy": policy,
        "candidates": {}, "selected": None, "output": None,
        "cross_view_consistency": "one transform applied to the master before extraction",
    }
    if policy["skipped"]:
        doc["result"] = "skipped"
        (out_dir / "enhancement.json").parent.mkdir(parents=True, exist_ok=True)
        (out_dir / "enhancement.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return doc

    scale = float(policy["target_scale"])
    # Classical floor is cheap and never cached; it is the honest no-model baseline.
    classical = classical_candidate(src, scale)
    doc["candidates"]["classical-edge-aware"] = {
        "kind": "classical", "selected_eligible": False,
        **compare_candidate(src, classical, scale),
    }
    if models is None:
        import super_resolve as sr
        models = sr.comfy_upscale_models()
    for model in models:
        tex, crep = cached_upscale(src, model, scale, cache_dir, runner=runner,
                                   tile=tile, overlap=overlap, force=force)
        doc["candidates"][model] = {
            "kind": "restoration-model", "cache": crep["cache"],
            "cache_key": crep["key"], "cache_path": crep["path"],
            "seconds": crep["seconds"],
            **compare_candidate(src, tex, scale),
        }
    eligible = {k: v for k, v in doc["candidates"].items()
                if v.get("kind") == "restoration-model" and v.get("identity_pass")}
    if not eligible:
        doc["result"] = "no-eligible-model"
        doc["fallback"] = "native source retained; classical is not a production substitute"
    else:
        best = max(eligible, key=lambda k: eligible[k]["score"])
        doc["selected"] = {"model": best, "metrics": eligible[best],
                           "why": "highest composite score among identity-passing models"}
        # Copy the selected cached texture to the registered enhanced master.
        cache_png = Path(doc["candidates"][best]["cache_path"])
        out_png = out_dir / f"{identity} Master x{scale:g}.png"
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache_png, out_png)
        doc["output"] = {"path": str(out_png),
                         "sha256": hashlib.sha256(out_png.read_bytes()).hexdigest(),
                         "dimensions": [int(src.shape[1] * scale), int(src.shape[0] * scale)],
                         "scale": scale}
        doc["result"] = "selected"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "enhancement.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", required=True)
    ap.add_argument("--views-json", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="outputs/sr_cache/multiview")
    ap.add_argument("--models", default="", help="comma-separated; default = registered ComfyUI models")
    ap.add_argument("--scale", type=float, default=0)
    ap.add_argument("--decompose-resolution", type=int, default=1024)
    ap.add_argument("--max-scale", type=float, default=2.5)
    ap.add_argument("--tile", type=int, default=DEFAULT_TILE)
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()] or None
    doc = enhance_master(Path(a.master), Path(a.views_json), a.identity, Path(a.out_dir),
                         Path(a.cache_dir), models=models,
                         target_scale=a.scale or None,
                         decompose_resolution=a.decompose_resolution,
                         max_scale=a.max_scale, force=a.force, tile=a.tile,
                         overlap=a.overlap)
    if a.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        p = doc["policy"]
        print(f"[enhance] scale={p['target_scale']} result={doc.get('result')} "
              f"selected={(doc.get('selected') or {}).get('model')} "
              f"output={(doc.get('output') or {}).get('path')}")
    return 0 if doc.get("result") in ("selected", "skipped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
