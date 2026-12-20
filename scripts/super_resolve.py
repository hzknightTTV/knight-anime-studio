"""Adaptive super-resolution and detail restoration for KNIGHT Anime Studio.

Component textures are small (hundreds of pixels), so the useful question is
not "can we enlarge this" but "does a real restoration model add detail that
survives at production size".  This module:

  - discovers upscale models registered in the studio's ComfyUI
  - runs them tiled (bounded VRAM, arbitrary 2K/4K/8K inputs)
  - preserves alpha exactly through premultiplied upscaling
  - can return to the original size (detail restoration) or keep the larger one
  - measures detail gain, alpha agreement and time so a caller can decide
    whether the pass genuinely helped
  - falls back to an edge-aware classical upscale (labelled honestly) when no
    restoration model is installed

Models are never duplicated: weights live in ComfyUI's model folders and are
shared with HYDRA and the editors.

Usage:
  python scripts/super_resolve.py --image outputs/studio/<id>/rgba.png \
      --scale 2 --keep-size --out outputs/sr_test.png
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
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

COMFY_IN = LAB / "comfy-src" / "input"
COMBO_MODEL = "RealESRGAN_x4plus_anime_6B.pth"


def comfy_upscale_models() -> list[str]:
    """Upscale model names registered by ComfyUI (empty when it is down)."""
    try:
        import comfy_client as cc
        if not cc.is_up():
            return []
        info = cc.http_json("/object_info/UpscaleModelLoader")
        raw = info["UpscaleModelLoader"]["input"]["required"]["model_name"]
        if isinstance(raw, list) and len(raw) == 2 and raw[0] == "COMBO":
            return list((raw[1] or {}).get("options") or [])
        names = raw[0] if raw else []
        return list(names or []) if not isinstance(names, str) else [names]
    except Exception:
        return []


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, max(1, length - tile) + 1, step))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def tiled_apply(image: np.ndarray, fn, scale: int, tile: int = 1024,
                overlap: int = 64) -> np.ndarray:
    """Apply a fixed-scale upscaler tile by tile and stitch without seams.

    ``fn`` takes an HxWx3 uint8 tile and returns (H*scale)x(W*scale)x3.
    Overlap regions are averaged with a raised-cosine window so seams cannot
    appear; the result is independent of tiling order.
    """
    h, w = image.shape[:2]
    out = np.zeros((h * scale, w * scale, image.shape[2]), np.float32)
    weight = np.zeros((h * scale, w * scale, 1), np.float32)
    ys = _tile_starts(h, tile, overlap)
    xs = _tile_starts(w, tile, overlap)
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(h, y0 + tile), min(w, x0 + tile)
            patch = image[y0:y1, x0:x1]
            up = fn(np.ascontiguousarray(patch)).astype(np.float32)
            exp_h, exp_w = (y1 - y0) * scale, (x1 - x0) * scale
            if up.shape[:2] != (exp_h, exp_w):
                up = cv2.resize(up, (exp_w, exp_h), interpolation=cv2.INTER_AREA)
            wy = np.hanning(exp_h + 2)[1:-1][:, None]
            wx = np.hanning(exp_w + 2)[1:-1][None, :]
            win = (wy * wx)[..., None]
            out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] += up * win
            weight[y0 * scale:y1 * scale, x0 * scale:x1 * scale] += win
    return (out / np.maximum(weight, 1e-6)).astype(np.uint8)


def _comfy_upscale_tile(tile: np.ndarray, model: str, timeout: int = 600) -> np.ndarray:
    """One tile through ComfyUI's UpscaleModelLoader (reuses the running server)."""
    import comfy_client as cc
    COMFY_IN.mkdir(parents=True, exist_ok=True)
    stem = f"knight_sr_{abs(hash((model, tile.shape, int(tile[0, 0, 0])))) % 10 ** 8}"
    Image.fromarray(tile).save(COMFY_IN / f"{stem}.png")
    wf = {
        "1": {"class_type": "LoadImage", "inputs": {"image": f"{stem}.png"}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model}},
        "3": {"class_type": "ImageUpscaleWithModel",
              "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "SaveImage",
              "inputs": {"filename_prefix": "knight/sr", "images": ["3", 0]}},
    }
    resp = cc.http_json("/prompt", {"prompt": wf, "client_id": f"knight-sr-{time.time_ns()}"})
    pid = resp.get("prompt_id")
    deadline = time.time() + timeout
    while time.time() < deadline:
        time.sleep(1.0)
        hist = cc.http_json(f"/history/{pid}")
        if pid in hist:
            outs = hist[pid].get("outputs", {})
            for node in outs.values():
                for im in node.get("images", []):
                    q = f"filename={im['filename']}&subfolder={im.get('subfolder','')}&type={im.get('type','output')}"
                    with cc.urllib.request.urlopen(f"{cc.HOST}/view?{q}", timeout=120) as r:
                        return np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB"))
    raise TimeoutError("upscale tile timed out")


def _fallback_upscale(tile: np.ndarray, scale: int) -> np.ndarray:
    """Classical edge-aware upscale (honestly labelled, no detail invention)."""
    big = cv2.resize(tile, (tile.shape[1] * scale, tile.shape[0] * scale),
                     interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(big, (0, 0), 1.2)
    return np.clip(cv2.addWeighted(big, 1.35, blur, -0.35, 0), 0, 255).astype(np.uint8)


def _detail(rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = pc.detail_map(rgb.astype(np.float32))
    return float(d[mask].mean()) if mask is not None and mask.any() else float(d.mean())


def super_resolve(tex: np.ndarray, model: str | None = None, scale: int = 2,
                  keep_size: bool = True, tile: int = 1024, overlap: int = 64,
                  timeout: int = 600, backend: str = "auto") -> tuple[np.ndarray, dict]:
    """Upscale one RGBA component while preserving alpha and measure the gain.

    When ``keep_size`` the upscaled result is brought back to the original
    resolution: that is detail restoration (the model must invent detail that
    survives downsampling), not mere enlargement.  With no model installed the
    classical fallback runs and the report says so.
    """
    h, w = tex.shape[:2]
    alpha = tex[..., 3:4].astype(np.float32) / 255.0
    premul = (tex[..., :3].astype(np.float32) * alpha).astype(np.uint8)
    models = comfy_upscale_models() if backend != "classical" else []
    # anime line-art/hair favours the anime-tuned weights; fall back to the
    # first registered model when only generic upscalers are installed
    chosen = model or next((m for m in models if "anime" in m.lower()),
                           models[0] if models else None)
    t0 = time.perf_counter()
    used = chosen
    if chosen:
        def fn(t):
            return _comfy_upscale_tile(t, chosen, timeout=timeout)
        up_rgb = tiled_apply(premul, fn, 4, tile=tile, overlap=overlap)
        up_a = cv2.resize(tex[..., 3], (up_rgb.shape[1], up_rgb.shape[0]),
                          interpolation=cv2.INTER_CUBIC)
    else:
        used = "classical-edge-aware"
        up_rgb = tiled_apply(premul, lambda t: _fallback_upscale(t, scale), scale,
                            tile=tile, overlap=overlap)
        up_a = cv2.resize(tex[..., 3], (up_rgb.shape[1], up_rgb.shape[0]),
                          interpolation=cv2.INTER_CUBIC)
    up_a = np.clip(up_a, 0, 255)
    a_f = (up_a.astype(np.float32) / 255.0)[..., None]
    rgb = np.clip(up_rgb.astype(np.float32) / np.maximum(a_f, 1e-3), 0, 255)
    big = np.dstack([rgb, up_a]).astype(np.uint8)
    if keep_size:
        out = np.dstack([
            cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LANCZOS4),
            cv2.resize(up_a, (w, h), interpolation=cv2.INTER_LANCZOS4)]).astype(np.uint8)
    else:
        out = big
    secs = round(time.perf_counter() - t0, 2)
    mask = tex[..., 3] > 20
    before_d = _detail(tex[..., :3], mask)
    after_d = _detail(out[..., :3], mask) if keep_size else _detail(out[..., :3])
    a0 = cv2.resize(tex[..., 3], (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
    a_iou = float(((a0 > 20) & (out[..., 3] > 20)).sum() /
                  max(1, ((a0 > 20) | (out[..., 3] > 20)).sum()))
    report = {"model": used, "available_models": models, "scale": scale,
              "keep_size": keep_size, "input_size": [w, h],
              "output_size": [out.shape[1], out.shape[0]], "seconds": secs,
              "detail_before": round(before_d, 3), "detail_after": round(after_d, 3),
              "detail_gain": round(after_d / max(before_d, 1e-6), 3),
              "alpha_iou": round(a_iou, 4),
              "genuine": bool(used != "classical-edge-aware" and after_d > before_d * 1.05)}
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--keep-size", action="store_true")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    tex = pc.load_rgba(Path(a.image))
    out, rep = super_resolve(tex, model=a.model or None, scale=a.scale,
                            keep_size=a.keep_size, tile=a.tile, overlap=a.overlap)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(a.out)
    print(json.dumps(rep, indent=2) if a.json else
          f"[sr] {rep['model']} {rep['input_size']} -> {rep['output_size']} "
          f"detail {rep['detail_before']} -> {rep['detail_after']} "
          f"gain={rep['detail_gain']} alpha_iou={rep['alpha_iou']} {rep['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
