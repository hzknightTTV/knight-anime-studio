"""Master-source component benchmark (Project POLISH separation workflow).

Reconstructs a component texture from the highest-quality source available
(the enhanced master) instead of re-processing degraded decomposition
derivatives, then benchmarks candidates against the accepted bundle texture
with :mod:`separation_qa` plus checkerboard visual crops:

  M1  master RGB (only where the master itself is solid) inside the current
      alpha/shape — geometry-safe texture refresh
  M2  M1 RGB + BiRefNet-on-master alpha (gated by master alpha, dilated
      current alpha, warm-skin exclusion; detached speckles removed)

Benchmarking is not promotion: both candidates were measured on Claymore
front hair (2026-12-21) and neither cleared the bar (M1 parity, M2 halo /
silhouette expansion), so the accepted texture was kept.  This tool's job
is to produce that evidence reproducibly for any character/layer.

BiRefNet alpha comes from ``scripts/matte_birefnet.py`` run with env-comfy
python on the enhanced view (weights cached; requires timm in that env).

Usage:
  python scripts/component_benchmark.py --id claymore --layer 前髪 \
      --master studio/claymore/views/enhanced/views/"Claymore Front.png" \
      --birefnet-rgba outputs/studio/claymore/krita_refine_claymore/master_birefnet_rgba.png \
      --out outputs/studio/claymore/benchmark_front_hair
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
sys.path.insert(0, str(SCRIPTS))

from bundle_texture_restore import alpha_bbox, face_anchored_affine, warp_rgba  # noqa: E402
from component_reconstruct import bundle_layers  # noqa: E402
from separation_qa import compare, separation_metrics  # noqa: E402


def candidate_m1(cur: np.ndarray, master_crop: np.ndarray) -> np.ndarray:
    """Master RGB where master is solid, else current paint; alpha unchanged."""
    out = cur.copy()
    take = (cur[..., 3] > 200) & (master_crop[..., 3] > 128)
    out[..., :3] = np.where(take[..., None], master_crop[..., :3], out[..., :3])
    return out


def candidate_m2(cur: np.ndarray, master_crop: np.ndarray,
                 biref_crop_alpha: np.ndarray, gate_canvas: np.ndarray,
                 skin_canvas: np.ndarray, box) -> np.ndarray:
    """M1 RGB + gated BiRefNet alpha; small detached components removed."""
    fx, fy, fw, fh = box
    out = candidate_m1(cur, master_crop)
    a2 = biref_crop_alpha.astype(np.float32).copy()
    gate = gate_canvas[fy:fy + fh, fx:fx + fw]
    skin = skin_canvas[fy:fy + fh, fx:fx + fw]
    master_ok = master_crop[..., 3] > 128
    a2 = np.where(gate & ~skin & master_ok, a2, 0)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats((a2 > 20).astype(np.uint8), 8)
    if n > 1:
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        small = [i for i in range(1, n) if i != main and stats[i, cv2.CC_STAT_AREA] < 80]
        a2[np.isin(lbl, small)] = 0
    out[..., 3] = np.where(a2 > 0, np.clip(a2, 0, 255),
                           np.where(cur[..., 3] > 20, cur[..., 3], 0)).astype(np.uint8)
    return out


def _checker(w, h, s=14):
    y, x = np.mgrid[0:h, 0:w]
    c = ((x // s + y // s) % 2 == 0)
    img = np.full((h, w, 4), 255, np.uint8)
    img[c] = [170, 170, 170, 255]
    return img


def benchmark(cid: str, layer_name: str, master_path: Path,
              biref_path: Path | None, out_dir: Path) -> dict:
    from k2d_bundle import read_bundle
    char = OUT / cid
    raw, jl, model = read_bundle(char / f"{cid}.k2d")
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    layers = bundle_layers(model, payload)
    by = {L["name"]: L for L in layers}
    if layer_name not in by or "輪郭ベース" not in by:
        return {"error": f"layer {layer_name!r} or face layer missing in {cid}"}
    target, face = by[layer_name], by["輪郭ベース"]
    geom = np.zeros((H, W, 4), np.uint8)
    for L in layers:
        t, x, y = L["tex"], L["x"], L["y"]
        h, w = min(t.shape[0], H - y), min(t.shape[1], W - x)
        if h > 0 and w > 0:
            sub = geom[y:y + h, x:x + w]
            sub[..., 3] = np.maximum(sub[..., 3], t[:h, :w, 3])
    master = np.asarray(Image.open(master_path).convert("RGBA"))
    M, anchor = face_anchored_affine(master, face["tex"], (face["x"], face["y"]),
                                     alpha_bbox(geom), alpha_bbox(master))
    aligned = warp_rgba(master, M, (W, H))
    fx, fy = int(target["x"]), int(target["y"])
    fw, fh = target["tex"].shape[1], target["tex"].shape[0]
    box = (fx, fy, fw, fh)
    master_crop = aligned[fy:fy + fh, fx:fx + fw].copy()
    cur = target["tex"].copy()
    cands = {"current": cur, "M1_masterRGB": candidate_m1(cur, master_crop)}
    if biref_path and Path(biref_path).exists():
        biref = np.asarray(Image.open(biref_path).convert("RGBA"))
        biref_canvas = warp_rgba(biref, M, (W, H))
        cur_canvas = np.zeros((H, W, 4), np.float32)
        cur_canvas[fy:fy + fh, fx:fx + fw] = cur.astype(np.float32)
        gate = cv2.dilate((cur_canvas[..., 3] > 20).astype(np.uint8),
                          np.ones((13, 13), np.uint8)).astype(bool)
        warm = aligned[..., 0].astype(np.int16) - aligned[..., 2].astype(np.int16)
        face_canvas = np.zeros((H, W, 4), np.float32)
        face_canvas[face["y"]:face["y"] + face["tex"].shape[0],
                    face["x"]:face["x"] + face["tex"].shape[1]] = face["tex"].astype(np.float32)
        skin = (warm > 12) & (aligned[..., 3] > 128) & (face_canvas[..., 3] > 200)
        biref_alpha = biref_canvas[fy:fy + fh, fx:fx + fw, 3]
        cands["M2_birefAlpha"] = candidate_m2(cur, master_crop, biref_alpha,
                                              gate, skin, box)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for name, tex in cands.items():
        Image.fromarray(tex).save(out_dir / f"{name}.png")
        metrics[name] = separation_metrics(tex)
    ref = metrics["current"]
    report = {"id": cid, "layer": layer_name, "anchor": anchor,
              "metrics": metrics,
              "vs_current": {k: compare(v, ref) for k, v in metrics.items() if k != "current"}}
    panels = []
    for tex in cands.values():
        bg = Image.fromarray(_checker(tex.shape[1], tex.shape[0]))
        bg.alpha_composite(Image.fromarray(tex))
        panels.append(bg.convert("RGB"))
    sheet = Image.new("RGB", (sum(p.size[0] for p in panels) + 8 * (len(panels) - 1),
                              max(p.size[1] for p in panels)), (25, 25, 25))
    x = 0
    for p in panels:
        sheet.paste(p, (x, 0))
        x += p.size[0] + 8
    sheet.save(out_dir / "checker.png")
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--layer", required=True, help="bundle layer name, e.g. 前髪")
    ap.add_argument("--master", required=True, help="enhanced master view PNG")
    ap.add_argument("--birefnet-rgba", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = benchmark(a.id, a.layer, Path(a.master),
                    Path(a.birefnet_rgba) if a.birefnet_rgba else None, Path(a.out))
    if rep.get("error"):
        print(json.dumps(rep, ensure_ascii=False))
        return 2
    for name, m in rep["metrics"].items():
        print(name, json.dumps(m, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
