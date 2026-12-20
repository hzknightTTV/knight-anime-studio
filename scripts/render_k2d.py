"""Render a .k2d bundle's layers to a PNG for visual QA (no GPU, no stage).

Composites the embedded textures in bundle order with per-layer opacity and
visibility, on the bundle's own canvas - i.e. approximately what the stage
draws at rest. Also reports per-layer coverage so missing body regions can be
traced to a layer.

Usage:
  python scripts/render_k2d.py <bundle.k2d> --out render.png [--list]
      [--only 4,29] [--skip 1,2] [--hide-names 前髪]
"""
import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from k2d_bundle import read_bundle  # noqa: E402


def render_bundle(k2d_path: Path, only=None, skip=None, hide_names=None):
    """Composite a bundle's layers in order; returns (canvas float HxWx4, model)."""
    raw, jl, model = read_bundle(Path(k2d_path))
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    skip = skip or set()
    hide_names = hide_names or set()

    canvas = np.zeros((H, W, 4), dtype=np.float32)
    rows = []
    for i, L in enumerate(model["layers"]):
        if only is not None and i not in only:
            continue
        if i in skip or L["name"] in hide_names or L.get("hidden"):
            rows.append((i, L["name"], 0, "hidden"))
            continue
        try:
            tex = Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")
        except Exception as e:  # noqa: BLE001
            rows.append((i, L["name"], 0, f"decode-fail {e}"))
            continue
        arr = np.asarray(tex, dtype=np.float32) / 255.0
        opacity = float(L.get("opacity", 1.0))
        arr[..., 3] *= opacity
        x, y, w, h = L["x"], L["y"], L["w"], L["h"]
        x, y = int(x), int(y)
        src = arr[:max(0, min(h, H - y)), :max(0, min(w, W - x))]
        if src.size == 0:
            continue
        dst = canvas[y:y + src.shape[0], x:x + src.shape[1]]
        sa, da = src[..., 3:4], dst[..., 3:4]
        out_a = sa + da * (1 - sa)
        rgb = np.where(out_a > 0, (src[..., :3] * sa + dst[..., :3] * da * (1 - sa)) / np.maximum(out_a, 1e-6), 0)
        dst[..., :3] = rgb
        dst[..., 3:4] = out_a
        rows.append((i, L["name"], int((src[..., 3] > 0.12).sum()), "drawn"))
    return canvas, model, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("k2d")
    ap.add_argument("--out", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    ap.add_argument("--hide-names", default="")
    ap.add_argument("--bg", default="transparent", choices=["transparent", "white"])
    a = ap.parse_args()

    only = {int(v) for v in a.only.split(",") if v.strip()} if a.only else None
    skip = {int(v) for v in a.skip.split(",") if v.strip()} if a.skip else set()
    hide_names = {n.strip() for n in a.hide_names.split(",") if n.strip()}

    canvas, model, rows = render_bundle(Path(a.k2d), only, skip, hide_names)
    W, H = model.get("size") or [2048, 2048]

    if a.list:
        for i, name, px, state in rows:
            print(f"{i:2d} {name:12s} {px:8d} {state}")
    if a.out:
        out = (canvas * 255).astype(np.uint8)
        if a.bg == "white":
            bg = np.full_like(out, 255)
            a_ = out[..., 3:4] / 255.0
            bg[..., :3] = (out[..., :3] * a_ + 255 * (1 - a_)).astype(np.uint8)
            out = bg
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(a.out)
        print(f"rendered {a.out} {W}x{H}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
