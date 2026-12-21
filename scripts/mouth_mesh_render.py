"""Rasterize a K2D bundle's P2L mouth meshes at rest (diagnostic).

The mouth is drawn by triangulated meshes (`model.p2lMouth`), not by ordinary
layers: the `口P2L_*` textures are hidden atlases mapped through the mesh. A
mis-registered mouth therefore cannot be seen in a layer composite - this
renders the actual mesh geometry with its texture so the rest mouth can be
compared against the lips measured from the source artwork.

Usage:
  python scripts/mouth_mesh_render.py --id vesper
  python scripts/mouth_mesh_render.py --id vesper --out outputs/studio/vesper/sheets/mouth_rest.png
"""
from __future__ import annotations

import argparse
import array
import base64
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
OUT = LAB / "outputs" / "studio"

from k2d_bundle import read_bundle  # noqa: E402


def _b64_f32(s: str) -> np.ndarray:
    a = array.array("f")
    a.frombytes(base64.b64decode(s))
    return np.asarray(a, dtype=np.float32)


def _b64_u16(s: str) -> np.ndarray:
    a = array.array("H")
    a.frombytes(base64.b64decode(s))
    return np.asarray(a, dtype=np.uint16)


def _over(dst: np.ndarray, src: np.ndarray, sel: np.ndarray) -> None:
    """Alpha-composite src onto dst in place where sel is set."""
    a = src[..., 3].astype(np.float32) / 255.0
    da = dst[..., 3].astype(np.float32) / 255.0
    na = a + da * (1 - a)
    for c in range(3):
        dst[..., c] = np.where(sel & (na > 0),
                              (src[..., c] * a + dst[..., c] * da * (1 - a)) / np.maximum(na, 1e-6),
                              dst[..., c])
    dst[..., 3] = np.where(sel, np.clip(na * 255, 0, 255), dst[..., 3])


def render_mouth(model: dict, payload: bytes) -> tuple[np.ndarray, list[dict]]:
    pm = model.get("p2lMouth") or {}
    meshes = pm.get("meshes") or []
    W, H = model.get("size") or [1024, 1024]
    out = np.zeros((H, W, 4), np.uint8)
    by = {L["name"]: L for L in model.get("layers", [])}
    report = []
    for ms in meshes:
        L = by.get(ms.get("tex"))
        if not L:
            continue
        tex = np.asarray(Image.open(io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"))
        th, tw = tex.shape[:2]
        rest = _b64_f32(ms["rest"]).reshape(-1, 2)
        uv = _b64_f32(ms["uv"]).reshape(-1, 2)
        idx = _b64_u16(ms["idx"]).reshape(-1, 3)
        layer = np.zeros((H, W, 4), np.uint8)
        for tri in idx:
            if max(tri) >= len(rest):
                continue
            dst = rest[tri].astype(np.float32)
            src = uv[tri].astype(np.float32) * np.array([tw, th], np.float32)
            if abs(cv2.contourArea(dst)) < 0.2:
                continue
            M = cv2.getAffineTransform(src, dst)
            warp = cv2.warpAffine(tex, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
            m = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(m, np.round(dst).astype(np.int32), 255)
            _over(layer, warp, m > 0)
        ys, xs = np.where(layer[..., 3] > 8)
        report.append({"id": ms.get("id"), "tex": ms.get("tex"),
                       "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if xs.size else None,
                       "opaque_px": int(xs.size)})
        _over(out, layer, layer[..., 3] > 0)
    return out, report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--k2d", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cdir = OUT / a.id
    k2d = Path(a.k2d) if a.k2d else cdir / f"{a.id}.k2d"
    raw, jl, model = read_bundle(k2d)
    mouth, rep = render_mouth(model, raw[8 + jl:])
    outp = Path(a.out) if a.out else cdir / "sheets" / "mouth_rest.png"
    outp.parent.mkdir(parents=True, exist_ok=True)
    bg = Image.new("RGBA", (mouth.shape[1], mouth.shape[0]), (24, 24, 30, 255))
    bg.alpha_composite(Image.fromarray(mouth, "RGBA"))
    # face context: composite ordinary face layers under it
    try:
        from facial_landmarks import _composite_head
        face = _composite_head(model, raw[8 + jl:])
        ctx = Image.new("RGBA", bg.size, (24, 24, 30, 255))
        ctx.alpha_composite(face)
        ctx.alpha_composite(Image.fromarray(mouth, "RGBA"))
        bg = ctx
    except Exception:
        pass
    bg.convert("RGB").save(outp)
    only = Image.fromarray(mouth, "RGBA")
    bg2 = Image.new("RGBA", only.size, (24, 24, 30, 255))
    bg2.alpha_composite(only)
    bg2.convert("RGB").save(outp.with_name(outp.stem + "_only.png"))
    doc = {"id": a.id, "k2d": str(k2d), "out": str(outp), "meshes": rep}
    if a.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(f"[mouth] {a.id}: {len(rep)} mesh(es) -> {outp}")
        for r in rep:
            print(f"  {r['id']:18} {r['tex']:10} bbox={r['bbox']} px={r['opaque_px']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
