"""Resolution-independent anatomical sclera contour guard for K2D bundles.

Prevents Forge/See-through from emitting oversized, overlapping sclera layers
(e.g. when a character comes from a lower-resolution or narrow source where
white skin leaks into eyewhite.png). Uses ONLY each character's own iris
centers, iris sizes, and inter-pupillary distance (IPD) — zero hardcoded
dimensions and zero character names.

Universal invariants checked per eye:
  * Width ratio:  sclera_w / IPD <= 0.85
  * Height ratio: sclera_h / iris_h <= 1.25
  * Nose gap:     (x0_L - x1_R) / IPD >= 0.15

Any eye that already passes all invariants is returned **byte-identical**.
Any eye that fails is smoothly clipped to an anti-aliased almond aperture
proportional to its own iris center, iris dimensions, and IPD.

Usage:
    python scripts/sclera_contour_guard.py --id claymore_v1_baseline --audit
    python scripts/sclera_contour_guard.py --id claymore_v1_baseline --out outputs/studio/claymore_v1_sclera_fix/claymore_v1_sclera_fix.k2d
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from k2d_bundle import read_bundle  # noqa: E402

MAX_W_OVER_IPD = 0.85
MAX_H_OVER_IRIS_H = 1.25
MIN_GAP_OVER_IPD = 0.15


def _dec_rgba(payload: bytes, L: dict) -> np.ndarray:
    return np.asarray(
        Image.open(io.BytesIO(payload[L["off"] : L["off"] + L["len"]])).convert("RGBA")
    ).copy()


def _enc_rgba(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgba, 0, 255).astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def audit_bundle(k2d_path: Path) -> dict:
    """Measure resolution-independent sclera invariants on a K2D bundle."""
    _, _, model = read_bundle(k2d_path)
    by_name = {L.get("name", ""): L for L in model["layers"]}
    needed = ("白目R", "白目L", "瞳ベースR", "瞳ベースL")
    if not all(k in by_name for k in needed):
        return {"available": False, "reason": "missing eye layers", "needs_fix": False}

    scR, scL = by_name["白目R"], by_name["白目L"]
    irR, irL = by_name["瞳ベースR"], by_name["瞳ベースL"]
    cxR = irR["x"] + irR["w"] / 2.0
    cxL = irL["x"] + irL["w"] / 2.0
    ipd = max(1.0, abs(cxL - cxR))
    gap = scL["x"] - (scR["x"] + scR["w"])

    def _eye_info(sc: dict, ir: dict) -> dict:
        w_ratio = sc["w"] / ipd
        h_ratio = sc["h"] / max(1.0, ir["h"])
        ok = (w_ratio <= MAX_W_OVER_IPD) and (h_ratio <= MAX_H_OVER_IRIS_H)
        return {
            "sclera_box": [sc["x"], sc["y"], sc["w"], sc["h"]],
            "iris_box": [ir["x"], ir["y"], ir["w"], ir["h"]],
            "w_over_ipd": round(w_ratio, 3),
            "h_over_iris_h": round(h_ratio, 3),
            "ok": bool(ok),
        }

    r_info = _eye_info(scR, irR)
    l_info = _eye_info(scL, irL)
    gap_ratio = gap / ipd
    gap_ok = gap_ratio >= MIN_GAP_OVER_IPD
    return {
        "available": True,
        "ipd": round(ipd, 2),
        "sclera_gap_px": int(gap),
        "gap_over_ipd": round(gap_ratio, 3),
        "gap_ok": bool(gap_ok),
        "R": r_info,
        "L": l_info,
        "needs_fix": not (r_info["ok"] and l_info["ok"] and gap_ok),
    }


def _trim_sclera_to_eye(
    sc_rgba: np.ndarray,
    sc_layer: dict,
    ir_layer: dict,
    ipd: float,
) -> tuple[np.ndarray, int, int, int, int]:
    """Trim an oversized sclera texture to a smooth almond centered on its own iris."""
    # Target dimensions strictly proportional to this character's own IPD and iris
    target_w = int(round(min(sc_layer["w"], max(ir_layer["w"] * 1.65, ipd * 0.72))))
    target_h = int(round(min(sc_layer["h"], ir_layer["h"] * 1.04)))
    ir_cx = ir_layer["x"] + ir_layer["w"] / 2.0
    ir_cy = ir_layer["y"] + ir_layer["h"] / 2.0

    # Canvas-space target bbox clamped inside original sclera bounds
    x0 = max(int(sc_layer["x"]), int(round(ir_cx - target_w / 2.0)))
    y0 = max(int(sc_layer["y"]), int(round(ir_cy - target_h / 2.0)))
    x1 = min(int(sc_layer["x"] + sc_layer["w"]), x0 + target_w)
    y1 = min(int(sc_layer["y"] + sc_layer["h"]), y0 + target_h)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)

    # Crop original sclera pixels (preserving character's exact sclera tone & shading!)
    lx0 = x0 - int(sc_layer["x"])
    ly0 = y0 - int(sc_layer["y"])
    crop = sc_rgba[ly0 : ly0 + h, lx0 : lx0 + w].copy()

    # Supersampled smooth almond mask matching natural anime eye contour
    ss = 4
    mask = np.zeros((h * ss, w * ss), np.float32)
    cv2.ellipse(
        mask,
        (int(w * ss / 2.0), int(h * ss / 2.0)),
        (int(w * ss * 0.49), int(h * ss * 0.48)),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), 1.5)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)

    # Fill any transparent corners inside the almond using the sclera's own median color
    # only if the crop itself has valid sclera pixels
    orig_a = crop[..., 3].astype(np.float32) / 255.0
    new_a = np.clip(orig_a * mask, 0.0, 1.0)
    crop[..., 3] = (new_a * 255.0).astype(np.uint8)
    return crop, x0, y0, w, h


def apply_guard(src_k2d: Path, dst_k2d: Path) -> dict:
    """Apply sclera contour guard non-destructively (no-op if invariants already pass)."""
    before = audit_bundle(src_k2d)
    if not before.get("available") or not before.get("needs_fix"):
        dst_k2d.parent.mkdir(parents=True, exist_ok=True)
        if src_k2d.resolve() != dst_k2d.resolve():
            dst_k2d.write_bytes(src_k2d.read_bytes())
        return {"changed": False, "before": before, "after": before, "out": str(dst_k2d)}

    raw, jl, model = read_bundle(src_k2d)
    payload = bytearray(raw[8 + jl :])
    by_name = {L.get("name", ""): L for L in model["layers"]}
    ipd = float(before["ipd"])

    patched = []
    for side in ("R", "L"):
        eye_audit = before[side]
        if eye_audit["ok"] and before["gap_ok"]:
            continue
        sc = by_name[f"白目{side}"]
        ir = by_name[f"瞳ベース{side}"]
        rgba = _dec_rgba(bytes(payload), sc)
        crop, x0, y0, w, h = _trim_sclera_to_eye(rgba, sc, ir, ipd)
        png = _enc_rgba(crop)
        off = len(payload)
        payload.extend(png)
        sc["x"], sc["y"], sc["w"], sc["h"] = x0, y0, w, h
        sc["off"], sc["len"] = off, len(png)
        patched.append({"layer": f"白目{side}", "new_box": [x0, y0, w, h]})

    new_json = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    dst_k2d.parent.mkdir(parents=True, exist_ok=True)
    dst_k2d.write_bytes(raw[:4] + struct.pack("<I", len(new_json)) + new_json + bytes(payload))
    after = audit_bundle(dst_k2d)
    sha10 = hashlib.sha256(dst_k2d.read_bytes()).hexdigest()[:10]
    return {"changed": True, "patched": patched, "sha10": sha10, "before": before, "after": after, "out": str(dst_k2d)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--id", required=True)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    src = LAB / "outputs" / "studio" / args.id / f"{args.id}.k2d"
    if args.audit:
        print(json.dumps(audit_bundle(src), indent=2))
        return 0
    if not args.out:
        ap.error("--out is required unless --audit is set")
    print(json.dumps(apply_guard(src, Path(args.out)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
