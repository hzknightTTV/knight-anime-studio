"""Semantic facial layers missing from our rigs: pupils, highlights, painted blink, under-jaw.

Celeste's advantage is not layer count by itself: she has the *parts* the stage
engine already animates - a painted closed eyelid, separate pupil and glint, and
an under-jaw piece.  Our decomposition emits one iris texture and deforms the
open eye for blink, which pinches.

This tool derives those parts from the rig's own artwork, inserts them into the
K2D layer stack at the correct draw positions, and records measured coverage.
It never redraws the character: iris base is inpainted only where the pupil and
glint are lifted out, the closed lid uses the existing lid/skin and lash colours,
and the under-jaw shadow is sampled from neck/face paint.

Usage:
  python scripts/facial_layers.py --id claymore --audit --json
  python scripts/facial_layers.py --id claymore --stage
  python scripts/facial_layers.py --id claymore --stage --apply
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
SCHEMA = "knight_facial_layers/1"


# ------------------------------------------------------------------ helpers
def _texture(model: dict, payload: bytes, idx: int) -> np.ndarray:
    L = model["layers"][idx]
    return np.asarray(Image.open(io.BytesIO(
        payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")).copy()


def _idx(model: dict, name: str, path: str | None = None) -> int | None:
    for i, L in enumerate(model["layers"]):
        if L.get("name") == name and (path is None or L.get("path") == path):
            return i
    return None


def _keep_main(mask: np.ndarray, near: tuple[float, float] | None = None,
               min_area: int = 4) -> np.ndarray:
    n, lbl, st, cc = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best, bestscore = 0, -1.0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_area:
            continue
        score = float(st[i, cv2.CC_STAT_AREA])
        if near is not None:
            d = np.hypot(cc[i][0] - near[0], cc[i][1] - near[1])
            score /= 1.0 + (d / 6.0) ** 2
        if score > bestscore:
            best, bestscore = i, score
    return lbl == best if best else np.zeros_like(mask, bool)


def split_iris(tex: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Lift a pupil and a glint out of an iris texture; inpaint the iris base."""
    a = tex[..., 3]
    alpha = a > 16
    rgb = tex[..., :3]
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    ys, xs = np.where(alpha)
    rep = {"alpha_px": int(alpha.sum())}
    if len(xs) < 4:
        empty = np.zeros_like(tex)
        return tex, empty, empty, {**rep, "skipped": "empty iris"}
    cx, cy = float(xs.mean()), float(ys.mean())
    # central weighting prevents the dark iris rim from becoming the pupil
    yy, xx = np.mgrid[0:tex.shape[0], 0:tex.shape[1]]
    rad = np.sqrt(((xx - cx) / max(2.0, (xs.max() - xs.min()) / 2)) ** 2
                  + ((yy - cy) / max(2.0, (ys.max() - ys.min()) / 2)) ** 2)
    vals = L[alpha]
    dark_thr = min(np.percentile(vals, 18), float(np.median(vals)) - 6.0)
    cand = alpha & (rad < 0.72) & (L <= dark_thr)
    pupil = _keep_main(cand, near=(cx, cy), min_area=3)
    if pupil.sum() < 3:
        rx = max(1.2, (xs.max() - xs.min()) * 0.13)
        ry = max(1.2, (ys.max() - ys.min()) * 0.17)
        pupil = alpha & (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1)
        rep["pupil_fallback"] = "central ellipse"
    bright_thr = max(np.percentile(vals, 97), float(np.median(vals)) + 18.0)
    cand_h = alpha & (rad < 0.85) & (L >= bright_thr)
    highlight = _keep_main(cand_h, near=(cx - 2, cy - 2), min_area=1)
    if highlight.sum() > max(4, alpha.sum() * 0.12):
        highlight = np.zeros_like(highlight)
    rep.update({"pupil_px": int(pupil.sum()), "highlight_px": int(highlight.sum()),
                "dark_threshold": round(float(dark_thr), 2),
                "bright_threshold": round(float(bright_thr), 2)})
    base = tex.copy()
    lift = (pupil | highlight).astype(np.uint8)
    if lift.sum():
        lift = cv2.dilate(lift, np.ones((3, 3), np.uint8)) & alpha.astype(np.uint8)
        base[..., :3] = cv2.inpaint(base[..., :3], lift, 3, cv2.INPAINT_TELEA)
    pup = np.zeros_like(tex)
    pup[pupil] = tex[pupil]
    hl = np.zeros_like(tex)
    hl[highlight] = tex[highlight]
    return base, pup, hl, rep


def closed_lid(eye_tex: np.ndarray, lid_tex: np.ndarray, lash_tex: np.ndarray,
               pad_x: int = 4, pad_y: int = 4) -> tuple[np.ndarray, dict]:
    """Paint a closed eyelid in the eye's local space from existing lid/lash paint."""
    ea = eye_tex[..., 3] > 12
    ys, xs = np.where(ea)
    if len(xs) == 0:
        return np.zeros((1, 1, 4), np.uint8), {"skipped": "empty eye"}
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    ew, eh = max(2, x1 - x0 + 1), max(2, y1 - y0 + 1)
    w, h = int(ew + 2 * pad_x), int(eh + 2 * pad_y)
    ox, oy = int(x0 - pad_x), int(y0 - pad_y)
    skin_px = lid_tex[..., :3][lid_tex[..., 3] > 40]
    if len(skin_px) < 10:
        skin_px = eye_tex[..., :3][ea]
    skin = np.median(skin_px, axis=0).astype(np.float32)
    lash_px = lash_tex[..., :3][lash_tex[..., 3] > 80]
    lash_col = np.median(lash_px, axis=0).astype(np.float32) if len(lash_px) else skin * 0.35
    out = np.zeros((h, w, 4), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx - (x0 - ox + ew / 2)) / max(1.0, ew / 2)
    # full soft almond that covers the aperture when blink reaches 1
    curve = (y0 - oy + eh * 0.52) + eh * 0.10 * (1 - np.clip(u, -1, 1) ** 2)
    dist = (yy - curve) / max(1.0, eh * 0.62)
    cover = np.clip(1.0 - dist * dist, 0, 1) * (np.abs(u) <= 1.05)
    feather = np.clip((1.05 - np.abs(u)) / 0.12, 0, 1)
    alpha = (cover * feather * 255).astype(np.uint8)
    shade = np.clip((yy - curve) / max(1.0, eh), 0, 1)
    col = skin[None, None, :] * (1.0 - 0.10 * shade[..., None])
    out[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out[..., 3] = alpha
    # tapered lash line on the closed curve
    lw = np.clip(1.6 * (1 - np.abs(u) ** 1.5), 0.25, 2.0)
    line = np.exp(-((yy - curve) / lw) ** 2) * (np.abs(u) <= 1.0)
    la = (line * 230).astype(np.uint8)
    out[..., :3] = np.where(la[..., None] > 0, lash_col.astype(np.uint8), out[..., :3])
    out[..., 3] = np.maximum(out[..., 3], la)
    return out, {"size": [w, h], "origin": [ox, oy], "skin_rgb": skin.round(1).tolist(),
                 "lash_rgb": lash_col.round(1).tolist(), "alpha_px": int((out[..., 3] > 16).sum()),
                 "lash_px": int((la > 16).sum())}


def under_jaw(face_tex: np.ndarray, neck_tex: np.ndarray) -> tuple[np.ndarray, dict]:
    """A soft chin shadow sized from the face contour and coloured by the neck."""
    fa = face_tex[..., 3] > 20
    ys, xs = np.where(fa)
    if len(xs) == 0:
        return np.zeros((1, 1, 4), np.uint8), {"skipped": "empty face"}
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    fw, fh = x1 - x0 + 1, y1 - y0 + 1
    w, h = int(fw * 0.72), int(fh * 0.34)
    ox, oy = int(x0 + fw * 0.14), int(y1 - fh * 0.06)
    neck_px = neck_tex[..., :3][neck_tex[..., 3] > 40]
    face_px = face_tex[..., :3][fa]
    base = np.median(neck_px, axis=0) if len(neck_px) else np.median(face_px, axis=0)
    col = np.clip(base * 0.72 + np.array([22, 4, 6]), 0, 255).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    u = (xx - w / 2) / max(1.0, w / 2)
    v = yy / max(1.0, h)
    crescent = (u * u + ((v - 0.05) / 0.95) ** 2 <= 1.0) & (v >= 0.05)
    alpha = (np.clip(1 - (u * u + ((v - 0.05) / 0.95) ** 2), 0, 1) ** 0.7
             * np.clip(v * 1.6, 0, 1) * 150).astype(np.uint8)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = col
    out[..., 3] = np.where(crescent, alpha, 0)
    return out, {"size": [w, h], "origin": [ox, oy], "rgb": col.round(1).tolist(),
                 "alpha_px": int((out[..., 3] > 16).sum())}


# ------------------------------------------------------------------ bundle edit
def _encode_png(tex: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(tex).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def insert_layers(k2d: Path, specs: list[dict], out: Path,
                  model_updates: dict | None = None) -> dict:
    """Insert RGBA layer specs (name/path/tex/box/after|before) into a bundle."""
    from k2d_bundle import read_bundle, write_bundle
    raw, jl, model = read_bundle(k2d)
    payload = bytearray(raw[8 + jl:])
    next_id = max([int(L.get("id", -1)) for L in model["layers"]] + [-1]) + 1
    built = []
    for s in specs:
        tex = s.pop("tex")
        data = _encode_png(tex)
        off = len(payload)
        payload.extend(data)
        L = {"id": next_id, "name": s["name"], "path": s["path"],
             "x": int(s["x"]), "y": int(s["y"]), "w": int(tex.shape[1]), "h": int(tex.shape[0]),
             "opacity": 1.0, "blend": "normal", "clip": False, "hidden": False,
             "mime": "image/png", "off": off, "len": len(data)}
        next_id += 1
        built.append((s, L))
    new = []
    pending = list(built)
    for L in model["layers"]:
        before = [p for p in pending if p[0].get("before") == L.get("name")]
        for s, NL in before:
            new.append(NL); pending.remove((s, NL))
        new.append(L)
        after = [p for p in pending if p[0].get("after") == L.get("name")]
        for s, NL in after:
            new.append(NL); pending.remove((s, NL))
    new.extend(NL for _, NL in pending)
    if pending:
        return {"error": f"unplaced layers: {[s['name'] for s, _ in pending]}"}
    model["layers"] = new
    if model_updates:
        model.update(model_updates)
    write_bundle(out, model, bytes(payload))
    return {"layers_before": len(new) - len(built), "layers_after": len(new),
            "inserted": [L["name"] for _, L in built],
            "size": [model.get("size"), sum(len(_encode_png(s['tex'])) if 'tex' in s else 0 for s in specs)]}


# ------------------------------------------------------------------ character
def build(cid: str, apply: bool = False) -> dict:
    from k2d_bundle import read_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    # names are read from the bundle; indices make the lookup independent of source encoding
    names = [L.get("name") for L in model["layers"]]
    def find(n):
        return names.index(n) if n in names else None
    i_face = find("輪郭ベース")
    i_neck = find("首")
    specs = []
    curve_C = {}
    report = {"schema": SCHEMA, "id": cid, "parts": {}, "staged": None, "applied": False}
    if i_face is None:
        return {"error": "face contour layer missing"}
    face_tex = _texture(model, payload, i_face)
    neck_tex = _texture(model, payload, i_neck) if i_neck is not None else face_tex
    uj, uj_rep = under_jaw(face_tex, neck_tex)
    # under_jaw's origin is in face-texture-local coordinates; the bundle box
    # must be canvas coordinates (face layer offset + local origin). Using the
    # local origin raw placed the crescent at the canvas corner (2026-12-21 fix).
    fx, fy = _layer_box(model, i_face)[:2]
    uj_x, uj_y = canvas_origin((fx, fy), uj_rep["origin"])
    specs.append({"name": "顎裏", "path": "頭/顔/顎裏", "tex": uj,
                  "x": uj_x, "y": uj_y,
                  "before": "輪郭ベース"})
    report["parts"]["under_jaw"] = uj_rep
    for side in ("R", "L"):
        i_eye = find(f"白目{side}")
        i_iris = find(f"瞳ベース{side}")
        i_lid = find(f"上まぶた肌{side}")
        i_lash = find(f"上まつ毛{side}")
        if None in (i_eye, i_iris, i_lid, i_lash):
            report["parts"][f"eye{side}"] = {"skipped": "missing eye part"}
            continue
        eye = _texture(model, payload, i_eye)
        irisL = model["layers"][i_iris]
        iris = _texture(model, payload, i_iris)
        lid = _texture(model, payload, i_lid)
        lash = _texture(model, payload, i_lash)
        base, pup, hl, ir_rep = split_iris(iris)
        report["parts"][f"iris{side}"] = ir_rep
        spec_common = {"path": f"頭/顔/瞳{side}", "x": int(irisL["x"]), "y": int(irisL["y"])}
        specs.append({"name": f"瞳孔{side}", "tex": pup, "after": f"瞳ベース{side}", **spec_common})
        specs.append({"name": f"ハイライト1{side}", "tex": hl, "after": f"瞳ベース{side}", **spec_common})
        cl, cl_rep = closed_lid(eye, lid, lash)
        report["parts"][f"closed{side}"] = cl_rep
        ex, ey = _layer_box(model, i_eye)[0], _layer_box(model, i_eye)[1]
        lid_x = int(ex + cl_rep.get("origin", [0])[0])
        lid_y = int(ey + cl_rep.get("origin", [0])[1])
        specs.append({"name": f"閉じ目{side}", "path": f"頭/顔/瞳{side}", "tex": cl,
                      "x": lid_x, "y": lid_y, "after": f"上まつ毛{side}"})
        curve_C[side] = _closed_curve(model.get("curves", {}).get(f"eye{side}"), eye, lid_x, lid_y)
        report["parts"][f"iris_base{side}"] = {"changed_px": int((base[..., :3] != iris[..., :3]).any(-1).sum())}
        # replace the existing iris texture with the inpainted base (surgical texture patch, same box)
        report.setdefault("_replace", {})[i_iris] = base
    stage = char / "facial_layers" / time.strftime("stage_%Y%m%d_%H%M%S")
    stage.mkdir(parents=True, exist_ok=True)
    # first replace iris base textures in a working copy
    work = stage / f"{cid}.work.k2d"
    shutil.copy2(k2d, work)
    if report.get("_replace"):
        from k2d_bundle import patch_bundle
        paths = {}
        for i, tex in report.pop("_replace").items():
            p = stage / f"replace_{i}.png"; Image.fromarray(tex).save(p); paths[i] = p
        patch_bundle(work, paths, work.with_name(f"{cid}.irisbase.k2d"))
        work = work.with_name(f"{cid}.irisbase.k2d")
    staged = stage / f"{cid}.facial.k2d"
    updates = {"paintedBlink": True, "browAmp": 15}
    if curve_C:
        import copy
        curves = copy.deepcopy(model.get("curves", {}))
        for side, C in curve_C.items():
            if C and f"eye{side}" in curves:
                curves[f"eye{side}"]["C"] = C
        updates["curves"] = curves
    ins = insert_layers(work, specs, staged, model_updates=updates)
    report.update({"insert": ins, "staged": str(staged)})
    if ins.get("error") or not staged.exists():
        (stage / "facial_layers.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
        return report
    report["k2d_sha256"] = hashlib.sha256(staged.read_bytes()).hexdigest()[:10]
    if apply:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = k2d.with_name(f"{cid}.k2d.pre_faciallayers_{stamp}")
        shutil.copy2(k2d, bak)
        shutil.copy2(staged, k2d)
        sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
        mp = STUDIO / cid / "character.json"
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            m.setdefault("rig", {})["sha256"] = sha
            m.setdefault("history", []).append({"stage": "facial_layers", "when": stamp,
                                               "sha256": sha, "parts": sorted(report["parts"])})
            mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError):
            pass
        subprocess.run([sys.executable, str(SCRIPTS / "studio.py"), "register", cid],
                       cwd=str(LAB), capture_output=True, text=True, timeout=600)
        report.update({"applied": True, "backup": str(bak), "sha256": sha})
    (stage / "facial_layers.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                             encoding="utf-8")
    return report


def canvas_origin(layer_xy: tuple[int, int], local_origin) -> tuple[int, int]:
    """Bundle-canvas position of a part derived in a layer's local texture space."""
    return int(layer_xy[0] + int(local_origin[0])), int(layer_xy[1] + int(local_origin[1]))


def fix_under_jaw_placement(cid: str, apply: bool = False) -> dict:
    """Move an existing 顎裏 layer from face-local to canvas coordinates.

    Bundles built before the 2026-12-21 fix carry the raw local origin, so the
    crescent renders detached at the canvas corner. Recompute the origin from
    the face/neck textures (same derivation as build()) and, with --apply,
    rewrite only that layer's x/y behind a pre_underjawfix backup.
    """
    from k2d_bundle import read_bundle, write_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    names = [L.get("name") for L in model["layers"]]
    def find(n):
        return names.index(n) if n in names else None
    i_face, i_neck, i_uj = find("輪郭ベース"), find("首"), find("顎裏")
    rep: dict = {"schema": SCHEMA, "fix": "under_jaw_placement", "id": cid,
                 "applied": False}
    if i_face is None or i_uj is None:
        rep["error"] = "face or under-jaw layer missing"
        return rep
    face_tex = _texture(model, payload, i_face)
    neck_tex = _texture(model, payload, i_neck) if i_neck is not None else face_tex
    _, uj_rep = under_jaw(face_tex, neck_tex)
    fx, fy = _layer_box(model, i_face)[:2]
    want = canvas_origin((fx, fy), uj_rep["origin"])
    have = (int(model["layers"][i_uj]["x"]), int(model["layers"][i_uj]["y"]))
    rep.update({"layer": i_uj, "have_xy": list(have), "want_xy": list(want),
                "correct": have == want})
    if rep["correct"] or not apply:
        return rep
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = k2d.with_name(f"{cid}.k2d.pre_underjawfix_{stamp}")
    shutil.copy2(k2d, bak)
    model["layers"][i_uj]["x"], model["layers"][i_uj]["y"] = want
    staged = char / f"{cid}.underjawfix.k2d"
    write_bundle(staged, model, payload)
    shutil.copy2(staged, k2d)
    sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
    mp = STUDIO / cid / "character.json"
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.setdefault("rig", {})["sha256"] = sha
        m.setdefault("history", []).append(
            {"stage": "underjawfix", "when": stamp, "sha256": sha,
             "from_xy": list(have), "to_xy": list(want)})
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    except (OSError, ValueError):
        pass
    subprocess.run([sys.executable, str(SCRIPTS / "studio.py"), "register", cid],
                   cwd=str(LAB), capture_output=True, text=True, timeout=600)
    rep.update({"applied": True, "backup": str(bak), "sha256": sha})
    return rep


def _closed_curve(curve: dict | None, eye_tex: np.ndarray, lid_x: int,
                  lid_y: int) -> list[float] | None:
    """Y of the painted closed lash line for every eye-curve sample (canvas space)."""
    if not curve or not curve.get("U"):
        return None
    ys, xs = np.where(eye_tex[..., 3] > 12)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    ew, eh = max(2, x1 - x0 + 1), max(2, y1 - y0 + 1)
    n = len(curve["U"])
    out = []
    for i in range(n):
        x = curve["xa"] + (curve["xb"] - curve["xa"]) * i / max(1, n - 1)
        u = (x - lid_x - 4 - ew / 2) / (ew / 2)
        if abs(u) > 1.05:
            out.append(float(curve["U"][i]))
        else:
            out.append(float(lid_y + 4 + eh * 0.52 + eh * 0.10 * (1 - u * u)))
    return out


def _layer_box(model: dict, i: int) -> tuple[int, int, int, int]:
    L = model["layers"][i]
    return int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--stage", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--fix-under-jaw", action="store_true",
                    help="repair a misplaced 顎裏 box (local origin used as canvas coords)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if not (a.audit or a.stage or a.apply or a.fix_under_jaw):
        ap.error("pass --audit, --stage, --apply or --fix-under-jaw")
    rep = (fix_under_jaw_placement(a.id, apply=a.apply) if a.fix_under_jaw
           else build(a.id, apply=a.apply))
    print(json.dumps(rep, indent=2, ensure_ascii=False) if a.json else
          f"[facial] {a.id}: {rep.get('insert', {}).get('inserted')} applied={rep.get('applied')}")
    return 0 if not rep.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
