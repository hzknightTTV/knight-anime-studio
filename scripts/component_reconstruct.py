"""Adaptive component reconstruction: procedural structure, then optional
generative refinement, applied surgically to a K2D bundle.

Generalizes the two techniques that worked in earlier sessions:

* mask-guided master sampling (``bundle_texture_restore.py``) - the enhanced
  master is the best available structure source and is aligned onto the K2D
  canvas; only RGB inside a layer's own alpha was replaced before.
* procedural hair reconstruction (``hair_polish.py``) - establish coherent
  structure first, then let a diffusion model add natural detail.

This tool adds the missing structural repairs and keeps every change inside the
existing bundle geometry (texture dimensions, boxes, meshes and deformers are
never touched):

  hair_fill    fill transparent holes of hair layers with the master's hair
               (silhouette + paint from the master), and make overlapping hair
               layers agree in their shared region so no hard seam remains.
  ghost_purge  remove low-alpha source-copy haze from accessory layers: pixels
               that match the composite underneath them and are not genuine
               solid ornament.

Every profile runs on a staged copy first and writes a report with before/after
metrics; ``--apply`` backs the bundle up before the surgical patch.

Usage:
  python scripts/component_reconstruct.py --id claymore --master <enhanced front> \
      --profile hair_fill --layers 前髪,後頭部 --stage --json
  python scripts/component_reconstruct.py --id claymore --master ... \
      --profile ghost_purge --layers 頭飾_後,頭飾 --stage --apply --json
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
sys.path.insert(0, str(SCRIPTS))

from bundle_texture_restore import alpha_bbox, bbox_affine, face_anchored_affine, warp_rgba  # noqa: E402
from render_k2d import render_bundle  # noqa: E402


# ---------------------------------------------------------------- helpers
def bundle_layers(model: dict, payload: bytes) -> list[dict]:
    rows = []
    for i, L in enumerate(model.get("layers") or []):
        if L.get("hidden"):
            continue
        try:
            tex = np.asarray(Image.open(
                io.BytesIO(payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"))
        except Exception:  # noqa: BLE001
            continue
        rows.append({"idx": i, "name": L.get("name"), "x": int(L.get("x", 0)),
                     "y": int(L.get("y", 0)), "tex": tex})
    return rows


def align_master(master: np.ndarray, layers: list[dict], W: int, H: int,
                 composite: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Align the enhanced master to the bundle canvas with the verified anchor.

    Bbox centring is wrong here: the rig bbox is asymmetric (hair and arms
    extend further on one side), so it shifts the mapping by hundreds of
    pixels. The face skin bbox is measurable in both images and gives the
    correct transform (verified visually: eyes, nose, lips and chin coincide).
    """
    geom = np.zeros((H, W, 4), np.uint8)
    for L in layers:
        t, x, y = L["tex"], L["x"], L["y"]
        h, w = min(t.shape[0], H - y), min(t.shape[1], W - x)
        if h > 0 and w > 0:
            sub = geom[y:y + h, x:x + w]
            sub[..., 3] = np.maximum(sub[..., 3], t[:h, :w, 3])
    sb, gb = alpha_bbox(master), alpha_bbox(geom)
    if sb is None or gb is None:
        raise ValueError("empty master or rig geometry")
    face = next((L for L in layers if L["name"] == "輪郭ベース"), None)
    if face is None:
        return warp_rgba(master, bbox_affine(sb, gb), (W, H)), "bbox (no face)"
    M, anchor = face_anchored_affine(master, face["tex"], (face["x"], face["y"]), gb, sb)
    return warp_rgba(master, M, (W, H)), anchor


def _lab(px: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(px[..., :3].astype(np.uint8).reshape(-1, 1, 3),
                       cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)


def palette(tex: np.ndarray, min_alpha: int = 200) -> np.ndarray:
    """Median Lab colour of a layer's solid pixels."""
    m = tex[..., 3] >= min_alpha
    if not m.any():
        return np.array([128, 128, 128], np.float32)
    return np.median(_lab(tex)[m.reshape(-1)], axis=0)


# ---------------------------------------------------------------- profiles
def profile_hair_fill(tex: np.ndarray, master_reg: np.ndarray,
                      face_box: tuple[int, int, int, int], box_xy: tuple[int, int],
                      fill_max_alpha: int = 32, feather: int = 2,
                      warmth_max: int = 8, y_max: int | None = None
                      ) -> tuple[np.ndarray, dict]:
    """Fill transparent holes of a hair layer with the master's hair.

    Hair/skin are separated by warmth (R - B), measured on this artwork: silver
    hair is neutral (R-B ~ 0-6) while the skin is pink (R-B ~ 15-23). A Lab
    nearest-palette test cannot separate them (both are pale), so warmth is used
    instead and the forehead skin is never painted over.
    """
    h, w = tex.shape[:2]
    out = tex.copy()
    fx, fy, fw, fh = face_box
    bx, by = box_xy
    if master_reg.shape[:2] != (h, w):
        raise ValueError("master region does not match the texture")
    rgb = master_reg[..., :3].astype(np.int16)
    warmth = rgb[..., 0] - rgb[..., 2]
    hair = (warmth <= warmth_max) & (master_reg[..., 3] > 128)
    # only around the head: inside the face box expanded horizontally, upper 60%
    x0 = max(0, fx - fw // 2 - bx)
    x1 = min(w, fx + fw + fw // 2 - bx)
    y0 = max(0, fy - fh - by)
    # above the hairline only: below it the master's neutral whites (eyewhite,
    # armour highlights) would pass the hair test
    y1 = min(h, (y_max if y_max is not None else fy + int(fh * 0.55) - by))
    region = np.zeros((h, w), bool)
    if x1 > x0 and y1 > y0:
        region[y0:y1, x0:x1] = True
    fill = (tex[..., 3] < fill_max_alpha) & hair & region
    if feather > 0 and fill.any():
        soft = cv2.GaussianBlur(fill.astype(np.float32), (feather * 2 + 1,) * 2, 0)
        soft = np.clip(soft * 1.6, 0, 1)
    else:
        soft = fill.astype(np.float32)
    a = tex[..., 3].astype(np.float32) / 255.0
    new_a = np.maximum(a, soft * (master_reg[..., 3].astype(np.float32) / 255.0))
    rgb = tex[..., :3].astype(np.float32)
    m = soft[..., None]
    rgb = rgb * (1 - m) + master_reg[..., :3].astype(np.float32) * m
    out[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(new_a * 255, 0, 255).astype(np.uint8)
    # agreement: inside existing alpha, sample the master too (same paint as the
    # overlapping layer, so the seam cannot show two different drawings)
    solid = tex[..., 3] > 160
    agree = solid & (master_reg[..., 3] > 128)
    if agree.any():
        b = (tex[..., 3:4].astype(np.float32) / 255.0)[agree]
        out_rgb = out[..., :3].astype(np.float32)
        out_rgb[agree] = (tex[..., :3].astype(np.float32)[agree] * (1 - b)
                          + master_reg[..., :3].astype(np.float32)[agree] * b)
        out[..., :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    rep = {"profile": "hair_fill",
           "fill_px": int(fill.sum()),
           "fill_frac_of_holes": round(float(fill.sum() / max(1, (tex[..., 3] < fill_max_alpha).sum())), 4),
           "agree_px": int(agree.sum()),
           "alpha_before": int((tex[..., 3] > 20).sum()),
           "alpha_after": int((out[..., 3] > 20).sum())}
    return out, rep


def profile_crown_reconcile(tex: np.ndarray, below_reg: np.ndarray,
                            fill_max_alpha: int = 32, feather: int = 2,
                            warmth_max: int = 8, agree_alpha: int = 160,
                            y_max: int | None = None
                            ) -> tuple[np.ndarray, dict]:
    """Make overlapping hair layers agree, using the composite underneath.

    The layer stack itself is a coherent painting of the same artwork: the back
    hair cap under the front hair is the correct structure for the crown. Holes
    in the upper layer are filled from it only where the underlying composite is
    hair (warmth test), so the forehead skin is never painted over. Where both
    layers are solid the upper layer adopts the lower paint, which removes the
    hard seam between two different drawings of the same crown.

    No external master is needed, so there is no alignment risk.
    """
    h, w = tex.shape[:2]
    out = tex.copy()
    if below_reg.shape[:2] != (h, w):
        raise ValueError("composite region does not match the texture")
    rgb = below_reg[..., :3].astype(np.int16)
    warm = rgb[..., 0] - rgb[..., 2]
    hair = (warm <= warmth_max) & (below_reg[..., 3] > 200)
    lim = np.ones((h, w), bool)
    if y_max is not None:
        lim[:] = False
        lim[:max(0, min(h, y_max))] = True
    # The crown band adopts the lower painting completely - no blend and no
    # ghost. The lower layer is the same hairstyle painted once, so replacing
    # (not averaging) is what removes the doubled drawing.
    band = hair & lim
    a = tex[..., 3].astype(np.float32)
    below_a = below_reg[..., 3].astype(np.float32)
    new_a = np.where(band, np.maximum(a, below_a), a)
    rgb_out = np.where(band[..., None], below_reg[..., :3].astype(np.float32),
                       tex[..., :3].astype(np.float32))
    out[..., :3] = np.clip(rgb_out, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(new_a, 0, 255).astype(np.uint8)
    return out, {"profile": "crown_reconcile",
                 "band_px": int(band.sum()),
                 "alpha_before": int((tex[..., 3] > 20).sum()),
                 "alpha_after": int((out[..., 3] > 20).sum())}


def profile_ghost_purge(tex: np.ndarray, composite_reg: np.ndarray,
                        match_tol: float = 16.0, solid_alpha: int = 170,
                        max_ghost_alpha: int = 165,
                        ghost_frac_min: float = 0.30,
                        solid_frac_max: float = 0.05) -> tuple[np.ndarray, dict]:
    """Remove haze that is a low-alpha source copy of the final composite.

    The contamination copies the whole character, so it is compared against the
    full composite (not only the layers below). A layer is treated as a ghost
    when most of its alpha matches the composite and it has almost no solid
    pixels; matched pixels below ``solid_alpha`` are then removed.
    """
    h, w = tex.shape[:2]
    out = tex.copy()
    if composite_reg.shape[:2] != (h, w):
        raise ValueError("composite region does not match the texture")
    have = composite_reg[..., 3] > 200
    diff = np.abs(tex[..., :3].astype(np.float32) - composite_reg[..., :3].astype(np.float32)).mean(axis=2)
    ghost = have & (diff < match_tol) & (tex[..., 3] > 8) & (tex[..., 3] < max_ghost_alpha)
    n_alpha = max(1, int((tex[..., 3] > 8).sum()))
    frac = float(ghost.sum() / n_alpha)
    solid = tex[..., 3] >= solid_alpha
    solid_frac = float(solid.sum() / n_alpha)
    acted = bool(frac > ghost_frac_min and solid_frac < solid_frac_max)
    if acted:
        out[..., 3] = np.where(ghost & ~solid, 0, tex[..., 3]).astype(np.uint8)
    rep = {"profile": "ghost_purge", "ghost_frac": round(frac, 4),
           "solid_frac": round(solid_frac, 4),
           "removed_px": int((ghost & ~solid).sum()) if acted else 0,
           "solid_kept_px": int(solid.sum()),
           "acted": acted,
           "alpha_before": int((tex[..., 3] > 8).sum()),
           "alpha_after": int((out[..., 3] > 8).sum())}
    return out, rep


# ---------------------------------------------------------------- runner
def _crop_region(canvas: np.ndarray, x: int, y: int, w: int, h: int) -> np.ndarray:
    H, W = canvas.shape[:2]
    reg = np.zeros((h, w, 4), canvas.dtype)
    hh, ww = min(h, H - y), min(w, W - x)
    if hh > 0 and ww > 0:
        reg[:hh, :ww] = canvas[y:y + hh, x:x + ww]
    return reg


def reconstruct(cid: str, master: Path, profile: str, layer_names: list[str],
                apply: bool = False, out_dir: Path | None = None) -> dict:
    from k2d_bundle import patch_bundle, read_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    W, H = model.get("size") or [2048, 2048]
    layers = bundle_layers(model, payload)
    by_name = {}
    for L in layers:
        by_name.setdefault(L["name"], []).append(L)
    comp_canvas, _, _ = render_bundle(k2d)
    composite = (comp_canvas * 255).astype(np.uint8)
    aligned = None
    anchor = None
    if profile == "hair_fill":
        if not master or not Path(master).exists():
            return {"error": "hair_fill needs --master"}
        master_img = np.asarray(Image.open(master).convert("RGBA"))
        aligned, anchor = align_master(master_img, layers, W, H, composite=composite)
    face = next((L for L in layers if L["name"] == "輪郭ベース"), None)
    if face is None:
        return {"error": "no face layer to anchor the head region"}
    face_box = (face["x"], face["y"], face["tex"].shape[1], face["tex"].shape[0])
    # hairline: topmost warm skin pixel of the face layer, in bundle canvas coords
    frgb = face["tex"][..., :3].astype(np.int16)
    fskin = ((frgb[..., 0] - frgb[..., 2]) > 8) & (face["tex"][..., 3] > 200)
    fys = np.where(fskin)[0]
    hairline_y = int(fys.min()) + face_box[1] if len(fys) else face_box[1] + face_box[3] // 3
    stage = out_dir or (char / "reconstruct" / time.strftime(f"stage_%Y%m%d_%H%M%S_{profile}"))
    stage.mkdir(parents=True, exist_ok=True)
    if aligned is not None:
        Image.fromarray(aligned).save(stage / "aligned_master.png")
    doc = {"schema": "knight_component_reconstruct/1", "id": cid, "profile": profile,
           "master": str(master), "align_anchor": anchor,
           "layers": {}, "stage": str(stage), "applied": False}
    patched: dict[int, Path] = {}
    cache_below: dict[int, np.ndarray] = {}
    for name in layer_names:
        for L in by_name.get(name, []):
            idx, tex, x, y = L["idx"], L["tex"], L["x"], L["y"]
            h, w = tex.shape[:2]
            if profile == "hair_fill":
                out, rep = profile_hair_fill(tex, _crop_region(aligned, x, y, w, h),
                                             face_box, (x, y),
                                             y_max=hairline_y + 8 - y)
            elif profile in ("ghost_purge", "crown_reconcile"):
                if profile == "ghost_purge":
                    reg = _crop_region(composite, x, y, w, h)
                else:
                    if idx not in cache_below:
                        canvas, _, _ = render_bundle(k2d, only=set(range(0, idx)))
                        cache_below[idx] = (canvas * 255).astype(np.uint8)
                    reg = _crop_region(cache_below[idx], x, y, w, h)
                if profile == "ghost_purge":
                    out, rep = profile_ghost_purge(tex, reg)
                else:
                    # only above the hairline: neutral whites (eyewhite, armour
                    # highlights) below it would otherwise pass the hair test
                    out, rep = profile_crown_reconcile(
                        tex, reg, y_max=hairline_y + 8 - y)
            else:
                return {"error": f"unknown profile {profile}"}
            rep.update({"idx": idx, "name": name})
            doc["layers"][f"{idx}:{name}"] = rep
            before = stage / f"{idx:02d}_{name}_before.png"
            after = stage / f"{idx:02d}_{name}_after.png"
            Image.fromarray(tex).save(before)
            Image.fromarray(out).save(after)
            changed = int((out != tex).any(axis=2).sum())
            rep["changed_px"] = changed
            if changed > 0:
                patched[idx] = after
    doc["patched"] = sorted(patched)
    if apply and patched:
        staged = char / f"{cid}.reconstructed.k2d"
        patch_bundle(k2d, patched, staged)
        # bundle gate: never promote a candidate that regresses the rest pose
        import hybrid_engine as he
        before_b = he.bundle_metrics(k2d, char / "rgba.png")
        after_b = he.bundle_metrics(staged, char / "rgba.png")
        gate_ok = bool(after_b["iou"] >= before_b["iou"] - 0.002
                       and all(after_b["regions"][r]["coverage"] >= before_b["regions"][r]["coverage"] - 0.02
                               for r in before_b["regions"]))
        doc["bundle"] = {"before": before_b, "after": after_b, "gate_pass": gate_ok}
        if not gate_ok:
            doc["error"] = "bundle gate rejected the candidate"
            (stage / "report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
            return doc
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = k2d.with_name(f"{cid}.k2d.pre_reconstruct_{stamp}")
        shutil.copy2(k2d, bak)
        shutil.copy2(staged, k2d)
        import hashlib
        sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
        doc.update({"applied": True, "backup": str(bak), "sha256": sha})
        mp = STUDIO / cid / "character.json"
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
            m.setdefault("rig", {})["sha256"] = sha
            m.setdefault("history", []).append(
                {"stage": "reconstruct", "when": stamp, "profile": profile,
                 "sha256": sha, "layers": sorted(k2d_layer_name(model, i) for i in patched)})
            mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        except (OSError, ValueError):
            pass
    (stage / "report.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def k2d_layer_name(model: dict, idx: int) -> str:
    return str(model["layers"][idx].get("name"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--master", default="", help="enhanced source view (hair_fill only)")
    ap.add_argument("--profile", required=True,
                    choices=["hair_fill", "ghost_purge", "crown_reconcile"])
    ap.add_argument("--layers", required=True, help="comma-separated bundle layer names")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    doc = reconstruct(a.id, Path(a.master), a.profile,
                      [n.strip() for n in a.layers.split(",") if n.strip()],
                      apply=a.apply)
    if a.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    else:
        print(f"[reconstruct] {a.id} {a.profile}: patched={doc.get('patched')} "
              f"applied={doc.get('applied')} stage={doc.get('stage')}")
    return 0 if not doc.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
