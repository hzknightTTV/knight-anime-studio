"""Extract independent character views from a transparent multiview model sheet.

The master sheet is never resized or repainted.  Opaque foreground components are
found from the alpha channel, large full-body components are ordered left to
right, and each view is cropped at native resolution with a transparent margin.
No pixel is resampled, so every extracted file keeps the source resolution,
transparency and character proportions of its view.

View labels are inferred from content, not from position alone:

* the view with the least warm face-skin evidence in its head band is the back;
* of the remaining two, the more left/right symmetric silhouette is the front;
* the less symmetric one is the three-quarter view.

The convention is recorded per view with the measurements that produced it, so
a surprising classification can be audited instead of silently trusted.

Usage:
  python scripts/multiview_extract.py --input inputs/Claymore.png \
      --identity Claymore --out-dir studio/claymore/views --json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCHEMA = "knight_anime_studio/multiview/1"
VIEW_ORDER = ("front", "three_quarter", "back")
VIEW_FILENAME = {"front": "Front", "three_quarter": "3-4", "back": "Back"}
VIEW_DISPLAY = {"front": "Front", "three_quarter": "3/4", "back": "Back"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_rgba(path: Path) -> np.ndarray:
    """Read any Pillow-supported image, including WebP stored as .png."""
    with Image.open(path) as im:
        return np.array(im.convert("RGBA"))


def _large_views(rgba: np.ndarray, min_height_frac: float = 0.35) -> list[dict]:
    alpha = rgba[:, :, 3]
    mask = (alpha > 8).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    h, w = mask.shape
    found = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if bh < h * min_height_frac or area < 1000:
            continue
        ys, xs = np.nonzero(labels == i)
        found.append({
            "component": i,
            "bbox": [x, y, x + bw, y + bh],
            "area": area,
            "opaque_alpha": int((alpha[labels == i] > 250).sum()),
            "centroid": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
        })
    return sorted(found, key=lambda d: d["bbox"][0])


def _view_features(rgba: np.ndarray, bbox: list[int]) -> dict:
    x0, y0, x1, y1 = bbox
    crop = rgba[y0:y1, x0:x1]
    h, w = crop.shape[:2]
    top = crop[:max(1, int(round(h * 0.35)))].astype(np.int16)
    r, g, b, a = top[:, :, 0], top[:, :, 1], top[:, :, 2], top[:, :, 3]
    opaque = a > 128
    warm = (r - b > 18) & (r - g > 6) & (r > 90) & opaque
    solid = a > 128
    mirrored = solid[:, ::-1]
    union = int((solid | mirrored).sum())
    symmetry = float((solid & mirrored).sum() / union) if union else 0.0
    return {
        "width_px": w,
        "height_px": h,
        "opaque_px": int(opaque.sum()),
        "warm_face_px": int(warm.sum()),
        "warm_face_frac": round(float(warm.sum() / max(1, opaque.sum())), 5),
        "silhouette_symmetry": round(symmetry, 5),
        "alpha_coverage": round(float((crop[:, :, 3] > 8).mean()), 5),
    }


def _classify(views: list[dict]) -> None:
    if len(views) != 3:
        raise ValueError(f"expected exactly 3 full-body views, found {len(views)}")
    by_warm = sorted(views, key=lambda v: v["features"]["warm_face_frac"])
    back = by_warm[0]
    rest = [v for v in views if v is not back]
    rest.sort(key=lambda v: v["features"]["silhouette_symmetry"], reverse=True)
    front, three = rest
    for v, label in ((front, "front"), (three, "three_quarter"), (back, "back")):
        v["view"] = label
    # A confidence margin makes a weak content decision visible in the report.
    warm_second = by_warm[1]["features"]["warm_face_frac"]
    warm_back = back["features"]["warm_face_frac"]
    back_margin = (warm_second - warm_back) / max(1e-6, warm_second)
    sym_margin = ((front["features"]["silhouette_symmetry"]
                   - three["features"]["silhouette_symmetry"])
                  / max(1e-6, front["features"]["silhouette_symmetry"]))
    for v in views:
        v["classification"] = {
            "method": "warm-face-evidence then silhouette-symmetry",
            "back_warm_margin": round(back_margin, 4),
            "front_3q_symmetry_margin": round(sym_margin, 4),
            "warm_face_frac": v["features"]["warm_face_frac"],
            "silhouette_symmetry": v["features"]["silhouette_symmetry"],
        }


def _crop_audit(rgba: np.ndarray, bbox: list[int], margin: int) -> dict:
    H, W = rgba.shape[:2]
    x0, y0, x1, y1 = bbox
    cx0, cy0 = max(0, x0 - margin), max(0, y0 - margin)
    cx1, cy1 = min(W, x1 + margin), min(H, y1 + margin)
    crop = rgba[cy0:cy1, cx0:cx1]
    alpha = crop[:, :, 3]
    mask = (alpha > 8).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    main = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA]) if n > 1 else 0
    speck_area = int(sum(stats[i, cv2.CC_STAT_AREA] for i in range(1, n) if i != main))
    speck_count = int(sum(1 for i in range(1, n) if i != main))
    return {
        "crop_bbox": [cx0, cy0, cx1, cy1],
        "crop_size": [int(cx1 - cx0), int(cy1 - cy0)],
        "clipped_edges": {
            "left": x0 <= 0, "top": y0 <= 0, "right": x1 >= W, "bottom": y1 >= H,
        },
        "small_alpha_components": speck_count,
        "small_alpha_area": speck_area,
        "transparent_margin_px": margin,
        "resampled": False,
    }


def extract(input_path: Path, out_dir: Path, identity: str, margin: int = 8,
            preserve_master: bool = True, overwrite: bool = False) -> dict:
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    rgba = _read_rgba(input_path)
    H, W = rgba.shape[:2]
    views = _large_views(rgba)
    for v in views:
        v["features"] = _view_features(rgba, v["bbox"])
    _classify(views)
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = {
        "schema": SCHEMA,
        "identity": identity,
        "display_name": identity,
        "source": {
            "path": str(input_path),
            "name": input_path.name,
            "sha256": sha256(input_path),
            "dimensions": [W, H],
            "format": Image.open(input_path).format,
            "mode": "RGBA (converted for analysis; master bytes preserved)",
        },
        "master_preserved": None,
        "extraction": {
            "method": "alpha connected components -> native-resolution crops",
            "resampled": False,
            "margin_px": margin,
            "view_count": len(views),
        },
        "views": {},
    }
    if preserve_master:
        fmt = (Image.open(input_path).format or "PNG").lower()
        master = out_dir / f"{identity} Master.{fmt}"
        if overwrite or not master.exists():
            shutil.copyfile(input_path, master)
        registry["master_preserved"] = {
            "path": str(master), "sha256": sha256(master),
            "same_bytes_as_source": sha256(master) == registry["source"]["sha256"],
            "note": "Exact source bytes; the .png filename may contain WebP data.",
        }

    heights = []
    for v in views:
        label = v["view"]
        fname = f"{identity} {VIEW_FILENAME[label]}.png"
        path = out_dir / fname
        if path.exists() and not overwrite:
            raise FileExistsError(f"{path} exists (pass --overwrite)")
        audit = _crop_audit(rgba, v["bbox"], margin)
        cx0, cy0, cx1, cy1 = audit["crop_bbox"]
        crop = rgba[cy0:cy1, cx0:cx1]
        Image.fromarray(crop, "RGBA").save(path, optimize=True)
        entry = {
            "view": label,
            "display": f"{identity} {VIEW_DISPLAY[label]}",
            "file": str(path),
            "filename": fname,
            "sha256": sha256(path),
            "dimensions": [int(crop.shape[1]), int(crop.shape[0])],
            "mode": "RGBA",
            "source_bbox": v["bbox"],
            "source_component": v["component"],
            "source_area_px": v["area"],
            **v["features"],
            **audit,
            "classification": v["classification"],
            "status": "registered",
            "pipeline_role": "primary" if label == "front" else "reserved-multiview",
            "processing": "decomposed and rigged this phase" if label == "front"
                          else "preserved for future multiview animation / SCULTA",
        }
        registry["views"][label] = entry
        heights.append(entry["height_px"])

    registry["alignment_audit"] = {
        "heights_px": heights,
        "height_spread_px": int(max(heights) - min(heights)) if heights else 0,
        "height_spread_frac": round(float((max(heights) - min(heights)) / max(1, np.mean(heights))), 4)
        if heights else None,
        "note": "Different poses need not share a bounding box; proportions are "
                "preserved because no view is rescaled.",
    }
    registry["integrity"] = {
        "all_views_distinct": len({v["sha256"] for v in registry["views"].values()}) == len(views),
        "all_native_resolution": all(v["resampled"] is False for v in registry["views"].values()),
        "any_clipped": any(any(v["clipped_edges"].values()) for v in registry["views"].values()),
    }
    (out_dir / "views.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    return registry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--no-preserve-master", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    reg = extract(Path(a.input), Path(a.out_dir), a.identity, margin=a.margin,
                  preserve_master=not a.no_preserve_master, overwrite=a.overwrite)
    if a.json:
        print(json.dumps(reg, indent=2, ensure_ascii=False))
    else:
        for k in ("front", "three_quarter", "back"):
            v = reg["views"][k]
            print(f"[multiview] {v['display']:24} {v['dimensions'][0]}x{v['dimensions'][1]} "
                  f"-> {v['file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
