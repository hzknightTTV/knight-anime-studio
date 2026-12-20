"""Repair decomposed layer colors from the original artwork, across whole dirs.

Runs recolor_layer_from_source.py on every color layer of a decomposition:
- skips depth maps, source copies and the reconstruction composite,
- head layers are mapped through the recorded head crop box (head_crop_meta.json),
- originals are kept as <name>.orig on first run,
- layers whose visible fraction is tiny are left alone (nothing to fix).

Face alpha hygiene: the decomposition can emit a translucent face layer (V5
measured median alpha 56, max 234). Forge's mouth stage needs the face matte
eroded by 13 px at alpha > 200 and a soft face starves it ("open_mouth_png did
not produce any mouth layers"). Making the face opaque where alpha > 24
reconstructs the source better (MAE 6.01 -> 2.76) and restores the mouth stage.

Usage:
  python scripts/repair_layers.py --source outputs/studio/<id>/rgba.png \
    --full outputs/studio/<id>/full/<id> --head outputs/studio/<id>/head/<id> [--dry-run]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SKIP = {"reconstruction.png", "src_img.png", "src_head.png"}
PY = Path(__file__).resolve().parents[1] / "env-seethrough" / "Scripts" / "python.exe"
TOOL = Path(__file__).resolve().parent / "recolor_layer_from_source.py"


def head_crop_box(head_dir: Path):
    meta = head_dir / "head_crop_meta.json"
    if not meta.exists():
        return None
    return ",".join(str(int(v)) for v in json.loads(meta.read_text())["box"])


def visible_fraction(layer: Path, source: np.ndarray, crop: str | None) -> float:
    la = np.asarray(Image.open(layer).convert("RGBA"))[:, :, 3] > 8
    if la.sum() == 0:
        return 0.0
    src = source
    if crop:
        x0, y0, x1, y1 = [int(v) for v in crop.split(",")]
        src = src[y0:y1, x0:x1]
    if src.shape[:2] != la.shape:
        import cv2
        src = cv2.resize(src, (la.shape[1], la.shape[0]), interpolation=cv2.INTER_AREA)
    sa = src[:, :, 3] > 8
    return float((la & sa).sum() / la.sum())


def normalize_face_alpha(path: Path) -> str | None:
    """Make a translucent face layer opaque inside its silhouette.

    Only fires when the layer is measurably soft (median alpha of the solid
    region < 160), so a normal solid face layer is left byte-identical. Edge
    pixels below the solid threshold keep their feather.
    """
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im).copy()
    a = arr[:, :, 3]
    solid = a > 24
    if not solid.any():
        return None
    med = float(np.median(a[solid]))
    if med >= 160:
        return None
    arr[:, :, 3] = np.where(solid, 255, a)
    Image.fromarray(arr).save(path)
    return f"median={med:.0f}->255 px={int(solid.sum())}"


def clip_eyewhite(path: Path, irides: Path) -> str | None:
    """Eye white can only exist around the iris.

    The decomposition can bleed a large region into eyewhite (V5 measured
    166x223 px down to the chest vs V4's tight 56x9), which then breaks the
    eye assembly (k2d-live Law9: one eye group 237x183 px). Clip to the irides
    bbox expanded by a margin; the original alpha inside is untouched.
    """
    if not path.exists() or not irides.exists():
        return None
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im).copy()
    ia = np.asarray(Image.open(irides).convert("RGBA"))[:, :, 3]
    ys, xs = np.where(ia > 20)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    mx = max(10, int((x1 - x0) * 0.3))
    my = max(8, int((y1 - y0) * 0.5))
    keep = np.zeros(arr.shape[:2], bool)
    keep[max(0, y0 - my):y1 + my + 1, max(0, x0 - mx):x1 + mx + 1] = True
    before = int((arr[:, :, 3] > 20).sum())
    arr[:, :, 3] = np.where(keep, arr[:, :, 3], 0)
    after = int((arr[:, :, 3] > 20).sum())
    if before == after:
        return None
    Image.fromarray(arr).save(path)
    return f"kept {after}/{before} px (eye box {x0 - mx},{y0 - my}-{x1 + mx},{y1 + my})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--full", required=True)
    ap.add_argument("--head", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-visible", type=float, default=0.05)
    args = ap.parse_args()

    source = np.asarray(Image.open(args.source).convert("RGBA"))
    jobs = []
    for label, d, crop in (("full", Path(args.full), None),
                          ("head", Path(args.head) if args.head else None,
                           head_crop_box(Path(args.head)) if args.head else None)):
        if not d or not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            if p.name in SKIP or p.name.endswith("_depth.png") or p.name.endswith(".orig"):
                continue
            vf = visible_fraction(p, source, crop)
            if vf >= args.min_visible:
                jobs.append((label, p, crop, vf))

    for label, p, crop, vf in jobs:
        print(f"[repair] {label} {p.name} visible={vf:.2f}"
              + (" (dry-run)" if args.dry_run else ""), flush=True)
        if args.dry_run:
            continue
        orig = p.with_name(p.name + ".orig")
        if not orig.exists():
            orig.write_bytes(p.read_bytes())
        cmd = [str(PY), str(TOOL), "--layer", str(p), "--source", args.source]
        if crop:
            cmd += ["--crop", crop]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[repair] FAILED {p.name}: {(r.stderr or r.stdout)[-300:]}", flush=True)

    # face alpha hygiene after the color pass (see module docstring)
    for d in (Path(args.full), Path(args.head) if args.head else None):
        if not d or not d.exists():
            continue
        face = d / "face.png"
        if not face.exists():
            continue
        if args.dry_run:
            im = np.asarray(Image.open(face).convert("RGBA"))[:, :, 3]
            med = float(np.median(im[im > 24])) if (im > 24).any() else 255.0
            print(f"[repair] face alpha median {med:.0f} (dry-run)")
            continue
        note = normalize_face_alpha(face)
        print(f"[repair] face alpha {note or 'already solid'}", flush=True)
        ew = d / "eyewhite.png"
        if ew.exists():
            if args.dry_run:
                print("[repair] eyewhite clip (dry-run)")
                continue
            note = clip_eyewhite(ew, d / "irides.png")
            print(f"[repair] eyewhite {note or 'already tight'}", flush=True)

    print(f"[repair] {len(jobs)} layer(s) processed")


if __name__ == "__main__":
    sys.exit(main())
