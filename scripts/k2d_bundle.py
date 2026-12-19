"""Inspect a K2D1 bundle: header JSON summary + layer list.

K2D1 layout: b"K2D1" + uint32 LE json_len + JSON model + texture payload.
Layer `off`/`len` are relative to the payload base (8 + json_len).
"""
import json
import struct
import sys
from pathlib import Path

MAGIC = b"K2D1"


def read_bundle(path: Path):
    raw = path.read_bytes()
    if raw[:4] != MAGIC:
        raise SystemExit(f"not a K2D1 bundle: {raw[:4]!r}")
    (json_len,) = struct.unpack_from("<I", raw, 4)
    model = json.loads(raw[8:8 + json_len].decode("utf-8"))
    return raw, json_len, model


def write_bundle(path: Path, model: dict, payload: bytes) -> None:
    js = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(MAGIC + struct.pack("<I", len(js)) + js + payload)


def resample(arr, n):
    """Linear resample of a float array to length n."""
    if not arr:
        return [0.0] * n
    if len(arr) == n:
        return list(arr)
    out = []
    for i in range(n):
        f = i * (len(arr) - 1) / max(1, n - 1)
        i0 = int(f)
        i1 = min(len(arr) - 1, i0 + 1)
        u = f - i0
        out.append(arr[i0] * (1 - u) + arr[i1] * u)
    return out


def fix_mouth(model: dict, canvas_h: int | None = None) -> dict:
    """Repair a degenerate curves.mouth (all values at the canvas bottom).

    The PSD assembly can drop the closed-mouth layer; the builder then fits the
    mouth line from an empty mask and mask_centroid returns the image center, so
    every Y becomes canvas_h/2 (measured: 1024 for a 2048 canvas). The open-mouth
    curve C0 is measured from the dark lip crease and is valid, so the closed
    line is rebuilt from it - same x span, Y resampled per column. Returns a
    change record.
    """
    curves = model.get("curves") or {}
    m = curves.get("mouth")
    mo = curves.get("mouthOpen")
    if not m or not mo:
        return {"changed": False, "reason": "missing mouth curves"}
    ys = m.get("Y") or []
    c0 = mo.get("C0") or []
    if not ys or not c0:
        return {"changed": False, "reason": "empty mouth curve"}
    h = canvas_h or (model.get("size") or [0, 0])[1]
    flat = max(ys) - min(ys) < 0.5
    # an empty mask makes mask_centroid return the image CENTER (h/2); a clamped
    # fit sits at the last row. A real mouth line always varies per column.
    degenerate = flat and (abs(min(ys) - h / 2.0) <= 1.5 or min(ys) >= h - 1)
    if not degenerate:
        return {"changed": False, "reason": "mouth curve looks valid"}
    xa, xb = int(mo.get("xa")), int(mo.get("xb"))
    n = xb - xa + 1
    new_y = resample([float(v) for v in c0], n)
    before = {"xa": m.get("xa"), "xb": m.get("xb"), "Y_mid": ys[len(ys) // 2]}
    m["xa"], m["xb"], m["Y"] = xa, xb, new_y
    return {"changed": True, "before": before,
            "after": {"xa": xa, "xb": xb, "Y_mid": new_y[len(new_y) // 2]}}


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    path = Path(sys.argv[1])
    raw, json_len, model = read_bundle(path)
    fix = "--fix-mouth" in sys.argv[2:]
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else path
    if fix:
        rec = fix_mouth(model)
        print("[fix-mouth]", json.dumps(rec))
        if rec.get("changed"):
            write_bundle(out, model, raw[8 + json_len:])
            print(f"[fix-mouth] wrote {out}")
        return
    print(f"file={path} size={len(raw)} json_len={json_len} payload={len(raw) - 8 - json_len}")
    print("model keys:", sorted(model.keys()))
    print("name:", model.get("name"), "pipeline:", model.get("pipeline"), "size:", model.get("size"))
    curves = model.get("curves") or {}
    print("curve keys:", sorted(curves.keys()))
    m = curves.get("mouth")
    if m:
        ys = m.get("Y") or []
        print(f"mouth: xa={m.get('xa')} xb={m.get('xb')} Y[0..4]={ys[:5]} Ymid={ys[len(ys)//2] if ys else None}")
    mo = curves.get("mouthOpen")
    if mo:
        c0 = mo.get("C0") or []
        print(f"mouthOpen: xa={mo.get('xa')} xb={mo.get('xb')} C0mid={c0[len(c0)//2] if c0 else None}")
    for i, L in enumerate(model.get("layers") or []):
        print(f"  [{i}] name={L.get('name')!r} path={L.get('path')!r} box=({L.get('x')},{L.get('y')},{L.get('w')},{L.get('h')}) off={L.get('off')} len={L.get('len')} hidden={L.get('hidden')}")


if __name__ == "__main__":
    main()
