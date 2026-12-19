"""Inspect, patch and incrementally rebuild K2D1 bundles.

K2D1 layout: b"K2D1" + uint32 LE json_len + JSON model + texture payload.
Layer `off`/`len` are relative to the payload base (8 + json_len).

Incremental rig (skip the ~2 min Forge build when nothing changed)::

    python scripts/k2d_bundle.py outputs/studio/<id>/<id>.k2d --incremental \
        --inputs outputs/studio/<id>/full outputs/studio/<id>/head \
                 outputs/studio/<id>/open_mouth.png outputs/studio/<id>/rgba.png \
                 outputs/studio/<id>/forge_work/<id>.psd \
        [--rig-cmd "python scripts/studio.py rig <id>"]

Every input is content-hashed into <id>.k2d.build.json next to the bundle
(gitignored together with outputs/). Unchanged inputs + a verified bundle ->
the rig is skipped and the cached sha is printed. A changed subset -> the
report names the exact inputs that changed; Forge exposes no incremental build
flags (checked in `live2d-forge.exe --help`, `run --help` and `build --help`)
and the assembled textures cannot be attributed to source layers, so the full
rig runs (with --rig-cmd) and the new bundle is diffed layer by layer. Without
--rig-cmd the command exits 2 ("rebuild required").

Surgical texture patch (format level, fully verified)::

    python scripts/k2d_bundle.py <id>.k2d --patch 5=new_texture.png [--patch ...] [--out OUT]

Replaces only the named embedded texture(s), keeps the model/rig JSON apart
from the layer off/len fields, rebuilds the payload offsets safely and verifies
by re-reading the result: every untouched texture hashes byte-identically, each
replaced texture decodes to the requested visible pixels (lossless WebP/PNG)
and the model JSON (offsets stripped) is unchanged. The patch is staged and
only moved into place after verification passes.

Exit codes: 0 ok/cached, 2 rebuild required, 3 rig or rebuild verification
failed, 5 patch verification failed.
"""
import argparse
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

MAGIC = b"K2D1"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
RECORD_SCHEMA = "k2d-build-record/1"
RECORD_SUFFIX = ".build.json"


class BundleError(ValueError):
    """The file is not a structurally valid K2D1 bundle (or a patch is unsafe)."""


# ---------------------------------------------------------------- hashing
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------- bundle core
def read_bundle(path: Path):
    raw = Path(path).read_bytes()
    if raw[:4] != MAGIC:
        raise BundleError(f"not a K2D1 bundle: {raw[:4]!r}")
    if len(raw) < 8:
        raise BundleError("truncated K2D1 header")
    (json_len,) = struct.unpack_from("<I", raw, 4)
    if 8 + json_len > len(raw):
        raise BundleError(f"JSON length {json_len} exceeds file size {len(raw)}")
    try:
        model = json.loads(raw[8:8 + json_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"model JSON is invalid: {exc}") from exc
    if not isinstance(model, dict):
        raise BundleError("model JSON is not an object")
    return raw, json_len, model


def write_bundle(path: Path, model: dict, payload: bytes) -> None:
    js = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    Path(path).write_bytes(MAGIC + struct.pack("<I", len(js)) + js + payload)


def _atomic_write(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _payload_layers(model: dict) -> list:
    """[(layer_idx, off, len)] sorted by off; rejects negative/overlapping slices."""
    layers = []
    for idx, L in enumerate(model.get("layers") or []):
        if not isinstance(L, dict):
            raise BundleError(f"layer {idx} is not an object")
        off, ln = L.get("off"), L.get("len")
        if (not isinstance(off, int) or isinstance(off, bool)
                or not isinstance(ln, int) or isinstance(ln, bool)):
            raise BundleError(f"layer {idx} has no integer off/len")
        if off < 0 or ln < 0:
            raise BundleError(f"layer {idx} has a negative off/len")
        layers.append((idx, off, ln))
    layers.sort(key=lambda t: t[1])
    prev_end = 0
    for idx, off, ln in layers:
        if off < prev_end:
            raise BundleError(f"layer {idx} overlaps the previous texture")
        prev_end = off + ln
    return layers


def model_core_sha256(model: dict) -> str:
    """sha256 of the model JSON with the layer payload references stripped."""
    clone = json.loads(json.dumps(model))
    for L in clone.get("layers") or []:
        if isinstance(L, dict):
            L.pop("off", None)
            L.pop("len", None)
    return sha256_bytes(_canonical_json(clone))


def bundle_state(path: Path) -> dict:
    """Content identity of a bundle: whole-file sha, model core sha, texture hashes."""
    raw, json_len, model = read_bundle(path)
    payload = raw[8 + json_len:]
    layers = _payload_layers(model)
    for idx, off, ln in layers:
        if off + ln > len(payload):
            raise BundleError(f"layer {idx} extends past the payload ({off}+{ln} > {len(payload)})")
    textures = [{"idx": idx, "name": model["layers"][idx].get("name"),
                 "off": off, "len": ln, "sha256": sha256_bytes(payload[off:off + ln])}
                for idx, off, ln in layers]
    textures.sort(key=lambda t: t["idx"])
    return {"path": str(path), "sha256": sha256_bytes(raw), "size": len(raw),
            "json_len": json_len, "model_core_sha256": model_core_sha256(model),
            "textures": textures}


# ---------------------------------------------------------------- inputs / record
def _input_key(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def expand_inputs(paths) -> dict:
    """{stable key: file} for files and directories (directories recurse)."""
    files: dict = {}
    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            raise FileNotFoundError(f"input does not exist: {p}")
        candidates = sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
        for q in candidates:
            key = _input_key(q)
            prev = files.get(key)
            if prev is not None and prev.resolve() != q.resolve():
                raise ValueError(f"two different files map to the same input key {key!r}")
            files[key] = q
    return dict(sorted(files.items()))


def snapshot_inputs(paths) -> dict:
    """{key: {sha256, size}} - the content snapshot stored in the build record."""
    files = expand_inputs(paths)
    return {key: {"sha256": sha256_file(p), "size": p.stat().st_size} for key, p in files.items()}


def diff_inputs(old: dict, new: dict) -> dict:
    old_keys, new_keys = set(old), set(new)
    return {
        "changed": [{"name": k, "old": old[k]["sha256"], "new": new[k]["sha256"]}
                    for k in sorted(old_keys & new_keys) if old[k]["sha256"] != new[k]["sha256"]],
        "added": [{"name": k, "new": new[k]["sha256"]} for k in sorted(new_keys - old_keys)],
        "removed": [{"name": k, "old": old[k]["sha256"]} for k in sorted(old_keys - new_keys)],
    }


def record_path_for(k2d) -> Path:
    k2d = Path(k2d)
    return k2d.with_name(k2d.name + RECORD_SUFFIX)


def make_record(k2d, inputs_snapshot: dict, extra: dict | None = None) -> dict:
    record = {"schema": RECORD_SCHEMA, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "k2d": bundle_state(k2d), "inputs": inputs_snapshot}
    if extra:
        record.update(extra)
    return record


def load_record(path) -> dict | None:
    """Validated build record, or None when missing/corrupt/foreign."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("schema") != RECORD_SCHEMA:
        return None
    k2d, inputs = record.get("k2d"), record.get("inputs")
    if not isinstance(k2d, dict) or not isinstance(k2d.get("sha256"), str):
        return None
    if not isinstance(k2d.get("textures"), list) or not isinstance(inputs, dict):
        return None
    return record


def save_record(path, record: dict) -> None:
    _atomic_write(Path(path), (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def verify_record(state: dict, record: dict) -> list:
    """Problems between the current bundle state and the record ([] = cache valid)."""
    problems = []
    k2d = record.get("k2d") or {}
    if k2d.get("sha256") != state["sha256"]:
        problems.append(f"k2d sha mismatch: record {str(k2d.get('sha256'))[:12]} vs bundle {state['sha256'][:12]}")
    if k2d.get("model_core_sha256") != state["model_core_sha256"]:
        problems.append("model JSON (offsets stripped) differs from the record")
    old_tex = {t.get("idx"): t.get("sha256") for t in (k2d.get("textures") or []) if isinstance(t, dict)}
    new_tex = {t["idx"]: t["sha256"] for t in state["textures"]}
    if old_tex != new_tex:
        bad = sorted(i for i in set(old_tex) | set(new_tex) if old_tex.get(i) != new_tex.get(i))
        shown = ", ".join(str(i) for i in bad[:10]) + ("..." if len(bad) > 10 else "")
        problems.append(f"embedded textures differ from the record at layers {shown}")
    return problems


# ---------------------------------------------------------------- surgical patch
def _encode_like(old: bytes, image) -> bytes:
    """Encode `image` in the same container family as `old`, always losslessly."""
    buf = io.BytesIO()
    if old[:4] == b"RIFF" and old[8:12] == b"WEBP":
        image.save(buf, "WEBP", lossless=True, quality=100, method=6)
    elif old[:8] == PNG_MAGIC:
        image.save(buf, "PNG", optimize=True)
    else:
        raise BundleError(f"unsupported texture codec {old[:4]!r} (WebP or PNG expected)")
    return buf.getvalue()


def _same_visible_pixels(a, b) -> bool:
    """True when a and b render identically: alpha exact, RGB exact where alpha > 0.

    Lossless WebP stores alpha separately and does not preserve RGB under fully
    transparent pixels; those are never displayed, so they do not count.
    """
    if a.size != b.size:
        return False
    if a.tobytes() == b.tobytes():
        return True
    from PIL import ImageChops
    dr, dg, db, da = ImageChops.difference(a, b).split()
    if da.getbbox() is not None:
        return False
    rgb = ImageChops.lighter(ImageChops.lighter(dr, dg), db)
    visible = a.getchannel("A").point(lambda v: 255 if v > 0 else 0)
    return ImageChops.multiply(rgb, visible).getbbox() is None


def patch_bundle(k2d, replacements: dict, out=None) -> dict:
    """Replace only the embedded textures at `replacements` ({layer_idx: image_path}).

    The model JSON is kept except for the layer off/len fields; the payload is
    rebuilt with offsets recomputed and gaps preserved. The result is written
    to a staging file, verified by re-reading it, and only then moved into
    place. Returns a report; raises BundleError when anything does not verify.
    """
    from PIL import Image  # inspection stays stdlib-only; only a patch needs pixels

    k2d = Path(k2d)
    if not replacements:
        raise BundleError("no replacements given")
    raw, json_len, model = read_bundle(k2d)
    payload = raw[8 + json_len:]
    layers = _payload_layers(model)
    textures = {idx: payload[off:off + ln] for idx, off, ln in layers}
    old_hashes = {idx: sha256_bytes(blob) for idx, blob in textures.items()}
    old_core = model_core_sha256(model)

    new_blobs = {}
    wanted = {}
    for idx, src in sorted(replacements.items()):
        if idx not in textures:
            raise BundleError(f"no embedded texture at layer index {idx}")
        image = Image.open(src).convert("RGBA")
        old_image = Image.open(io.BytesIO(textures[idx])).convert("RGBA")
        if image.size != old_image.size:
            raise BundleError(
                f"layer {idx}: replacement is {image.size}, embedded texture is {old_image.size} - "
                "a size change needs a model/rig rebuild, not a texture patch")
        new_blobs[idx] = _encode_like(textures[idx], image)
        wanted[idx] = image

    # Rebuild the payload from the ordered slices, preserving leading gaps,
    # inter-layer gaps and the tail, then recompute every layer offset.
    parts, pos, new_refs = [], 0, {}
    for idx, off, ln in layers:
        if off > pos:
            parts.append(payload[pos:off])
        blob = new_blobs.get(idx, payload[off:off + ln])
        new_refs[idx] = (sum(len(p) for p in parts), len(blob))
        parts.append(blob)
        pos = off + ln
    parts.append(payload[pos:])
    new_payload = b"".join(parts)
    for idx, (off, ln) in new_refs.items():
        model["layers"][idx]["off"] = off
        model["layers"][idx]["len"] = ln
    if model_core_sha256(model) != old_core:
        raise BundleError("internal error: model JSON changed beyond the layer offsets")
    js = json.dumps(model, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    data = MAGIC + struct.pack("<I", len(js)) + js + new_payload

    target = Path(out) if out else k2d
    staging = target.with_name(target.name + ".staging")
    _atomic_write(staging, data)
    problems = []
    try:
        raw2, json_len2, model2 = read_bundle(staging)
        payload2 = raw2[8 + json_len2:]
        layers2 = _payload_layers(model2)
        if model_core_sha256(model2) != old_core:
            problems.append("model JSON changed beyond off/len")
        for idx, off, ln in layers2:
            blob = payload2[off:off + ln]
            if idx in new_blobs:
                got = Image.open(io.BytesIO(blob)).convert("RGBA")
                if not _same_visible_pixels(got, wanted[idx]):
                    problems.append(f"layer {idx}: patched texture does not decode to the requested image")
            elif sha256_bytes(blob) != old_hashes[idx]:
                problems.append(f"layer {idx}: untouched texture changed")
        if problems:
            raise BundleError("patch verification failed: " + "; ".join(problems))
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    os.replace(staging, target)
    return {"k2d": str(target), "patched": sorted(new_blobs), "layers": len(layers2),
            "bytes_before": len(raw), "bytes_after": len(raw2),
            "sha256_before": sha256_bytes(raw), "sha256_after": sha256_bytes(raw2),
            "unchanged_verified": len(layers2) - len(new_blobs), "problems": []}


# ---------------------------------------------------------------- incremental rig
def _parse_cmd(text: str):
    """'["python","x.py"]' -> argv list; anything else -> shell string."""
    text = text.strip()
    if text.startswith("["):
        argv = json.loads(text)
        if not isinstance(argv, list) or not argv:
            raise ValueError("rig command JSON must be a non-empty array")
        return [str(a) for a in argv]
    return text


def _display_cmd(cmd) -> str:
    return cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)


def run_rig(cmd) -> int:
    print(f"[k2d-inc] $ {_display_cmd(cmd)}", flush=True)
    if isinstance(cmd, str):
        return subprocess.call(cmd, shell=True)
    return subprocess.call([str(c) for c in cmd])


def _emit(report: dict, json_out) -> None:
    if json_out:
        Path(json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _finish(report: dict, json_out, started: float, code: int) -> int:
    report["total_sec"] = round(time.perf_counter() - started, 3)
    _emit(report, json_out)
    return code


def _print_diff(report: dict) -> None:
    for item in report["changed"]:
        print(f"[k2d-inc]   changed {item['name']}: {item['old'][:10]} -> {item['new'][:10]}")
    for item in report["added"]:
        print(f"[k2d-inc]   added   {item['name']}: {item['new'][:10]}")
    for item in report["removed"]:
        print(f"[k2d-inc]   removed {item['name']}: {item['old'][:10]}")


def incremental(k2d, inputs, rig_cmd=None, record=None, force: bool = False,
                json_out=None) -> int:
    """Hash-skip / rebuild / re-record one k2d. Returns the process exit code."""
    started = time.perf_counter()
    k2d = Path(k2d)
    rec_path = Path(record) if record else record_path_for(k2d)
    report = {"k2d": str(k2d), "record": str(rec_path), "action": None,
              "k2d_sha256": None, "cached_sha256": None, "problems": [],
              "changed": [], "added": [], "removed": [], "hash_sec": 0.0,
              "rig_sec": 0.0, "textures_changed": [], "identical_sha": False}

    rec = load_record(rec_path)
    state = None
    if not k2d.exists():
        report["problems"].append("k2d missing")
    else:
        try:
            state = bundle_state(k2d)
        except BundleError as exc:
            report["problems"].append(f"bundle unreadable: {exc}")
    if rec is None:
        report["problems"].append("no valid build record" if rec_path.exists() else "no build record yet")
    elif state is not None:
        report["problems"].extend(verify_record(state, rec))

    t_hash = time.perf_counter()
    snapshot = snapshot_inputs(inputs)
    report["hash_sec"] = round(time.perf_counter() - t_hash, 3)
    if rec is not None:
        diff = diff_inputs(rec.get("inputs") or {}, snapshot)
    else:
        diff = {"changed": [], "removed": [],
                "added": [{"name": k, "new": v["sha256"]} for k, v in snapshot.items()]}
    report.update(diff)

    unchanged = (rec is not None and state is not None
                 and not report["problems"] and not any(diff.values()))
    if unchanged and not force:
        report["action"] = "cached"
        report["k2d_sha256"] = report["cached_sha256"] = state["sha256"]
        print(f"[k2d-inc] cached: sha={state['sha256']} - all {len(snapshot)} inputs unchanged, "
              f"rig skipped (hash {report['hash_sec']}s)")
        return _finish(report, json_out, started, 0)
    if force:
        report["problems"].append("forced rebuild")

    print(f"[k2d-inc] rebuild required: {len(report['changed'])} changed, "
          f"{len(report['added'])} added, {len(report['removed'])} removed")
    for problem in report["problems"]:
        print(f"[k2d-inc]   reason: {problem}")
    _print_diff(report)
    print("[k2d-inc] no incremental path inside Forge: `build`/`run` expose no incremental flags "
          "(checked --help) and assembled textures cannot be attributed to source layers")
    if rig_cmd is None:
        report["action"] = "rebuild-required"
        return _finish(report, json_out, started, 2)

    t_rig = time.perf_counter()
    rc = run_rig(rig_cmd)
    report["rig_sec"] = round(time.perf_counter() - t_rig, 3)
    if rc != 0:
        report["action"] = "rig-failed"
        print(f"[k2d-inc] rig failed rc={rc} after {report['rig_sec']}s")
        return _finish(report, json_out, started, 3)
    if not k2d.exists():
        report["action"] = "rig-failed"
        print(f"[k2d-inc] rig succeeded but produced no {k2d}")
        return _finish(report, json_out, started, 3)
    try:
        new_state = bundle_state(k2d)
    except BundleError as exc:
        report["action"] = "rig-failed"
        print(f"[k2d-inc] rig produced an unreadable bundle: {exc}")
        return _finish(report, json_out, started, 3)

    if state is not None:
        old_tex = {t["idx"]: t["sha256"] for t in state["textures"]}
        new_tex = {t["idx"]: t["sha256"] for t in new_state["textures"]}
        report["textures_changed"] = sorted(i for i in set(old_tex) | set(new_tex)
                                           if old_tex.get(i) != new_tex.get(i))
        report["identical_sha"] = state["sha256"] == new_state["sha256"]
    report["k2d_sha256"] = new_state["sha256"]
    report["action"] = "rebuilt"
    # The rig can rewrite the PSD assembly, so re-snapshot before recording.
    save_record(rec_path, make_record(k2d, snapshot_inputs(inputs),
                                      {"rig": {"cmd": _display_cmd(rig_cmd),
                                               "sec": report["rig_sec"]}}))
    print(f"[k2d-inc] rebuilt: sha={new_state['sha256']} in {report['rig_sec']}s; "
          f"embedded textures changed: {len(report['textures_changed'])} of {len(new_state['textures'])}")
    if report["identical_sha"]:
        print("[k2d-inc] WARNING: k2d sha is identical to the previous build - the rig was a no-op "
              "(find which input really changed before registering)")
    return _finish(report, json_out, started, 0)


# ---------------------------------------------------------------- mouth repair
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


# ---------------------------------------------------------------- CLI
def _inspect(path: Path, raw: bytes, json_len: int, model: dict) -> None:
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


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="k2d_bundle.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle")
    ap.add_argument("--fix-mouth", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--incremental", action="store_true")
    ap.add_argument("--inputs", nargs="+", default=[], metavar="PATH",
                    help="rig inputs: files or directories (directories recurse)")
    ap.add_argument("--record", default="", help="build record path (default: <bundle>.build.json)")
    ap.add_argument("--rig-cmd", default="",
                    help='rig command; shell string or JSON argv, e.g. "python scripts/studio.py rig <id>"')
    ap.add_argument("--force", action="store_true", help="rebuild even when the cache is valid")
    ap.add_argument("--patch", action="append", default=[], metavar="IDX=FILE",
                    help="replace embedded texture IDX with FILE (repeatable)")
    ap.add_argument("--json-out", default="")
    return ap


def main(argv=None) -> int:
    sys.stdout.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    path = Path(args.bundle)
    try:
        if args.incremental:
            if not args.inputs:
                print("[k2d-inc] --incremental needs --inputs", file=sys.stderr)
                return 2
            try:
                rig_cmd = _parse_cmd(args.rig_cmd) if args.rig_cmd else None
            except ValueError as exc:
                print(f"[k2d-inc] bad --rig-cmd: {exc}", file=sys.stderr)
                return 2
            try:
                return incremental(path, args.inputs, rig_cmd=rig_cmd,
                                   record=args.record or None, force=args.force,
                                   json_out=args.json_out or None)
            except (OSError, ValueError) as exc:
                print(f"[k2d-inc] {exc}", file=sys.stderr)
                return 2
        if args.patch:
            replacements = {}
            for item in args.patch:
                idx_text, sep, file_text = item.partition("=")
                if not sep or not idx_text.isdigit() or not file_text:
                    print(f"[patch] expected IDX=FILE, got {item!r}", file=sys.stderr)
                    return 5
                replacements[int(idx_text)] = Path(file_text)
            try:
                rep = patch_bundle(path, replacements, Path(args.out) if args.out else None)
            except (BundleError, OSError) as exc:
                print(f"[patch] FAILED: {exc}", file=sys.stderr)
                return 5
            # keep a record next to the patched bundle consistent if one exists
            rec_path = record_path_for(Path(args.out) if args.out else path)
            rec = load_record(rec_path)
            if rec is not None:
                rec["k2d"] = bundle_state(Path(args.out) if args.out else path)
                rec["last_patch"] = {"patched": rep["patched"], "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
                save_record(rec_path, rec)
            print(f"[patch] ok: {rep['layers']} layers, {rep['bytes_before']} -> {rep['bytes_after']} bytes, "
                  f"patched {rep['patched']}, {rep['unchanged_verified']} untouched textures verified")
            return 0
        raw, json_len, model = read_bundle(path)
        if args.fix_mouth:
            record = fix_mouth(model)
            print("[fix-mouth]", json.dumps(record))
            if record.get("changed"):
                out = Path(args.out) if args.out else path
                write_bundle(out, model, raw[8 + json_len:])
                print(f"[fix-mouth] wrote {out}")
            return 0
        _inspect(path, raw, json_len, model)
        return 0
    except BundleError as exc:
        print(f"[k2d] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
