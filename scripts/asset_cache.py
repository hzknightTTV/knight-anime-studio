#!/usr/bin/env python
"""Content-addressed intermediate cache for the KNIGHT Anime Studio 2D pipeline.

Why
---
Stages such as decomposition, layer repair and rigging are expensive (GPU
minutes) but deterministic given their inputs.  This module stores stage
outputs under a sha256 key so an unchanged character can skip the expensive
work and restore the previous result instead.

On-disk layout
--------------
    <root>/
        hits.jsonl                  append-only get() hit/miss log
        ab/                         first two hex chars of the key
            ab12...ef/              one cache entry
                manifest.json       {key, created, files: [{name, bytes, sha256}]}
        ab12...ef.corrupt-<ts>/     quarantined entry (never reused)

Integration points in scripts/studio.py
---------------------------------------
The stage commands already persist their products in ``char_dir(cid)``:
``full/``, ``head/`` and ``metrics.json`` for decompose, the repaired layers
for repair, ``forge_work/<id>.psd`` plus ``<id>.k2d`` for rig.  Wrap the
expensive call instead of always re-running it::

    import asset_cache as ac

    CACHE_ROOT = LAB / "outputs" / ".asset-cache"   # outside char_dir

    # --- cmd_decompose ---------------------------------------------------
    key = ac.cache_key(
        {"rgba.png": d / "rgba.png"},
        {"stage": "decompose", "profile": args.profile, "psd": args.psd,
         "script": DECOMPOSE_VERSION},        # bump when run_decompose.py changes
    )
    staging = d / ".restore-decompose"
    if ac.get(CACHE_ROOT, key, staging):
        # cache hit: move full/, head/ and metrics.json into place, skip
        # _decompose_local()/_decompose_alonso() entirely
        ...
    else:
        rc = _decompose_local(args.id, prof, args.psd)   # or _decompose_alonso
        payload = d / ".cache-payload"    # holds only full/, head/, metrics.json
        ac.put(CACHE_ROOT, key, payload)

    # --- cmd_rig ---------------------------------------------------------
    key = ac.cache_key(
        {"rgba.png": d / "rgba.png",
         "full": dec["out_full"], "head": dec["out_head"],
         "open_mouth": open_mouth},
        {"stage": "rig", "no_hair_finish": args.no_hair_finish,
         "script": RIG_VERSION},
    )
    if ac.get(CACHE_ROOT, key, staging_rig):
        # restore forge_work/<id>.psd and <id>.k2d, skip FORGE_EXE
        ...
    else:
        ...run forge...
        ac.put(CACHE_ROOT, key, payload_rig)

Only cache stage *outputs*, never the whole character directory (it would
contain the restore staging dir and the cache itself).  ``get`` returns False
on a miss or when the entry is corrupt (the entry is quarantined), so callers
only need ``if get(...): reuse else: recompute``.  ``put`` refuses to
overwrite, which makes concurrent workers safe: treat ``FileExistsError`` as
"someone else already cached this key".

The key covers each input file's sha256 (streamed; only the *logical* name and
content matter, never the path), a canonical JSON form of the config dict and
``SCHEMA_VERSION``.  Bump ``SCHEMA_VERSION`` when the entry format or key
derivation changes; bump the per-stage ``script`` value when the stage
implementation changes.  If a caller already has input hashes (for example
``m["prep"]["sha256"]`` in the studio manifest), ``cache_key_from_hashes``
computes the same key without re-reading the files.

CLI
---
    python scripts/asset_cache.py --root CACHE key --inputs rgba.png pose.json \
        --config '{"profile": "balanced"}'
    python scripts/asset_cache.py --root CACHE put --key KEY --src DIR
    python scripts/asset_cache.py --root CACHE get --key KEY --dst DIR
    python scripts/asset_cache.py --root CACHE status --json

``manifest.json`` is reserved at the top of a cached directory.  Keys are
lowercase hex (4-64 chars).  Empty directories inside a cached tree are not
preserved; parent directories of files are recreated on restore.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping

__all__ = [
    "SCHEMA_VERSION",
    "cache_key",
    "cache_key_from_hashes",
    "file_sha256",
    "get",
    "main",
    "put",
    "status",
]

SCHEMA_VERSION = "k2d-asset-cache-v1"
MANIFEST_NAME = "manifest.json"
HITS_NAME = "hits.jsonl"
CHUNK_SIZE = 1 << 20  # 1 MiB
_KEY_RE = re.compile(r"[0-9a-f]{4,64}")
_SHA_RE = re.compile(r"[0-9a-f]{64}")


class _CorruptEntry(Exception):
    """A cache entry exists but its payload does not match the manifest."""


# ---------------------------------------------------------------------------
# keys
# ---------------------------------------------------------------------------


def file_sha256(path: str | os.PathLike[str], chunk_size: int = CHUNK_SIZE) -> str:
    """Return the sha256 of a file, streamed in chunks (path-independent)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    """Stable JSON encoding: sorted keys, no whitespace, ASCII, strict floats."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def _normalize_config(value: Any) -> Any:
    """Recursively turn a config value into a deterministic JSON value."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key in out:
                raise ValueError(f"config keys collide after str(): {key!r}")
            out[key] = _normalize_config(item)
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize_config(item) for item in value]
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"config value of type {type(value).__name__} is not JSON-serializable")


def _iter_inputs(
    inputs: Mapping[str, Any] | Iterable[Any],
) -> Iterator[tuple[str, Any]]:
    """Yield (logical name, path) pairs; iterables use the file's basename."""
    if isinstance(inputs, Mapping):
        for name, path in inputs.items():
            yield str(name), path
    else:
        for path in inputs:
            yield os.path.basename(os.fspath(path)), path


def _key_from_records(records: list[dict[str, str]], config: Any) -> str:
    records = sorted(records, key=lambda record: record["name"])
    names = [record["name"] for record in records]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate logical input names: {sorted(names)}")
    payload = {
        "schema": SCHEMA_VERSION,
        "config": _normalize_config({} if config is None else config),
        "inputs": records,
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def cache_key(
    inputs: Mapping[str, Any] | Iterable[Any],
    config: Mapping[str, Any] | None = None,
) -> str:
    """Return a stable sha256 key for input files plus a config dict.

    ``inputs`` is either ``{logical_name: path}`` or an iterable of paths (the
    basename is then the logical name).  Only content and logical names are
    hashed - moving a file does not change the key.
    """
    records = [
        {"name": name, "sha256": file_sha256(path)}
        for name, path in _iter_inputs(inputs)
    ]
    return _key_from_records(records, config)


def cache_key_from_hashes(
    input_hashes: Mapping[str, str],
    config: Mapping[str, Any] | None = None,
) -> str:
    """Same key as :func:`cache_key` when the input sha256 values are known."""
    records = []
    for name, digest in input_hashes.items():
        if not isinstance(digest, str) or not _SHA_RE.fullmatch(digest):
            raise ValueError(f"input {name!r} is not a lowercase sha256 hex digest")
        records.append({"name": str(name), "sha256": digest})
    return _key_from_records(records, config)


def _validate_key(key: str) -> str:
    if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
        raise ValueError(f"invalid cache key {key!r}: expected 4-64 lowercase hex chars")
    return key


# ---------------------------------------------------------------------------
# filesystem helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _safe_relname(name: str) -> Path:
    """Validate a manifest-relative POSIX name and return it as a local path."""
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        raise ValueError(f"unsafe manifest path {name!r}")
    pure = PurePosixPath(name)
    if pure.is_absolute() or not pure.parts or any(part in ("", ".", "..") for part in pure.parts):
        raise ValueError(f"unsafe manifest path {name!r}")
    if ":" in pure.parts[0]:  # Windows drive / alternate stream
        raise ValueError(f"unsafe manifest path {name!r}")
    return Path(*pure.parts)


def _copy_and_hash(
    src: str | os.PathLike[str],
    dst: str | os.PathLike[str],
    chunk_size: int = CHUNK_SIZE,
) -> tuple[int, str]:
    """Copy ``src`` to ``dst`` while hashing the exact bytes written."""
    digest = hashlib.sha256()
    total = 0
    with open(src, "rb") as reader, open(dst, "wb") as writer:
        for chunk in iter(lambda: reader.read(chunk_size), b""):
            digest.update(chunk)
            total += len(chunk)
            writer.write(chunk)
    return total, digest.hexdigest()


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with open(path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _load_manifest(entry: Path, key: str) -> dict[str, Any]:
    """Read and structurally validate an entry manifest (raises ValueError)."""
    raw = (entry / MANIFEST_NAME).read_text(encoding="utf-8")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict):
        raise ValueError("manifest is not a JSON object")
    if manifest.get("key") != key:
        raise ValueError("manifest key does not match entry key")
    if not isinstance(manifest.get("created"), str):
        raise ValueError("manifest has no created timestamp")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError("manifest files is not a list")
    seen: set[str] = set()
    for record in files:
        if not isinstance(record, dict):
            raise ValueError("manifest file record is not an object")
        name = record.get("name")
        size = record.get("bytes")
        digest = record.get("sha256")
        if not isinstance(name, str) or not name:
            raise ValueError("manifest file record has no name")
        if name == MANIFEST_NAME:
            raise ValueError("manifest.json is reserved at the top of an entry")
        _safe_relname(name)
        if name in seen:
            raise ValueError(f"duplicate manifest file {name!r}")
        seen.add(name)
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"bad byte count for {name!r}")
        if not isinstance(digest, str) or not _SHA_RE.fullmatch(digest):
            raise ValueError(f"bad sha256 for {name!r}")
    return manifest


# ---------------------------------------------------------------------------
# put / get
# ---------------------------------------------------------------------------


def put(root: str | os.PathLike[str], key: str, src_dir: str | os.PathLike[str]) -> Path:
    """Atomically store ``src_dir`` under ``root/<key[:2]>/<key>``.

    Returns the entry path.  Raises ``FileExistsError`` if the entry is already
    cached (the existing entry is never modified).
    """
    key = _validate_key(key)
    src = Path(src_dir)
    if not src.is_dir():
        raise NotADirectoryError(f"{src} is not a directory")
    if (src / MANIFEST_NAME).exists():
        raise ValueError(f"{MANIFEST_NAME} is reserved at the top of a cached tree")

    rootp = Path(root)
    prefix = rootp / key[:2]
    final = prefix / key
    if final.exists():
        raise FileExistsError(f"cache entry already exists: {final}")
    prefix.mkdir(parents=True, exist_ok=True)

    # Build the whole entry in a sibling temp dir, then rename it into place:
    # readers either see nothing or a complete entry.
    tmp: Path | None = Path(tempfile.mkdtemp(prefix=f".tmp-{key}-", dir=prefix))
    try:
        records: list[dict[str, Any]] = []
        for path in sorted(p for p in src.rglob("*") if p.is_file()):
            name = path.relative_to(src).as_posix()
            target = tmp / _safe_relname(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            size, digest = _copy_and_hash(path, target)
            records.append({"name": name, "bytes": size, "sha256": digest})
        _write_manifest(
            tmp / MANIFEST_NAME,
            {"key": key, "created": _utc_now(), "files": records},
        )
        if final.exists():  # re-check: another worker may have won the race
            raise FileExistsError(f"cache entry already exists: {final}")
        os.rename(tmp, final)  # atomic; fails instead of replacing on Windows
        tmp = None
        return final
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def _quarantine(entry: Path, key: str) -> Path | None:
    """Move a corrupt entry aside to ``<key>.corrupt-<ts>``."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    target = entry.with_name(f"{key}.corrupt-{stamp}")
    serial = 1
    while target.exists():
        target = entry.with_name(f"{key}.corrupt-{stamp}-{serial}")
        serial += 1
    try:
        os.rename(entry, target)
    except FileNotFoundError:  # another process already quarantined it
        return None
    return target


def get(root: str | os.PathLike[str], key: str, dst_dir: str | os.PathLike[str]) -> bool:
    """Restore a cached entry into ``dst_dir``.

    Returns True on a verified hit.  Returns False on a miss or when the entry
    is corrupt (the entry is then quarantined to ``<key>.corrupt-<ts>``).  Every
    file is re-hashed while being copied; nothing is left behind on failure.
    """
    key = _validate_key(key)
    rootp = Path(root)
    entry = rootp / key[:2] / key
    dst = Path(dst_dir)

    if dst.exists():
        if not dst.is_dir():
            raise FileExistsError(f"{dst} exists and is not a directory")
        if any(dst.iterdir()):
            raise FileExistsError(f"{dst} exists and is not empty")

    if not entry.is_dir():
        _log_event(rootp, key, False)
        return False

    try:
        manifest = _load_manifest(entry, key)
    except (OSError, ValueError):
        _quarantine(entry, key)
        _log_event(rootp, key, False)
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".get-{key}-", dir=dst.parent))
    try:
        for record in manifest["files"]:
            name = _safe_relname(record["name"])
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            size, digest = _copy_and_hash(entry / name, target)
            if size != record["bytes"] or digest != record["sha256"]:
                raise _CorruptEntry(record["name"])
    except (_CorruptEntry, FileNotFoundError):
        shutil.rmtree(staging, ignore_errors=True)
        _quarantine(entry, key)
        _log_event(rootp, key, False)
        return False
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    try:
        if dst.exists():  # verified empty above
            dst.rmdir()
        os.replace(staging, dst)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _log_event(rootp, key, True)
    return True


# ---------------------------------------------------------------------------
# status / hit log
# ---------------------------------------------------------------------------


def _append_log(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON line using O_APPEND plus an advisory file lock."""
    data = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o644)
    locked = False
    try:
        locked = _try_lock(fd)
        os.write(fd, data)
    finally:
        if locked:
            _unlock(fd)
        os.close(fd)


def _try_lock(fd: int) -> bool:
    """Best-effort cross-process lock; O_APPEND still makes writes atomic."""
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX)
        return True
    except OSError:
        return False


def _unlock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def _log_event(root: Path, key: str, hit: bool) -> None:
    """Record a get() outcome; logging never turns a hit into a failure."""
    try:
        _append_log(root / HITS_NAME, {"ts": _utc_now(), "key": key, "hit": hit})
    except OSError:
        pass


def _read_hits(root: Path) -> tuple[int, int]:
    hits = misses = 0
    try:
        with open(root / HITS_NAME, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(record, dict):
                    continue
                if record.get("hit") is True:
                    hits += 1
                elif record.get("hit") is False:
                    misses += 1
    except FileNotFoundError:
        pass
    return hits, misses


def _entry_bytes(entry: Path) -> int:
    try:
        manifest = json.loads((entry / MANIFEST_NAME).read_text(encoding="utf-8"))
        return sum(int(record["bytes"]) for record in manifest["files"])
    except (OSError, ValueError, KeyError, TypeError):
        total = 0
        for path in entry.rglob("*"):
            if path.is_file() and path.name != MANIFEST_NAME:
                total += path.stat().st_size
        return total


def status(root: str | os.PathLike[str]) -> dict[str, Any]:
    """Summarize the cache: entries, total payload bytes and hit statistics."""
    rootp = Path(root)
    entries = 0
    total_bytes = 0
    corrupt = 0
    if rootp.is_dir():
        for prefix in rootp.iterdir():
            if not prefix.is_dir():
                continue
            for child in prefix.iterdir():
                if not child.is_dir():
                    continue
                if _KEY_RE.fullmatch(child.name) and (child / MANIFEST_NAME).is_file():
                    entries += 1
                    total_bytes += _entry_bytes(child)
                elif ".corrupt-" in child.name:
                    corrupt += 1
    hits, misses = _read_hits(rootp)
    observed = hits + misses
    return {
        "root": str(rootp),
        "entries": entries,
        "total_bytes": total_bytes,
        "corrupt_entries": corrupt,
        "hits": hits,
        "misses": misses,
        "hit_rate": (hits / observed) if observed else 0.0,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _json_object(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("config must be a JSON object")
    return value


def _human_bytes(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{count} B"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="asset_cache.py",
        description="Content-addressed intermediate cache for the 2D pipeline.",
    )
    parser.add_argument("--root", required=True, help="cache root directory")
    sub = parser.add_subparsers(dest="command", required=True)

    key_cmd = sub.add_parser("key", help="print the cache key for inputs + config")
    key_cmd.add_argument("--inputs", nargs="+", required=True, metavar="FILE")
    key_cmd.add_argument("--config", type=_json_object, default={}, metavar="JSON")

    put_cmd = sub.add_parser("put", help="store a directory tree under a key")
    put_cmd.add_argument("--key", required=True)
    put_cmd.add_argument("--src", required=True, metavar="DIR")

    get_cmd = sub.add_parser("get", help="restore a cached tree")
    get_cmd.add_argument("--key", required=True)
    get_cmd.add_argument("--dst", required=True, metavar="DIR")

    status_cmd = sub.add_parser("status", help="show cache size and hit statistics")
    status_cmd.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = Path(args.root)

    if args.command == "key":
        print(cache_key(args.inputs, args.config))
        return 0

    if args.command == "put":
        final = put(root, args.key, Path(args.src))
        print(final)
        return 0

    if args.command == "get":
        dst = Path(args.dst)
        if get(root, args.key, dst):
            print(f"hit {args.key} -> {dst}")
            return 0
        print(f"miss {args.key}")
        return 1

    if args.command == "status":
        stats = status(root)
        if args.as_json:
            print(json.dumps(stats, indent=2, sort_keys=True))
        else:
            observed = stats["hits"] + stats["misses"]
            rate = f"{stats['hit_rate'] * 100:.1f}%" if observed else "n/a"
            print(f"root: {stats['root']}")
            print(f"entries: {stats['entries']}  quarantined: {stats['corrupt_entries']}")
            print(f"total bytes: {_human_bytes(stats['total_bytes'])} ({stats['total_bytes']})")
            print(f"hits: {stats['hits']}  misses: {stats['misses']}  hit rate: {rate}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
