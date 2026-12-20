"""GPU lease client shared with HYDRA (compatible file protocol).

HYDRA serializes heavy GPU work on this machine with lease files at
``%LOCALAPPDATA%/KNIGHT/gpu-leases/gpu-<machine>.json``.  The Anime Studio must
take the same lease before driving ComfyUI so two agents cannot run on the RX
6700 XT at once.  This is a small client for that protocol, not a second
scheduler.

Usage:
  python scripts/gpu_lease.py status
  python scripts/gpu_lease.py acquire --owner anime-studio:hair-polish --pid 1234 --ttl 3600
  python scripts/gpu_lease.py release --owner anime-studio:hair-polish
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

LEASE_DIR = Path(os.environ.get("KNIGHT_GPU_LEASE_DIR")
                 or (Path(os.environ.get("LOCALAPPDATA") or Path.home())
                     / "KNIGHT" / "gpu-leases"))
DEFAULT_MACHINE = "local-amd"


def lease_path(machine: str = DEFAULT_MACHINE) -> Path:
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in machine).strip("-").lower()
    return LEASE_DIR / f"gpu-{slug}.json"


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    try:
        if os.name == "nt":
            r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                               capture_output=True, text=True, timeout=10)
            return str(pid) in (r.stdout or "")
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def read(machine: str = DEFAULT_MACHINE) -> dict:
    try:
        return json.loads(lease_path(machine).read_text(encoding="utf-8-sig"))
    except Exception:
        return {}


def stale(doc: dict) -> bool:
    try:
        started = float(doc.get("started") or 0)
    except (TypeError, ValueError):
        return True
    if not started:
        return True
    ttl = float(doc.get("ttlSeconds") or 7200)
    if time.time() > started + ttl:
        return True
    pid = doc.get("pid")
    return bool(pid) and not pid_alive(int(pid))


def status(machine: str = DEFAULT_MACHINE) -> dict:
    doc = read(machine)
    if not doc or stale(doc):
        return {"held": False, "machine": machine, "path": str(lease_path(machine))}
    return {"held": True, "machine": machine, "owner": doc.get("owner"),
            "pid": doc.get("pid"),
            "ageSeconds": round(time.time() - float(doc.get("started") or 0), 1),
            "ttlSeconds": doc.get("ttlSeconds"), "path": str(lease_path(machine))}


def acquire(owner: str, pid: int | None = None, ttl: int = 3600,
            machine: str = DEFAULT_MACHINE, wait: float = 0.0) -> dict:
    LEASE_DIR.mkdir(parents=True, exist_ok=True)
    path = lease_path(machine)
    deadline = time.time() + wait
    while True:
        cur = read(machine)
        if not cur or stale(cur):
            doc = {"machine": machine, "owner": owner, "pid": int(pid or os.getpid()),
                   "started": time.time(), "ttlSeconds": max(600, int(ttl))}
            try:
                fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                if wait and time.time() < deadline:
                    time.sleep(2.0)
                    continue
                return {"acquired": False, "held_by": status(machine)}
            with os.fdopen(fd, "w") as f:
                json.dump(doc, f)
            return {"acquired": True, **doc}
        if not wait or time.time() >= deadline:
            return {"acquired": False, "held_by": status(machine)}
        time.sleep(2.0)


def release(owner: str, machine: str = DEFAULT_MACHINE) -> bool:
    doc = read(machine)
    if doc.get("owner") != owner:
        return False
    try:
        lease_path(machine).unlink()
        return True
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "acquire", "release"])
    ap.add_argument("--machine", default=DEFAULT_MACHINE)
    ap.add_argument("--owner", default="anime-studio")
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--ttl", type=int, default=3600)
    ap.add_argument("--wait", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.command == "status":
        doc = status(a.machine)
    elif a.command == "acquire":
        doc = acquire(a.owner, pid=a.pid or None, ttl=a.ttl, machine=a.machine, wait=a.wait)
    else:
        doc = {"released": release(a.owner, a.machine)}
    print(json.dumps(doc, indent=2) if a.json else doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
