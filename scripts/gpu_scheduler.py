"""Live multi-GPU resource probe and job scheduler for KNIGHT Anime Studio.

The lab spans two machines:

  hzknight  local node - AMD Radeon RX 6700 XT 12 GB (ROCm). Live state comes
            from ComfyUI (http://127.0.0.1:8188) when it is up, otherwise from
            torch. torch is imported lazily, only inside a function, only when
            ComfyUI is down; the env-seethrough interpreter is used as a
            fallback when the current interpreter has no torch.
  hzknight-cuda  local NVIDIA node - RTX 2060 12 GB via the isolated G:-only
            CUDA 12.6 environment (torch 2.14.1+cu126); telemetry comes from
            nvidia-smi and runtime is verified lazily with the CUDA Python.
  alonso    remote node - RTX 2060 12 GB + RTX 4060 8 GB, queried over ssh
            with nvidia-smi (BatchMode, short timeout).

Capabilities:
  probe_node(node)       live state for one node
  probe_fleet()          both nodes, merged with HYDRA's static inventory names
  rank_devices(job, ...) order GPUs for a job (VRAM headroom, utilization,
                         interactive/user-facing policy)
  --heartbeat PATH       atomically publish live state (tmp + rename) so HYDRA
                         or any other system can consume it

Memory figures are GiB (bytes / 1024**3, MiB / 1024) so ComfyUI, nvidia-smi and
HYDRA's vramGB agree. Stdlib only; torch is optional.

Usage:
  python scripts/gpu_scheduler.py --json
  python scripts/gpu_scheduler.py --rank --vram 10 --prefer alonso,hzknight
  python scripts/gpu_scheduler.py --rank --vram 2 --interactive
  python scripts/gpu_scheduler.py --heartbeat outputs/gpu-heartbeat.json
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
COMFY_URL = os.environ.get("KNIGHT_COMFY_URL", "http://127.0.0.1:8188")
ALONSO_SSH = os.environ.get("KNIGHT_ALONSO_SSH", "1@100.70.231.35")
HYDRA_INVENTORY = Path(os.environ.get(
    "KNIGHT_HYDRA_GPU_INVENTORY",
    r"D:\ChatGPT-Work\KNIGHT-INFRA-WT-Main\config\hydra\gpu-inventory.json"))
SEETHROUGH_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
CUDA_PY = Path(os.environ.get("KNIGHT_CUDA_PY", r"G:\Grijalva Studio\tools\cuda126-venv\Scripts\python.exe"))


def find_ssh_exe() -> str:
    """Prefer an explicit override or Git's OpenSSH client (Windows System32 OpenSSH 9.5 hangs before connect on HZKNIGHT)."""
    override = os.environ.get("KNIGHT_SSH_EXE", "").strip()
    if override:
        return override
    git_ssh = r"C:\Program Files\Git\usr\bin\ssh.exe"
    return git_ssh if os.path.exists(git_ssh) else "ssh"


SSH_EXE = find_ssh_exe()

NODE_ORDER = ("hzknight", "hzknight-cuda", "alonso")

_COMET_TIMEOUT = 3.0

COMFY_TIMEOUT = 3.0          # seconds; connection refused is instant anyway
SSH_TIMEOUT = 15            # seconds; ConnectTimeout below is shorter
TORCH_TIMEOUT = 120        # torch ROCm import can be slow on first load
SSH_CONNECT_TIMEOUT = 5     # ssh -o ConnectTimeout

HEADROOM_GB = 1.5          # reserve on top of a job's VRAM requirement
INTERACTIVE_MAX_VRAM_GB = 4.0   # interactive (user-facing) jobs must be shareable

# Ranking weights. Preference is a strong bonus, utilization a penalty, spare
# room a tie-breaker-friendly bonus; interactive adds a heavy idle bonus.
PREFER_BONUS = 100.0
UTIL_PENALTY = 2.0
SPARE_BONUS = 5.0
INTERACTIVE_IDLE_BONUS = 3.0
SPARE_BONUS_CAP_GB = 12.0

QUEUE_IDLE = 0
QUEUE_PENDING = 30         # ComfyUI has no per-GPU util; queue activity is the proxy
QUEUE_RUNNING = 100

_TORCH_MARKER = "KNIGHT_TORCH_JSON "
_TORCH_SNIPPET = r'''
import json
marker = "KNIGHT_TORCH_JSON "
try:
    import torch
    devices = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total = float(props.total_memory)
            try:
                free, _ = torch.cuda.mem_get_info(i)
            except Exception:
                free = max(total - float(torch.cuda.memory_reserved(i)), 0.0)
            devices.append({"index": i, "name": props.name,
                            "total": total, "free": float(free)})
    print(marker + json.dumps({"devices": devices}))
except Exception as exc:
    print(marker + json.dumps({"error": str(exc), "devices": []}))
'''


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _gib(value):
    """Bytes -> GiB, rounded like nvidia-smi's MiB/1024."""
    value = _to_float(value)
    return None if value is None else round(value / (1024 ** 3), 1)


def _mib(value):
    """MiB -> GiB."""
    value = _to_float(value)
    return None if value is None else round(value / 1024, 1)


def _offline(node: str, error: str) -> dict:
    return {"node": node, "reachable": False, "source": None, "gpus": [],
            "error": str(error), "checked_at": _iso_now()}


def _run(cmd, timeout):
    """subprocess.run with a hard timeout that is safe on Windows.

    On Windows subprocess.run() kills the child when the timeout expires
    (TimeoutExpired), so ssh/curl style hangs cannot block the scheduler.
    """
    kwargs = {"capture_output": True, "timeout": timeout,
              "text": True, "encoding": "utf-8", "errors": "replace"}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(cmd, **kwargs)


def _http_json(path: str, timeout: float = COMFY_TIMEOUT):
    with urllib.request.urlopen(COMFY_URL.rstrip("/") + path, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


# --------------------------------------------------------------------------
# local node (hzknight)
# --------------------------------------------------------------------------
def _probe_comfy():
    """ComfyUI /system_stats + /queue, or raise when ComfyUI is down."""
    stats = _http_json("/system_stats")
    try:
        queue = _http_json("/queue")
    except Exception:
        queue = {}
    return stats, queue


def _queue_state(queue: dict) -> dict:
    running = len(queue.get("queue_running") or [])
    pending = len(queue.get("queue_pending") or [])
    util = QUEUE_RUNNING if running else (QUEUE_PENDING if pending else QUEUE_IDLE)
    return {"running": running, "pending": pending, "util_pct": util}


def _gpus_from_comfy(stats: dict, queue_state: dict) -> list:
    gpus = []
    for index, dev in enumerate(stats.get("devices") or []):
        gpus.append({
            "id": f"hzknight-gpu{index}",
            "name": str(dev.get("name") or f"GPU {index}").strip(),
            "vram_total_gb": _gib(dev.get("vram_total")),
            "vram_free_gb": _gib(dev.get("vram_free")),
            "util_pct": queue_state["util_pct"],
            "source": "comfyui",
            "reachable": True,
        })
    return gpus


def _gpus_from_torch(devices: list) -> list:
    gpus = []
    for dev in devices:
        total = _to_float(dev.get("total"))
        free = _to_float(dev.get("free"))
        util = None
        if total and free is not None:
            util = int(round(100.0 * (1.0 - free / total)))
        gpus.append({
            "id": f"hzknight-gpu{dev.get('index', len(gpus))}",
            "name": str(dev.get("name") or "GPU"),
            "vram_total_gb": _gib(total),
            "vram_free_gb": _gib(free),
            "util_pct": util,
            "source": "torch",
            "reachable": True,
        })
    return gpus


def _torch_gpus():
    """Local GPU state from torch, or None when torch is not installed.

    The import is deliberately inside this function: the module must stay
    importable without torch, and the ROCm build is heavy. Only called when
    ComfyUI is down.
    """
    try:
        import torch
    except Exception:
        return None
    try:
        if not torch.cuda.is_available():
            return []
        devices = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            total = float(props.total_memory)
            try:
                free, _ = torch.cuda.mem_get_info(index)
            except Exception:
                free = max(total - float(torch.cuda.memory_reserved(index)), 0.0)
            devices.append({"index": index, "name": props.name,
                            "total": total, "free": float(free)})
        return _gpus_from_torch(devices)
    except Exception:
        return []


def _torch_gpus_via_env():
    """Second chance: run the torch probe in env-seethrough (ROCm torch)."""
    if not SEETHROUGH_PY.exists():
        return None
    try:
        result = _run([str(SEETHROUGH_PY), "-c", _TORCH_SNIPPET], timeout=TORCH_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in reversed((result.stdout or "").splitlines()):
        if line.startswith(_TORCH_MARKER):
            try:
                doc = json.loads(line[len(_TORCH_MARKER):])
            except ValueError:
                return None
            if doc.get("error"):
                return None
            return _gpus_from_torch(doc.get("devices") or [])
    return None


def _probe_hzknight() -> dict:
    errors = []
    try:
        stats, queue = _probe_comfy()
        queue_state = _queue_state(queue)
        gpus = _gpus_from_comfy(stats, queue_state)
        if gpus:
            return {"node": "hzknight", "reachable": True, "source": "comfyui",
                    "gpus": gpus, "queue": queue_state, "error": None,
                    "checked_at": _iso_now()}
        errors.append("comfyui: /system_stats listed no devices")
    except Exception as exc:
        errors.append(f"comfyui: {exc}")

    gpus = _torch_gpus()
    if not gpus:
        fallback = _torch_gpus_via_env()
        if fallback:
            gpus = fallback
    if gpus:
        return {"node": "hzknight", "reachable": True, "source": "torch",
                "gpus": gpus, "error": None, "checked_at": _iso_now()}
    if gpus == []:
        errors.append("torch: no ROCm/CUDA device visible")
    else:
        errors.append("torch: unavailable")
    return _offline("hzknight", "; ".join(errors))


_CUDA_RUNTIME_CACHE: dict | None = None


def _verify_cuda_runtime() -> dict:
    """Verify the isolated G: CUDA Python can see the local NVIDIA GPU (cached per process)."""
    global _CUDA_RUNTIME_CACHE
    if _CUDA_RUNTIME_CACHE is not None:
        return _CUDA_RUNTIME_CACHE
    if not CUDA_PY.exists():
        _CUDA_RUNTIME_CACHE = {"ok": False, "error": f"CUDA env missing: {CUDA_PY}"}
        return _CUDA_RUNTIME_CACHE
    code = ("import json,torch;"
            "d={'ok':bool(torch.cuda.is_available()),'torch':torch.__version__,"
            "'cuda':torch.version.cuda,"
            "'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None};"
            "print('KNIGHT_CUDA_JSON '+json.dumps(d))")
    try:
        result = _run([str(CUDA_PY), "-B", "-c", code], timeout=60)
    except Exception as exc:
        _CUDA_RUNTIME_CACHE = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return _CUDA_RUNTIME_CACHE
    if result.returncode != 0:
        _CUDA_RUNTIME_CACHE = {"ok": False, "error": (result.stderr or "CUDA probe failed")[-300:]}
        return _CUDA_RUNTIME_CACHE
    for line in reversed((result.stdout or "").splitlines()):
        if line.startswith("KNIGHT_CUDA_JSON "):
            try:
                _CUDA_RUNTIME_CACHE = json.loads(line[len("KNIGHT_CUDA_JSON "):])
                return _CUDA_RUNTIME_CACHE
            except ValueError:
                break
    _CUDA_RUNTIME_CACHE = {"ok": False, "error": "CUDA probe returned no JSON"}
    return _CUDA_RUNTIME_CACHE


def _probe_hzknight_cuda() -> dict:
    """Probe the local RTX 2060 CUDA node without touching the AMD/ROCm node."""
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
           "--format=csv,noheader,nounits"]
    try:
        result = _run(cmd, timeout=8)
    except subprocess.TimeoutExpired:
        return _offline("hzknight-cuda", "nvidia-smi timed out")
    except OSError as exc:
        return _offline("hzknight-cuda", f"nvidia-smi failed: {exc}")
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "nvidia-smi exited nonzero").strip()[-300:]
        return _offline("hzknight-cuda", detail)
    gpus = parse_nvidia_smi(result.stdout or "", node="hzknight-cuda")
    if not gpus:
        return _offline("hzknight-cuda", "nvidia-smi returned no NVIDIA GPUs")
    runtime = _verify_cuda_runtime()
    for gpu in gpus:
        gpu.update({"backend": "cuda", "runtime": "cu126",
                    "env": str(CUDA_PY),
                    "runtime_verified": bool(runtime.get("ok")),
                    "runtime_device": runtime.get("device"),
                    "reachable": bool(runtime.get("ok"))})
    if not runtime.get("ok"):
        for gpu in gpus:
            gpu["error"] = runtime.get("error") or "CUDA runtime unavailable"
        return {"node": "hzknight-cuda", "reachable": False, "source": "nvidia-smi",
                "gpus": gpus, "error": f"CUDA runtime unavailable: {runtime.get('error')}",
                "checked_at": _iso_now()}
    return {"node": "hzknight-cuda", "reachable": True, "source": "nvidia-smi",
            "backend": "cuda", "runtime": "cu126", "env": str(CUDA_PY),
            "gpus": gpus, "error": None, "checked_at": _iso_now()}


# --------------------------------------------------------------------------
# remote node (alonso)
# --------------------------------------------------------------------------
def parse_nvidia_smi(text: str, node: str = "alonso") -> list:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu`.

    Handles [N/A] fields and stray whitespace; ignores malformed rows.
    """
    gpus = []
    for row in csv.reader((text or "").splitlines()):
        if len(row) < 5:
            continue
        parts = [p.strip() for p in row]
        try:
            index = int(parts[0])
        except ValueError:
            continue
        util = _to_float(parts[4])
        gpus.append({
            "id": f"{node}-gpu{index}",
            "name": parts[1] or f"GPU {index}",
            "vram_total_gb": _mib(parts[2]),
            "vram_free_gb": _mib(parts[3]),
            "util_pct": int(util) if util is not None else None,
            "source": "nvidia-smi",
            "reachable": True,
        })
    return gpus


def _probe_alonso() -> dict:
    cmd = [SSH_EXE,
           "-o", "BatchMode=yes",
           "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT}",
           "-o", "StrictHostKeyChecking=accept-new",
           ALONSO_SSH, "nvidia-smi",
           "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
           "--format=csv,noheader,nounits"]
    try:
        result = _run(cmd, timeout=SSH_TIMEOUT)
    except subprocess.TimeoutExpired:
        return _offline("alonso", f"ssh timed out after {SSH_TIMEOUT}s")
    except OSError as exc:
        return _offline("alonso", f"ssh failed: {exc}")
    if result.returncode != 0:
        stderr = [line for line in (result.stderr or "").splitlines() if line.strip()]
        detail = stderr[-1][:300] if stderr else "no output"
        return _offline("alonso", f"ssh exited {result.returncode}: {detail}")
    gpus = parse_nvidia_smi(result.stdout or "")
    if not gpus:
        return _offline("alonso", "nvidia-smi returned no GPUs")
    return {"node": "alonso", "reachable": True, "source": "nvidia-smi",
            "gpus": gpus, "error": None, "checked_at": _iso_now()}


def probe_node(node: str) -> dict:
    """Probe one node ('hzknight' | 'hzknight-cuda' | 'alonso'), never raising for offline nodes."""
    key = str(node or "").strip().lower()
    probes = {"hzknight": _probe_hzknight, "hzknight-cuda": _probe_hzknight_cuda, "alonso": _probe_alonso}
    probe = probes.get(key)
    if probe is None:
        return _offline(key or "?", f"unknown node {node!r} (known: {', '.join(NODE_ORDER)})")
    return probe()


# --------------------------------------------------------------------------
# fleet + HYDRA inventory merge
# --------------------------------------------------------------------------
def load_inventory(path=None) -> dict:
    """Read HYDRA's static GPU inventory; empty dict when unreadable."""
    inventory_path = Path(path) if path else HYDRA_INVENTORY
    try:
        doc = json.loads(inventory_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    nodes = doc.get("nodes") if isinstance(doc, dict) else None
    return nodes if isinstance(nodes, dict) else {}


def _name_tokens(name) -> set:
    return {token for token in "".join(
        ch.lower() if ch.isalnum() else " " for ch in str(name or "")).split()
        if len(token) >= 2}


def _match_inventory_gpu(gpu: dict, inventory_gpus: list):
    """Match a probed GPU to an inventory entry by shared model number/tokens."""
    probe_tokens = _name_tokens(gpu.get("name"))
    if not probe_tokens:
        return None
    for entry in inventory_gpus:
        if entry.get("present") is False:
            continue
        inv_tokens = _name_tokens(entry.get("name"))
        shared = inv_tokens & probe_tokens
        if shared and (any(any(ch.isdigit() for ch in t) for t in shared)
                       or inv_tokens <= probe_tokens):
            return entry
    return None


def merge_inventory(fleet: dict, inventory: dict) -> dict:
    """Fill canonical names (and missing totals) from HYDRA's inventory in place."""
    for node, probe in (fleet or {}).items():
        entry = (inventory or {}).get(node) or {}
        present = [g for g in (entry.get("gpus") or []) if g.get("present") is not False]
        for index, gpu in enumerate(probe.get("gpus") or []):
            match = _match_inventory_gpu(gpu, present)
            if match is None and not gpu.get("name") and index < len(present):
                match = present[index]
            if not match:
                continue
            if match.get("name"):
                gpu["name"] = match["name"]
            gpu["inventory_id"] = match.get("id")
            if gpu.get("vram_total_gb") is None and match.get("vramGB") is not None:
                gpu["vram_total_gb"] = float(match["vramGB"])
    return fleet


def probe_fleet(inventory_path=None) -> dict:
    """Probe every node, then merge HYDRA inventory names when readable."""
    fleet = {node: probe_node(node) for node in NODE_ORDER}
    inventory = load_inventory(inventory_path)
    if inventory:
        merge_inventory(fleet, inventory)
    return fleet


# --------------------------------------------------------------------------
# ranking
# --------------------------------------------------------------------------
def _score(node: str, gpu: dict, vram_gb: float, prefer: list,
           interactive: bool, util: float) -> float:
    score = 0.0
    if node in prefer:
        score += PREFER_BONUS * (len(prefer) - prefer.index(node))
    score -= util * UTIL_PENALTY
    spare = max(float(gpu.get("vram_free_gb") or 0.0) - vram_gb, 0.0)
    score += min(spare, SPARE_BONUS_CAP_GB) * SPARE_BONUS
    if interactive:
        score += (100.0 - util) * INTERACTIVE_IDLE_BONUS
    return score


def rank_devices(job: dict, fleet: dict) -> list:
    """Order candidate GPUs for a job.

    job = {"vram_gb": float, "prefer": ["alonso", "hzknight"], "interactive": bool}

    Rules:
      * unreachable nodes/GPUs and unknown free VRAM are skipped;
      * GPUs need vram_gb + HEADROOM_GB free;
      * utilization is penalized (busy GPUs rank lower);
      * interactive (stage viewer / user-facing) jobs must be shareable
        (<= INTERACTIVE_MAX_VRAM_GB) and get a heavy idle-GPU bonus;
      * ties break deterministically: free VRAM desc, then node, then GPU id.
    """
    vram_gb = float(job.get("vram_gb") or 0.0)
    prefer = [str(p).strip().lower() for p in (job.get("prefer") or []) if str(p).strip()]
    interactive = bool(job.get("interactive"))
    if interactive and vram_gb > INTERACTIVE_MAX_VRAM_GB:
        return []

    candidates = []
    for node, probe in (fleet or {}).items():
        if not probe or not probe.get("reachable"):
            continue
        for gpu in probe.get("gpus") or []:
            if gpu.get("reachable") is False:
                continue
            free = _to_float(gpu.get("vram_free_gb"))
            if free is None or free < vram_gb + HEADROOM_GB:
                continue
            util = _to_float(gpu.get("util_pct"))
            util = 0.0 if util is None else util
            score = _score(node, gpu, vram_gb, prefer, interactive, util)
            candidates.append({
                "node": node,
                "id": gpu.get("id"),
                "name": gpu.get("name"),
                "vram_total_gb": gpu.get("vram_total_gb"),
                "vram_free_gb": free,
                "util_pct": gpu.get("util_pct"),
                "source": gpu.get("source"),
                "backend": gpu.get("backend"),
                "runtime": gpu.get("runtime"),
                "env": gpu.get("env"),
                "spare_gb": round(free - vram_gb, 2),
                "score": round(score, 3),
            })
    candidates.sort(key=lambda c: (-c["score"], -c["vram_free_gb"],
                                   c["node"], str(c["id"])))
    return candidates


# --------------------------------------------------------------------------
# heartbeat (atomic publish for HYDRA)
# --------------------------------------------------------------------------
def build_heartbeat(fleet: dict) -> dict:
    gpus = [g for probe in fleet.values() for g in (probe.get("gpus") or [])]
    free = [float(g["vram_free_gb"]) for g in gpus if g.get("vram_free_gb") is not None]
    by_backend: dict[str, int] = {}
    for gpu in gpus:
        key = str(gpu.get("backend") or gpu.get("source") or "unknown")
        by_backend[key] = by_backend.get(key, 0) + 1
    return {
        "schema": "knight-gpu-scheduler-heartbeat-v1",
        "generated": _iso_now(),
        "host": platform.node(),
        "fleet": fleet,
        "summary": {
            "nodes": len(fleet),
            "reachable_nodes": [n for n, p in fleet.items() if p.get("reachable")],
            "gpu_count": len(gpus),
            "free_vram_gb": round(sum(free), 2),
            "busy_gpus": sum(1 for g in gpus if (_to_float(g.get("util_pct")) or 0) >= 50),
            "gpus_by_backend": by_backend,
        },
    }


def write_heartbeat(path, payload: dict) -> Path:
    """Write JSON atomically: temp file in the same directory, then rename."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp",
                                   dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)   # atomic on Windows and POSIX
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return target


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _print_fleet(fleet: dict) -> None:
    for node, probe in fleet.items():
        if not probe.get("reachable"):
            print(f"{node}: OFFLINE - {probe.get('error')}")
            continue
        gpus = probe.get("gpus") or []
        print(f"{node}: {probe.get('source')} ({len(gpus)} GPU)")
        for gpu in gpus:
            print(f"  [{gpu.get('id')}] {gpu.get('name')}  "
                  f"free {gpu.get('vram_free_gb')}/{gpu.get('vram_total_gb')} GiB  "
                  f"util {gpu.get('util_pct')}%")


def _print_ranking(job: dict, candidates: list) -> None:
    mode = "interactive" if job.get("interactive") else "batch"
    print(f"job: {job.get('vram_gb')} GiB, {mode}, prefer={job.get('prefer') or '-'}")
    if not candidates:
        print("  no candidate GPU (offline, insufficient VRAM or interactive cap)")
        return
    for place, cand in enumerate(candidates, 1):
        print(f"  {place}. {cand['node']} [{cand['id']}] {cand['name']}  "
              f"free {cand['vram_free_gb']} GiB, util {cand['util_pct']}%  "
              f"score {cand['score']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="print the fleet probe as JSON")
    parser.add_argument("--rank", action="store_true", help="rank devices for a job")
    parser.add_argument("--vram", type=float, default=None, help="job VRAM requirement in GiB")
    parser.add_argument("--prefer", default="",
                        help="comma-separated node preference, e.g. alonso,hzknight")
    parser.add_argument("--interactive", action="store_true",
                        help="user-facing job (stage viewer): shareable, idle GPUs first")
    parser.add_argument("--heartbeat", default=None, metavar="PATH",
                        help="atomically write live state JSON for HYDRA")
    parser.add_argument("--inventory", default=None,
                        help="override HYDRA gpu-inventory.json path")
    args = parser.parse_args(argv)

    if args.rank and args.vram is None:
        parser.error("--rank requires --vram")

    fleet = probe_fleet(args.inventory)

    if args.heartbeat:
        target = write_heartbeat(args.heartbeat, build_heartbeat(fleet))
        print(f"[gpu-scheduler] heartbeat -> {target}", file=sys.stderr)

    if args.rank:
        job = {"vram_gb": args.vram,
               "prefer": [p.strip() for p in args.prefer.split(",") if p.strip()],
               "interactive": args.interactive}
        candidates = rank_devices(job, fleet)
        if args.json:
            print(json.dumps({"job": job, "candidates": candidates}, indent=2))
        else:
            _print_ranking(job, candidates)
    elif args.json:
        print(json.dumps(fleet, indent=2))
    else:
        _print_fleet(fleet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
