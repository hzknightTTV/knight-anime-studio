"""KNIGHT Anime Studio - one CLI that drives the local 2D animation pipeline.

Stages: generate -> prep -> decompose -> rig -> register -> stage/QA.
Works on HZKNIGHT (RX 6700 XT, ROCm, CPU VAE decode) and ALONSO
(RTX 2060 12GB + RTX 4060 8GB, CUDA) over SSH.

Character manifests live in studio/<id>/character.json (small, tracked);
heavy artifacts live in outputs/studio/<id>/ (gitignored).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", Path(__file__).resolve().parent.parent))
FORGE = LAB / "forge-src"
FORGE_EXE = Path(os.environ.get("KNIGHT_FORGE_EXE", FORGE / "live2d-forge.exe"))
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
STUDIO = LAB / "studio"
OUT = LAB / "outputs" / "studio"
ALONSO = "1@100.70.231.35"
ALONSO_LAB = r"C:\Users\1\knight-anime-studio"
ALONSO_WORKER = ALONSO_LAB + r"\studio\_worker\jobs"


def find_ssh_tool(name: str) -> str:
    """Prefer explicit override or Git's OpenSSH tools (System32 ssh.exe 9.5 hangs before connect on HZKNIGHT)."""
    override = os.environ.get("KNIGHT_SSH_EXE" if name == "ssh" else "KNIGHT_SCP_EXE", "").strip()
    if override:
        return override
    git_tool = Path(r"C:\Program Files\Git\usr\bin") / (name + ".exe")
    return str(git_tool) if git_tool.exists() else name


SSH_EXE = find_ssh_tool("ssh")
SCP_EXE = find_ssh_tool("scp")
# Persistent decomposition worker (warm models across characters).
WORKER_JOBS = Path(os.environ.get("KNIGHT_DECOMPOSE_JOBS", str(OUT / "_worker" / "jobs")))

# Shared stage infrastructure (sibling modules live in scripts/).
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import asset_cache as ac  # noqa: E402
import gpu_scheduler as gs  # noqa: E402

# Content-addressed cache for stage outputs (outside the character dirs).
CACHE_ROOT = Path(os.environ.get("KNIGHT_ASSET_CACHE", str(LAB / "outputs" / ".asset-cache")))
# Bump these when a stage changes what it writes (asset_cache's documented contract).
DECOMPOSE_VERSION = "decompose-v1"
RIG_VERSION = "rig-v1"
# Measured peaks (HANDOFF-2026-12-19E section 4): full pass 10.34 GiB, head pass 6.83 GiB.
DECOMPOSE_VRAM_GB = 10.4
HEAD_PASS_VRAM_GB = 6.83
# Owner policy: the local RX 6700 XT is reserved for other work unless asked for.
RESERVED_LOCAL_NODE = "hzknight"

PROFILES = {
    "fast":     {"resolution": 512,  "steps": 8,  "head_steps": 4,  "depth_resolution": 512, "depth_steps": 1},
    "balanced": {"resolution": 1024, "steps": 18, "head_steps": 14, "depth_resolution": 512, "depth_steps": 1},
    "quality":  {"resolution": 1280, "steps": 30, "head_steps": 26, "depth_resolution": 768, "depth_steps": 1},
}

DEFAULT_PROMPTS = {
    "knight_operator": (
        "masterpiece, best quality, very aesthetic, absurdres, white background, simple background, "
        "full body, standing, whole body, head to toe, 1girl, solo, front view, looking at viewer, "
        "adult woman, mature female, beautiful detailed face, detailed eyes, long eyelashes, "
        "long black hair, red hair streak, heterochromia, blue eye, red eye, "
        "futuristic armor, mechanical armor, intricate armor details, shoulder armor, armored gauntlets, "
        "thigh armor, armored boots, red glowing accents, black and red armor, white armor plates, "
        "glossy metal, soft shading, detailed shading, cinematic lighting, professional illustration"
    ),
    "second_char": (
        "1boy, original character, masterpiece, best quality, absurdres, score_9, score_8_up, "
        "upper body, portrait, front facing, facing viewer, calm expression, "
        "short silver hair, amber eyes, teal flight jacket, orange scarf, "
        "clean lineart, cel shading, white background, simple background"
    ),
}


# ---------------------------------------------------------------- helpers
def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha256(path: Path, n: int = 10) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def manifest_path(cid: str) -> Path:
    return STUDIO / cid / "character.json"


def load_manifest(cid: str) -> dict:
    p = manifest_path(cid)
    if not p.exists():
        sys.exit(f"[studio] no manifest for '{cid}' - run: studio.py init {cid}")
    return json.loads(p.read_text(encoding="utf-8"))


def save_manifest(cid: str, m: dict) -> None:
    p = manifest_path(cid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")


def record(m: dict, stage: str, **info) -> None:
    m.setdefault("history", []).append({"stage": stage, "when": now(), **info})


def char_dir(cid: str) -> Path:
    d = OUT / cid
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(cmd: list, cwd: Path = LAB, env: dict | None = None, timeout: int | None = None) -> int:
    e = os.environ.copy()
    if env:
        e.update(env)
    print(f"[studio] $ {' '.join(str(c) for c in cmd)}", flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=str(cwd), env=e, timeout=timeout)


def ssh_reachable() -> bool:
    try:
        r = subprocess.run(
            [SSH_EXE, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO, "echo OK"],
            capture_output=True, text=True, timeout=30,
        )
        return "OK" in r.stdout
    except Exception:
        return False


def alonso_gpu_free() -> list:
    """[(index, name, free_mib, util)] on ALONSO or [] when unreachable."""
    try:
        r = subprocess.run(
            [SSH_EXE, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
             "nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv,noheader"],
            capture_output=True, text=True, timeout=30,
        )
        rows = []
        for line in r.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4 and parts[0].isdigit():
                rows.append((int(parts[0]), parts[1], int(parts[2].split()[0]), parts[3]))
        return rows
    except Exception:
        return []


def alonso_cuda_index(rows: list | None = None) -> str:
    """CUDA index of ALONSO's 12 GB decomposition card (RTX 2060), probed via torch.

    MEASURED 2026-12-20: on ALONSO, nvidia-smi index order and CUDA device
    order DISAGREE (nvidia-smi: 0=2060, 1=4060; torch/CUDA_VISIBLE_DEVICES:
    0=4060, 1=2060).  Resolving from nvidia-smi therefore selects the 8 GB
    4060 for a 10.4 GB job.  The only trustworthy probe is torch itself in
    ALONSO's env-cuda; fall back to the historically correct CUDA index 1.
    (The 2026-12-20 v5legacy failures were a missing head_layers.py on
    ALONSO, not the GPU index.)
    """
    try:
        probe = ("import torch,json;print('KNIGHT_CUDA_JSON '+json.dumps("
                 "[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))")
        r = subprocess.run([SSH_EXE, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
                            f"{ALONSO_LAB}\\env-cuda\\Scripts\\python.exe -c \"{probe}\""],
                           capture_output=True, text=True, timeout=180)
        for line in (r.stdout or "").splitlines():
            if line.startswith("KNIGHT_CUDA_JSON "):
                names = json.loads(line[len("KNIGHT_CUDA_JSON "):])
                for i, name in enumerate(names):
                    if "2060" in str(name):
                        return str(i)
                break
    except Exception:
        pass
    return "1"


def _ssh_script(script: str, timeout: int = 120) -> str:
    r = subprocess.run([SSH_EXE, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
                        "powershell -NoProfile -Command -"],
                       input=script, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")

def alonso_worker_alive(max_age: int = 150) -> bool:
    """Heartbeat age of the ALONSO persistent decomposition worker."""
    hb = ALONSO_WORKER.replace("\\", "/") + "/worker.heartbeat"
    out = _ssh_script(
        f"$h='{hb}'; if (Test-Path $h) {{ [int]((Get-Date) - (Get-Item $h).LastWriteTime).TotalSeconds }} else {{ -1 }}\n",
        timeout=30)
    ages = []
    for line in out.splitlines():
        try:
            ages.append(int(line.strip()))
        except ValueError:
            continue  # banners, errors, empty lines - not a heartbeat age
    if not ages:
        return False
    return 0 <= ages[-1] < max_age

ALONSO_WORKER_TASK = "KnightDecomposeWorker"


def alonso_worker_start() -> bool:
    """Start the persistent worker on ALONSO (RTX 2060, CUDA env) if not running.

    A Start-Process child of an SSH session is killed when the session closes
    (measured: the worker was gone minutes after a successful start), so the
    worker is launched through a scheduled task, which runs outside the SSH
    job object and survives the connection. Success is only reported once the
    worker heartbeat actually appears.
    """
    if alonso_worker_alive():
        return True
    jobdir = ALONSO_WORKER.replace("\\", "/")
    cmd_lines = [
        "@echo off",
        f"set KNIGHT_LAB_ROOT={ALONSO_LAB}",
        f"set CUDA_VISIBLE_DEVICES={alonso_cuda_index()}",  # RTX 2060 12GB, resolved live
        "set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "set PYTHONUNBUFFERED=1",
        f"cd /d {ALONSO_LAB}",
        (f"env-cuda\\Scripts\\python.exe scripts\\run_decompose.py --serve {ALONSO_WORKER} "
         "--idle-unload 900"),
    ]
    script = (
        f"$dir='{jobdir}'\n"
        "New-Item -ItemType Directory -Force -Path $dir | Out-Null\n"
        f"[IO.File]::WriteAllLines('$dir\\run-worker.cmd', @({','.join(repr(x) for x in cmd_lines)}))\n"
        f"$tr='cmd.exe /c \"$dir\\run-worker.cmd\" >> \"$dir\\worker.out.log\" 2>> \"$dir\\worker.err.log\"'\n"
        f"schtasks /Create /TN {ALONSO_WORKER_TASK} /TR $tr /SC ONCE /ST 23:59 /F | Out-Null\n"
        f"schtasks /Run /TN {ALONSO_WORKER_TASK} | Out-Null\n"
        "Write-Output STARTED\n"
    )
    out = _ssh_script(script, timeout=90)
    if "STARTED" not in out:
        return False
    time.sleep(10)  # let the worker write its first heartbeat
    return alonso_worker_alive()


def alonso_worker_stop() -> None:
    """Stop the scheduled worker task and its process (heartbeat pid)."""
    hb = ALONSO_WORKER.replace("\\", "/") + "/worker.heartbeat"
    script = (
        f"schtasks /End /TN {ALONSO_WORKER_TASK} 2>$null | Out-Null\n"
        f"schtasks /Delete /TN {ALONSO_WORKER_TASK} /F 2>$null | Out-Null\n"
        f"$h='{hb}'\n"
        "if (Test-Path $h) { $pid2 = (Get-Content $h).Split()[0]; if ($pid2) { taskkill /F /PID $pid2 2>$null | Out-Null } }\n"
        f"Remove-Item $h -Force -ErrorAction SilentlyContinue\n"
        "Write-Output STOPPED\n"
    )
    _ssh_script(script, timeout=60)

def _decompose_alonso_worker(cid: str, prof: dict, psd: bool) -> int:
    """Submit to the warm ALONSO worker, wait, pull the artifacts back."""
    import base64
    d = char_dir(cid)
    rdir = f"{ALONSO_LAB}/studio/{cid}"
    mk = (f"New-Item -ItemType Directory -Force -Path '{rdir}/in','{rdir}/out' | Out-Null\n"
          "Write-Output MK_OK\n")
    _ssh_script(mk)
    subprocess.run([SCP_EXE, "-q", str(d / "rgba.png"), f"{ALONSO}:{rdir}/in/{cid}.png"], timeout=300)
    jid = f"{cid}-{int(time.time())}"
    tokens = ["--input", f"{rdir}/in/{cid}.png", "--char-id", cid,
              "--out-full", f"{rdir}/out/full", "--out-head", f"{rdir}/out/head",
              "--resolution", prof["resolution"], "--steps", prof["steps"],
              "--head-steps", prof["head_steps"],
              "--depth-resolution", prof["depth_resolution"], "--depth-steps", prof["depth_steps"],
              "--metrics-out", f"{rdir}/out/metrics.json"]
    if psd:
        tokens.append("--psd")
    payload = json.dumps({"id": jid, "args": [str(t) for t in tokens], "min_vram_gb": 9.5})
    b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    write = (
        f"$b='{b64}'\n"
        "New-Item -ItemType Directory -Force -Path '" + ALONSO_WORKER.replace("\\", "/") + "' | Out-Null\n"
        f"$p='{ALONSO_WORKER.replace(chr(92), '/')}/{jid}.job.json.tmp'\n"
        "[IO.File]::WriteAllText($p, [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b)))\n"
        f"Move-Item -Force $p ('{ALONSO_WORKER.replace(chr(92), '/')}/{jid}.job.json')\n"
        "Write-Output JOB_OK\n"
    )
    out = _ssh_script(write, timeout=60)
    if "JOB_OK" not in out:
        print("[studio] could not submit job to ALONSO worker:", out[-300:], flush=True)
        return 1
    print(f"[studio] ALONSO worker job {jid} submitted", flush=True)
    deadline = time.time() + 7200
    res_path = f"{ALONSO_WORKER}/{jid}.result.json"
    while time.time() < deadline:
        time.sleep(15)
        check = (f"if (Test-Path '{res_path}') {{ Get-Content '{res_path}' -Raw }} else {{ 'PENDING' }}\n")
        out = _ssh_script(check, timeout=30).strip()
        if out and "PENDING" not in out:
            try:
                r = json.loads(out)
            except json.JSONDecodeError:
                continue
            print(f"[studio] ALONSO worker job {jid}: ok={r.get('ok')} {r.get('sec')}s {r.get('error', '')}", flush=True)
            if not r.get("ok"):
                return 1
            break
        if not alonso_worker_alive(600):
            print("[studio] ALONSO worker heartbeat lost", flush=True)
            return 1
    else:
        return 1
    for sub in ("full", "head"):
        target = d / sub
        if target.exists():
            shutil.rmtree(target)
        subprocess.run([SCP_EXE, "-q", "-r", f"{ALONSO}:{rdir}/out/{sub}", str(d)], timeout=900)
    subprocess.run([SCP_EXE, "-q", f"{ALONSO}:{rdir}/out/metrics.json", str(d / "metrics.json")], timeout=300)
    return 0


def worker_alive(max_age: float = 120.0) -> bool:
    hb = WORKER_JOBS / "worker.heartbeat"
    try:
        _, ts = hb.read_text(encoding="utf-8").split()
        return time.time() - float(ts) < max_age
    except (OSError, ValueError):
        return False


def _decompose_worker(cid: str, prof: dict, psd: bool) -> int:
    """Submit a decomposition job to the warm persistent worker and wait."""
    d = char_dir(cid)
    jid = f"{cid}-{int(time.time())}"
    tokens = ["--input", str(d / "rgba.png"), "--char-id", cid,
              "--out-full", str(d / "full"), "--out-head", str(d / "head"),
              "--resolution", prof["resolution"], "--steps", prof["steps"],
              "--head-steps", prof["head_steps"],
              "--depth-resolution", prof["depth_resolution"], "--depth-steps", prof["depth_steps"],
              "--metrics-out", str(d / "metrics.json")]
    if psd:
        tokens.append("--psd")
    WORKER_JOBS.mkdir(parents=True, exist_ok=True)
    jobp = WORKER_JOBS / f"{jid}.job.json"
    tmp = WORKER_JOBS / f"{jid}.job.json.tmp"
    tmp.write_text(json.dumps({"id": jid, "args": [str(t) for t in tokens],
                              "min_vram_gb": 9.5,
                              "env": {"KNIGHT_VAE_CPU_DECODE": "1"}}), encoding="utf-8")
    tmp.replace(jobp)
    print(f"[studio] worker job {jid} submitted ({WORKER_JOBS})", flush=True)
    res = WORKER_JOBS / f"{jid}.result.json"
    deadline = time.time() + 7200
    while time.time() < deadline:
        if res.exists():
            r = json.loads(res.read_text(encoding="utf-8"))
            print(f"[studio] worker job {jid}: ok={r.get('ok')} {r.get('sec')}s {r.get('error', '')}", flush=True)
            return 0 if r.get("ok") else 1
        if not worker_alive():
            print("[studio] worker heartbeat lost - job abandoned", flush=True)
            return 1
        time.sleep(2)
    return 1


# ---------------------------------------------------------------- device policy
def decompose_job(profile: str = "balanced") -> dict:
    """Job spec for rank_devices(): a full decomposition needs ~10.4 GiB."""
    return {"vram_gb": DECOMPOSE_VRAM_GB, "prefer": ["alonso"],
            "interactive": False, "kind": "decompose", "profile": profile}


def _candidate_policy_reject(cand: dict, job: dict) -> str | None:
    """Owner GPU policy on top of rank_devices(): reserved local card, VRAM fit."""
    node = str(cand.get("node") or "").lower()
    name = str(cand.get("name") or "").lower()
    if node == RESERVED_LOCAL_NODE and any(
            token in name for token in ("amd", "radeon", "6700", "rocm")):
        return "RX 6700 XT is reserved - use --device local explicitly"
    if node == "hzknight-cuda" and str(job.get("kind") or "") == "decompose":
        return "local RTX 2060 CUDA env has no Hunyuan3D decompose runtime wired; ALONSO RTX 2060 remains decompose lane"
    total = cand.get("vram_total_gb")
    required = float(job.get("vram_gb") or 0.0)
    if total is not None and float(total) < required:
        return f"{float(total):g} GiB card cannot host a {required:g} GiB job"
    return None


def choose_device(requested: str, job: dict | None = None,
                  fleet: dict | None = None) -> dict:
    """Resolve --device into a decision dict; never touches the GPU itself.

    'auto' ranks the live fleet through gpu_scheduler and then applies the
    owner policy: the local RX 6700 XT is never chosen for heavy work (only an
    explicit --device local may use it), and cards whose total VRAM cannot fit
    the job are rejected (RTX 4060 8 GB for a full decomposition).
    """
    requested = str(requested or "auto").strip().lower()
    decision = {"requested": requested, "device": requested, "node": None,
                "gpu": None, "reason": "--device given explicitly",
                "candidates": [], "rejected": []}
    if requested != "auto":
        return decision
    job = dict(job or decompose_job())
    fleet = gs.probe_fleet() if fleet is None else fleet
    for cand in gs.rank_devices(job, fleet):
        why = _candidate_policy_reject(cand, job)
        if why:
            decision["rejected"].append(dict(cand, policy=why))
        else:
            decision["candidates"].append(cand)
    if not decision["candidates"]:
        if decision["rejected"]:
            decision["reason"] = "every GPU that fits is excluded by policy"
        else:
            decision["reason"] = (f"no reachable GPU with {job.get('vram_gb')} GiB "
                                  "+ headroom free")
        decision["device"] = None
        return decision
    best = decision["candidates"][0]
    decision["node"] = str(best["node"]).lower()
    decision["gpu"] = best
    if decision["node"] == RESERVED_LOCAL_NODE:
        decision["device"] = "worker" if worker_alive() else "local"
    else:
        decision["device"] = decision["node"]
    decision["reason"] = (f"best ranked GPU {best['id']} ({best['name']}, "
                          f"{best['vram_free_gb']} GiB free)")
    return decision


def print_device_decision(decision: dict) -> None:
    print(f"[studio] device {decision['requested']} -> "
          f"{decision['device'] or 'NONE'}: {decision['reason']}", flush=True)
    for place, cand in enumerate(decision.get("candidates") or [], 1):
        print(f"  {place}. {cand['node']} [{cand['id']}] {cand['name']}  "
              f"free {cand['vram_free_gb']}/{cand['vram_total_gb']} GiB  "
              f"util {cand['util_pct']}%  score {cand['score']}", flush=True)
    for cand in decision.get("rejected") or []:
        print(f"  x  {cand['node']} [{cand['id']}] {cand['name']}: {cand['policy']}",
              flush=True)


def pick_device(requested: str) -> str:
    """Backward-compatible wrapper: resolve --device or exit on a policy veto."""
    decision = choose_device(requested)
    if decision["device"] is None:
        sys.exit(f"[studio] no allowed GPU: {decision['reason']} "
                 "(pass --device local to use the RX 6700 XT explicitly)")
    return decision["device"]


# ---------------------------------------------------------------- stage cache
def decompose_cache_key(d: Path, profile: str, psd: bool, structure_opt: bool = False,
                        parallel_head_gpu: int = -1) -> str:
    """Cache key for one decomposition: input bytes + profile + PSD + run shape."""
    return ac.cache_key(
        {"rgba.png": d / "rgba.png"},
        {"stage": "decompose", "profile": profile, "params": PROFILES[profile],
         "psd": bool(psd), "structure_opt": bool(structure_opt),
         "parallel_head_gpu": int(parallel_head_gpu), "script": DECOMPOSE_VERSION})


def rig_cache_key(d: Path, dec: dict, open_mouth: Path, no_hair_finish: bool,
                  no_open_mouth: bool = False) -> str:
    """Cache key for rigging: every layer file, open-mouth, rgba + rig config."""
    inputs = {"rgba.png": d / "rgba.png"}
    for label, field in (("full", "out_full"), ("head", "out_head")):
        base = Path(dec.get(field) or "")
        if not base.is_dir():
            continue
        for path in sorted(base.iterdir()):
            if path.is_file():
                inputs[f"{label}/{path.name}"] = path
    if open_mouth.exists():
        inputs["open_mouth.png"] = open_mouth
    return ac.cache_key(inputs, {"stage": "rig",
                                 "no_hair_finish": bool(no_hair_finish),
                                 "no_open_mouth": bool(no_open_mouth),
                                 "script": RIG_VERSION})


def _promote(staging: Path, mapping: dict) -> None:
    """Move staged cache entries into place, replacing stale stage outputs."""
    try:
        for name, target in mapping.items():
            src = staging / name
            if not src.exists():
                continue
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(target))
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _cache_store(key: str, entries: dict, payload: Path,
                 extra: dict | None = None) -> bool:
    """Copy stage outputs into ``payload`` and store them under ``key``."""
    missing = [name for name, src in entries.items() if not Path(src).exists()]
    if missing:
        print(f"[studio] cache: not stored, missing {', '.join(missing)}", flush=True)
        return False
    shutil.rmtree(payload, ignore_errors=True)
    try:
        payload.mkdir(parents=True)
        for name, src in entries.items():
            src = Path(src)
            target = payload / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, target)
            else:
                shutil.copy2(src, target)
        for name, value in (extra or {}).items():
            target = payload / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
        try:
            final = ac.put(CACHE_ROOT, key, payload)
            print(f"[studio] cache: stored {key[:12]} -> {final}", flush=True)
        except FileExistsError:
            print(f"[studio] cache: already stored {key[:12]}", flush=True)
        except (OSError, ValueError) as exc:
            print(f"[studio] cache: store failed: {exc}", flush=True)
            return False
        return True
    finally:
        shutil.rmtree(payload, ignore_errors=True)


def _is_cache_key(name: str) -> bool:
    return 4 <= len(name) <= 64 and all(ch in "0123456789abcdef" for ch in name)


def _entry_bytes(entry: Path) -> int:
    try:
        manifest = json.loads((entry / ac.MANIFEST_NAME).read_text(encoding="utf-8"))
        return sum(int(r.get("bytes", 0)) for r in manifest.get("files", []))
    except (OSError, ValueError, TypeError):
        return 0


def gc_cache(days: float) -> dict:
    """Delete cache entries (and quarantined dirs) older than ``days`` days."""
    root = Path(CACHE_ROOT)
    cutoff = time.time() - float(days) * 86400.0
    removed = {"entries": 0, "corrupt": 0, "bytes": 0}
    if not root.is_dir():
        return removed
    for prefix in sorted(p for p in root.iterdir() if p.is_dir()):
        for entry in sorted(p for p in prefix.iterdir() if p.is_dir()):
            manifest = entry / ac.MANIFEST_NAME
            if _is_cache_key(entry.name) and manifest.is_file():
                try:
                    created = json.loads(manifest.read_text(encoding="utf-8"))["created"]
                    ts = datetime.fromisoformat(created).timestamp()
                except (OSError, ValueError, KeyError, TypeError):
                    try:
                        ts = entry.stat().st_mtime
                    except OSError:
                        continue  # deleted by another process while scanning
                if ts >= cutoff:
                    continue
                size = _entry_bytes(entry)
                shutil.rmtree(entry, ignore_errors=True)
                if not entry.exists():
                    removed["entries"] += 1
                    removed["bytes"] += size
            elif ".corrupt-" in entry.name:
                try:
                    stale = entry.stat().st_mtime < cutoff
                except OSError:
                    continue
                if stale:
                    shutil.rmtree(entry, ignore_errors=True)
                    if not entry.exists():
                        removed["corrupt"] += 1
    return removed


def cmd_cache(args) -> None:
    if args.gc_days is not None:
        removed = gc_cache(args.gc_days)
        print(f"[studio] cache gc: removed {removed['entries']} entries, "
              f"{removed['corrupt']} quarantined, {removed['bytes']} bytes", flush=True)
    if args.status or args.gc_days is None:
        stats = ac.status(CACHE_ROOT)
        observed = stats["hits"] + stats["misses"]
        rate = f"{stats['hit_rate'] * 100:.1f}%" if observed else "n/a"
        print(f"[studio] cache root: {stats['root']}")
        print(f"  entries: {stats['entries']}  quarantined: {stats['corrupt_entries']}  "
              f"bytes: {stats['total_bytes']}")
        print(f"  hits: {stats['hits']}  misses: {stats['misses']}  hit rate: {rate}")


# ---------------------------------------------------------------- commands
def cmd_doctor(args) -> None:
    print("== KNIGHT Anime Studio doctor ==")
    print(f"lab root     : {LAB}")
    print(f"forge exe    : {FORGE_EXE} ({'OK' if FORGE_EXE.exists() else 'MISSING'})")
    print(f"venv python  : {VENV_PY} ({'OK' if VENV_PY.exists() else 'MISSING'})")
    if VENV_PY.exists():
        r = subprocess.run([str(VENV_PY), "-c",
                            "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"],
                           capture_output=True, text=True)
        print(f"local torch  : {r.stdout.strip() or r.stderr.strip()}")
    hf = Path(os.environ.get("HF_HOME", r"G:\LocalLLM\huggingface-cache"))
    print(f"HF cache     : {hf}")
    if hf.exists():
        for name in ("models--layerdifforg--seethroughv0.0.2_layerdiff3d",
                     "models--cagliostrolab--animagine-xl-4.0",
                     "models--madebyollin--sdxl-vae-fp16-fix"):
            print(f"  {'cached ' if (hf / 'hub' / name).exists() else 'missing'} {name}")
    print(f"ALONSO       : {'reachable' if ssh_reachable() else 'unreachable'}")
    for idx, name, free, util in alonso_gpu_free():
        print(f"  GPU {idx} {name}: {free} MiB free, util {util}")


def cmd_init(args) -> None:
    cid = args.id
    m = load_manifest(cid) if manifest_path(cid).exists() else {
        "schema": "knight_anime_studio/1", "id": cid, "title": args.title or cid,
        "created": now(), "prompt": DEFAULT_PROMPTS.get(cid, args.prompt or ""),
        "negative_prompt": "", "seed": 42,
        "art": {}, "prep": {}, "decompose": {}, "rig": {}, "stage": {},
    }
    if args.title:
        m["title"] = args.title
    if args.prompt:
        m["prompt"] = args.prompt
    if getattr(args, "art", ""):
        src = Path(args.art)
        if not src.exists():
            sys.exit(f"[studio] art not found: {src}")
        dst = char_dir(cid) / "art.png"
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        m["art"] = {"file": str(dst), "source": "external-import", "origin": str(args.art),
                    "sha256": sha256(dst)}
        record(m, "init", art=str(dst), origin=str(args.art))
    save_manifest(cid, m)
    print(f"[studio] manifest: {manifest_path(cid)}")


def cmd_generate(args) -> None:
    m = load_manifest(args.id)
    if not m.get("prompt"):
        sys.exit("[studio] manifest has no prompt")
    out = char_dir(args.id) / "art.png"
    g = m.get("gen") or {}
    if out.exists() and not args.force:
        print(f"[studio] art exists: {out} (use --force to regenerate)")
    else:
        cmd = [VENV_PY, LAB / "scripts" / "gen_characters.py",
               "--prompt", m["prompt"], "--negative", m.get("negative_prompt", ""),
               "--out", out, "--seed", m.get("seed", 42),
               "--model", g.get("model", "cagliostrolab/animagine-xl-4.0"),
               "--steps", g.get("steps", 30), "--cfg", g.get("cfg", 5.5),
               "--scheduler", g.get("scheduler", "dpmpp_2m_karras")]
        if g.get("hires"):
            cmd += ["--hires", g["hires"], "--hires-denoise", g.get("hires_denoise", 0.4)]
        if g.get("lora"):
            cmd += ["--lora", g["lora"], "--lora-scale", g.get("lora_scale", 0.8)]
        if g.get("decode"):
            cmd += ["--decode", g["decode"]]
        if g.get("width"):
            cmd += ["--width", g["width"], "--height", g.get("height", 1024)]
        rc = run(cmd, env={"KNIGHT_VAE_CPU_DECODE": "1"})
        if rc != 0:
            sys.exit(f"[studio] generate failed rc={rc}")
    m["art"] = {"file": str(out), "sha256": sha256(out), "seed": m.get("seed", 42),
                "model": g.get("model", "cagliostrolab/animagine-xl-4.0"),
                "hires": g.get("hires", 0)}
    # reject cropped characters before any expensive decomposition/rigging
    rep = char_dir(args.id) / "composition.json"
    expect = m.get("composition", "full-body")
    rc = run([VENV_PY, LAB / "scripts" / "validate_composition.py", "--input", out,
              "--expect", expect, "--out-json", rep])
    if rc != 0 and not args.allow_cropped:
        save_manifest(args.id, m)
        sys.exit("[studio] composition validation FAILED (cropped character) - see " + str(rep)
                 + " (use --allow-cropped to override)")
    m["art"]["composition_ok"] = rc == 0
    record(m, "generate", file=str(out))
    save_manifest(args.id, m)
    print(f"[studio] art -> {out}")


def cmd_prep(args) -> None:
    m = load_manifest(args.id)
    art = Path(m["art"]["file"])
    out = char_dir(args.id) / "rgba.png"
    rc = run([FORGE_EXE, "prep", art, "-o", out, "--vlm", "off",
              "--out-json", char_dir(args.id) / "prep.json"])
    if rc != 0:
        sys.exit(f"[studio] prep failed rc={rc}")
    m["prep"] = {"file": str(out), "sha256": sha256(out)}
    record(m, "prep", file=str(out))
    save_manifest(args.id, m)
    print(f"[studio] rgba -> {out}")


def _decompose_local(cid: str, prof: dict, psd: bool) -> int:
    d = char_dir(cid)
    cmd = [VENV_PY, LAB / "scripts" / "run_decompose.py",
           "--input", d / "rgba.png", "--char-id", cid,
           "--out-full", d / "full", "--out-head", d / "head",
           "--resolution", prof["resolution"], "--steps", prof["steps"],
           "--head-steps", prof["head_steps"],
           "--depth-resolution", prof["depth_resolution"], "--depth-steps", prof["depth_steps"],
           "--metrics-out", d / "metrics.json"]
    if psd:
        cmd.append("--psd")
    return run(cmd, env={"KNIGHT_VAE_CPU_DECODE": "1"})


def _decompose_alonso(cid: str, prof: dict, psd: bool, structure_opt: bool = False,
                      parallel_head_gpu: int = -1, head_group_offload: bool = False,
                      head_resolution: int = 0) -> int:
    """Copy the input to ALONSO, run the harness there on CUDA, pull results back."""
    d = char_dir(cid)
    rdir = f"{ALONSO_LAB}/studio/{cid}".replace("\\", "/")
    mk = (f"New-Item -ItemType Directory -Force -Path '{rdir}/in','{rdir}/out' | Out-Null\n"
          "Write-Output MK_OK\n")
    subprocess.run([SSH_EXE, ALONSO, "powershell -NoProfile -Command -"],
                   input=mk, capture_output=True, text=True, timeout=120)
    for _dep in ("run_decompose.py", "head_layers.py"):
        subprocess.run([SCP_EXE, "-q", str(LAB / "scripts" / _dep),
                        f"{ALONSO}:{ALONSO_LAB}/scripts/{_dep}"], timeout=300)
    subprocess.run([SCP_EXE, "-q", str(d / "rgba.png"), f"{ALONSO}:{rdir}/in/{cid}.png"], timeout=300)
    ps_flag = " --psd" if psd else ""
    extra = ""
    if structure_opt:
        extra += " --structure-opt"
    if parallel_head_gpu >= 0:
        extra += f" --parallel-head-gpu {parallel_head_gpu}"
    if head_group_offload:
        extra += " --head-group-offload"
    if head_resolution:
        extra += f" --head-resolution {head_resolution}"
    script = f"""
$ErrorActionPreference='Continue'
Set-Location {ALONSO_LAB}
$env:KNIGHT_LAB_ROOT='{ALONSO_LAB}'
$env:CUDA_VISIBLE_DEVICES='{alonso_cuda_index()}'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
$env:PYTHONUNBUFFERED='1'
& env-cuda\\Scripts\\python.exe scripts\\run_decompose.py --input {rdir}/in/{cid}.png --char-id {cid} --out-full {rdir}/out/full --out-head {rdir}/out/head --resolution {prof['resolution']} --steps {prof['steps']} --head-steps {prof['head_steps']} --depth-resolution {prof['depth_resolution']} --depth-steps {prof['depth_steps']} --group-offload --metrics-out {rdir}/out/metrics.json{ps_flag}{extra}
Write-Output "REMOTE_EXIT=$LASTEXITCODE"
"""
    r = subprocess.run([SSH_EXE, ALONSO, "powershell -NoProfile -Command -"],
                       input=script, capture_output=True, text=True, timeout=7200)
    tail = "\n".join((r.stdout or "").splitlines()[-15:])
    print(tail, flush=True)
    if "REMOTE_EXIT=0" not in (r.stdout or ""):
        return 1
    # pull artifacts back (scp -r nests into an existing dir, so clear first)
    for sub in ("full", "head"):
        target = d / sub
        if target.exists():
            shutil.rmtree(target)
        subprocess.run([SCP_EXE, "-q", "-r", f"{ALONSO}:{rdir}/out/{sub}", str(d)], timeout=900)
    subprocess.run([SCP_EXE, "-q", f"{ALONSO}:{rdir}/out/metrics.json", str(d / "metrics.json")], timeout=300)
    return 0


def cmd_decompose(args) -> None:
    m = load_manifest(args.id)
    prof = PROFILES[args.profile]
    decision = choose_device(args.device, decompose_job(args.profile))
    if getattr(args, "verbose", False) or getattr(args, "dry_run", False):
        print_device_decision(decision)
    if getattr(args, "dry_run", False):
        return
    if decision["device"] is None:
        sys.exit(f"[studio] no allowed GPU: {decision['reason']} "
                 "(pass --device local to use the RX 6700 XT explicitly)")
    device = decision["device"]
    d = char_dir(args.id)
    if not (d / "rgba.png").exists():
        sys.exit("[studio] missing rgba.png - run prep first")
    print(f"[studio] decompose {args.id} profile={args.profile} device={device}", flush=True)
    cache_state = "off"
    key = None
    if not getattr(args, "no_cache", False):
        key = decompose_cache_key(d, args.profile, args.psd,
                                  getattr(args, "structure_opt", False),
                                  getattr(args, "parallel_head_gpu", -1))
        staging = d / ".restore-decompose"
        shutil.rmtree(staging, ignore_errors=True)  # only our own transient dir
        if ac.get(CACHE_ROOT, key, staging):
            _promote(staging, {"full": d / "full", "head": d / "head",
                               "metrics.json": d / "metrics.json"})
            cache_state = "hit"
            print(f"[studio] cache hit {key[:12]} - skipped decomposition", flush=True)
        else:
            cache_state = "miss"
    if cache_state != "hit":
        rc = (_decompose_alonso(args.id, prof, args.psd,
                                structure_opt=getattr(args, "structure_opt", False),
                                parallel_head_gpu=getattr(args, "parallel_head_gpu", -1),
                                head_group_offload=getattr(args, "head_group_offload", False),
                                head_resolution=getattr(args, "head_resolution", 0))
              if device == "alonso"
              else _decompose_worker(args.id, prof, args.psd) if device == "worker"
              else _decompose_local(args.id, prof, args.psd))
        if rc != 0:
            sys.exit(f"[studio] decompose failed rc={rc}")
        if key:
            _cache_store(key, {"full": d / "full", "head": d / "head",
                               "metrics.json": d / "metrics.json"},
                         d / ".cache-payload")
    metrics = {}
    mp = d / "metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text(encoding="utf-8"))
    m["decompose"] = {"profile": args.profile, "device": device, "when": now(),
                      "out_full": str(d / "full" / args.id), "out_head": str(d / "head" / args.id),
                      "psd": str(d / "full" / f"{args.id}.psd") if args.psd else "",
                      "total_sec": metrics.get("total_sec"), "layers": len(metrics.get("full_layers", [])),
                      "structure_opt": bool(getattr(args, "structure_opt", False)),
                      "cache": cache_state}
    record(m, "decompose", profile=args.profile, device=device,
           total_sec=metrics.get("total_sec"), cache=cache_state,
           structure_opt=bool(getattr(args, "structure_opt", False)))
    save_manifest(args.id, m)
    print(f"[studio] decomposed: {m['decompose']}")


def cmd_open_mouth(args) -> None:
    m = load_manifest(args.id)
    dec = m.get("decompose") or {}
    if not dec.get("out_full"):
        sys.exit("[studio] decompose first")
    d = char_dir(args.id)
    rc = run([VENV_PY, LAB / "scripts" / "make_open_mouth.py",
              "--art", d / "rgba.png", "--layers", dec["out_full"],
              "--out", d / "open_mouth.png"])
    if rc != 0:
        sys.exit(f"[studio] open-mouth failed rc={rc}")
    record(m, "open_mouth")
    save_manifest(args.id, m)


def cmd_voice(args) -> None:
    m = load_manifest(args.id)
    rc = run([VENV_PY, LAB / "scripts" / "stage_voice.py",
              "--id", args.id, "--text", args.text, "--lang", args.lang])
    if rc != 0:
        sys.exit(f"[studio] voice failed rc={rc}")
    record(m, "voice", lang=args.lang)
    save_manifest(args.id, m)


def cmd_rig(args) -> None:
    m = load_manifest(args.id)
    dec = m.get("decompose") or {}
    if not dec.get("out_full"):
        sys.exit("[studio] decompose first")
    d = char_dir(args.id)
    k2d = d / f"{args.id}.k2d"
    work = d / "forge_work"
    open_mouth = d / "open_mouth.png"
    psd = work / f"{args.id}.psd"
    cache_state = "off"
    key = None
    verify_ok = True
    if not getattr(args, "no_cache", False):
        key = rig_cache_key(d, dec, open_mouth, getattr(args, "no_hair_finish", False))
        staging = d / ".restore-rig"
        shutil.rmtree(staging, ignore_errors=True)  # only our own transient dir
        if ac.get(CACHE_ROOT, key, staging):
            meta = staging / "rig.json"
            if meta.exists():
                try:
                    verify_ok = bool(json.loads(meta.read_text(encoding="utf-8")).get("strict_verify"))
                except (OSError, ValueError):
                    pass
            _promote(staging, {f"forge_work/{args.id}.psd": psd,
                               f"{args.id}.k2d": k2d})
            cache_state = "hit"
            print(f"[studio] cache hit {key[:12]} - skipped Forge", flush=True)
        else:
            cache_state = "miss"
    if cache_state != "hit":
        # never pack a stale assembly: if the PSD predates its newest input, move it aside
        if psd.exists():
            inputs = [open_mouth, d / "rgba.png"]
            if dec.get("out_full"):
                inputs += list(Path(dec["out_full"]).glob("*.png"))
            newest = max((p.stat().st_mtime for p in inputs if p.exists()), default=0)
            if psd.stat().st_mtime < newest:
                stale = psd.with_suffix(".psd.stale")
                psd.replace(stale)
                print(f"[studio] stale assembly moved aside -> {stale} (rebuilding)", flush=True)
        cmd = [FORGE_EXE, "run", d / "rgba.png", "-o", k2d,
               "--backend", "seethrough", "--skip-prep",
               "--seethrough-dir", dec["out_full"],
               "--work-dir", work, "--vlm", "off"]
        if dec.get("out_head") and Path(dec["out_head"]).exists():
            cmd += ["--seethrough-head-dir", dec["out_head"]]
        if open_mouth.exists() and not getattr(args, "no_open_mouth", False):
            cmd += ["--open-mouth", open_mouth]
        if getattr(args, "no_hair_finish", False):
            cmd += ["--no-hair-finish"]
        rc = run(cmd)
        verify_ok = rc == 0
        if rc != 0:
            # Strict visual gates need a VLM (hosted - excluded in this lab). The
            # assembly PSD is still valid; pack it directly via the split path.
            if psd.exists():
                print(f"[studio] verify gates failed; packing assembled PSD directly: {psd}", flush=True)
                rc = run([FORGE_EXE, "build", psd, "-o", k2d, "--orig", d / "rgba.png", "--quality", "94"])
            if rc != 0:
                sys.exit(f"[studio] rig failed rc={rc}")
        # post-build data guard: the PSD assembly can drop the closed-mouth layer,
        # which collapses curves.mouth to the canvas center (features anchored there
        # fly off the face on rotation). Repair from the measured lip crease.
        run([VENV_PY, LAB / "scripts" / "k2d_bundle.py", k2d, "--fix-mouth"])
        if key:
            _cache_store(key, {f"forge_work/{args.id}.psd": psd, f"{args.id}.k2d": k2d},
                         d / ".cache-payload",
                         extra={"rig.json": {"strict_verify": verify_ok}})
    prev_sha = (m.get("rig") or {}).get("sha256")
    m["rig"] = {"k2d": str(k2d), "sha256": sha256(k2d), "when": now(),
                "psd": str(psd), "strict_verify": verify_ok, "cache": cache_state}
    # Identical-sha guard: the V3/V4/V5 sessions repeatedly found that a
    # "successful" rebuild can ship the previous bundle when a changed input
    # never reaches the assembly. A rebuild whose inputs changed must not
    # reproduce the old sha silently.
    if cache_state != "hit" and prev_sha and m["rig"]["sha256"] == prev_sha:
        print(f"[studio] WARNING: k2d sha unchanged ({prev_sha}) after a rebuild - "
              "a changed input may not have reached the bundle; verify the PSD and layers "
              "before shipping (see reports/ITERATIONS.md identical-sha lesson)", flush=True)
        m["rig"]["identical_sha_warning"] = True
    # Visual gate (hybrid engine era): measure the rest composite against the
    # V3-derived floors so a defective rig is recorded loudly at build time,
    # not discovered weeks later.  Warn by default; --visual-gate fails hard.
    visual_problems = []
    try:
        import visual_regression as _vr
        _doc = _vr.load_baselines()
        _cur = _vr.character_metrics(args.id)
        if _cur:
            _base = (_doc.get("characters") or {}).get(args.id)
            _eff = _base if (_base and _base.get("status") != "defective") else None
            visual_problems = _vr.compare(_cur, _eff, floors=_doc.get("floors"))
            m["rig"]["visual"] = {**_cur, "problems": visual_problems}
            print(f"[studio] visual: iou={_cur['iou']:.4f} "
                  f"face mae={_cur['regions']['face']['mae']:.1f} "
                  f"legs cov={_cur['regions']['legs']['coverage']:.3f} "
                  f"{'GATE FAIL ' + str(visual_problems) if visual_problems else 'gate PASS'}",
                  flush=True)
    except Exception as exc:  # measurement must never break a good rig
        print(f"[studio] visual gate skipped: {exc}", flush=True)
    record(m, "rig", k2d=str(k2d), sha256=m["rig"]["sha256"], cache=cache_state,
           identical_sha=bool(m["rig"].get("identical_sha_warning")),
           visual_problems=visual_problems)
    save_manifest(args.id, m)
    print(f"[studio] rig -> {k2d}")
    if getattr(args, "visual_gate", False) and visual_problems:
        sys.exit(f"[studio] rig visual gate FAILED: {visual_problems}")


def cmd_register(args) -> None:
    m = load_manifest(args.id)
    k2d = (m.get("rig") or {}).get("k2d")
    if not k2d or not Path(k2d).exists():
        sys.exit("[studio] no rigged .k2d - run rig first")
    rc = run([VENV_PY, LAB / "scripts" / "register_stage_char.py",
              "--k2d", k2d, "--id", args.id, "--label", m.get("title", args.id)])
    if rc != 0:
        sys.exit(f"[studio] register failed rc={rc}")
    # The running stage server serves pages_dist/, NOT stage/: without a sync
    # it keeps serving the previous bundle byte-for-byte (measured 2026-12-20:
    # live V4/V5 still showed the old defects after promotion because
    # pages_dist still held the pre-hybrid bundles).  Sync on every register.
    run([FORGE_EXE, "site", "sync"], cwd=FORGE)
    m.setdefault("stage", {})["registered"] = True
    m["stage"]["when"] = now()
    record(m, "register")
    save_manifest(args.id, m)


def cmd_worker(args) -> None:
    hb = WORKER_JOBS / "worker.heartbeat"
    if args.stop:
        try:
            pid = int(hb.read_text(encoding="utf-8").split()[0])
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            print(f"[studio] worker {pid} stopped")
        except (OSError, ValueError):
            print("[studio] no worker heartbeat")
        hb.unlink(missing_ok=True)
        return
    if args.start:
        if worker_alive():
            print("[studio] worker already running")
            return
        WORKER_JOBS.mkdir(parents=True, exist_ok=True)
        logp = WORKER_JOBS / "worker.out.log"
        env = os.environ.copy()
        env.setdefault("KNIGHT_VAE_CPU_DECODE", "1")
        flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
        with open(logp, "ab") as log:
            p = subprocess.Popen([str(VENV_PY), str(LAB / "scripts" / "run_decompose.py"),
                                  "--serve", str(WORKER_JOBS), "--idle-unload", str(args.idle_unload)],
                                 cwd=str(LAB), env=env, stdout=log, stderr=log, creationflags=flags)
        print(f"[studio] worker started pid={p.pid} log={logp}")
        return
    if worker_alive():
        pid, ts = hb.read_text(encoding="utf-8").split()
        print(f"[studio] worker ALIVE pid={pid} heartbeat {round(time.time() - float(ts), 1)}s ago")
    else:
        print("[studio] worker not running")
    if WORKER_JOBS.exists():
        for j in sorted(WORKER_JOBS.glob("*.job.json")):
            print("  pending", j.name)
        for r in sorted(WORKER_JOBS.glob("*.result.json"))[-5:]:
            try:
                print("  recent ", r.name, "ok=" + str(json.loads(r.read_text(encoding="utf-8")).get("ok")))
            except (OSError, json.JSONDecodeError):
                pass


def cmd_serve(args) -> None:
    # site commands resolve stage/, pages_dist/ and scripts/ against the cwd
    run([FORGE_EXE, "site", "sync"], cwd=FORGE)
    run([FORGE_EXE, "site", "serve", str(args.port)], cwd=FORGE)


def cmd_qa(args) -> None:
    rc = run([FORGE_EXE, "site", "qa"], cwd=FORGE)
    sys.exit(rc)


def cmd_repair(args) -> None:
    m = load_manifest(args.id)
    dec = m.get("decompose") or {}
    if not dec.get("out_full"):
        sys.exit("[studio] decompose first")
    src = char_dir(args.id) / "rgba.png"
    cmd = [VENV_PY, LAB / "scripts" / "repair_layers.py", "--source", src, "--full", dec["out_full"]]
    clip = [VENV_PY, LAB / "scripts" / "clip_layers_to_source.py", "--source", src, "--full", dec["out_full"]]
    if dec.get("out_head") and Path(dec["out_head"]).exists():
        cmd += ["--head", dec["out_head"]]
        clip += ["--head", dec["out_head"]]
    if args.dry_run:
        cmd.append("--dry-run")
        clip.append("--dry-run")
    rc = run(cmd)
    if rc != 0:
        sys.exit(f"[studio] repair (recolor) failed rc={rc}")
    rc = run(clip)
    if rc != 0:
        sys.exit(f"[studio] repair (clip/dehalo) failed rc={rc}")
    record(m, "repair")
    save_manifest(args.id, m)


def cmd_compare(args) -> None:
    m = load_manifest(args.id)
    d = char_dir(args.id)
    dec = m.get("decompose") or {}
    if not Path(m["art"]["file"]).exists():
        sys.exit("[studio] no art yet")
    rc = run([VENV_PY, LAB / "scripts" / "compare_stages.py", "--id", args.id,
              "--out", d / "compare" / "stages_sheet.png"])
    if rc != 0:
        sys.exit(f"[studio] compare failed rc={rc}")
    if dec.get("out_full"):
        rc = run([VENV_PY, LAB / "scripts" / "fidelity_composite.py", "--source", d / "rgba.png",
                  "--layers", dec["out_full"], "--out", d / "compare" / "fidelity.png",
                  "--crop", "0.35", "0.02", "0.65", "0.22"])
        if rc != 0:
            sys.exit(f"[studio] fidelity composite failed rc={rc}")
    record(m, "compare")
    save_manifest(args.id, m)


def cmd_hybrid(args) -> None:
    """Adaptive hybrid component engine: delegate to scripts/hybrid_engine.py."""
    load_manifest(args.id)
    cmd = [sys.executable, str(LAB / "scripts" / "hybrid_engine.py"), "--id", args.id]
    if getattr(args, "stage", False):
        cmd.append("--stage")
    if getattr(args, "apply", False):
        cmd.append("--apply")
    for xc in getattr(args, "candidate_char", []) or []:
        cmd += ["--candidate-char", xc]
    if getattr(args, "gpu_refine", False):
        cmd.append("--gpu-refine")
        cmd += ["--provider", getattr(args, "provider", "mock")]
    rc = run(cmd)
    # record the attempt (report details live next to the character artifacts)
    m = load_manifest(args.id)
    record(m, "hybrid", rc=rc, apply=bool(getattr(args, "apply", False)),
           candidates=list(getattr(args, "candidate_char", []) or []))
    save_manifest(args.id, m)
    if rc != 0:
        sys.exit(f"[studio] hybrid failed rc={rc}")


def cmd_validate(args) -> None:
    img = Path(args.image) if args.image else Path(load_manifest(args.id)["art"]["file"])
    rep = char_dir(args.id) / "composition.json"
    rc = run([VENV_PY, LAB / "scripts" / "validate_composition.py", "--input", img,
              "--expect", args.expect, "--out-json", rep])
    sys.exit(rc)


def cmd_status(args) -> None:
    if not STUDIO.exists():
        print("[studio] no characters yet")
        return
    print(f"{'id':18} {'art':4} {'prep':5} {'decomp':7} {'rig':4} {'stage':6} title")
    for p in sorted(STUDIO.glob("*/character.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        print(f"{m['id']:18} {'Y' if m.get('art') else '-':4} {'Y' if m.get('prep') else '-':5} "
              f"{'Y' if m.get('decompose') else '-':7} {'Y' if m.get('rig') else '-':4} "
              f"{'Y' if (m.get('stage') or {}).get('registered') else '-':6} {m.get('title','')}")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(prog="studio", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("doctor"); p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("init"); p.add_argument("id"); p.add_argument("--title", default="")
    p.add_argument("--prompt", default="")
    p.add_argument("--art", default="", help="import an existing artwork file as outputs/studio/<id>/art.png")
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("generate"); p.add_argument("id"); p.add_argument("--force", action="store_true")
    p.add_argument("--allow-cropped", action="store_true")
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("prep"); p.add_argument("id"); p.set_defaults(fn=cmd_prep)
    p = sub.add_parser("decompose"); p.add_argument("id")
    p.add_argument("--profile", choices=list(PROFILES), default="balanced")
    p.add_argument("--device", choices=["auto", "local", "alonso", "worker"], default="auto")
    p.add_argument("--psd", action="store_true")
    p.add_argument("--dry-run", action="store_true",
                   help="print the device ranking decision and exit")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="print the device ranking decision")
    p.add_argument("--no-cache", action="store_true",
                   help="bypass the content-addressed stage cache")
    p.add_argument("--structure-opt", action="store_true",
                   help="skip the redundant UNet group in each pass (measured 1.73x on ALONSO)")
    p.add_argument("--parallel-head-gpu", type=int, default=-1,
                   help="run the head pass concurrently on this CUDA device index of ALONSO "
                        "(implies structure-opt; 0 = RTX 4060, 1 = RTX 2060)")
    p.add_argument("--head-group-offload", action="store_true",
                   help="group offload for the parallel head pass (fits the 8 GB RTX 4060)")
    p.add_argument("--head-resolution", type=int, default=0,
                   help="head inference resolution (0 = same as --resolution, 768 for the 4060)")
    p.set_defaults(fn=cmd_decompose)
    p = sub.add_parser("worker"); p.add_argument("--start", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--idle-unload", type=int, default=240); p.set_defaults(fn=cmd_worker)
    p = sub.add_parser("rig"); p.add_argument("id")
    p.add_argument("--no-hair-finish", action="store_true")
    p.add_argument("--no-open-mouth", action="store_true",
                   help="skip the open-mouth guide (mouth stage refuses some characters)")
    p.add_argument("--no-cache", action="store_true",
                   help="bypass the content-addressed stage cache")
    p.add_argument("--visual-gate", action="store_true",
                   help="fail the rig when rest-composite metrics breach the V3 floors")
    p.set_defaults(fn=cmd_rig)
    p = sub.add_parser("hybrid", help="adaptive hybrid component engine (per-component technique selection)")
    p.add_argument("id")
    p.add_argument("--stage", action="store_true", help="build a staging rig and gate it")
    p.add_argument("--apply", action="store_true", help="promote winning components in place if the gate passes")
    p.add_argument("--candidate-char", action="append", default=[],
                   help="extra character id whose layers join candidacy (e.g. ALONSO legacy clone)")
    p.add_argument("--gpu-refine", action="store_true")
    p.add_argument("--provider", default="mock", choices=["mock", "alonso", "comfyui"])
    p.set_defaults(fn=cmd_hybrid)
    p = sub.add_parser("open-mouth"); p.add_argument("id"); p.set_defaults(fn=cmd_open_mouth)
    p = sub.add_parser("voice"); p.add_argument("id"); p.add_argument("--text", required=True)
    p.add_argument("--lang", default="zh", choices=["zh", "en"]); p.set_defaults(fn=cmd_voice)
    p = sub.add_parser("register"); p.add_argument("id"); p.set_defaults(fn=cmd_register)
    p = sub.add_parser("serve"); p.add_argument("--port", type=int, default=8798); p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("qa"); p.set_defaults(fn=cmd_qa)
    p = sub.add_parser("validate"); p.add_argument("id"); p.add_argument("--image", default="")
    p.add_argument("--expect", choices=["any", "full-body"], default="full-body")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("repair"); p.add_argument("id"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_repair)
    p = sub.add_parser("compare"); p.add_argument("id"); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("cache", help="inspect or garbage-collect the stage cache")
    p.add_argument("--status", action="store_true",
                   help="show entries, size and hit rate (default)")
    p.add_argument("--gc-days", type=float, default=None, metavar="N",
                   help="delete entries and quarantined dirs older than N days")
    p.set_defaults(fn=cmd_cache)
    p = sub.add_parser("status"); p.set_defaults(fn=cmd_status)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
