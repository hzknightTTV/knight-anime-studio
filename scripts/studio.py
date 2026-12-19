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
from pathlib import Path

LAB = Path(os.environ.get("KNIGHT_LAB_ROOT", Path(__file__).resolve().parent.parent))
FORGE = LAB / "forge-src"
FORGE_EXE = FORGE / "live2d-forge.exe"
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
STUDIO = LAB / "studio"
OUT = LAB / "outputs" / "studio"
ALONSO = "1@100.70.231.35"
ALONSO_LAB = r"C:\Users\1\knight-anime-studio"
ALONSO_WORKER = ALONSO_LAB + r"\studio\_worker\jobs"
# Persistent decomposition worker (warm models across characters).
WORKER_JOBS = Path(os.environ.get("KNIGHT_DECOMPOSE_JOBS", str(OUT / "_worker" / "jobs")))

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
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO, "echo OK"],
            capture_output=True, text=True, timeout=30,
        )
        return "OK" in r.stdout
    except Exception:
        return False


def alonso_gpu_free() -> list:
    """[(index, name, free_mib, util)] on ALONSO or [] when unreachable."""
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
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


def _ssh_script(script: str, timeout: int = 120) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
                        "powershell -NoProfile -Command -"],
                       input=script, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")

def alonso_worker_alive(max_age: int = 150) -> bool:
    """Heartbeat age of the ALONSO persistent decomposition worker."""
    hb = ALONSO_WORKER.replace("\\", "/") + "/worker.heartbeat"
    out = _ssh_script(
        f"$h='{hb}'; if (Test-Path $h) {{ [int]((Get-Date) - (Get-Item $h).LastWriteTime).TotalSeconds }} else {{ -1 }}\n",
        timeout=30)
    try:
        age = int([l for l in out.splitlines() if l.strip().lstrip("-").isdigit()][-1])
    except IndexError:
        return False
    return 0 <= age < max_age

def alonso_worker_start() -> bool:
    """Start the persistent worker on ALONSO (RTX 2060, CUDA env) if not running."""
    if alonso_worker_alive():
        return True
    jobdir = ALONSO_WORKER.replace("\\", "/")
    script = (
        f"$dir='{jobdir}'\n"
        "New-Item -ItemType Directory -Force -Path $dir | Out-Null\n"
        f"Set-Location '{ALONSO_LAB}'\n"
        f"$env:KNIGHT_LAB_ROOT='{ALONSO_LAB}'\n"
        "$env:CUDA_VISIBLE_DEVICES='1'\n"  # RTX 2060 12GB is device 1 on ALONSO
        "$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'\n"
        "$env:PYTHONUNBUFFERED='1'\n"
        "Start-Process -FilePath 'env-cuda\\Scripts\\python.exe' "
        "-ArgumentList @('scripts\\run_decompose.py','--serve',$dir,'--idle-unload','900') "
        "-WorkingDirectory 'C:\\Users\\1\\knight-anime-studio' -WindowStyle Hidden "
        "-RedirectStandardOutput \"$dir\\worker.out.log\" -RedirectStandardError \"$dir\\worker.err.log\"\n"
        "Write-Output STARTED\n"
    )
    out = _ssh_script(script, timeout=90)
    return "STARTED" in out

def _decompose_alonso_worker(cid: str, prof: dict, psd: bool) -> int:
    """Submit to the warm ALONSO worker, wait, pull the artifacts back."""
    import base64
    d = char_dir(cid)
    rdir = f"{ALONSO_LAB}/studio/{cid}"
    mk = (f"New-Item -ItemType Directory -Force -Path '{rdir}/in','{rdir}/out' | Out-Null\n"
          "Write-Output MK_OK\n")
    _ssh_script(mk)
    subprocess.run(["scp", "-q", str(d / "rgba.png"), f"{ALONSO}:{rdir}/in/{cid}.png"], timeout=300)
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
        subprocess.run(["scp", "-q", "-r", f"{ALONSO}:{rdir}/out/{sub}", str(d)], timeout=900)
    subprocess.run(["scp", "-q", f"{ALONSO}:{rdir}/out/metrics.json", str(d / "metrics.json")], timeout=300)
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


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if worker_alive():
        return "worker"
    gpus = alonso_gpu_free()
    if gpus and any(free >= 9000 for _, _, free, _ in gpus):
        return "alonso"
    return "local"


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


def _decompose_alonso(cid: str, prof: dict, psd: bool) -> int:
    """Copy the input to ALONSO, run the harness there on CUDA, pull results back."""
    d = char_dir(cid)
    rdir = f"{ALONSO_LAB}/studio/{cid}".replace("\\", "/")
    mk = (f"New-Item -ItemType Directory -Force -Path '{rdir}/in','{rdir}/out' | Out-Null\n"
          "Write-Output MK_OK\n")
    subprocess.run(["ssh", ALONSO, "powershell -NoProfile -Command -"],
                   input=mk, capture_output=True, text=True, timeout=120)
    subprocess.run(["scp", "-q", str(LAB / "scripts" / "run_decompose.py"),
                    f"{ALONSO}:{ALONSO_LAB}/scripts/run_decompose.py"], timeout=300)
    subprocess.run(["scp", "-q", str(d / "rgba.png"), f"{ALONSO}:{rdir}/in/{cid}.png"], timeout=300)
    ps_flag = " --psd" if psd else ""
    script = f"""
$ErrorActionPreference='Continue'
Set-Location {ALONSO_LAB}
$env:KNIGHT_LAB_ROOT='{ALONSO_LAB}'
$env:CUDA_VISIBLE_DEVICES='1'
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
$env:PYTHONUNBUFFERED='1'
& env-cuda\\Scripts\\python.exe scripts\\run_decompose.py --input {rdir}/in/{cid}.png --char-id {cid} --out-full {rdir}/out/full --out-head {rdir}/out/head --resolution {prof['resolution']} --steps {prof['steps']} --head-steps {prof['head_steps']} --depth-resolution {prof['depth_resolution']} --depth-steps {prof['depth_steps']} --group-offload --metrics-out {rdir}/out/metrics.json{ps_flag}
Write-Output "REMOTE_EXIT=$LASTEXITCODE"
"""
    r = subprocess.run(["ssh", ALONSO, "powershell -NoProfile -Command -"],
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
        subprocess.run(["scp", "-q", "-r", f"{ALONSO}:{rdir}/out/{sub}", str(d)], timeout=900)
    subprocess.run(["scp", "-q", f"{ALONSO}:{rdir}/out/metrics.json", str(d / "metrics.json")], timeout=300)
    return 0


def cmd_decompose(args) -> None:
    m = load_manifest(args.id)
    if not (char_dir(args.id) / "rgba.png").exists():
        sys.exit("[studio] missing rgba.png - run prep first")
    prof = PROFILES[args.profile]
    device = pick_device(args.device)
    print(f"[studio] decompose {args.id} profile={args.profile} device={device}", flush=True)
    rc = (_decompose_alonso(args.id, prof, args.psd) if device == "alonso"
          else _decompose_worker(args.id, prof, args.psd) if device == "worker"
          else _decompose_local(args.id, prof, args.psd))
    if rc != 0:
        sys.exit(f"[studio] decompose failed rc={rc}")
    d = char_dir(args.id)
    metrics = {}
    mp = d / "metrics.json"
    if mp.exists():
        metrics = json.loads(mp.read_text(encoding="utf-8"))
    m["decompose"] = {"profile": args.profile, "device": device, "when": now(),
                      "out_full": str(d / "full" / args.id), "out_head": str(d / "head" / args.id),
                      "psd": str(d / "full" / f"{args.id}.psd") if args.psd else "",
                      "total_sec": metrics.get("total_sec"), "layers": len(metrics.get("full_layers", []))}
    record(m, "decompose", profile=args.profile, device=device, total_sec=metrics.get("total_sec"))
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
    # never pack a stale assembly: if the PSD predates its newest input, move it aside
    psd_guess = work / f"{args.id}.psd"
    if psd_guess.exists():
        inputs = [open_mouth, d / "rgba.png"]
        if dec.get("out_full"):
            inputs += list(Path(dec["out_full"]).glob("*.png"))
        newest = max((p.stat().st_mtime for p in inputs if p.exists()), default=0)
        if psd_guess.stat().st_mtime < newest:
            stale = psd_guess.with_suffix(".psd.stale")
            psd_guess.replace(stale)
            print(f"[studio] stale assembly moved aside -> {stale} (rebuilding)", flush=True)
    cmd = [FORGE_EXE, "run", d / "rgba.png", "-o", k2d,
           "--backend", "seethrough", "--skip-prep",
           "--seethrough-dir", dec["out_full"],
           "--work-dir", work, "--vlm", "off"]
    if dec.get("out_head") and Path(dec["out_head"]).exists():
        cmd += ["--seethrough-head-dir", dec["out_head"]]
    if open_mouth.exists():
        cmd += ["--open-mouth", open_mouth]
    if getattr(args, "no_hair_finish", False):
        cmd += ["--no-hair-finish"]
    rc = run(cmd)
    verify_ok = rc == 0
    psd = work / f"{args.id}.psd"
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
    m["rig"] = {"k2d": str(k2d), "sha256": sha256(k2d), "when": now(),
                "psd": str(psd), "strict_verify": verify_ok}
    record(m, "rig", k2d=str(k2d), sha256=m["rig"]["sha256"])
    save_manifest(args.id, m)
    print(f"[studio] rig -> {k2d}")


def cmd_register(args) -> None:
    m = load_manifest(args.id)
    k2d = (m.get("rig") or {}).get("k2d")
    if not k2d or not Path(k2d).exists():
        sys.exit("[studio] no rigged .k2d - run rig first")
    rc = run([VENV_PY, LAB / "scripts" / "register_stage_char.py",
              "--k2d", k2d, "--id", args.id, "--label", m.get("title", args.id)])
    if rc != 0:
        sys.exit(f"[studio] register failed rc={rc}")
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
    run([FORGE_EXE, "site", "sync"])
    run([FORGE_EXE, "site", "serve", str(args.port)])


def cmd_qa(args) -> None:
    rc = run([FORGE_EXE, "site", "qa"])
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
    p.add_argument("--prompt", default=""); p.set_defaults(fn=cmd_init)
    p = sub.add_parser("generate"); p.add_argument("id"); p.add_argument("--force", action="store_true")
    p.add_argument("--allow-cropped", action="store_true")
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("prep"); p.add_argument("id"); p.set_defaults(fn=cmd_prep)
    p = sub.add_parser("decompose"); p.add_argument("id")
    p.add_argument("--profile", choices=list(PROFILES), default="balanced")
    p.add_argument("--device", choices=["auto", "local", "alonso", "worker"], default="auto")
    p.add_argument("--psd", action="store_true"); p.set_defaults(fn=cmd_decompose)
    p = sub.add_parser("worker"); p.add_argument("--start", action="store_true")
    p.add_argument("--stop", action="store_true")
    p.add_argument("--idle-unload", type=int, default=240); p.set_defaults(fn=cmd_worker)
    p = sub.add_parser("rig"); p.add_argument("id")
    p.add_argument("--no-hair-finish", action="store_true")
    p.set_defaults(fn=cmd_rig)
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
    p = sub.add_parser("status"); p.set_defaults(fn=cmd_status)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
