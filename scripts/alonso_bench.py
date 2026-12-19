"""Benchmark the persistent decomposition worker on ALONSO over SSH.

Runs N identical decomposition jobs through the warm worker (models stay hot
between jobs) and records cold (first job: model load + run) versus warm
(later jobs) phase timings from each job's metrics.json. Never writes into a
character's directory: everything lives under a per-run benchmark folder.

Usage (stdlib only, any python):
  python scripts/alonso_bench.py --input outputs/studio/knight_operator_v4/rgba.png \
      --name v4-baseline --jobs 2 [--steps 18 --head-steps 14] [--extra-args ...]
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ALONSO = "1@100.70.231.35"
ALONSO_LAB = r"C:\Users\1\knight-anime-studio"
WORKER_JOBS = ALONSO_LAB + r"\studio\_worker\jobs"
LAB = Path(__file__).resolve().parent.parent


def ssh_script(script: str, timeout: int = 120) -> str:
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
                        "powershell -NoProfile -Command -"],
                       input=script, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")


def worker_alive(max_age: int = 150) -> bool:
    hb = WORKER_JOBS.replace("\\", "/") + "/worker.heartbeat"
    out = ssh_script(
        f"$h='{hb}'; if (Test-Path $h) {{ [int]((Get-Date) - (Get-Item $h).LastWriteTime).TotalSeconds }} else {{ -1 }}\n",
        timeout=30)
    try:
        age = int([ln for ln in out.splitlines() if ln.strip().lstrip("-").isdigit()][-1])
    except IndexError:
        return False
    return 0 <= age < max_age


def worker_start(idle_unload: int = 900) -> bool:
    """Launch the worker as a scheduled task so it survives the SSH session."""
    if worker_alive():
        return True
    jobdir = WORKER_JOBS.replace("\\", "/")
    lines = ["@echo off", f"set KNIGHT_LAB_ROOT={ALONSO_LAB}", "set CUDA_VISIBLE_DEVICES=1",
             "set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True", "set PYTHONUNBUFFERED=1",
             f"cd /d {ALONSO_LAB}",
             f"env-cuda\\Scripts\\python.exe scripts\\run_decompose.py --serve {WORKER_JOBS} "
             f"--idle-unload {idle_unload}"]
    arr = ",".join(repr(x) for x in lines)
    script = (
        f"$dir='{jobdir}'\n"
        "New-Item -ItemType Directory -Force -Path $dir | Out-Null\n"
        f"[IO.File]::WriteAllLines('$dir\\run-worker.cmd', @({arr}))\n"
        f"$tr='cmd.exe /c \"$dir\\run-worker.cmd\" >> \"$dir\\worker.out.log\" 2>> \"$dir\\worker.err.log\"'\n"
        "schtasks /Create /TN KnightDecomposeWorker /TR $tr /SC ONCE /ST 23:59 /F | Out-Null\n"
        "schtasks /Run /TN KnightDecomposeWorker | Out-Null\n"
        "Start-Sleep -Seconds 10\n"
        "Write-Output ('HEARTBEAT=' + (Test-Path \"$dir\\worker.heartbeat\"))\n"
    )
    out = ssh_script(script, timeout=90)
    return "HEARTBEAT=True" in out


def submit_and_wait(jid: str, args: list, min_vram_gb: float, timeout: int = 7200) -> dict:
    payload = json.dumps({"id": jid, "args": [str(a) for a in args], "min_vram_gb": min_vram_gb})
    b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    write = (
        f"$b='{b64}'\n"
        "New-Item -ItemType Directory -Force -Path '" + WORKER_JOBS.replace("\\", "/") + "' | Out-Null\n"
        f"$p='{WORKER_JOBS.replace(chr(92), '/')}/{jid}.job.json.tmp'\n"
        "[IO.File]::WriteAllText($p, [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($b)))\n"
        f"Move-Item -Force $p ('{WORKER_JOBS.replace(chr(92), '/')}/{jid}.job.json')\n"
        "Write-Output JOB_OK\n"
    )
    out = ssh_script(write, timeout=60)
    if "JOB_OK" not in out:
        raise SystemExit(f"submit failed: {out[-300:]}")
    res_path = f"{WORKER_JOBS}/{jid}.result.json"
    deadline = time.time() + timeout
    t0 = time.time()
    while time.time() < deadline:
        time.sleep(10)
        out = ssh_script(f"if (Test-Path '{res_path}') {{ Get-Content '{res_path}' -Raw }} else {{ 'PENDING' }}\n",
                         timeout=30).strip()
        if out and "PENDING" not in out:
            try:
                r = json.loads(out)
            except json.JSONDecodeError:
                continue
            r["wall_sec"] = round(time.time() - t0, 1)
            return r
        if not worker_alive(600):
            raise SystemExit("worker heartbeat lost")
    raise SystemExit("benchmark job timed out")


def fetch_metrics(remote_metrics: str) -> dict:
    out = ssh_script(f"if (Test-Path '{remote_metrics}') {{ Get-Content '{remote_metrics}' -Raw }} else {{ '' }}\n",
                     timeout=30)
    start = out.find("{")
    if start < 0:
        return {}
    try:
        return json.loads(out[start:])
    except json.JSONDecodeError:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--head-steps", type=int, default=14)
    ap.add_argument("--resolution", type=int, default=1024)
    ap.add_argument("--depth-resolution", type=int, default=512)
    ap.add_argument("--depth-steps", type=int, default=1)
    ap.add_argument("--psd", action="store_true")
    ap.add_argument("--min-vram-gb", type=float, default=9.5)
    ap.add_argument("--out", default="")
    ap.add_argument("--pull", action="store_true", help="copy full/head layer dirs back for quality comparison")
    ap.add_argument("--extra", default="", help="extra run_decompose flags, e.g. '--structure-opt --offload-stream'")
    a = ap.parse_args()

    src = Path(a.input)
    if not src.is_absolute():
        src = (LAB / src).resolve()
    cid = f"bench_{a.name}"
    rdir = f"{ALONSO_LAB}/studio/{cid}".replace("\\", "/")
    outdir = Path(a.out) if a.out else LAB / "outputs" / "bench" / a.name
    outdir.mkdir(parents=True, exist_ok=True)

    ssh_script(f"New-Item -ItemType Directory -Force -Path '{rdir}/in','{rdir}/out' | Out-Null\nWrite-Output MK_OK\n")
    subprocess.run(["scp", "-q", str(src), f"{ALONSO}:{rdir}/in/{cid}.png"], timeout=300)

    if not worker_start():
        raise SystemExit("could not start the ALONSO worker")

    runs = []
    for i in range(1, a.jobs + 1):
        jid = f"{cid}-r{i}-{int(time.time())}"
        metrics_path = f"{rdir}/out/r{i}/metrics.json"
        tokens = ["--input", f"{rdir}/in/{cid}.png", "--char-id", cid,
                  "--out-full", f"{rdir}/out/r{i}/full", "--out-head", f"{rdir}/out/r{i}/head",
                  "--resolution", a.resolution, "--steps", a.steps, "--head-steps", a.head_steps,
                  "--depth-resolution", a.depth_resolution, "--depth-steps", a.depth_steps,
                  "--metrics-out", metrics_path]
        if a.psd:
            tokens.append("--psd")
        tokens += a.extra.split()
        print(f"[bench] job {i}/{a.jobs}: {jid}", flush=True)
        r = submit_and_wait(jid, tokens, a.min_vram_gb)
        m = fetch_metrics(metrics_path) if r.get("ok") else {}
        if a.pull and r.get("ok"):
            for sub in ("full", "head"):
                local = outdir / f"r{i}"
                local.mkdir(parents=True, exist_ok=True)
                subprocess.run(["scp", "-q", "-r", f"{ALONSO}:{rdir}/out/r{i}/{sub}", str(local)], timeout=1800)
        row = {"run": i, "ok": r.get("ok"), "error": r.get("error", ""), "job_sec": r.get("sec"),
               "wall_sec": r.get("wall_sec"), "phases": m.get("phases", {}),
               "total_sec": m.get("total_sec"), "head_crop_box": m.get("head_crop_box")}
        runs.append(row)
        print(json.dumps(row, indent=1), flush=True)

    report = {"name": a.name, "input": str(src), "config": vars(a), "runs": runs,
              "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    (outdir / "bench.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[bench] wrote {outdir / 'bench.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
