"""NATS job fabric for KNIGHT Anime Studio - submit studio commands to workers.

Runs under the nats env (nats-py):
  D:\\ChatGPT-Work\\Tools\\agent-skills\\envs\\nats\\Scripts\\python.exe

The NATS server on HZKNIGHT listens on all interfaces, so workers on ALONSO or
any fleet node can consume jobs. Each job is a studio.py command line; the worker
runs it and publishes the result with a log tail.

Examples:
  python scripts/nats_jobs.py submit --cmd "status"
  python scripts/nats_jobs.py worker            # on any machine with the lab checkout
  python scripts/nats_jobs.py results --count 1 --timeout 600
"""
import argparse
import asyncio
import json
import os
import socket
import subprocess
import time
import uuid
from pathlib import Path

import nats

LAB = Path(__file__).resolve().parent.parent
STUDIO = LAB / "scripts" / "studio.py"
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
SUBJ_JOBS = "knight.anime.jobs"
SUBJ_RESULTS = "knight.anime.results"


async def submit(args) -> None:
    nc = await nats.connect(args.server, token=args.token or None)
    job = {"id": uuid.uuid4().hex[:12], "cmd": args.cmd, "submitted": time.time(),
           "host": socket.gethostname()}
    await nc.publish(SUBJ_JOBS, json.dumps(job).encode())
    await nc.flush()
    print("[submit]", json.dumps(job))
    await nc.close()


async def worker(args) -> None:
    nc = await nats.connect(args.server, token=args.token or None)
    done = asyncio.Event()
    ran = 0

    async def handle(msg):
        nonlocal ran
        job = json.loads(msg.data)
        print(f"[worker] got job {job['id']}: {job['cmd']}", flush=True)
        t0 = time.time()
        p = subprocess.run([str(VENV_PY), str(STUDIO), *job["cmd"].split()],
                           capture_output=True, text=True, cwd=str(LAB))
        res = {"id": job["id"], "cmd": job["cmd"], "rc": p.returncode,
               "sec": round(time.time() - t0, 1), "host": socket.gethostname(),
               "tail": (p.stdout or "").strip().splitlines()[-6:]}
        await nc.publish(SUBJ_RESULTS, json.dumps(res).encode())
        print(f"[worker] done rc={res['rc']} in {res['sec']}s", flush=True)
        ran += 1
        if args.once and ran >= 1:
            done.set()

    await nc.subscribe(SUBJ_JOBS, cb=handle)
    print(f"[worker] listening on {SUBJ_JOBS} at {args.server} "
          f"({VENV_PY.name} + {STUDIO.name})", flush=True)
    await nc.flush()
    if args.once:
        await asyncio.wait_for(done.wait(), timeout=args.timeout)
    else:
        while True:
            await asyncio.sleep(3600)
    await nc.close()


async def results(args) -> None:
    nc = await nats.connect(args.server, token=args.token or None)
    sub = await nc.subscribe(SUBJ_RESULTS)
    print(f"[results] waiting for {args.count} result(s)", flush=True)
    for _ in range(args.count):
        msg = await sub.next_msg(timeout=args.timeout)
        print(msg.data.decode(), flush=True)
    await nc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=os.environ.get("NATS_URL", "nats://127.0.0.1:4222"))
    ap.add_argument("--token", default=os.environ.get("NATS_TOKEN", ""))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("submit"); p.add_argument("--cmd", required=True)
    p.set_defaults(fn=submit)
    p = sub.add_parser("worker"); p.add_argument("--once", action="store_true")
    p.add_argument("--timeout", type=int, default=3600); p.set_defaults(fn=worker)
    p = sub.add_parser("results"); p.add_argument("--count", type=int, default=1)
    p.add_argument("--timeout", type=int, default=3600); p.set_defaults(fn=results)
    args = ap.parse_args()
    asyncio.run(args.fn(args))


if __name__ == "__main__":
    main()
