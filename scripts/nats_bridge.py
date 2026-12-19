"""NATS <-> filesystem bridge for the KNIGHT decomposition worker.

The warm worker on ALONSO consumes *.job.json files from its job dir and
writes *.result.json. This bridge (nats-py) connects that durable directory to
the KNIGHT NATS backbone so neither the worker nor the client needs a held SSH
session:

    HYDRA/PROMETHEUS --NATS--> bridge --> job.json --> worker (scheduled task)
    worker --> result.json --> bridge --NATS--> results subject

Runs where the job dir lives (ALONSO) with nats-py available:
  env-cuda\\Scripts\\python.exe scripts\\nats_bridge.py bridge \
      --jobs-dir C:\\Users\\1\\knight-anime-studio\\studio\\_worker\\jobs

Client side (any node that can reach NATS, e.g. HZKNIGHT):
  python scripts\\nats_bridge.py submit --spec job.json [--wait]

The token is read from --token-file (default .knight/nats.token) or
NATS_TOKEN; it is never printed.
"""
import argparse
import asyncio
import json
import os
import socket
import time
import uuid
from pathlib import Path

SUBJ_JOBS = "knight.anime.decompose.jobs"
SUBJ_RESULTS = "knight.anime.decompose.results"


def read_token(args) -> str:
    if args.token:
        return args.token
    tf = Path(os.path.expandvars(args.token_file)) if args.token_file else None
    if tf and tf.exists():
        return tf.read_text(encoding="utf-8").strip()
    return os.environ.get("NATS_TOKEN", "")


async def _connect(args):
    import nats
    token = read_token(args)
    return await nats.connect(args.server, token=token or None)


def _write_atomic(path: Path, data: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


async def bridge(args) -> None:
    import nats
    nc = await _connect(args)
    jobs = Path(args.jobs_dir)
    jobs.mkdir(parents=True, exist_ok=True)
    archive = Path(args.archive) if args.archive else jobs / "archive"
    archive.mkdir(parents=True, exist_ok=True)
    hb = jobs / "bridge.heartbeat"
    print(f"[bridge] {socket.gethostname()}: {SUBJ_JOBS} -> {jobs} ; results -> {SUBJ_RESULTS}",
          flush=True)

    async def on_job(msg):
        try:
            job = json.loads(msg.data)
            jid = str(job["id"])
        except (ValueError, KeyError) as e:
            print(f"[bridge] bad job message: {e}", flush=True)
            return
        _write_atomic(jobs / f"{jid}.job.json", json.dumps(job))
        print(f"[bridge] queued {jid} ({len(job.get('args', []))} args)", flush=True)

    await nc.subscribe(SUBJ_JOBS, cb=on_job)
    await nc.flush()
    seen: set[str] = set()
    t0 = time.time()
    while not args.max_seconds or time.time() - t0 < args.max_seconds:
        hb.write_text(f"{os.getpid()} {time.time():.0f}", encoding="utf-8")
        for res in sorted(jobs.glob("*.result.json")):
            if res.name in seen:
                continue
            try:
                payload = json.loads(res.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            payload["bridged"] = time.time()
            await nc.publish(SUBJ_RESULTS, json.dumps(payload).encode())
            await nc.flush()
            seen.add(res.name)
            res.replace(archive / res.name)
            print(f"[bridge] result {payload.get('id')} ok={payload.get('ok')} "
                  f"sec={payload.get('sec')} -> NATS", flush=True)
        await asyncio.sleep(args.poll)


async def submit(args) -> None:
    nc = await _connect(args)
    job = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    job.setdefault("id", uuid.uuid4().hex[:12])
    job["submitted"] = time.time()
    job["host"] = socket.gethostname()
    if args.wait:
        sub = await nc.subscribe(SUBJ_RESULTS)
        await nc.publish(SUBJ_JOBS, json.dumps(job).encode())
        await nc.flush()
        print(f"[submit] {job['id']} sent, waiting for result", flush=True)
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            msg = await sub.next_msg(timeout=max(1.0, deadline - time.time()))
            res = json.loads(msg.data)
            if str(res.get("id")) == str(job["id"]):
                print(json.dumps(res, indent=2), flush=True)
                await nc.close()
                return
        await nc.close()
        raise SystemExit(f"timeout waiting for {job['id']}")
    await nc.publish(SUBJ_JOBS, json.dumps(job).encode())
    await nc.flush()
    print(f"[submit] {job['id']} sent: {json.dumps(job)[:300]}", flush=True)
    await nc.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=os.environ.get("NATS_URL", "nats://127.0.0.1:4222"))
    ap.add_argument("--token", default="")
    ap.add_argument("--token-file", default=str(Path.home() / ".knight" / "nats.token"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("bridge"); p.add_argument("--jobs-dir", required=True)
    p.add_argument("--archive", default=""); p.add_argument("--poll", type=float, default=1.0)
    p.add_argument("--max-seconds", type=int, default=0, help="bounded run for smoke tests (0 = forever)")
    p.set_defaults(fn=bridge)
    p = sub.add_parser("submit"); p.add_argument("--spec", required=True)
    p.add_argument("--wait", action="store_true"); p.add_argument("--timeout", type=int, default=7200)
    p.set_defaults(fn=submit)
    args = ap.parse_args()
    asyncio.run(args.fn(args))


if __name__ == "__main__":
    main()
