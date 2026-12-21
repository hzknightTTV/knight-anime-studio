"""Minimal ComfyUI API client for KNIGHT Anime Studio.

ComfyUI runs as a local backend (env-comfy venv, ROCm gfx1031) and executes
reusable workflow JSON files (API format) posted to /prompt. This client:
  start   - launch ComfyUI in the background (idempotent)
  status  - query /system_stats and the queue
  run     - submit a workflow, wait, and copy the output images back
  import  - register externally generated artwork into the studio

Workflow overrides use dotted paths:
  --set '2.inputs.text=...' --set '5.inputs.seed=7'

Usage:
  python scripts/comfy_client.py start
  python scripts/comfy_client.py run --workflow workflows/knight_sdxl_hires_api.json \
      --set "5.inputs.seed=7" --out outputs/studio/knight_operator/cand/comfy_7.png
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
COMFY = LAB / "comfy-src"
COMFY_PY = LAB / "env-comfy" / "Scripts" / "python.exe"
# COMFY_HOST selects the ComfyUI endpoint, e.g. an ssh-forwarded ALONSO RTX
# 2060 instance (http://127.0.0.1:8189) instead of the local RX 6700 XT.
HOST = os.environ.get("COMFY_HOST", "http://127.0.0.1:8188")


def http_json(path: str, payload: dict | None = None, timeout: int = 60):
    url = HOST + path
    if payload is None:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code} from {path}: {body[:2000]}") from None


def upload_image(path: Path, name: str | None = None, timeout: int = 120) -> str:
    """Upload a local image to the server's input dir; returns the stored name.

    Required when HOST is remote (e.g. an ssh-forwarded ALONSO ComfyUI):
    writing into the local comfy-src/input is invisible to that server.
    """
    import uuid
    path = Path(path)
    fname = name or path.name
    boundary = "----knight" + uuid.uuid4().hex
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
        f"filename=\"{fname}\"\r\nContent-Type: image/png\r\n\r\n".encode(),
        path.read_bytes(), b"\r\n",
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n".encode(),
        f"--{boundary}--\r\n".encode(),
    ]
    req = urllib.request.Request(
        HOST + "/upload/image", data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return resp.get("name") or fname


def is_up() -> bool:
    try:
        http_json("/system_stats", timeout=4)
        return True
    except Exception:
        return False


def cmd_start(args) -> int:
    if is_up():
        print("[comfy] already running at", HOST)
        return 0
    log = LAB / "outputs" / "comfy.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "ab")
    env = os.environ.copy()
    # gfx1031: keep the persistent MIOpen kernel cache (~/.miopen) across
    # restarts; the first generation at a new shape may tune for minutes.
    env["MIOPEN_FIND_MODE"] = "FAST"  # exhaustive search is slow/fault-prone here
    env["PYTHONUNBUFFERED"] = "1"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    # Sub-quadratic attention is the default on this ROCm build; split-cross is
    # retained as the compatibility fallback (comfy-kitchen HIP kernels smear
    # on gfx1031 - verified via cand/comfy_99.png).
    attn = {"subquadratic": "--use-quad-cross-attention",
            "quad": "--use-quad-cross-attention",
            "split": "--use-split-cross-attention",
            "pytorch": "--use-pytorch-cross-attention",
            "default": ""}[args.attention]
    cmd = [str(COMFY_PY), "main.py", "--listen", "127.0.0.1", "--port", "8188"]
    if attn:
        cmd.append(attn)
    # fp16 VAE is the gfx1031 default (no bf16 hardware); fp32 is the fallback
    # for VAEs that turn black or NaN in half precision.
    if args.vae_precision == "fp16":
        cmd.append("--fp16-vae")
    elif args.vae_precision == "fp32":
        cmd.append("--fp32-vae")
    subprocess.Popen(cmd,
                     cwd=str(COMFY), env=env, stdout=f, stderr=subprocess.STDOUT,
                     creationflags=flags, close_fds=True)
    print(f"[comfy] starting attention={args.attention} vae={args.vae_precision} "
          f"(MIOPEN_FIND_MODE=FAST, cache preserved), log: {log}")
    for _ in range(90):
        time.sleep(2)
        if is_up():
            print("[comfy] up at", HOST)
            return 0
    print("[comfy] failed to come up in 180s - see", log)
    return 1


def cmd_status(args) -> int:
    if not is_up():
        print("[comfy] not running")
        return 1
    stats = http_json("/system_stats")
    q = http_json("/queue")
    dev = stats.get("devices", [{}])[0]
    print(f"[comfy] up: {dev.get('name')} vram_total={dev.get('vram_total')} "
          f"queue running={len(q.get('queue_running', []))} pending={len(q.get('queue_pending', []))}")
    return 0


def apply_overrides(wf: dict, sets: list) -> dict:
    for s in sets or []:
        path, _, val = s.partition("=")
        parts = path.split(".")
        node = wf[parts[0]]
        for p in parts[1:-1]:
            node = node[p]
        key = parts[-1]
        old = node.get(key)
        if isinstance(old, bool):
            node[key] = val.lower() in ("1", "true", "yes")
        elif isinstance(old, int) and not isinstance(old, bool):
            node[key] = int(val)
        elif isinstance(old, float):
            node[key] = float(val)
        else:
            node[key] = val
    return wf


def cmd_run(args) -> int:
    if not is_up():
        print("[comfy] not running - start it first")
        return 1
    wf = apply_overrides(json.loads(Path(args.workflow).read_text(encoding="utf-8")), args.set)
    client_id = f"knight-{int(time.time())}"
    resp = http_json("/prompt", {"prompt": wf, "client_id": client_id})
    pid = resp.get("prompt_id")
    print(f"[comfy] queued prompt {pid}")
    deadline = time.time() + args.timeout
    hist = {}
    while time.time() < deadline:
        time.sleep(2)
        h = http_json(f"/history/{pid}")
        if pid in h:
            hist = h[pid]
            break
    else:
        print("[comfy] timed out waiting for the prompt")
        return 1
    status = hist.get("status", {})
    if status.get("status_str") not in (None, "success"):
        print("[comfy] execution failed:", json.dumps(status)[:800])
        return 1
    outs = hist.get("outputs", {})
    imgs = []
    for node in outs.values():
        for im in node.get("images", []):
            imgs.append(im)
    if not imgs:
        print("[comfy] no images in output")
        return 1
    saved = []
    for i, im in enumerate(imgs):
        q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""),
                                    "type": im.get("type", "output")})
        with urllib.request.urlopen(f"{HOST}/view?{q}", timeout=120) as r:
            data = r.read()
        dest = Path(args.out) if args.out and len(imgs) == 1 else \
            Path(args.out).with_name(f"{Path(args.out).stem}_{i}{Path(args.out).suffix}") if args.out else \
            LAB / "outputs" / "comfy" / im["filename"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        saved.append(str(dest))
        print(f"[comfy] saved {dest} ({len(data)} bytes)")
    return 0


def cmd_import(args) -> int:
    """Register externally generated artwork as a character's art."""
    src = Path(args.image)
    if not src.exists():
        print("[comfy] missing", src)
        return 1
    d = LAB / "outputs" / "studio" / args.id
    d.mkdir(parents=True, exist_ok=True)
    dest = d / "art.png"
    dest.write_bytes(src.read_bytes())
    mf = LAB / "studio" / args.id / "character.json"
    if mf.exists():
        m = json.loads(mf.read_text(encoding="utf-8"))
        m["art"] = {"file": str(dest), "source": "external-import", "origin": str(src)}
        mf.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[comfy] imported {src} -> {dest}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start"); p.add_argument("--attention", default="subquadratic",
        choices=["subquadratic", "quad", "split", "pytorch", "default"])
    p.add_argument("--vae-precision", default="fp16", choices=["fp16", "fp32"])
    p.set_defaults(fn=cmd_start)
    p = sub.add_parser("status"); p.set_defaults(fn=cmd_status)
    p = sub.add_parser("run"); p.add_argument("--workflow", required=True)
    p.add_argument("--set", action="append", default=[]); p.add_argument("--out", default="")
    p.add_argument("--timeout", type=int, default=1800); p.set_defaults(fn=cmd_run)
    p = sub.add_parser("import"); p.add_argument("--image", required=True)
    p.add_argument("--id", required=True); p.set_defaults(fn=cmd_import)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
