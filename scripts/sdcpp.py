"""stable-diffusion.cpp runner tuned for the RX 6700 XT (RDNA2, gfx1031).

Applies the measured workarounds from the rx6700xt-local-ai research:
  - Vulkan on Windows caps single buffers at 2 GiB. Above ~768x768 the UNet
    attention matrix and the VAE im2col tensor cross that cap and sd.cpp
    silently falls back to CPU (30x slower). GGML_VK_FORCE_MAX_BUFFER_SIZE and
    GGML_VK_FORCE_MAX_ALLOCATION_SIZE lift the cap (the driver accepts 3 GiB).
  - Flash attention: loss on Vulkan (<768 especially), win on ROCm/HIP.
  - Direct VAE convolution: helps Vulkan at high res, a trap on ROCm.
  - sd-server keeps weights resident (--weight-residency-ttl -1) so repeated
    jobs skip the multi-second model load.

Flags are probed from `sd-cli --help` because this build renamed the old ones
(--diffusion-fa -> --attn-type, --vae-conv-direct -> --conv-direct).

Usage:
  python scripts/sdcpp.py devices
  python scripts/sdcpp.py generate --model dreamshaper_xl --prompt "..." --out x.png
  python scripts/sdcpp.py generate --model dreamshaper_xl --prompt "..." --width 832 --height 1216
  python scripts/sdcpp.py serve --model dreamshaper_xl --port 1234
  python scripts/sdcpp.py status --port 1234
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
BIN = Path(r"D:\ChatGPT-Work\kn\stable-diffusion.cpp\build\bin\Release")
SD_CLI = BIN / "sd-cli.exe"
SD_SERVER = BIN / "sd-server.exe"
MODELS_PATH = LAB / "studio" / "sdcpp_models.json"
OUT_DIR = LAB / "outputs" / "sdcpp"
LOG = OUT_DIR / "sd-server.log"

# 3 GiB: the research repo measured the AMD Windows Vulkan driver accepting
# this value while ignoring its documented 2 GiB per-buffer cap.
VK_MAX_BUFFER = "3221225472"

DEFAULT_MODELS = {
    "schema": "knight_anime_studio/sdcpp/1",
    "models": {
        "dreamshaper_xl": {
            "family": "sdxl", "steps": 6, "cfg": 2.0, "sampler": "dpm++2m",
            "model": r"G:\LocalLLM\huggingface-cache\hub\models--Lykon--dreamshaper-xl-lightning\snapshots\561086c22aba3925b1e8803a73857f061635c7c3\DreamShaperXL_Lightning.safetensors",
            "vae": r"G:\LocalLLM\huggingface-cache\hub\models--madebyollin--sdxl-vae-fp16-fix\snapshots\207b116dae70ace3637169f1ddd2434b91b3a8cd\sdxl.vae.safetensors",
        },
        "illustrious_xl": {
            "family": "sdxl", "steps": 28, "cfg": 5.5, "sampler": "dpm++2m",
            "model": r"G:\LocalLLM\huggingface-cache\hub\models--OnomaAIResearch--Illustrious-XL-v2.0\snapshots\69459c1fe6f46db41ab31e6114f05acc0e06bcaa\Illustrious-XL-v2.0.safetensors",
            "vae": r"G:\LocalLLM\huggingface-cache\hub\models--madebyollin--sdxl-vae-fp16-fix\snapshots\207b116dae70ace3637169f1ddd2434b91b3a8cd\sdxl.vae.safetensors",
        },
    },
}


def load_models() -> dict:
    if MODELS_PATH.exists():
        return json.loads(MODELS_PATH.read_text(encoding="utf-8"))
    MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODELS_PATH.write_text(json.dumps(DEFAULT_MODELS, indent=2), encoding="utf-8")
    return json.loads(json.dumps(DEFAULT_MODELS))


def help_text(exe: Path) -> str:
    try:
        r = subprocess.run([str(exe), "--help"], capture_output=True, text=True, timeout=60)
        return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""


def supports(exe: Path, flag: str, cache: dict) -> bool:
    key = (str(exe), flag)
    if key not in cache:
        cache[key] = flag in help_text(exe)
    return cache[key]


def vk_env(width: int, height: int, force: bool = True) -> dict:
    """Vulkan buffer-cap workaround for the AMD Windows driver (>2 GiB tensors)."""
    env = os.environ.copy()
    if force and width * height >= 640 * 640:  # attention im2col grows with tokens^2
        env["GGML_VK_FORCE_MAX_BUFFER_SIZE"] = VK_MAX_BUFFER
        env["GGML_VK_FORCE_MAX_ALLOCATION_SIZE"] = VK_MAX_BUFFER
    return env


def attention_args(backend: str, width: int, height: int, cache: dict) -> list:
    """Flash attention policy: OFF on Vulkan below 768, ON on ROCm, ON Vulkan >=768."""
    big = width * height >= 768 * 768
    want_fa = (backend == "rocm") or (backend == "vulkan" and big)
    if not want_fa:
        return []
    if supports(SD_CLI, "--attn-type", cache):
        return ["--attn-type", "diffusion=flash"]
    if supports(SD_CLI, "--diffusion-fa", cache):
        return ["--diffusion-fa"]
    return []


def vae_args(backend: str, width: int, height: int, cache: dict) -> list:
    """Direct VAE conv: Vulkan fix at high res, trap on ROCm."""
    if not (backend == "vulkan" and width * height >= 768 * 768):
        return []
    if supports(SD_CLI, "--conv-direct", cache):
        return ["--conv-direct", "vae=on"]
    if supports(SD_CLI, "--vae-conv-direct", cache):
        return ["--vae-conv-direct"]
    return []


def backend_args(backend: str, cache: dict) -> list:
    """Pin weights on the compute device so they are not streamed per step."""
    if backend == "vulkan":
        if supports(SD_CLI, "--params-backend", cache):
            return ["--params-backend", "vulkan0", "--auto-fit", "off"]
    elif backend == "rocm":
        if supports(SD_CLI, "--backend", cache):
            return ["--backend", "clip=cpu,vae=cuda0,diffusion=cuda0"]
    return []


def cmd_devices(args) -> int:
    r = subprocess.run([str(SD_CLI), "--list-devices"], capture_output=True, text=True, timeout=120)
    print((r.stdout or "") + (r.stderr or ""))
    return r.returncode


def cmd_generate(args) -> int:
    reg = load_models()["models"]
    spec = reg[args.model]
    model, vae = Path(spec["model"]), Path(spec.get("vae", ""))
    if not model.exists():
        print(f"[sdcpp] missing model: {model}")
        return 1
    cache: dict = {}
    width, height = args.width, args.height
    out = Path(args.out) if args.out else OUT_DIR / f"{args.model}_{int(time.time())}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(SD_CLI), "-m", str(model), "-p", args.prompt,
           "-n", args.negative, "--steps", str(args.steps or spec["steps"]),
           "--cfg-scale", str(args.cfg or spec["cfg"]),
           "--sampling-method", args.sampler or spec["sampler"],
           "-W", str(width), "-H", str(height), "-s", str(args.seed),
           "-o", str(out), "--color"]
    if vae.exists():
        cmd += ["--vae", str(vae)]
    cmd += attention_args(args.backend, width, height, cache)
    cmd += vae_args(args.backend, width, height, cache)
    cmd += backend_args(args.backend, cache)
    env = (vk_env(width, height, force=args.buffer_cap != "off")
           if args.backend == "vulkan" else os.environ.copy())
    print(f"[sdcpp] backend={args.backend} {width}x{height} steps={args.steps or spec['steps']} "
          f"bufcap={'on' if 'GGML_VK_FORCE_MAX_BUFFER_SIZE' in env else 'off'}")
    print("[sdcpp] " + " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=args.timeout)
    sec = round(time.time() - t0, 1)
    tail = ((r.stdout or "") + (r.stderr or "")).strip().splitlines()
    for line in tail[-25:]:
        print("   ", line)
    ok = r.returncode == 0 and out.exists()
    print(f"[sdcpp] {'OK' if ok else 'FAIL'} rc={r.returncode} {sec}s -> {out}")
    rec = {"model": args.model, "backend": args.backend, "width": width, "height": height,
           "steps": args.steps or spec["steps"], "seed": args.seed, "sec": sec,
           "ok": ok, "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "out": str(out)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "bench.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return 0 if ok else 1


def cmd_serve(args) -> int:
    reg = load_models()["models"]
    spec = reg[args.model]
    model = Path(spec["model"])
    if not model.exists():
        print(f"[sdcpp] missing model: {model}")
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [str(SD_SERVER), "-m", str(model), "--listen-ip", "127.0.0.1",
           "--listen-port", str(args.port), "--weight-residency-ttl", "-1"]
    if Path(spec.get("vae", "")).exists():
        cmd += ["--vae", spec["vae"]]
    if args.backend == "vulkan":
        cmd += ["--params-backend", "vulkan0", "--auto-fit", "off"]
    env = vk_env(1024, 1024)
    f = open(LOG, "ab")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, creationflags=flags,
                     close_fds=True)
    print(f"[sdcpp] sd-server starting on 127.0.0.1:{args.port} (weights stay resident), log: {LOG}")
    for _ in range(60):
        time.sleep(2)
        if server_up(args.port):
            print("[sdcpp] up")
            return 0
    print("[sdcpp] did not come up in 120s - see", LOG)
    return 1


def server_up(port: int) -> bool:
    for path in ("/", "/health", "/docs", "/v1/models"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                return True
        except Exception:
            continue
    return False


def cmd_status(args) -> int:
    ok = server_up(args.port)
    print(f"[sdcpp] sd-server 127.0.0.1:{args.port}: {'UP' if ok else 'DOWN'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices").set_defaults(fn=cmd_devices)

    def common(p):
        p.add_argument("--model", default="dreamshaper_xl")
        p.add_argument("--backend", default="vulkan", choices=["vulkan", "rocm", "cpu"])

    p = sub.add_parser("generate"); common(p)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="lowres, bad anatomy, worst quality, blurry, watermark, text")
    p.add_argument("--width", type=int, default=832); p.add_argument("--height", type=int, default=1216)
    p.add_argument("--steps", type=int, default=0); p.add_argument("--cfg", type=float, default=0.0)
    p.add_argument("--sampler", default=""); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--buffer-cap", default="auto", choices=["auto", "on", "off"],
                   help="Vulkan 2GiB buffer-cap workaround (auto = on above 640px)")
    p.add_argument("--out", default=""); p.add_argument("--timeout", type=int, default=3600)
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("serve"); common(p)
    p.add_argument("--port", type=int, default=1234); p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("status"); p.add_argument("--port", type=int, default=1234)
    p.set_defaults(fn=cmd_status)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
