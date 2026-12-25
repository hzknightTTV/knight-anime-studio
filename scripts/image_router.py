"""Unified image-generation router for KNIGHT Anime Studio (free-only).

Routes image jobs across every legitimate free provider available to this lab and
picks one automatically from quality, capabilities, latency, availability and
remaining free quota. The policy mirrors HYDRA MAX / config/model-routing.json in
knight-infrastructure: **no paid inference and no paid fallback** - a provider
without a verified free tier is never eligible, even if everything else is down.

Providers
---------
comfyui        local ComfyUI on the RX 6700 XT (Illustrious XL + pose ControlNet,
               latent hires). Always free (local compute), highest anime quality,
               supports pose conditioning and hi-res refinement.
illustrious    direct diffusers sampling (scripts/gen_characters.py) - local
               fallback when the ComfyUI server is down.
ai_horde       AI Horde (https://aihorde.net) - free crowdsourced SDXL/SD15,
               anonymous key "0000000000", txt2img/img2img/controlnet on capable
               models, queue latency.
cloudflare     Cloudflare Workers AI - free daily neuron allowance; requires
               CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID in the environment.
nvidia_nim     NVIDIA NIM hosted APIs - requires NVIDIA_API_KEY in the environment.
huggingface    Hugging Face Inference API - requires HF_TOKEN for most models.

A provider whose credentials are missing is listed as `credentials_missing` and
is skipped - never silently replaced by a paid path.

State
-----
outputs/router/state.json     quota + reliability counters (gitignored, live)
outputs/router/bench.jsonl    one record per generation (latency, provider, ...)
studio/router_config.json    tracked provider registry (models, quality, caps)

Usage
-----
  python scripts/image_router.py providers
  python scripts/image_router.py select --capabilities pose,hires
  python scripts/image_router.py generate --prompt "..." --out x.png
  python scripts/image_router.py candidates --prompt "..." --n 4 --dir cand/
  python scripts/image_router.py bench
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
COMFY_PY = LAB / "env-comfy" / "Scripts" / "python.exe"
CUDA_ENV_PY = Path(os.environ.get("KNIGHT_CUDA_PY", r"G:\Grijalva Studio\tools\cuda126-venv\Scripts\python.exe"))
CONFIG_PATH = LAB / "studio" / "router_config.json"
STATE_DIR = LAB / "outputs" / "router"
STATE_PATH = STATE_DIR / "state.json"
BENCH_PATH = STATE_DIR / "bench.jsonl"
COMFY_HOST = "http://127.0.0.1:8188"
HORDE = "https://aihorde.net/api/v2"
HORDE_KEY = "0000000000"  # anonymous: free, slower queue
SD_CLI = Path(r"D:\ChatGPT-Work\kn\stable-diffusion.cpp\build\bin\Release\sd-cli.exe")
SDCPP = LAB / "scripts" / "sdcpp.py"
HARDWARE_PATH = LAB / "studio" / "hardware.json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import gpu_discovery
except Exception:  # discovery is an enhancement, never a hard dependency
    gpu_discovery = None

_HW_CACHE: dict = {}


def hardware_state(refresh: bool = False) -> dict:
    """Live hardware snapshot (nvidia-smi / torch / WMI). Cached per process."""
    if _HW_CACHE and not refresh:
        return _HW_CACHE["doc"]
    if gpu_discovery is None:
        return {}
    try:
        doc = gpu_discovery.discover()
    except Exception:
        doc = {}
    _HW_CACHE["doc"] = doc
    return doc


def cuda_interpreter() -> str:
    """Interpreter that can actually see a CUDA device, if any."""
    for rt in hardware_state().get("runtimes", []):
        if rt.get("devices") and not rt.get("hip"):
            return rt.get("python", "")
    return ""

DEFAULT_CONFIG = {
    "schema": "knight_anime_studio/router/1",
    "policy": {"free_only": True, "paid_fallback": False,
               "weights": {"quality": 0.50, "latency": 0.20, "quota": 0.15, "reliability": 0.15,
                            "strength": 0.30}},
    "models": {
        "illustrious_xl_v2": {
            "provider": "comfyui", "family": "sdxl", "quality": 9.0,
            "strengths": {"character_concept": 9.5, "anime": 10, "creature": 6,
                           "gothic_horror": 5, "dark_fantasy": 6, "architecture": 5,
                           "environment": 5.5},
            "workflows": {"pose_hires": "workflows/knight_sdxl_pose_hires_api.json",
                           "txt2img_hires": "workflows/knight_sdxl_hires_api.json",
                           "img2img": "workflows/knight_sdxl_img2img_api.json"},
        },
        "sdxl_base_refiner": {
            "provider": "comfyui", "family": "sdxl", "quality": 7.5,
            "strengths": {"gothic_horror": 8, "dark_fantasy": 8, "architecture": 8.5,
                           "environment": 8, "creature": 7.5, "character_concept": 6.5},
            "workflows": {"base_refiner": "workflows/sdxl_base_refiner_api.json",
                           "lora": "workflows/sdxl_lora_api.json",
                           "inpaint": "workflows/sdxl_inpaint_api.json"},
        },
        "dreamshaper_lightning": {
            "provider": "comfyui", "family": "sdxl", "quality": 7.8,
            "strengths": {"gothic_horror": 8.5, "dark_fantasy": 9, "architecture": 7.5,
                           "environment": 8, "creature": 8.5, "character_concept": 7.5},
            "workflows": {"lightning": "workflows/dreamshaper_lightning_api.json"},
        },
        "crystal_clear_xl": {
            "provider": "comfyui", "family": "sdxl", "quality": 7.8,
            "strengths": {"gothic_horror": 7.5, "dark_fantasy": 7.5, "architecture": 8,
                           "environment": 8, "creature": 7.5, "character_concept": 7.5},
        },
        "animagine_xl4": {
            "provider": "comfyui", "family": "sdxl", "quality": 8.2,
            "strengths": {"character_concept": 8.5, "anime": 9, "creature": 6.5,
                           "gothic_horror": 5.5, "dark_fantasy": 6.5, "architecture": 5,
                           "environment": 5.5},
        },
        "pony_xl_v6": {
            "provider": "comfyui", "family": "sdxl", "quality": 7.8,
            "strengths": {"character_concept": 8, "anime": 8.5, "creature": 7,
                           "gothic_horror": 6, "dark_fantasy": 7, "architecture": 5,
                           "environment": 5.5},
        },
        "noobai_xl": {
            "provider": "comfyui", "family": "sdxl", "quality": 8.3,
            "license": "FAIPL non-commercial - benchmark only",
            "strengths": {"character_concept": 8.5, "anime": 9.5, "creature": 6.5,
                           "gothic_horror": 5.5, "dark_fantasy": 6.5, "architecture": 5,
                           "environment": 5.5},
        },
        "real_cartoon_xl_v4": {
            "provider": "comfyui", "family": "sdxl", "quality": 7.6,
            "strengths": {"character_concept": 8, "anime": 8, "creature": 7,
                           "gothic_horror": 6, "dark_fantasy": 6.5, "architecture": 5.5,
                           "environment": 6},
        },
    },
    "providers": {
        "comfyui": {
            "kind": "local", "enabled": True, "quality": 9.0, "latency_sec": 900,
            "capabilities": ["txt2img", "pose", "hires", "img2img"],
            "quota": {"kind": "unlimited-local"},
            "models": {"pose_hires": "workflows/knight_sdxl_pose_hires_api.json",
                        "txt2img_hires": "workflows/knight_sdxl_hires_api.json"},
        },
        "sdcpp_vulkan": {
            "kind": "local", "enabled": True, "quality": 7.0, "latency_sec": 200,
            "capabilities": ["txt2img", "img2img", "sdxl"],
            "quota": {"kind": "unlimited-local"},
            "models": {"default": "dreamshaper_xl"},
        },
        "local_cuda": {
            "kind": "local", "enabled": True, "quality": 9.2, "latency_sec": 25,
            "capabilities": ["txt2img", "img2img", "sdxl"],
            "quota": {"kind": "unlimited-local"},
            "models": {"default": "G:/LocalLLM/comfy-models/checkpoints/dreamshaper-xl-lightning.safetensors"},
        },
        "illustrious": {
            "kind": "local", "enabled": True, "quality": 8.0, "latency_sec": 240,
            "capabilities": ["txt2img"],
            "quota": {"kind": "unlimited-local"},
            "models": {"checkpoint": "OnomaAIResearch/Illustrious-XL-v2.0"},
        },
        "ai_horde": {
            "kind": "cloud-free", "enabled": True, "quality": 6.0, "latency_sec": 300,
            "capabilities": ["txt2img", "img2img", "controlnet"],
            "quota": {"kind": "queue", "concurrent": 1},
            "models": {"allow": []},  # empty = Horde auto-selects a SFW model
        },
        "cloudflare": {
            "kind": "cloud-free", "enabled": True, "quality": 7.5, "latency_sec": 8,
            "capabilities": ["txt2img"],
            "quota": {"kind": "daily-neurons", "free_per_day": 10000, "used_today": 0},
            "env": ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"],
            "models": {"default": "@cf/black-forest-labs/flux-1-schnell"},
        },
        "nvidia_nim": {
            "kind": "cloud-free", "enabled": True, "quality": 8.0, "latency_sec": 12,
            "capabilities": ["txt2img"],
            "quota": {"kind": "rate-limit", "free": True},
            "env": ["NVIDIA_API_KEY"],
            "models": {"default": "black-forest-labs/flux.1-schnell",
                        "endpoint": "https://ai.api.nvidia.com/v1/genai/{model}"},
        },
        "huggingface": {
            "kind": "cloud-free", "enabled": True, "quality": 7.0, "latency_sec": 40,
            "capabilities": ["txt2img"],
            "quota": {"kind": "rate-limit", "free": True},
            "env": ["HF_TOKEN"],
            "models": {"default": "black-forest-labs/FLUX.1-schnell"},
        },
    },
}

NEG_DEFAULT = ("lowres, bad anatomy, bad hands, worst quality, low quality, blurry, "
               "multiple people, cropped, out of frame, close-up, upper body, portrait, "
               "watermark, signature")


# ---------------------------------------------------------------- state / config
def load_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(DEFAULT_CONFIG, indent=2), encoding="utf-8")
    return json.loads(json.dumps(DEFAULT_CONFIG))


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"providers": {}}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def record_run(rec: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with open(BENCH_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def http_json(url: str, payload: dict | None = None, headers: dict | None = None,
              timeout: int = 60, method: str | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data else "GET"),
                                 headers={"Content-Type": "application/json", "User-Agent": "knight-2d-lab", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    try:
        return json.loads(body.decode("utf-8"))
    except Exception:
        return body


def http_image(url: str, payload: dict | None = None, headers: dict | None = None,
               timeout: int = 300) -> bytes:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json", "User-Agent": "knight-2d-lab", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


# ---------------------------------------------------------------- health
def comfyui_up() -> bool:
    try:
        http_json(COMFY_HOST + "/system_stats", timeout=4)
        return True
    except Exception:
        return False


def provider_status(pid: str, cfg: dict, state: dict) -> dict:
    p = cfg["providers"][pid]
    st = state["providers"].get(pid, {})
    entry = {"id": pid, "kind": p["kind"], "enabled": p.get("enabled", True),
             "quality": p["quality"], "latency_sec": p["latency_sec"],
             "capabilities": p["capabilities"], "quota": p.get("quota", {})}
    missing = [e for e in p.get("env", []) if not os.environ.get(e)]
    entry["missing_env"] = missing
    if not entry["enabled"]:
        entry["status"] = "disabled"
    elif missing:
        entry["status"] = "credentials_missing"
    elif pid == "comfyui":
        entry["status"] = "available" if comfyui_up() else "offline"
    elif pid == "illustrious":
        entry["status"] = "available" if VENV_PY.exists() else "offline"
    elif pid == "sdcpp_vulkan":
        hw = hardware_state()
        vulkan = hw.get("backends", {}).get("vulkan", False)
        entry["status"] = "available" if (SD_CLI.exists() and vulkan) else "offline"
    elif pid == "local_cuda":
        hw = hardware_state()
        route = hw.get("routing", {}).get("local_cuda", {})
        if route.get("usable"):
            entry["status"] = "available"
            entry["cuda_env"] = route.get("python") or str(CUDA_ENV_PY)
        elif route.get("hardware"):
            entry["status"] = "runtime_missing"  # card installed, no CUDA torch env yet
        else:
            entry["status"] = "hardware_missing"
        entry["hardware_present"] = bool(route.get("hardware"))
    elif pid == "ai_horde":
        if st.get("cooldown_until", 0) > time.time():
            entry["status"] = "quota_exhausted"
        else:
            try:
                s = http_json(HORDE + "/status/heartbeat", timeout=8)
                entry["status"] = "available"
                entry["horde"] = s
            except Exception as e:
                entry["status"] = f"offline ({type(e).__name__})"
    else:
        entry["status"] = "available"  # credentials present; probed lazily on first use
    runs = st.get("runs", 0)
    ok = st.get("ok", 0)
    entry["runs"] = runs
    entry["success_rate"] = round(ok / runs, 3) if runs else None
    return entry


# ---------------------------------------------------------------- selection
def score(entry: dict, cfg: dict, want_caps: list, category: str = "") -> float | None:
    if entry["status"] not in ("available",):
        return None
    caps = set(entry["capabilities"])
    if not set(want_caps).issubset(caps):
        return None
    w = cfg["policy"]["weights"]
    q = entry["quality"] / 10.0
    lat = min(entry["latency_sec"], 3600) / 3600.0
    quota = entry["quota"]
    if quota.get("kind") == "unlimited-local":
        qfrac = 1.0
    elif quota.get("kind") == "daily-neurons":
        qfrac = max(0.0, 1.0 - quota.get("used_today", 0) / max(1, quota.get("free_per_day", 1)))
    else:
        qfrac = 0.6
    rel = entry["success_rate"] if entry["success_rate"] is not None else 0.6
    s = w["quality"] * q + w["latency"] * (1 - lat) + w["quota"] * qfrac + w["reliability"] * rel
    if category:
        best = 0.0
        for m in cfg.get("models", {}).values():
            if m.get("provider") == entry["id"]:
                best = max(best, m.get("strengths", {}).get(category, 0.0))
        s += w.get("strength", 0.0) * (best / 10.0)
    return round(s, 4)


def ranked(want_caps: list, cfg: dict, state: dict, category: str = "") -> list:
    rows = []
    for pid in cfg["providers"]:
        e = provider_status(pid, cfg, state)
        s = score(e, cfg, want_caps, category)
        if s is not None:
            rows.append((s, pid, e))
    rows.sort(key=lambda r: -r[0])
    return rows


# ---------------------------------------------------------------- provider adapters
def gen_comfyui(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
                pose_image: str | None, steps: int, hires_steps: int, cfg_scale: float,
                reference: str | None = None, denoise: float = 0.55) -> dict:
    if reference and not pose_image:
        wf_name = "img2img"
        wf = LAB / "workflows" / "knight_sdxl_img2img_api.json"
        dst = LAB / "comfy-src" / "input" / "reference.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(reference).read_bytes())
        sets = [f"2.inputs.text={prompt}", f"3.inputs.text={neg}",
                "4.inputs.image=reference.png", f"6.inputs.seed={seed}",
                f"6.inputs.steps={steps}", f"6.inputs.cfg={cfg_scale}",
                f"6.inputs.denoise={denoise}"]
    else:
        wf_name = "pose_hires" if pose_image else "txt2img_hires"
        wf = LAB / "workflows" / ("knight_sdxl_pose_hires_api.json" if pose_image else "knight_sdxl_hires_api.json")
        sets = [
            f"2.inputs.text={prompt}",
            f"3.inputs.text={neg}",
            f"4.inputs.width={width}",  # pose workflow node 4; absent in txt2img wf -> ignored below
            f"5.inputs.seed={seed}", f"5.inputs.steps={steps}", f"5.inputs.cfg={cfg_scale}",
            f"7.inputs.seed={seed}", f"7.inputs.steps={hires_steps}", f"7.inputs.cfg={cfg_scale}",
        ]
        if pose_image:
            dst = LAB / "comfy-src" / "input" / "pose_router.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(pose_image).read_bytes())
            sets.append("10.inputs.image=pose_router.png")
    wf_json = json.loads(wf.read_text(encoding="utf-8"))
    cmd = [str(VENV_PY), str(LAB / "scripts" / "comfy_client.py"), "run", "--workflow", str(wf),
           "--out", str(out), "--timeout", "5400"]
    for s in sets:
        path = s.split("=", 1)[0].split(".")
        node = wf_json.get(path[0])
        ok = node is not None
        for p in path[1:-1]:
            ok = ok and isinstance(node, dict) and p in node
            node = node[p] if ok else None
        ok = ok and isinstance(node, dict) and path[-1] in node
        if ok:
            cmd += ["--set", s]
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = (r.stdout or r.stderr or "").strip().splitlines()[-3:]
    return {"ok": r.returncode == 0 and out.exists(), "tail": tail, "model": wf_name}


def gen_illustrious(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
                    steps: int, cfg_scale: float) -> dict:
    cmd = [str(VENV_PY), str(LAB / "scripts" / "gen_characters.py"),
           "--prompt", prompt, "--negative", neg, "--out", str(out), "--seed", str(seed),
           "--model", "OnomaAIResearch/Illustrious-XL-v2.0",
           "--steps", str(steps), "--cfg", str(cfg_scale), "--scheduler", "dpmpp_2m_karras",
           "--width", str(width), "--height", str(height), "--decode", "gpu"]
    env = {**os.environ, "MIOPEN_FIND_MODE": "FAST"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    tail = (r.stdout or r.stderr or "").strip().splitlines()[-3:]
    return {"ok": r.returncode == 0 and out.exists(), "tail": tail, "model": "Illustrious-XL-v2.0"}


def gen_sdcpp(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
              steps: int, cfg_scale: float, model: str) -> dict:
    """stable-diffusion.cpp on the RX 6700 XT (Vulkan workarounds handled by sdcpp.py)."""
    cmd = [sys.executable, str(SDCPP), "generate", "--model", model or "dreamshaper_xl",
           "--prompt", prompt, "--negative", neg, "--width", str(width),
           "--height", str(height), "--seed", str(seed), "--out", str(out),
           "--steps", str(min(steps, 8)), "--cfg", str(cfg_scale)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    tail = (r.stdout or r.stderr or "").strip().splitlines()[-3:]
    return {"ok": r.returncode == 0 and out.exists(), "tail": tail, "model": model or "dreamshaper_xl"}


def gen_local_cuda(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
                   steps: int, cfg_scale: float, model: str) -> dict:
    """PyTorch CUDA path for an NVIDIA card on this host (auto-discovered)."""
    py = cuda_interpreter()
    if not py:
        return {"ok": False, "tail": ["no CUDA torch interpreter discovered"]}
    cmd = [py, str(LAB / "scripts" / "gen_characters.py"), "--prompt", prompt,
           "--negative", neg, "--out", str(out), "--seed", str(seed),
           "--model", model or "G:/LocalLLM/comfy-models/checkpoints/dreamshaper-xl-lightning.safetensors",
           "--steps", str(steps), "--cfg", str(cfg_scale), "--scheduler", "dpmpp_2m_karras",
           "--width", str(width), "--height", str(height), "--decode", "gpu"]
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("DIFFUSERS_OFFLINE", "1")
    env.setdefault("HF_HOME", r"G:\LocalLLM\huggingface-cache")
    env.setdefault("HF_HUB_CACHE", r"G:\LocalLLM\huggingface-cache\hub")
    env.setdefault("TEMP", r"G:\Grijalva Studio\temp")
    env.setdefault("TMP", env["TEMP"])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
    tail = (r.stdout or r.stderr or "").strip().splitlines()[-3:]
    return {"ok": r.returncode == 0 and out.exists(), "tail": tail, "model": model or "dreamshaper_xl_lightning"}


def gen_ai_horde(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
                 steps: int, cfg_scale: float, source_image: str | None, denoise: float,
                 controlnet: str | None, model_allow: list, max_wait: int = 900) -> dict:
    body = {
        "prompt": f"{prompt} ### {neg}" if neg else prompt,
        "params": {"width": width, "height": height, "steps": steps, "cfg_scale": cfg_scale,
                    "karras": True, "n": 1, "sampler_name": "k_euler_a"},
        "nsfw": False, "r2": True, "censor_nsfw": False,
        "models": model_allow or [],
    }
    if seed:
        body["params"]["seed"] = str(seed)
    if source_image:
        body["source_image"] = base64.b64encode(Path(source_image).read_bytes()).decode()
        body["source_processing"] = "img2img"
        body["params"]["denoising_strength"] = denoise
    if controlnet:
        body["controlnet"] = {"control_type": "pose", "image": base64.b64encode(Path(controlnet).read_bytes()).decode()}
    headers = {"apikey": HORDE_KEY}
    try:
        sub = http_json(HORDE + "/generate/async", body, headers=headers, timeout=60)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        if e.code == 429:  # anonymous pool saturated: cool down before retrying
            state = load_state()
            st = state.setdefault("providers", {}).setdefault("ai_horde", {})
            st["cooldown_until"] = time.time() + 1800
            save_state(state)
        return {"ok": False, "tail": [f"submit HTTP {e.code}: {detail}"]}
    jid = sub.get("id")
    if not jid:
        return {"ok": False, "tail": [f"no job id: {sub}"]}
    t0 = time.time()
    while time.time() - t0 < max_wait:
        time.sleep(6)
        chk = http_json(f"{HORDE}/generate/check/{jid}", timeout=30)
        if chk.get("faulted"):
            return {"ok": False, "tail": [f"faulted: {chk}"]}
        if chk.get("done") or chk.get("finished", 0) >= 1:
            break
    else:
        try:
            http_json(f"{HORDE}/generate/status/{jid}", method="DELETE", timeout=30)
        except Exception:
            pass
        return {"ok": False, "tail": ["timeout waiting in Horde queue"]}
    st = http_json(f"{HORDE}/generate/status/{jid}", timeout=60)
    gens = st.get("generations") or []
    if not gens:
        return {"ok": False, "tail": [f"no generations: {json.dumps(st)[:300]}"]}
    img = gens[0].get("img")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = http_image(img, timeout=180)
    out.write_bytes(data)
    return {"ok": True, "tail": [f"horde model {gens[0].get('model')} seed {gens[0].get('seed')}"],
            "model": gens[0].get("model", "horde")}


def gen_cloudflare(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
                   steps: int, cfg_scale: float, model: str) -> dict:
    acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/run/{model}"
    body = {"prompt": prompt, "negative_prompt": neg, "width": width, "height": height,
            "seed": seed, "num_steps": min(steps, 8)}
    try:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                      headers={"Authorization": f"Bearer {token}",
                                               "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            data = r.read()
            ctype = r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return {"ok": False, "tail": [f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"]}
    if ctype.startswith("image/"):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return {"ok": True, "tail": [f"image {ctype}"], "model": model}
    return {"ok": False, "tail": [data.decode("utf-8", "replace")[:400]]}


def gen_nvidia(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
               steps: int, cfg_scale: float, pcfg: dict) -> dict:
    model = pcfg["models"]["default"]
    url = pcfg["models"].get("endpoint", "https://ai.api.nvidia.com/v1/genai/{model}").format(model=model)
    key = os.environ.get("NVIDIA_API_KEY")
    body = {"prompt": prompt, "negative_prompt": neg, "width": width, "height": height,
            "seed": seed, "steps": min(steps, 8), "cfg_scale": cfg_scale}
    try:
        data = http_image(url, body, headers={"Authorization": f"Bearer {key}"}, timeout=180)
    except urllib.error.HTTPError as e:
        return {"ok": False, "tail": [f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return {"ok": True, "tail": ["nvidia nim image"], "model": model}


def gen_huggingface(prompt: str, neg: str, width: int, height: int, seed: int, out: Path,
                    steps: int, cfg_scale: float, pcfg: dict) -> dict:
    model = pcfg["models"]["default"]
    url = f"https://api-inference.huggingface.co/models/{urllib.parse.quote(model)}"
    token = os.environ.get("HF_TOKEN")
    try:
        data = http_image(url, {"inputs": prompt, "parameters": {"negative_prompt": neg,
                                                               "width": width, "height": height,
                                                               "num_inference_steps": min(steps, 8)}},
                          headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=180)
    except urllib.error.HTTPError as e:
        return {"ok": False, "tail": [f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return {"ok": True, "tail": ["hf inference"], "model": model}


def generate_on(pid: str, cfg: dict, args, out: Path) -> dict:
    p = cfg["providers"][pid]
    common = dict(prompt=args.prompt, neg=args.negative, width=args.width, height=args.height,
                  seed=args.seed, out=out, steps=args.steps, cfg_scale=args.cfg)
    t0 = time.time()
    try:
        if pid == "comfyui":
            r = gen_comfyui(pose_image=args.pose, hires_steps=args.hires_steps,
                            reference=args.reference, denoise=args.denoise, **common)
        elif pid == "illustrious":
            r = gen_illustrious(**common)
        elif pid == "sdcpp_vulkan":
            r = gen_sdcpp(model=args.model or p["models"].get("default", ""), **common)
        elif pid == "local_cuda":
            r = gen_local_cuda(model=args.model or p["models"].get("default", ""), **common)
        elif pid == "ai_horde":
            r = gen_ai_horde(source_image=args.reference, denoise=args.denoise,
                             controlnet=args.pose, model_allow=p["models"].get("allow", []),
                             max_wait=args.max_wait, **common)
        elif pid == "cloudflare":
            r = gen_cloudflare(model=args.model or p["models"]["default"], **common)
        elif pid == "nvidia_nim":
            r = gen_nvidia(pcfg=p, **common)
        elif pid == "huggingface":
            r = gen_huggingface(pcfg=p, **common)
        else:
            r = {"ok": False, "tail": [f"unknown provider {pid}"]}
    except Exception as e:  # adapter crashes are recorded, never hidden
        r = {"ok": False, "tail": [f"{type(e).__name__}: {e}"]}
    r.update(provider=pid, sec=round(time.time() - t0, 1), when=time.strftime("%Y-%m-%dT%H:%M:%S"),
             out=str(out), width=args.width, height=args.height, seed=args.seed,
             pose=bool(args.pose), reference=bool(args.reference))
    state = load_state()
    st = state["providers"].setdefault(pid, {})
    st["runs"] = st.get("runs", 0) + 1
    st["ok"] = st.get("ok", 0) + (1 if r["ok"] else 0)
    st["last_sec"] = r["sec"]
    st["last_when"] = r["when"]
    save_state(state)
    record_run({k: r[k] for k in ("provider", "ok", "sec", "when", "out", "width", "height",
                                  "seed", "pose", "reference", "model") if k in r})
    return r


# ---------------------------------------------------------------- commands
def cmd_providers(args) -> int:
    cfg, state = load_config(), load_state()
    for pid in cfg["providers"]:
        e = provider_status(pid, cfg, state)
        print(f"{pid:12} {e['status']:20} q={e['quality']:<4} lat~{e['latency_sec']:>4}s "
              f"runs={e['runs']:<3} ok={e['success_rate'] if e['success_rate'] is not None else '-':<5} "
              f"caps={','.join(e['capabilities'])}"
              + (f" missing={','.join(e['missing_env'])}" if e["missing_env"] else ""))
    return 0


def cmd_select(args) -> int:
    cfg, state = load_config(), load_state()
    want = [c.strip() for c in args.capabilities.split(",") if c.strip()]
    rows = ranked(want, cfg, state, args.category)
    if not rows:
        print(f"[router] no provider satisfies {want}", file=sys.stderr)
        return 1
    print(f"[router] requirements={want}")
    for s, pid, e in rows:
        print(f"  {s:6.3f}  {pid:12} quality={e['quality']} latency~{e['latency_sec']}s")
    return 0


def cmd_generate(args) -> int:
    cfg, state = load_config(), load_state()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.provider and args.provider != "auto":
        pid = args.provider
    else:
        want = ["txt2img"] + (["pose"] if args.pose else []) + (["hires"] if args.hires else []) \
               + (["img2img"] if args.reference else [])
        rows = ranked(want, cfg, state, args.category)
        if not rows:
            print(f"[router] no free provider available for {want}", file=sys.stderr)
            return 1
        pid = rows[0][1]
        print(f"[router] selected {pid} (score {rows[0][0]}) for {want}")
    r = generate_on(pid, cfg, args, out)
    print(f"[router] {'OK' if r['ok'] else 'FAIL'} {pid} {r['sec']}s -> {out}")
    for line in r.get("tail", []):
        print(f"  {line}")
    return 0 if r["ok"] else 1


def cmd_candidates(args) -> int:
    """Parallel candidate fan-out: N seeds on one provider, or one per provider."""
    cfg, state = load_config(), load_state()
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    jobs = []
    if args.providers and args.providers != "auto":
        pids = [p.strip() for p in args.providers.split(",")]
        for i in range(args.n):
            jobs.append((pids[i % len(pids)], args.seed + i))
    else:
        want = ["txt2img"] + (["pose"] if args.pose else []) + (["hires"] if args.hires else [])
        rows = ranked(want, cfg, state, args.category)
        if not rows:
            print(f"[router] no free provider available for {want}", file=sys.stderr)
            return 1
        pid = rows[0][1]
        for i in range(args.n):
            jobs.append((pid, args.seed + i))
    def one(job):
        pid, seed = job
        a = argparse.Namespace(**vars(args))
        a.seed = seed
        out = d / f"{pid}_{seed}.png"
        r = generate_on(pid, cfg, a, out)
        return {"provider": pid, "seed": seed, "ok": r["ok"], "sec": r["sec"], "out": str(out),
                "tail": r.get("tail", [])}
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        results = list(ex.map(one, jobs))
    print(json.dumps(results, indent=2))
    (d / "candidates.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0 if any(r["ok"] for r in results) else 1


def cmd_bench(args) -> int:
    if not BENCH_PATH.exists():
        print("[bench] no runs recorded yet")
        return 0
    rows = [json.loads(l) for l in BENCH_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by = {}
    for r in rows:
        b = by.setdefault(r["provider"], {"runs": 0, "ok": 0, "sec": []})
        b["runs"] += 1
        b["ok"] += 1 if r["ok"] else 0
        b["sec"].append(r["sec"])
    print(f"{'provider':12} {'runs':>4} {'ok':>4} {'mean_s':>8} {'min_s':>8} {'max_s':>8}")
    for pid, b in sorted(by.items()):
        secs = b["sec"]
        print(f"{pid:12} {b['runs']:>4} {b['ok']:>4} {sum(secs)/len(secs):>8.1f} {min(secs):>8.1f} {max(secs):>8.1f}")
    print(f"ledger: {BENCH_PATH}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("providers").set_defaults(fn=cmd_providers)
    p = sub.add_parser("select"); p.add_argument("--capabilities", default="txt2img"); p.add_argument("--category", default="")
    p.set_defaults(fn=cmd_select)

    def common(p):
        p.add_argument("--prompt", required=True)
        p.add_argument("--negative", default=NEG_DEFAULT)
        p.add_argument("--width", type=int, default=832)
        p.add_argument("--height", type=int, default=1216)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--steps", type=int, default=28)
        p.add_argument("--hires-steps", type=int, default=16)
        p.add_argument("--cfg", type=float, default=5.5)
        p.add_argument("--provider", default="auto")
        p.add_argument("--model", default="")
        p.add_argument("--pose", default="")
        p.add_argument("--reference", default="")
        p.add_argument("--denoise", type=float, default=0.5)
        p.add_argument("--hires", action="store_true")
        p.add_argument("--max-wait", type=int, default=900)
        p.add_argument("--category", default="", help="artistic category for strength-based routing")

    p = sub.add_parser("generate"); common(p); p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_generate)
    p = sub.add_parser("candidates"); common(p)
    p.add_argument("--n", type=int, default=4); p.add_argument("--dir", required=True)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--providers", default="auto")
    p.set_defaults(fn=cmd_candidates)
    sub.add_parser("bench").set_defaults(fn=cmd_bench)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
