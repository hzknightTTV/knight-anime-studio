"""Free cloud image generation and editing for KNIGHT Anime Studio (no GPU).

Live-verified 2026-12-19 from this lab: every provider below answered without
any credential and returned a real decodable image. Credentials are resolved by
environment-variable NAME only - values are never read into logs or output.

Providers
---------
pollinations   Pollinations Classic GET API (https://image.pollinations.ai).
               Keyless, model `sana`, one image per 45 s per IP, output scaled
               to fit a 768x768 area. A POLLINATIONS_API_KEY unlocks the newer
               gen.pollinations.ai API (flux/kontext models, image edits).
hf-schnell     Public Hugging Face Space black-forest-labs/FLUX.1-schnell
               (Gradio /infer, txt2img). Shared queue, no token.
hf-kontext     Public Hugging Face Space black-forest-labs/FLUX.1-Kontext-Dev
               (Gradio /lambda preprocess + /infer, image editing).
hf-kolors      Public Hugging Face Space Kwai-Kolors/Kolors (Gradio /infer,
               txt2img with an optional IP-adapter reference image).
ai_horde       AI Horde crowdsourced SDXL/SD15 (anonymous key 0000000000, or
               AIHORDE_API_KEY for queue priority). Anonymous pool may be
               saturated - a 429 is reported as-is, never hidden.
cloudflare     Cloudflare Workers AI REST API (needs CLOUDFLARE_API_TOKEN +
               CLOUDFLARE_ACCOUNT_ID). 10,000 free neurons per day shared by every
               Workers AI model, resets 00:00 UTC. FLUX.2 Klein 4B is the cheap
               reference-based edit model (multipart, up to 4 input images below
               512x512, fixed 4 steps); FLUX.1 schnell is the cheapest t2i.
               Quota guard: neurons are NOT reported in API responses, so local
               estimates from the published rates are tracked in
               outputs/cloud/quota.json and marked as estimates, never as usage.

Blocked in this environment (no credential present): huggingface inference
(HF_TOKEN), openrouter image models (OPENROUTER_API_KEY), pollinations gen/edit
(POLLINATIONS_API_KEY), zhipu CogView-3-Flash (ZHIPUAI_API_KEY). Cloudflare is
configured but BLOCKED until CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID exist.
NVIDIA is key-authenticated (KNIGHT_VOICE_CLOUD_KEY works) but its image endpoint
was retired on 2026-12-06 (HTTP 410) and the catalog has no image model.

Usage
-----
  python scripts/cloud_image.py list
  python scripts/cloud_image.py test
  python scripts/cloud_image.py test --provider hf-kontext
  python scripts/cloud_image.py generate --provider pollinations --prompt "red fox"
  python scripts/cloud_image.py edit --provider hf-kontext --image outputs/studio/knight_operator_v4/rgba.png --prompt "sunset background"
"""
import argparse
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import requests
from PIL import Image

LAB = Path(__file__).resolve().parent.parent
CLOUD_DIR = LAB / "outputs" / "cloud"
BENCH_PATH = CLOUD_DIR / "bench.jsonl"
QUOTA_PATH = CLOUD_DIR / "quota.json"
UA = {"User-Agent": "knight-2d-lab/1.0"}
HORDE = "https://aihorde.net/api/v2"
HORDE_ANON = "0000000000"  # documented public anonymous key, not a secret
DEFAULT_PROMPT = "a red fox sitting in a snowy forest, oil painting"
CF_BASE = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
CF_FREE_NEURONS_DAY = 10000   # official free allocation, shared by all Workers AI models
CF_QUOTA_BUDGET = 9000        # local guard: stop before the hard 10,000 limit
CF_MAX_INPUT_PX = 512        # "All input images must be smaller than 512x512"

PROVIDERS = {
    "pollinations": {
        "kind": "pollinations", "caps": ["txt2img"], "models": ["sana"],
        "auth_env": ["POLLINATIONS_API_KEY"], "auth_required": False,
        "free": "keyless classic: 1 image/45 s per IP, <=768x768 area, model sana; key unlocks gen API + kontext edits",
        "endpoint": "https://image.pollinations.ai/prompt/{prompt}",
        "max_area": 768 * 768,
    },
    "hf-schnell": {
        "kind": "gradio", "caps": ["txt2img"],
        "host": "black-forest-labs-flux-1-schnell", "api": "infer",
        "auth_env": [], "auth_required": False,
        "free": "public Space, shared ZeroGPU queue, no token; anonymous quota ran out after ~50 s of GPU use in testing",
        "params": ["prompt", "seed", "randomize_seed", "width", "height", "num_inference_steps"],
        "defaults": {"steps": 4},
    },
    "hf-kontext": {
        "kind": "gradio", "caps": ["edit", "img2img"],
        "host": "black-forest-labs-flux-1-kontext-dev", "api": "infer",
        "preprocess": "lambda",
        "auth_env": [], "auth_required": False,
        "free": "public Space, shared ZeroGPU queue, no token; anonymous quota ran out after ~50 s of GPU use in testing",
        "params": ["input_image", "prompt", "seed", "randomize_seed", "guidance_scale", "steps"],
        "defaults": {"steps": 28, "guidance": 2.5},
    },
    "hf-kolors": {
        "kind": "gradio", "caps": ["txt2img"],
        "host": "kwai-kolors-kolors", "api": "infer",
        "auth_env": [], "auth_required": False,
        "free": "public Space, shared ZeroGPU queue, no token; anonymous quota ran out after ~50 s of GPU use in testing",
        "params": ["prompt", "ip_adapter_image", "ip_adapter_scale", "negative_prompt",
                   "seed", "randomize_seed", "width", "height", "guidance_scale", "num_inference_steps"],
        "defaults": {"steps": 25, "guidance": 5.0},
    },
    "ai_horde": {
        "kind": "horde", "caps": ["txt2img", "img2img"],
        "auth_env": ["AIHORDE_API_KEY"], "auth_required": False,
        "free": "anonymous key 0000000000 (lowest queue priority); a free account key raises priority",
        "endpoint": HORDE,
    },
    "cloudflare": {
        "kind": "cloudflare", "caps": ["txt2img", "img2img", "edit"],
        "auth_env": ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"], "auth_required": True,
        "free": "10,000 neurons/day shared across Workers AI (resets 00:00 UTC); Text-to-Image 720 rpm",
        "endpoint": CF_BASE,
        "default": "flux-2-klein-4b",
        "prefer_edit": "flux-2-klein-4b",
        # Neuron rates: developers.cloudflare.com/workers-ai/platform/pricing (2026-12-14)
        "models": {
            "flux-2-klein-4b": {"id": "@cf/black-forest-labs/flux-2-klein-4b", "mode": "multipart",
                                "edit": True, "steps": 4, "in_tile": 5.37, "out_tile": 26.05},
            "flux-1-schnell": {"id": "@cf/black-forest-labs/flux-1-schnell", "mode": "json",
                               "edit": False, "steps": 4, "max_steps": 8, "tile": 4.80, "step": 9.60},
            "flux-2-klein-9b": {"id": "@cf/black-forest-labs/flux-2-klein-9b", "mode": "multipart",
                                "edit": True, "first_mp": 1363.64, "next_mp": 181.82, "in_mp": 181.82},
            "flux-2-dev": {"id": "@cf/black-forest-labs/flux-2-dev", "mode": "multipart",
                           "edit": True, "steps": 25, "in_tile_step": 18.75, "out_tile_step": 37.50},
            "lucid-origin": {"id": "@cf/leonardo/lucid-origin", "mode": "json",
                             "edit": False, "tile": 636.00, "step": 12.00},
            "phoenix-1.0": {"id": "@cf/leonardo/phoenix-1.0", "mode": "json",
                           "edit": False, "tile": 530.00, "step": 10.00},
        },
    },
}

# Providers whose adapters exist in image_router.py but that cannot run here.
BLOCKED = {
    "huggingface": ["HF_TOKEN"],
    "nvidia_nim": ["NVIDIA_API_KEY", "NGC_API_KEY"],
    "openrouter": ["OPENROUTER_API_KEY"],
    "zhipu": ["ZHIPUAI_API_KEY"],
}


# ---------------------------------------------------------------- helpers
def auth_status(pid: str) -> str:
    """Credential state by env-var NAME only - values are never touched."""
    p = PROVIDERS[pid]
    names = p.get("auth_env", [])
    if not names:
        return "none needed"
    present = [n for n in names if os.environ.get(n)]
    if present:
        return f"{present[0]} present"
    tag = "missing" if p.get("auth_required") else "optional"
    return f"{tag}: {', '.join(names)}"


def sniff(data: bytes):
    """Return (format, width, height) for real image bytes, else None."""
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        return im.format, im.size[0], im.size[1]
    except Exception:
        return None


def save_image(data: bytes, pid: str, kind: str, seed: int, out: str | None = None) -> Path:
    meta = sniff(data)
    if meta is None:
        head = data[:200].decode("utf-8", "replace")
        raise RuntimeError(f"response is not an image: {head!r}")
    fmt, w, h = meta
    if out:
        p = Path(out)
    else:
        ext = {"JPEG": ".jpg", "WEBP": ".webp", "PNG": ".png", "GIF": ".gif"}.get(fmt, ".img")
        p = CLOUD_DIR / pid / f"{kind}_{seed}{ext}"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def http_bytes(url: str, payload: dict | None = None, headers: dict | None = None,
               timeout: int = 300):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json", **UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", ""), r.status


def record(rec: dict) -> None:
    BENCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BENCH_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def result(pid: str, kind: str, ok: bool, sec: float, out: Path | None, extra: dict,
           error: str = "") -> dict:
    rec = {"provider": pid, "kind": kind, "ok": ok, "sec": round(sec, 1),
           "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "out": str(out) if out else None,
           "error": error, **extra}
    record(rec)
    return rec


# ---------------------------------------------------------------- pollinations
def pollinations_generate(prompt: str, width: int, height: int, seed: int,
                          model: str = "", out: str | None = None) -> dict:
    p = PROVIDERS["pollinations"]
    area = max(1, width * height)
    if area > p["max_area"]:  # classic API silently scales to fit; keep the aspect
        scale = (p["max_area"] / area) ** 0.5
        width, height = int(width * scale), int(height * scale)
    key = os.environ.get("POLLINATIONS_API_KEY")
    model = model or "sana"
    if key:  # newer API - header carries the key, never the URL
        url = ("https://gen.pollinations.ai/image/" + urllib.parse.quote(prompt)
               + f"?model={urllib.parse.quote(model)}&width={width}&height={height}&seed={seed}")
        headers = {"Authorization": f"Bearer {key}"}
    else:
        if model not in p["models"]:
            raise RuntimeError(f"keyless classic serves only {p['models']}; {model} needs POLLINATIONS_API_KEY")
        url = (p["endpoint"].format(prompt=urllib.parse.quote(prompt))
               + f"?width={width}&height={height}&seed={seed}&nologo=true")
        headers = {}
    t0 = time.time()
    try:
        data, ctype, status = http_bytes(url, headers=headers, timeout=180)
    except urllib.error.HTTPError as e:
        detail = e.read()[:400].decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from None
    path = save_image(data, "pollinations", "t2i", seed, out)
    fmt, w, h = sniff(data)
    return result("pollinations", "txt2img", True, time.time() - t0, path,
                  {"model": model, "width": w, "height": h, "format": fmt, "bytes": len(data),
                   "http": status, "ctype": ctype})


def pollinations_edit(image: str, prompt: str, model: str = "black-forest-labs/flux.1-kontext-pro",
                      out: str | None = None) -> dict:
    key = os.environ.get("POLLINATIONS_API_KEY")
    if not key:  # documented gen.pollinations.ai route, unverified here (no key)
        raise RuntimeError("BLOCKED: pollinations editing needs POLLINATIONS_API_KEY")
    t0 = time.time()
    with open(image, "rb") as f:
        r = requests.post("https://gen.pollinations.ai/v1/images/edits",
                          headers={**UA, "Authorization": f"Bearer {key}"},
                          files={"image": (Path(image).name, f, "image/png")},
                          data={"prompt": prompt, "model": model}, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
    path = save_image(r.content, "pollinations", "edit", 0, out)
    fmt, w, h = sniff(r.content)
    return result("pollinations", "edit", True, time.time() - t0, path,
                  {"model": model, "width": w, "height": h, "format": fmt, "bytes": len(r.content)})


# ---------------------------------------------------------------- gradio spaces
def space_url(pid: str, path: str = "") -> str:
    return f"https://{PROVIDERS[pid]['host']}.hf.space{path}"


def sse_last(stream: str):
    event, last = None, None
    for line in stream.splitlines():
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            last = (event, line.split(":", 1)[1].strip())
    if last is None:
        raise RuntimeError("gradio returned no events: " + stream[-300:])
    return last


def gradio_call(pid: str, api: str, data: list, timeout: int = 600) -> list:
    r = requests.post(space_url(pid, f"/gradio_api/call/{api}"), json={"data": data},
                      headers=UA, timeout=60)
    r.raise_for_status()
    eid = r.json().get("event_id")
    stream = requests.get(space_url(pid, f"/gradio_api/call/{api}/{eid}"),
                          headers=UA, timeout=timeout).text
    event, payload = sse_last(stream)
    if event == "error":
        raise RuntimeError(f"gradio error event: {payload[:400]}")
    return json.loads(payload)


def gradio_upload(pid: str, path: str) -> str:
    import mimetypes
    mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        r = requests.post(space_url(pid, "/gradio_api/upload"),
                          files={"files": (Path(path).name, f, mime)}, headers=UA, timeout=120)
    r.raise_for_status()
    return r.json()[0]


def file_data(path: str) -> dict:
    return {"path": path, "meta": {"_type": "gradio.FileData"}}


def gradio_generate(pid: str, prompt: str, width: int, height: int, seed: int,
                    steps: int | None = None, out: str | None = None) -> dict:
    p = PROVIDERS[pid]
    d = p["defaults"]
    steps = steps or d["steps"]
    if pid == "hf-schnell":
        data = [prompt, seed, False, width, height, steps]
    elif pid == "hf-kolors":
        data = [prompt, None, 0.6, "lowres, blurry, watermark", seed, False,
                width, height, d["guidance"], steps]
    else:
        raise RuntimeError(f"{pid} does not support txt2img")
    t0 = time.time()
    res = gradio_call(pid, p["api"], data)
    f = res[0]
    img = requests.get(f["url"], headers=UA, timeout=180)
    img.raise_for_status()
    path = save_image(img.content, pid, "t2i", seed, out)
    fmt, w, h = sniff(img.content)
    return result(pid, "txt2img", True, time.time() - t0, path,
                  {"width": w, "height": h, "format": fmt, "bytes": len(img.content), "seed": res[-1]})


def gradio_edit(pid: str, image: str, prompt: str, seed: int,
                steps: int | None = None, out: str | None = None) -> dict:
    p = PROVIDERS[pid]
    t0 = time.time()
    uploaded = gradio_upload(pid, image)
    src = file_data(uploaded)
    if p.get("preprocess"):
        res = gradio_call(pid, p["preprocess"], [src])
        src = res[0]
    steps = steps or p["defaults"]["steps"]
    res = gradio_call(pid, p["api"], [src, prompt, seed, False,
                                      p["defaults"]["guidance"], steps], timeout=900)
    f = res[0]
    img = requests.get(f["url"], headers=UA, timeout=180)
    img.raise_for_status()
    path = save_image(img.content, pid, "edit", seed, out)
    fmt, w, h = sniff(img.content)
    return result(pid, "edit", True, time.time() - t0, path,
                  {"width": w, "height": h, "format": fmt, "bytes": len(img.content), "seed": res[-1]})


# ---------------------------------------------------------------- ai horde
def horde_headers() -> dict:
    key = os.environ.get("AIHORDE_API_KEY") or HORDE_ANON
    return {"apikey": key, "Client-Agent": "knight-2d-lab:1.0",
            "User-Agent": "knight-2d-lab/1.0", "Content-Type": "application/json"}


def horde_generate(prompt: str, width: int, height: int, seed: int, steps: int = 20,
                   source_image: str | None = None, denoise: float = 0.6,
                   max_wait: int = 600, out: str | None = None) -> dict:
    body = {
        "prompt": f"{prompt} ### lowres, blurry, watermark",
        "params": {"width": width, "height": height, "steps": steps, "cfg_scale": 7.0,
                    "n": 1, "sampler_name": "k_euler_a", "karras": True, "seed": str(seed)},
        "nsfw": False, "r2": True, "censor_nsfw": False, "models": [],
    }
    if source_image:
        import base64
        body["source_image"] = base64.b64encode(Path(source_image).read_bytes()).decode()
        body["source_processing"] = "img2img"
        body["params"]["denoising_strength"] = denoise
    t0 = time.time()
    try:
        sub, _, _ = http_bytes(HORDE + "/generate/async", body, headers=horde_headers(), timeout=60)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode('utf-8', 'replace')}") from None
    jid = json.loads(sub).get("id")
    if not jid:
        raise RuntimeError(f"no job id: {sub[:300]}")
    deadline = time.time() + max_wait
    while time.time() < deadline:
        time.sleep(6)
        chk, _, _ = http_bytes(f"{HORDE}/generate/check/{jid}", headers=horde_headers(), timeout=30)
        c = json.loads(chk)
        if c.get("faulted"):
            raise RuntimeError(f"job faulted: {c}")
        if c.get("done") or c.get("finished", 0) >= 1:
            break
    else:
        try:
            http_bytes(f"{HORDE}/generate/status/{jid}", headers=horde_headers(), timeout=30)
        except Exception:
            pass
        raise RuntimeError(f"timeout after {max_wait}s in queue")
    st, _, _ = http_bytes(f"{HORDE}/generate/status/{jid}", headers=horde_headers(), timeout=60)
    gens = json.loads(st).get("generations") or []
    if not gens:
        raise RuntimeError(f"no generations: {st[:300]}")
    g = gens[0]
    data, _, _ = http_bytes(g["img"], timeout=180)
    path = save_image(data, "ai_horde", "t2i", seed, out)
    fmt, w, h = sniff(data)
    return result("ai_horde", "txt2img", True, time.time() - t0, path,
                  {"model": g.get("model"), "worker": g.get("worker_name"),
                   "width": w, "height": h, "format": fmt, "bytes": len(data)})


# ---------------------------------------------------------------- cloudflare
def cf_credentials() -> tuple:
    """Token and account id from env NAMES only - values are never printed."""
    token = os.environ.get("CLOUDFLARE_API_TOKEN")
    acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    missing = [n for n, v in (("CLOUDFLARE_API_TOKEN", token),
                             ("CLOUDFLARE_ACCOUNT_ID", acct)) if not v]
    if missing:
        raise RuntimeError("BLOCKED: needs " + " + ".join(missing))
    return token, acct


def cf_estimate(model_key: str, width: int, height: int, n_inputs: int = 0,
                steps: int | None = None):
    """Neurons from the published per-model rate. Arithmetic, not a measurement."""
    m = PROVIDERS["cloudflare"]["models"][model_key]
    tiles = max(1, -(-width // 512)) * max(1, -(-height // 512))  # ceil per axis
    if "in_tile" in m:  # klein 4B: flat per tile, fixed 4 steps included
        return round(tiles * m["out_tile"] + n_inputs * m["in_tile"], 2)
    if "tile" in m:  # schnell / leonardo: per tile + per step
        return round(tiles * m["tile"] + (steps or m["steps"]) * m["step"], 2)
    if "first_mp" in m:  # klein 9B: per megapixel
        mp = max(1.0, width * height / (1024 * 1024))
        return round(m["first_mp"] + max(0.0, mp - 1.0) * m["next_mp"] + n_inputs * m["in_mp"], 2)
    if "out_tile_step" in m:  # FLUX.2 dev: per tile per step
        st = steps or m["steps"]
        return round(tiles * st * m["out_tile_step"] + n_inputs * st * m["in_tile_step"], 2)
    return None


def utc_today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def load_quota() -> dict:
    if QUOTA_PATH.exists():
        doc = json.loads(QUOTA_PATH.read_text(encoding="utf-8"))
        if doc.get("date") == utc_today():
            return doc
    return {"date": utc_today(), "neurons_estimated_total": 0.0, "api_reported": False,
            "unknown": True, "entries": [],
            "note": "Workers AI does not report neurons in API responses; totals are local estimates from the published per-model rates."}


def save_quota(doc: dict) -> None:
    QUOTA_PATH.parent.mkdir(parents=True, exist_ok=True)
    QUOTA_PATH.write_text(json.dumps(doc, indent=2), encoding="utf-8")


def quota_check(estimate, budget: int) -> tuple:
    doc = load_quota()
    spent = doc.get("neurons_estimated_total", 0.0)
    if estimate is None:
        return doc, f"quota unknown for this model; estimated spend so far {spent:.1f}"
    if spent + estimate > budget:
        return doc, (f"quota guard: estimated {spent:.1f} spent + {estimate:.1f} for this call "
                     f"would exceed the local budget {budget} of {CF_FREE_NEURONS_DAY}/day")
    return doc, ""


def quota_record(model_key: str, estimate, api_usage, desc: str) -> dict:
    doc = load_quota()
    doc["entries"].append({"when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                           "model": model_key, "estimate": estimate, "api_usage": api_usage,
                           "request": desc})
    if api_usage is not None:  # only when the API itself reports it
        doc["neurons_estimated_total"] = round(doc.get("neurons_estimated_total", 0.0) + api_usage, 2)
        doc["api_reported"] = True
        doc["unknown"] = False
    elif estimate is not None:
        doc["neurons_estimated_total"] = round(doc.get("neurons_estimated_total", 0.0) + estimate, 2)
        doc["unknown"] = True
    else:
        doc["unknown"] = True
    save_quota(doc)
    return doc


def cf_usage(doc: dict, headers) -> float | None:
    """Neuron usage only if the API reports it - currently it does not."""
    if isinstance(doc, dict):
        for key in ("neurons", "neuron_usage"):
            if isinstance(doc.get(key), (int, float)):
                return float(doc[key])
        usage = doc.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("neurons"), (int, float)):
            return float(usage["neurons"])
    for h in ("cf-ai-neurons", "cf-ai-usage"):
        try:
            if headers.get(h):
                return float(headers[h])
        except (TypeError, ValueError):
            pass
    return None


def cf_prep_input(path: str) -> bytes:
    """RGB PNG below 512x512 on the longest side (Cloudflare's input constraint)."""
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    scale = min(1.0, (CF_MAX_INPUT_PX - 1) / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def cf_generate(prompt: str, width: int, height: int, seed: int, model: str = "",
                steps: int | None = None, images: list | None = None,
                out: str | None = None, budget: int = CF_QUOTA_BUDGET) -> dict:
    token, acct = cf_credentials()
    p = PROVIDERS["cloudflare"]
    images = images or []
    if len(images) > 4:
        raise RuntimeError("FLUX.2 models accept at most 4 input images")
    key = model if model in p["models"] else (p["prefer_edit"] if images else p["default"])
    m = p["models"][key]
    if images and not m.get("edit"):
        raise RuntimeError(f"{key} is text-to-image only; use {p['prefer_edit']} for reference edits")
    steps = steps or m.get("steps")
    estimate = cf_estimate(key, width, height, len(images), steps)
    doc, refuse = quota_check(estimate, budget)
    if refuse:
        raise RuntimeError(refuse)
    url = CF_BASE.format(account=acct, model=m["id"])
    headers = {"Authorization": f"Bearer {token}"}
    t0 = time.time()
    if m["mode"] == "multipart":
        fields = {"prompt": (None, prompt), "width": (None, str(width)),
                  "height": (None, str(height)), "seed": (None, str(seed))}
        if m.get("guidance"):
            fields["guidance"] = (None, str(m["guidance"]))
        for i, img in enumerate(images):
            fields[f"input_image_{i}"] = (Path(img).name, cf_prep_input(img), "image/png")
        r = requests.post(url, headers=headers, files=fields, timeout=300)
    else:
        body = {"prompt": prompt, "width": width, "height": height, "seed": seed}
        if steps and m.get("max_steps"):
            body["steps"] = min(steps, m["max_steps"])
        r = requests.post(url, headers=headers, json=body, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
    payload = r.json()
    if not payload.get("success", False):
        raise RuntimeError(f"API error: {json.dumps(payload.get('errors') or payload)[:400]}")
    b64 = (payload.get("result") or {}).get("image")
    if not b64:
        raise RuntimeError(f"no image in result: {json.dumps(payload)[:300]}")
    data = base64.b64decode(b64)
    usage = cf_usage(payload, r.headers)
    doc = quota_record(key, estimate, usage, f"{len(images)} input image(s), {width}x{height}, steps={steps}")
    path = save_image(data, "cloudflare", "edit" if images else "t2i", seed, out)
    fmt, w, h = sniff(data)
    return result("cloudflare", "edit" if images else "txt2img", True, time.time() - t0, path,
                  {"model": key, "width": w, "height": h, "format": fmt, "bytes": len(data),
                   "neurons_estimate": estimate, "neurons_api": usage,
                   "quota_estimated_total": doc.get("neurons_estimated_total"),
                   "quota_unknown": doc.get("unknown")})


# ---------------------------------------------------------------- dispatch
def run_generate(pid: str, a) -> dict:
    if pid == "pollinations":
        return pollinations_generate(a.prompt, a.width, a.height, a.seed, a.model, a.out)
    if PROVIDERS[pid]["kind"] == "gradio":
        return gradio_generate(pid, a.prompt, a.width, a.height, a.seed, a.steps, a.out)
    if pid == "ai_horde":
        return horde_generate(a.prompt, a.width, a.height, a.seed, a.steps or 20,
                              max_wait=a.max_wait, out=a.out)
    if pid == "cloudflare":
        return cf_generate(a.prompt, a.width, a.height, a.seed, a.model, a.steps,
                           out=a.out, budget=a.budget)
    raise RuntimeError(f"no generator for {pid}")


def run_edit(pid: str, a) -> dict:
    if pid == "pollinations":
        return pollinations_edit(a.image, a.prompt, out=a.out)
    if PROVIDERS[pid]["kind"] == "gradio" and "edit" in PROVIDERS[pid]["caps"]:
        return gradio_edit(pid, a.image, a.prompt, a.seed, a.steps, a.out)
    if pid == "ai_horde":
        return horde_generate(a.prompt, 512, 512, a.seed, source_image=a.image, out=a.out)
    if pid == "cloudflare":
        return cf_generate(a.prompt, a.width, a.height, a.seed, a.model, a.steps,
                           images=[a.image], out=a.out, budget=a.budget)
    raise RuntimeError(f"{pid} has no edit adapter")


# ---------------------------------------------------------------- commands
def cmd_list(args) -> int:
    print(f"{'provider':12} {'caps':22} {'auth':34} free")
    for pid, p in PROVIDERS.items():
        print(f"{pid:12} {','.join(p['caps']):22} {auth_status(pid):34} {p['free']}")
    print("\nblocked (no credential in this environment):")
    for pid, env in BLOCKED.items():
        print(f"{pid:12} needs {', '.join(env)}")
    return 0


def cmd_test(args) -> int:
    pids = list(PROVIDERS) if args.provider == "all" else [s.strip() for s in args.provider.split(",")]
    edit_src = args.edit_image
    if edit_src and not Path(edit_src).exists():
        print(f"[test] edit source not found: {edit_src}", file=sys.stderr)
        return 2
    ok_all = True
    for pid in pids:
        p = PROVIDERS[pid]
        ns = argparse.Namespace(prompt=args.prompt, width=args.width or (1024 if p["kind"] == "gradio" else 768),
                                height=args.height or (1024 if p["kind"] == "gradio" else 768),
                                seed=args.seed, model="", steps=None, out=None,
                                max_wait=args.max_wait, image=edit_src, budget=args.budget)
        try:
            r = run_generate(pid, ns)
            print(json.dumps(r))
        except Exception as e:
            ok_all = False
            r = result(pid, "txt2img", False, 0.0, None, {}, error=f"{type(e).__name__}: {e}")
            print(json.dumps(r))
        if edit_src and ("edit" in p["caps"] or "img2img" in p["caps"]):
            ns.image, ns.prompt, ns.out = edit_src, args.edit_prompt, None
            try:
                r = run_edit(pid, ns)
                print(json.dumps(r))
            except Exception as e:
                ok_all = False
                print(json.dumps(result(pid, "edit", False, 0.0, None, {},
                                        error=f"{type(e).__name__}: {e}")))
    return 0 if ok_all else 1


def cmd_models(args) -> int:
    for pid, p in PROVIDERS.items():
        if args.provider != "all" and pid != args.provider:
            continue
        print(pid)
        if pid == "cloudflare":
            for key, m in p["models"].items():
                tags = ["edit" if m.get("edit") else "t2i"]
                if key == p["default"]:
                    tags.append("default")
                if key == p["prefer_edit"]:
                    tags.append("preferred-edit")
                print(f"  {key:18} {m['id']:44} {','.join(tags)}")
        elif p.get("models"):
            print(f"  {','.join(p['models'])}")
        else:
            print("  (models defined by the Space)")
    return 0


def cmd_generate(args) -> int:
    if args.provider not in PROVIDERS:
        print(f"[cloud] unknown provider {args.provider}; use `list`", file=sys.stderr)
        return 2
    try:
        r = run_generate(args.provider, args)
    except Exception as e:
        print(json.dumps({"provider": args.provider, "ok": False, "error": f"{type(e).__name__}: {e}"}))
        return 1
    print(json.dumps(r))
    return 0


def cmd_edit(args) -> int:
    if args.provider not in PROVIDERS:
        print(f"[cloud] unknown provider {args.provider}; use `list`", file=sys.stderr)
        return 2
    try:
        r = run_edit(args.provider, args)
    except Exception as e:
        print(json.dumps({"provider": args.provider, "ok": False, "error": f"{type(e).__name__}: {e}"}))
        return 1
    print(json.dumps(r))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    m = sub.add_parser("models")
    m.add_argument("--provider", default="all")
    m.set_defaults(fn=cmd_models)

    def common(p):
        p.add_argument("--provider", default="all")
        p.add_argument("--prompt", default=DEFAULT_PROMPT)
        p.add_argument("--width", type=int, default=0)
        p.add_argument("--height", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--steps", type=int, default=0)

    t = sub.add_parser("test")
    common(t)
    t.add_argument("--edit-image", default=str(LAB / "outputs" / "studio" / "knight_operator_v4" / "rgba.png"))
    t.add_argument("--edit-prompt", default="replace the background with a warm sunset over a city skyline")
    t.add_argument("--max-wait", type=int, default=600)
    t.add_argument("--budget", type=int, default=CF_QUOTA_BUDGET)
    t.set_defaults(fn=cmd_test)

    g = sub.add_parser("generate")
    common(g)
    g.add_argument("--model", default="")
    g.add_argument("--out", default="")
    g.add_argument("--max-wait", type=int, default=600)
    g.add_argument("--budget", type=int, default=CF_QUOTA_BUDGET)
    g.set_defaults(fn=cmd_generate, image="")

    e = sub.add_parser("edit")
    e.add_argument("--provider", required=True)
    e.add_argument("--image", required=True)
    e.add_argument("--prompt", required=True)
    e.add_argument("--model", default="")
    e.add_argument("--width", type=int, default=1024)
    e.add_argument("--height", type=int, default=1024)
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--steps", type=int, default=0)
    e.add_argument("--out", default="")
    e.add_argument("--budget", type=int, default=CF_QUOTA_BUDGET)
    e.set_defaults(fn=cmd_edit)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
