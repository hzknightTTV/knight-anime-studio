"""NightCafe-style iterative image evolution for KNIGHT Anime Studio.

Reproduces the workflow recovered from the historical NightCafe archive:
start from an existing image, then gradually evolve it with weighted positive
and negative prompts, low noise (5-15%), adjustable refiner share (20-50%),
seed locking and branching history - instead of regenerating from scratch.

Weight syntax (A1111/NightCafe style): "(phrase:1.2)", "(bad anatomy:-0.3)".
How each provider consumes weights is NOT assumed to match NightCafe:
  - comfyui: passed through natively (ComfyUI supports A1111 weights);
  - alonso (diffusers): weights are applied by embedding interpolation
    (base prompt embedding + w * (weighted - base)), which is a documented
    approximation, benchmarked against the ComfyUI behavior.

Commands
  init     --project P --image img.png
  evolve   --project P [--from NODE] --prompt ... [--negative ...] --denoise 0.10
           [--refiner 0.3] [--cfg 5.5] [--seed 42] [--model sdxl_base_refiner]
           [--provider alonso|comfyui]
  sweep    --project P --axis denoise --values 0.05,0.10,0.15 [same options]
  compare  --project P --nodes a,b,c --out sheet.png
  tree     --project P            (writes tree.html + prints the DAG)
  rollback --project P --to NODE  (moves the head pointer; nothing is deleted)
  save-recipe --project P --node NODE --name "..."
  recipes                        (list retained recipes)

State: outputs/evolve/<project>/tree.json, images/<node>.png (gitignored).
Recipes: studio/recipes/*.json (tracked, reusable).
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "evolve"
RECIPES = LAB / "studio" / "recipes"
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
ALONSO = "1@100.70.231.35"
ALONSO_LAB = r"C:\Users\1\knight-anime-studio"
ART_ARCHIVE = Path(r"D:\ChatGPT-Work\KNIGHT-Art-Archive")


# ---------------------------------------------------------------- weights
W_RE = re.compile(r"\(([^()]+):\s*(-?\d+(?:\.\d+)?)\)")


def parse_weights(text: str) -> list:
    """[(phrase, weight)] for every top-level '(phrase:w)' in text."""
    out = []
    for m in W_RE.finditer(text or ""):
        out.append((m.group(1).strip(), float(m.group(2))))
    return out


def strip_weights(text: str) -> str:
    prev = None
    t = text or ""
    while prev != t:
        prev = t
        t = W_RE.sub(lambda m: m.group(1), t)
    return t


# ---------------------------------------------------------------- state
def project_dir(pid: str) -> Path:
    d = OUT / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "images").mkdir(exist_ok=True)
    return d


def load_tree(pid: str) -> dict:
    p = project_dir(pid) / "tree.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"schema": "knight_evo/1", "project": pid, "nodes": {}, "head": None}


def save_tree(t: dict) -> None:
    p = project_dir(t["project"]) / "tree.json"
    p.write_text(json.dumps(t, indent=2, ensure_ascii=False), encoding="utf-8")


def new_node(t: dict, parent: str | None) -> str:
    nid = f"n{len(t['nodes']) + 1:03d}"
    t["nodes"][nid] = {"id": nid, "parent": parent, "children": [], "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if parent and parent in t["nodes"]:
        t["nodes"][parent]["children"].append(nid)
    return nid


# ---------------------------------------------------------------- providers
def _alonso_2060_index() -> str:
    """Live CUDA index of ALONSO's RTX 2060, probed via torch in env-cuda.

    nvidia-smi order and CUDA order disagree on ALONSO (measured 2026-12-20:
    CUDA 1 = 2060 while nvidia-smi 0 = 2060), so only torch can resolve it.
    """
    try:
        probe = ("import torch,json;print('KNIGHT_CUDA_JSON '+json.dumps("
                 "[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))")
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", ALONSO,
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


def run_alonso(img: Path, out: Path, args) -> dict:
    """SSH-dispatch to ALONSO's CUDA env (GPU via KNIGHT_EVOLVE_GPU, else the 2060 resolved live)."""
    gpu = os.environ.get("KNIGHT_EVOLVE_GPU") or _alonso_2060_index()
    rdir = f"{ALONSO_LAB}/studio/_evolve".replace("\\", "/")
    mk = (f"New-Item -ItemType Directory -Force -Path '{rdir}/in','{rdir}/out' | Out-Null\n"
          "Write-Output MK_OK\n")
    subprocess.run(["ssh", ALONSO, "powershell -NoProfile -Command -"],
                   input=mk, capture_output=True, text=True, timeout=120)
    script = "scripts/evolve_gen_alonso.py"
    subprocess.run(["scp", "-q", str(LAB / "scripts" / "evolve_gen_alonso.py"),
                    f"{ALONSO}:{ALONSO_LAB}/{script.replace('/', chr(92))}"], timeout=120)
    subprocess.run(["scp", "-q", str(img), f"{ALONSO}:{rdir}/in/{img.name}"], timeout=300)
    params_doc = {"prompt": args.prompt, "negative": args.negative,
                  "denoise": args.denoise, "refiner": args.refiner, "cfg": args.cfg,
                  "seed": args.seed, "model": args.model, "steps": args.steps,
                  "weight_mode": getattr(args, "weight_mode", "plain")}
    params_file = out.with_name(out.stem + "_params.json")
    params_file.write_text(json.dumps(params_doc), encoding="utf-8")
    subprocess.run(["scp", "-q", str(params_file), f"{ALONSO}:{rdir}/in/{params_file.name}"], timeout=120)
    remote = (f"cd {ALONSO_LAB} && set CUDA_VISIBLE_DEVICES={gpu} && set PYTHONUNBUFFERED=1 && "
              f"env-cuda\\Scripts\\python.exe scripts\\evolve_gen_alonso.py "
              f"--input {rdir}/in/{img.name} --out {rdir}/out/{out.name} "
              f"--params-file {rdir}/in/{params_file.name}")
    r = subprocess.run(["ssh", ALONSO, remote], capture_output=True, text=True, timeout=3600)
    tail = "\n".join((r.stdout or "").splitlines()[-8:])
    if r.returncode != 0:
        return {"ok": False, "tail": tail + "\n" + (r.stderr or "")[-400:]}
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", f"{ALONSO}:{rdir}/out/{out.name}", str(out)], timeout=300)
    return {"ok": out.exists(), "tail": tail}


def run_comfyui(img: Path, out: Path, args) -> dict:
    wf = LAB / "workflows" / "knight_sdxl_img2img_api.json"
    # unique input name per output: ComfyUI caches LoadImage by filename, so a
    # reused name can silently feed the previous crop into a new run
    in_name = f"evolve_input_{out.stem}.png"
    dst = LAB / "comfy-src" / "input" / in_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(img.read_bytes())
    sets = [f"2.inputs.text={args.prompt}", f"3.inputs.text={args.negative}",
            f"4.inputs.image={in_name}", f"6.inputs.seed={args.seed}",
            f"6.inputs.steps={args.steps}", f"6.inputs.cfg={args.cfg}",
            f"6.inputs.denoise={args.denoise}"]
    cmd = [str(VENV_PY), str(LAB / "scripts" / "comfy_client.py"), "run",
           "--workflow", str(wf), "--out", str(out), "--timeout", "3600"]
    for s in sets:
        cmd += ["--set", s]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {"ok": r.returncode == 0 and out.exists(),
            "tail": (r.stdout or r.stderr or "").strip().splitlines()[-3:]}


def run_mock(img: Path, out: Path, args) -> dict:
    """Deterministic GPU-free provider: sharpened + slightly contrast-boosted copy.

    Exists so the evolution loop (regional refinement, QA, prompt optimization)
    can be exercised and unit-tested end to end without a GPU.
    """
    from PIL import Image, ImageEnhance, ImageFilter
    im = Image.open(img).convert("RGB")
    im = im.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    im = ImageEnhance.Contrast(im).enhance(1.05)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return {"ok": True, "tail": ["mock provider (deterministic sharpen)"]}


# ---------------------------------------------------------------- regional refinement
# Fractions of the canvas (x0, y0, x1, y1) tuned for full-body 832x1216 portraits.
# Heuristics by design: override with --region-box or --region-mask for precision.
REGION_PRESETS = {
    "face": (0.30, 0.06, 0.70, 0.22),
    "eyes": (0.33, 0.08, 0.67, 0.15),
    "mouth": (0.40, 0.14, 0.60, 0.19),
    "hair": (0.18, 0.00, 0.82, 0.30),
    "bust": (0.20, 0.00, 0.80, 0.45),
}


def region_box(args, width: int, height: int):
    """(x0, y0, x1, y1) in pixels from --region-box / --region-mask / preset."""
    box = getattr(args, "region_box", "") or ""
    if box:
        vals = [float(v) for v in box.split(",")]
        if len(vals) != 4:
            raise SystemExit("--region-box wants x0,y0,x1,y1")
        if max(vals) <= 1.0:  # fractions
            x0, y0, x1, y1 = vals
            return (int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height))
        return tuple(int(v) for v in vals)
    mask = getattr(args, "region_mask", "") or ""
    if mask:
        from PIL import Image
        import numpy as np
        a = np.array(Image.open(mask).convert("L"))
        ys, xs = np.nonzero(a > 8)
        if len(xs) == 0:
            raise SystemExit(f"--region-mask {mask} is empty")
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    preset = REGION_PRESETS.get(getattr(args, "region", "") or "", None)
    if preset:
        x0, y0, x1, y1 = preset
        return (int(x0 * width), int(y0 * height), int(x1 * width), int(y1 * height))
    raise SystemExit(f"unknown region {getattr(args, 'region', '')!r}")


def crop_upscale(src: Path, box, scale: float, out: Path, pad: int = 32) -> tuple:
    """Crop box (with padding) and upscale so the region gets real model detail."""
    from PIL import Image
    im = Image.open(src).convert("RGB")
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(im.width, x1 + pad), min(im.height, y1 + pad)
    crop = im.crop((x0, y0, x1, y1))
    if scale and scale != 1.0:
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)),
                           Image.Resampling.LANCZOS)
    # SDXL VAE needs multiples of 8 - a <=7px stretch is invisible
    w8, h8 = (crop.width + 7) // 8 * 8, (crop.height + 7) // 8 * 8
    if (w8, h8) != crop.size:
        crop = crop.resize((w8, h8), Image.Resampling.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out)
    return (x0, y0, x1, y1), crop.size


def paste_region(parent: Path, refined: Path, box, feather: int, out: Path) -> None:
    """Feathered composite: refined pixels inside the region, parent outside.

    Alpha is preserved: the paste mask is clipped to the parent's alpha and the
    refined alpha is faded by it, so a generated crop that fills transparency
    with background color can never invent opaque area (or drop the alpha).
    """
    from PIL import Image, ImageDraw, ImageFilter
    import numpy as np
    p = Image.open(parent).convert("RGBA")
    r = Image.open(refined).convert("RGBA").resize((box[2] - box[0], box[3] - box[1]),
                                                 Image.Resampling.LANCZOS)
    mask = Image.new("L", p.size, 0)
    ImageDraw.Draw(mask).rectangle([box[0], box[1], box[2] - 1, box[3] - 1], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    m = np.minimum(np.asarray(mask), np.asarray(p.getchannel("A")))
    patch = Image.new("RGBA", p.size, (0, 0, 0, 0))
    patch.paste(r, (box[0], box[1]))
    patch.putalpha(Image.fromarray(
        np.minimum(np.asarray(patch.getchannel("A")), m).astype(np.uint8)))
    out_im = Image.alpha_composite(p, patch)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_im.save(out)


# ---------------------------------------------------------------- image QA
def image_qa(path: Path, parent: Path | None, min_sharp: float = 8.0,
             min_contrast: float = 12.0) -> dict:
    """Deterministic QA on a single image (blank/flat/degraded detection)."""
    import numpy as np
    from PIL import Image
    try:
        im = Image.open(path).convert("RGB")
    except Exception as e:
        return {"pass": False, "reasons": [f"unreadable: {e}"]}
    a = np.asarray(im, dtype=np.float32)
    gray = a.mean(axis=2)
    reasons = []
    if min(gray.std(), 255) < min_contrast:
        reasons.append(f"flat image (contrast {gray.std():.1f})")
    m = image_metrics(path, parent)
    if m.get("sharpness", 0) < min_sharp:
        reasons.append(f"blurry (sharpness {m.get('sharpness')})")
    if parent is not None and Path(parent).exists():
        pm = image_metrics(parent)
        if m.get("drift", 1.0) > 0.999:
            reasons.append(f"no real change (drift {m.get('drift')})")
        if m.get("sharpness", 0) < pm.get("sharpness", 0) * 0.75:
            reasons.append(f"sharpness collapse {pm.get('sharpness')} -> {m.get('sharpness')}")
    return {"pass": not reasons, "reasons": reasons, "metrics": m}


# ---------------------------------------------------------------- commands
def cmd_init(args) -> int:
    t = load_tree(args.project)
    src = Path(args.image)
    if not src.exists():
        print("[evo] missing", src)
        return 1
    nid = new_node(t, None)
    dst = project_dir(args.project) / "images" / f"{nid}.png"
    dst.write_bytes(src.read_bytes())
    t["nodes"][nid].update(kind="root", image=str(dst), params={})
    t["head"] = nid
    save_tree(t)
    print(f"[evo] root {nid} <- {src} (project {args.project})")
    return 0


def _evolve_one(t: dict, parent: str, args, overrides: dict | None = None) -> dict:
    o = overrides or {}
    denoise = o.get("denoise", args.denoise)
    refiner = o.get("refiner", args.refiner)
    seed = o.get("seed", args.seed)
    prompt = o.get("prompt", args.prompt)
    parent_img = Path(t["nodes"][parent]["image"])
    nid = new_node(t, parent)
    out = project_dir(t["project"]) / "images" / f"{nid}.png"
    params = {"prompt": prompt, "negative": args.negative, "denoise": denoise,
              "refiner": refiner, "cfg": args.cfg, "seed": seed, "model": args.model,
              "steps": args.steps, "provider": args.provider,
              "weights_pos": parse_weights(prompt), "weights_neg": parse_weights(args.negative)}
    work_img, box, crop_size = parent_img, None, None
    region = getattr(args, "region", "") or getattr(args, "region_mask", "") or ""
    if region:
        from PIL import Image as _Image
        box = region_box(args, *_Image.open(parent_img).size)
        crop_path = project_dir(t["project"]) / "images" / f"{nid}_crop.png"
        box, crop_size = crop_upscale(parent_img, box, getattr(args, "region_upscale", 1.0), crop_path)
        work_img = crop_path
        params.update(region={"box": box, "upscale": getattr(args, "region_upscale", 1.0),
                              "feather": getattr(args, "region_feather", 12)})
    t0 = time.time()
    runner = {"comfyui": run_comfyui, "mock": run_mock}.get(args.provider, run_alonso)
    raw_out = out if box is None else out.with_name(out.stem + "_raw.png")
    r = runner(work_img, raw_out, argparse.Namespace(**{**vars(args), "denoise": denoise,
                                                        "refiner": refiner, "seed": seed,
                                                        "prompt": prompt}))
    qa = None
    if r["ok"] and box is not None:
        paste_region(parent_img, raw_out, box, params["region"]["feather"], out)
        raw_out.unlink(missing_ok=True)
    if r["ok"] and getattr(args, "qa", False):
        qa = image_qa(out, parent_img)
        if not qa["pass"]:
            r = {**r, "ok": False, "tail": list(r.get("tail", [])) + ["QA FAIL: " + "; ".join(qa["reasons"])]}
    node = t["nodes"][nid]
    node.update(kind="evolve", image=str(out) if r["ok"] else "", params=params,
                 sec=round(time.time() - t0, 1), ok=r["ok"], tail=r.get("tail", []), qa=qa)
    if r["ok"]:
        t["head"] = nid
    save_tree(t)
    print(f"[evo] {nid} <- {parent} ok={r['ok']} {node['sec']}s denoise={denoise} "
          f"refiner={refiner} seed={seed}" + (f" region={params['region']['box']}" if box else "")
          + (f" qa={'PASS' if qa and qa['pass'] else 'FAIL'}" if qa else ""))
    for line in str(r.get("tail") or "").splitlines()[-6:]:
        print("   ", line)
    return node


def cmd_evolve(args) -> int:
    t = load_tree(args.project)
    parent = args.parent or t["head"]
    if not parent or parent not in t["nodes"]:
        print("[evo] no parent node - run init first")
        return 1
    node = _evolve_one(t, parent, args)
    return 0 if node["ok"] else 1


def cmd_sweep(args) -> int:
    t = load_tree(args.project)
    parent = args.parent or t["head"]
    values = [float(v) for v in args.values.split(",")]
    ok = 0
    for v in values:
        node = _evolve_one(t, parent, args, overrides={args.axis: v})
        ok += 1 if node["ok"] else 0
    print(f"[evo] sweep {args.axis} over {values}: {ok}/{len(values)} ok")
    return 0 if ok else 1


def cmd_compare(args) -> int:
    from PIL import Image, ImageDraw
    t = load_tree(args.project)
    ids = [i.strip() for i in args.nodes.split(",")]
    tiles = []
    for nid in ids:
        n = t["nodes"].get(nid)
        if not n or not n.get("image"):
            print(f"[evo] skip {nid} (no image)")
            continue
        im = Image.open(n["image"]).convert("RGBA")
        h = args.height
        w = int(im.width * h / im.height)
        im = im.resize((w, h), Image.Resampling.LANCZOS)
        tile = Image.new("RGBA", (w, h + 22), (14, 14, 18, 255))
        tile.alpha_composite(im, (0, 22))
        p = n.get("params", {})
        ImageDraw.Draw(tile).text((6, 4), f"{nid} d={p.get('denoise')} r={p.get('refiner')} s={p.get('seed')}",
                                  fill=(230, 230, 230, 255))
        tiles.append(tile)
    if not tiles:
        return 1
    sheet = Image.new("RGBA", (sum(x.width for x in tiles) + 8 * (len(tiles) - 1), tiles[0].height), (8, 8, 10, 255))
    x = 0
    for tile in tiles:
        sheet.alpha_composite(tile, (x, 0))
        x += tile.width + 8
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(out)
    print(f"[evo] compare sheet -> {out}")
    return 0


# ---------------------------------------------------------------- quality metrics
def image_metrics(p: Path, ref: Path | None = None) -> dict:
    """Cheap, honest quality proxies for degradation detection (no VLM needed).

    sharpness: variance of the Laplacian (focus/detail proxy)
    contrast:  std of luminance
    colorful:  Hasler-Susstrunk colorfulness
    drift:     SSIM against the reference (parent) when given
    """
    import numpy as np
    import cv2
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        return {}
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    m = {"sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
         "contrast": round(float(gray.std()), 2)}
    b, g, r = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
    rg, yb = r - g, 0.5 * (r + g) - b
    m["colorful"] = round(float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)), 2)
    if ref is not None and Path(ref).exists():
        from skimage.metrics import structural_similarity as ssim
        a = cv2.cvtColor(cv2.imread(str(ref), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
        if a.shape == gray.shape:
            m["drift"] = round(float(ssim(a, gray, data_range=255)), 4)
    return m


def is_degraded(child: dict, parent: dict, thresh: dict) -> tuple:
    """(degraded, reasons) - cumulative degradation heuristics."""
    reasons = []
    if not child or not parent:
        return False, []
    if child.get("sharpness", 0) < parent.get("sharpness", 0) * (1 - thresh.get("sharpness_drop", 0.15)):
        reasons.append(f"sharpness {parent.get('sharpness')} -> {child.get('sharpness')}")
    if child.get("contrast", 0) < parent.get("contrast", 0) * (1 - thresh.get("contrast_drop", 0.25)):
        reasons.append(f"contrast {parent.get('contrast')} -> {child.get('contrast')}")
    if child.get("drift", 1.0) > thresh.get("drift_same", 0.995):
        reasons.append(f"no real change (drift {child.get('drift')})")
    return bool(reasons), reasons


def cmd_chain(args) -> int:
    """Adaptive master -> refine -> escalate chain, chosen by measured strength.

    Stage 1 (master): highest-quality model at higher noise from the head node.
    Stage 2..n (refine): lighter/specialized models at low noise, each checked
      for cumulative degradation; a degraded or stalled stage escalates to the
      stronger model once before the chain stops.
    The full model sequence and parameters are stored on every node and can be
    retained with save-recipe.
    """
    t = load_tree(args.project)
    parent = args.parent or t["head"]
    if not parent:
        print("[evo] init the project first")
        return 1
    seq = [s.strip() for s in args.sequence.split(",") if s.strip()]
    if not seq:
        print("[evo] empty sequence")
        return 1
    thresh = {"sharpness_drop": args.max_sharpness_drop,
              "contrast_drop": args.max_contrast_drop,
              "drift_same": args.max_drift_same}
    history = []
    escalated = False
    for i, stage in enumerate(seq):
        model, _, d = stage.partition(":")
        denoise = float(d) if d else (args.master_denoise if i == 0 else args.refine_denoise)
        refiner = args.refiner if i == 0 else args.refine_refiner
        parent_img = Path(t["nodes"][parent]["image"])
        parent_metrics = t["nodes"][parent].get("metrics") or image_metrics(parent_img)
        node = _evolve_one(t, parent, args, overrides={"denoise": denoise})
        t["nodes"][node["id"]]["model"] = model
        t["nodes"][node["id"]]["params"]["model"] = model
        if not node["ok"]:
            history.append({"stage": i, "model": model, "ok": False})
            break
        child_img = Path(node["image"])
        m = image_metrics(child_img, parent_img)
        t["nodes"][node["id"]]["metrics"] = m
        degraded, reasons = is_degraded(m, parent_metrics, thresh)
        stalled = m.get("sharpness", 0) <= parent_metrics.get("sharpness", 0) * 1.02 and \
            m.get("drift", 0) > thresh["drift_same"] - 0.02
        history.append({"stage": i, "model": model, "node": node["id"], "denoise": denoise,
                        "metrics": m, "degraded": degraded, "reasons": reasons})
        save_tree(t)
        if (degraded or stalled) and args.escalate_model and not escalated:
            print(f"[evo] stage {i} ({model}) degraded/stalled {reasons or '(stalled)'} -> "
                  f"escalating to {args.escalate_model}")
            esc = _evolve_one(t, parent, args, overrides={"denoise": max(denoise, args.refine_denoise)})
            t["nodes"][esc["id"]]["model"] = args.escalate_model
            t["nodes"][esc["id"]]["params"]["model"] = args.escalate_model
            if esc["ok"]:
                em = image_metrics(Path(esc["image"]), parent_img)
                t["nodes"][esc["id"]]["metrics"] = em
                edeg, ereasons = is_degraded(em, parent_metrics, thresh)
                history.append({"stage": i, "model": args.escalate_model, "node": esc["id"],
                                "escalation": True, "metrics": em, "degraded": edeg,
                                "reasons": ereasons})
                escalated = True
                if not edeg:
                    parent = esc["id"]
                    save_tree(t)
                    continue
            break
        if degraded:
            break
        parent = node["id"]
        save_tree(t)
    doc = {"project": args.project, "sequence": seq, "escalate_model": args.escalate_model,
           "history": history, "final_head": t["head"]}
    outp = project_dir(args.project) / f"chain_{int(time.time())}.json"
    outp.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    print(json.dumps([{k: h.get(k) for k in ("stage", "model", "node", "degraded", "escalation")}
                       for h in history], indent=1))
    print(f"[evo] chain record -> {outp}")
    return 0


def cmd_auto(args) -> int:
    """Generate variants, measure them, keep the best - automated refinement loop.

    Variants vary one axis (denoise/refiner/model). Each child is scored with
    image metrics against the parent:
      detail   = sharpness gain weighted by change (drift)
      identity = closeness to the parent (drift)
      balanced = geometric mean of the two
    The best-scoring child becomes the new head; the ranking is saved as a recipe.
    """
    t = load_tree(args.project)
    parent = args.parent or t["head"]
    if not parent:
        print("[evo] init first")
        return 1
    parent_img = Path(t["nodes"][parent]["image"])
    pm = t["nodes"][parent].get("metrics") or image_metrics(parent_img)
    variants = []
    for v in [x.strip() for x in args.values.split(",") if x.strip()]:
        ov = {args.axis: float(v)}
        if args.axis == "model":
            ov = {}
        node = _evolve_one(t, parent, args, overrides=ov if args.axis != "model" else {})
        if args.axis == "model":
            t["nodes"][node["id"]]["params"]["model"] = v
        if not node["ok"]:
            variants.append({"node": node["id"], "value": v, "ok": False})
            continue
        m = image_metrics(Path(node["image"]), parent_img)
        t["nodes"][node["id"]]["metrics"] = m
        sg = max(0.0, m.get("sharpness", 0) - pm.get("sharpness", 0)) / max(1e-3, pm.get("sharpness", 1))
        drift = m.get("drift", 0.0)
        detail = (sg + 0.05) * (0.5 + 0.5 * drift)
        identity = drift
        balanced = ((sg + 0.05) * drift) ** 0.5
        score = {"detail": detail, "identity": identity, "balanced": balanced}[args.objective]
        variants.append({"node": node["id"], "value": v, "ok": True, "score": round(score, 4),
                         "sharpness": m.get("sharpness"), "drift": drift, "sec": node["sec"]})
        save_tree(t)
    ok = [v for v in variants if v.get("ok")]
    variants.sort(key=lambda v: -v.get("score", -1))
    print(f"[evo] objective={args.objective} ranking:")
    for v in variants:
        print("  ", v)
    if ok:
        best = ok[0]
        t["head"] = best["node"]
        save_tree(t)
        print(f"[evo] head -> {best['node']} ({args.axis}={best['value']}, score {best['score']})")
    rec = {"project": args.project, "parent": parent, "axis": args.axis,
           "objective": args.objective, "variants": variants,
           "best": t["head"], "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    outp = project_dir(args.project) / f"auto_{int(time.time())}.json"
    outp.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[evo] record -> {outp}")
    return 0 if ok else 1


def _variant_score(m: dict, pm: dict, objective: str) -> float:
    sg = max(0.0, m.get("sharpness", 0) - pm.get("sharpness", 0)) / max(1e-3, pm.get("sharpness", 1))
    drift = m.get("drift", 0.0)
    scores = {"detail": (sg + 0.05) * (0.5 + 0.5 * drift), "identity": drift,
              "balanced": ((sg + 0.05) * drift) ** 0.5}
    return scores[objective]


def mutate_prompt(prompt: str, rng: random.Random, step: float = 0.15) -> tuple:
    """One prompt mutation: reweight an existing phrase or weight a plain fragment."""
    phrases = parse_weights(prompt)
    if phrases:
        idx = rng.randrange(len(phrases))
        phrase, w = phrases[idx]
        new_w = round(max(0.5, min(1.8, w + rng.choice([-step, step]))), 2)
        count = [0]

        def repl(m):
            i = count[0]
            count[0] += 1
            return f"({m.group(1)}:{new_w:.2f})" if i == idx else m.group(0)
        return W_RE.sub(repl, prompt), {"phrase": phrase, "from": w, "to": new_w}
    parts = [p.strip() for p in prompt.split(",") if p.strip()]
    if not parts:
        return prompt, {}
    idx = rng.randrange(len(parts))
    w = rng.choice([0.8, 1.2])
    parts[idx] = f"({parts[idx]}:{w})"
    return ", ".join(parts), {"phrase": parts[idx], "from": 1.0, "to": w}


def cmd_optimize(args) -> int:
    """Continuous prompt optimization: hill-climb weights against measured quality.

    Each iteration branches from the SAME parent so variants are comparable,
    mutates one phrase weight, generates, measures sharpness gain x identity,
    and keeps the best. Stops on patience or iteration budget; the winning
    prompt is saved as a recipe.
    """
    t = load_tree(args.project)
    parent = args.parent or t["head"]
    if not parent:
        print("[evo] init first")
        return 1
    parent_img = Path(t["nodes"][parent]["image"])
    pm = t["nodes"][parent].get("metrics") or image_metrics(parent_img)
    rng = random.Random(args.seed)
    best_prompt, best_score, best_node = args.prompt, -1.0, ""
    history, patience = [], 0
    for i in range(args.iterations):
        cand, mutation = mutate_prompt(best_prompt, rng, args.weight_step)
        node = _evolve_one(t, parent, args, overrides={"prompt": cand})
        if not node["ok"]:
            history.append({"iter": i, "node": node["id"], "prompt": cand, "ok": False,
                            "mutation": mutation})
            patience += 1
            if patience >= args.patience:
                break
            continue
        m = image_metrics(Path(node["image"]), parent_img)
        t["nodes"][node["id"]]["metrics"] = m
        score = _variant_score(m, pm, args.objective)
        improved = score > best_score
        history.append({"iter": i, "node": node["id"], "prompt": cand, "mutation": mutation,
                        "score": round(score, 4), "sharpness": m.get("sharpness"),
                        "drift": m.get("drift"), "best": improved})
        print(f"[opt] {i}: score={score:.4f} {'KEEP' if improved else 'drop'} {mutation}")
        if improved:
            best_prompt, best_score, best_node = cand, score, node["id"]
            patience = 0
        else:
            patience += 1
        save_tree(t)
        if patience >= args.patience:
            break
    if best_node:
        t["head"] = best_node
        save_tree(t)
    doc = {"project": args.project, "parent": parent, "objective": args.objective,
           "best_prompt": best_prompt, "best_score": round(best_score, 4),
           "best_node": best_node, "history": history,
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    outp = project_dir(args.project) / f"optimize_{int(time.time())}.json"
    outp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[opt] best score {best_score:.4f} prompt: {best_prompt}")
    print(f"[opt] record -> {outp}")
    return 0 if best_node else 1


def cmd_select_model(args) -> int:
    """Intelligent model selection from the router registry (strength + quality)."""
    cfg = json.loads((LAB / "studio" / "router_config.json").read_text(encoding="utf-8"))
    rows = []
    for mid, m in cfg.get("models", {}).items():
        if args.provider and m.get("provider") != args.provider:
            continue
        strength = m.get("strengths", {}).get(args.category, 0.0)
        rows.append({"model": mid, "provider": m.get("provider"), "strength": strength,
                     "quality": m.get("quality", 0.0),
                     "score": round(0.7 * strength + 0.3 * m.get("quality", 0.0), 3)})
    rows.sort(key=lambda r: -r["score"])
    for r in rows:
        print(f"{r['score']:6.2f}  {r['model']:28} {r['provider']:10} "
              f"strength({args.category})={r['strength']} quality={r['quality']}")
    if rows and args.json:
        print(json.dumps(rows[0], indent=2))
    return 0 if rows else 1


def cmd_tree(args) -> int:
    t = load_tree(args.project)
    lines = []

    def walk(nid, depth):
        n = t["nodes"][nid]
        p = n.get("params", {})
        mark = "*" if nid == t["head"] else " "
        lines.append(f"{'  ' * depth}{mark}{nid} [{n.get('kind')}] d={p.get('denoise','-')} "
                     f"r={p.get('refiner','-')} seed={p.get('seed','-')}")
        for ch in n["children"]:
            walk(ch, depth + 1)
    roots = [k for k, n in t["nodes"].items() if not n["parent"]]
    for r in roots:
        walk(r, 0)
    print("\n".join(lines))
    html = ["<html><body style='background:#111;color:#ddd;font-family:monospace'>",
            f"<h2>Evolution tree - {t['project']}</h2><pre>"]
    html += [l.replace("<", "&lt;") for l in lines]
    html.append("</pre>")
    imgs = [n for n in t["nodes"].values() if n.get("image")]
    html.append("<div style='display:flex;flex-wrap:wrap;gap:12px'>")
    for n in imgs:
        rel = os.path.relpath(n["image"], project_dir(t["project"])).replace("\\", "/")
        html.append(f"<figure><img src='{rel}' style='height:360px'/><figcaption>{n['id']} "
                    f"d={n.get('params',{}).get('denoise','-')}</figcaption></figure>")
    html.append("</div></body></html>")
    outp = project_dir(t["project"]) / "tree.html"
    outp.write_text("\n".join(html), encoding="utf-8")
    print(f"[evo] html -> {outp}")
    return 0


def cmd_rollback(args) -> int:
    t = load_tree(args.project)
    if args.to not in t["nodes"]:
        print("[evo] unknown node", args.to)
        return 1
    t["head"] = args.to
    save_tree(t)
    print(f"[evo] head -> {args.to} (nothing deleted; branch from here)")
    return 0


def cmd_save_recipe(args) -> int:
    t = load_tree(args.project)
    n = t["nodes"].get(args.node)
    if not n or not n.get("params"):
        print("[evo] node has no params", args.node)
        return 1
    RECIPES.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", args.name.lower()).strip("-")[:60] or args.node
    doc = {"schema": "knight_recipe/1", "name": args.name, "project": args.project,
           "node": args.node, "params": n["params"], "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    p = RECIPES / f"{slug}.json"
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[evo] recipe -> {p}")
    return 0


def cmd_recipes(args) -> int:
    if not RECIPES.exists():
        print("[evo] no recipes yet")
        return 0
    for p in sorted(RECIPES.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        pr = d.get("params", {})
        print(f"{p.stem:40} {d.get('name','')[:40]:40} d={pr.get('denoise')} r={pr.get('refiner')} model={pr.get('model')}")
    return 0


def cmd_archive_search(args) -> int:
    """Query the NightCafe archive catalog (read-only) for reference artwork."""
    cat = ART_ARCHIVE / "catalog" / "catalog.json"
    if not cat.exists():
        print(f"[evo] archive catalog not imported yet: {cat}\n"
              "     import the NightCafe export (see KNIGHT-Art-Archive/README.md) first")
        return 1
    doc = json.loads(cat.read_text(encoding="utf-8"))
    q = args.query.lower()
    hits = []
    for it in doc.get("items", []):
        hay = " ".join(str(it.get(k, "")) for k in
                       ("title", "prompt", "description", "model")).lower() + \
              " " + " ".join(it.get("tags", [])) + " " + " ".join(it.get("themes", []))
        if q in hay:
            hits.append(it)
        if len(hits) >= args.limit:
            break
    for it in hits:
        print(f"{it.get('id')}  {it.get('model')}  seed={it.get('seed')}  {it.get('original')}")
        if it.get("prompt"):
            print(f"    prompt: {it['prompt'][:160]}")
    print(f"[evo] {len(hits)} match(es) for '{args.query}'")
    return 0 if hits else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, with_model=True):
        p.add_argument("--project", required=True)
        p.add_argument("--parent", default="")
        p.add_argument("--prompt", default="")
        p.add_argument("--negative", default="")
        p.add_argument("--denoise", type=float, default=0.10)
        p.add_argument("--refiner", type=float, default=0.30)
        p.add_argument("--cfg", type=float, default=5.5)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--steps", type=int, default=24)
        p.add_argument("--provider", default="alonso", choices=["alonso", "comfyui", "mock"])
        p.add_argument("--weight-mode", default="plain", choices=["plain", "compel", "embed"],
                       help="prompt weighting: plain strips weights, compel is native A1111-style, "
                            "embed is the experimental embedding-interpolation path")
        p.add_argument("--region", default="", choices=["", *REGION_PRESETS.keys()],
                       help="regional refinement preset (generates a crop, pastes it back)")
        p.add_argument("--region-box", default="", help="x0,y0,x1,y1 (pixels or 0-1 fractions)")
        p.add_argument("--region-mask", default="", help="PNG mask; its bbox defines the region")
        p.add_argument("--region-feather", type=int, default=12)
        p.add_argument("--region-upscale", type=float, default=1.0,
                       help="upscale the cropped region before generation (detail boost)")
        p.add_argument("--qa", action="store_true", help="run image QA and fail degraded outputs")
        if with_model:
            p.add_argument("--model", default="sdxl_base_refiner")

    p = sub.add_parser("init"); p.add_argument("--project", required=True); p.add_argument("--image", required=True)
    p.set_defaults(fn=cmd_init)
    p = sub.add_parser("evolve"); common(p); p.set_defaults(fn=cmd_evolve)
    p = sub.add_parser("sweep"); common(p)
    p.add_argument("--axis", default="denoise", choices=["denoise", "refiner", "seed"])
    p.add_argument("--values", required=True); p.set_defaults(fn=cmd_sweep)
    p = sub.add_parser("compare"); p.add_argument("--project", required=True)
    p.add_argument("--nodes", required=True); p.add_argument("--out", required=True)
    p.add_argument("--height", type=int, default=700); p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("tree"); p.add_argument("--project", required=True); p.set_defaults(fn=cmd_tree)
    p = sub.add_parser("rollback"); p.add_argument("--project", required=True)
    p.add_argument("--to", required=True); p.set_defaults(fn=cmd_rollback)
    p = sub.add_parser("save-recipe"); p.add_argument("--project", required=True)
    p.add_argument("--node", required=True); p.add_argument("--name", required=True)
    p.set_defaults(fn=cmd_save_recipe)
    p = sub.add_parser("recipes"); p.set_defaults(fn=cmd_recipes)
    p = sub.add_parser("optimize"); common(p)
    p.add_argument("--iterations", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--weight-step", type=float, default=0.15)
    p.add_argument("--objective", default="balanced", choices=["balanced", "detail", "identity"])
    p.set_defaults(fn=cmd_optimize)
    p = sub.add_parser("select-model")
    p.add_argument("--category", default="anime")
    p.add_argument("--provider", default="")
    p.add_argument("--json", action="store_true"); p.set_defaults(fn=cmd_select_model)
    p = sub.add_parser("archive-search"); p.add_argument("--query", required=True)
    p.add_argument("--limit", type=int, default=10); p.set_defaults(fn=cmd_archive_search)
    p = sub.add_parser("chain"); common(p)
    p.add_argument("--sequence", required=True,
                   help="model[:denoise],model[:denoise],... e.g. sdxl_base_refiner:0.5,dreamshaper_lightning:0.12")
    p.add_argument("--escalate-model", default="sdxl_base_refiner")
    p.add_argument("--master-denoise", type=float, default=0.45)
    p.add_argument("--refine-denoise", type=float, default=0.12)
    p.add_argument("--refine-refiner", type=float, default=0.0)
    p.add_argument("--max-sharpness-drop", type=float, default=0.15)
    p.add_argument("--max-contrast-drop", type=float, default=0.25)
    p.add_argument("--max-drift-same", type=float, default=0.995)
    p.set_defaults(fn=cmd_chain)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
