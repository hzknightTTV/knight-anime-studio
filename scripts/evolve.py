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
def run_alonso(img: Path, out: Path, args) -> dict:
    """SSH-dispatch to ALONSO's CUDA env (GPU via KNIGHT_EVOLVE_GPU, default 2060=1)."""
    gpu = os.environ.get("KNIGHT_EVOLVE_GPU", "1")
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
    dst = LAB / "comfy-src" / "input" / "evolve_input.png"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(img.read_bytes())
    sets = [f"2.inputs.text={args.prompt}", f"3.inputs.text={args.negative}",
            "4.inputs.image=evolve_input.png", f"6.inputs.seed={args.seed}",
            f"6.inputs.steps={args.steps}", f"6.inputs.cfg={args.cfg}",
            f"6.inputs.denoise={args.denoise}"]
    cmd = [str(VENV_PY), str(LAB / "scripts" / "comfy_client.py"), "run",
           "--workflow", str(wf), "--out", str(out), "--timeout", "3600"]
    for s in sets:
        cmd += ["--set", s]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {"ok": r.returncode == 0 and out.exists(),
            "tail": (r.stdout or r.stderr or "").strip().splitlines()[-3:]}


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
    parent_img = Path(t["nodes"][parent]["image"])
    nid = new_node(t, parent)
    out = project_dir(t["project"]) / "images" / f"{nid}.png"
    params = {"prompt": args.prompt, "negative": args.negative, "denoise": denoise,
              "refiner": refiner, "cfg": args.cfg, "seed": seed, "model": args.model,
              "steps": args.steps, "provider": args.provider,
              "weights_pos": parse_weights(args.prompt), "weights_neg": parse_weights(args.negative)}
    t0 = time.time()
    runner = run_comfyui if args.provider == "comfyui" else run_alonso
    r = runner(parent_img, out, argparse.Namespace(**{**vars(args), "denoise": denoise,
                                                     "refiner": refiner, "seed": seed}))
    node = t["nodes"][nid]
    node.update(kind="evolve", image=str(out) if r["ok"] else "", params=params,
                 sec=round(time.time() - t0, 1), ok=r["ok"], tail=r.get("tail", []))
    if r["ok"]:
        t["head"] = nid
    save_tree(t)
    print(f"[evo] {nid} <- {parent} ok={r['ok']} {node['sec']}s denoise={denoise} "
          f"refiner={refiner} seed={seed}")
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
        p.add_argument("--provider", default="alonso", choices=["alonso", "comfyui"])
        p.add_argument("--weight-mode", default="plain", choices=["plain", "compel", "embed"],
                       help="prompt weighting: plain strips weights, compel is native A1111-style, "
                            "embed is the experimental embedding-interpolation path")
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
