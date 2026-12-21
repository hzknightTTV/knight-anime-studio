"""Interactive production workspace server for KNIGHT Anime Studio.

Serves the generated review workspaces and exposes the real actions an
artist or an agent needs while polishing a character:

  status      editors, latest polish metrics, speech verification, jobs
  versions    every k2d backup and manifest history entry, newest first
  rollback    restore a version (current bundle is backed up first)
  open        open a component in Krita, or upload it to InvokeAI
  regenerate  run hair/component polishing as a background job
  approve     promote a gated staged bundle through the same gate as the CLI
  recipes     reproducible recipes written by every action
  jobs        background job status and log path

It is deliberately a thin control surface over the existing CLIs
(``hair_polish.py``, ``component_polish.py``, ``studio.py``, ``editors.py``);
no polishing logic is duplicated here.  Bound to 127.0.0.1 only.

Usage:
  python scripts/workspace_server.py --port 8801
  (then open outputs/studio/<id>/sheets/index.html and use the Polish tab)
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from PIL import Image
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
REGISTRY = LAB / "workflows" / "pipeline_registry.json"

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def version_display_map() -> dict:
    """Short display version per production id (naming registry is authoritative)."""
    try:
        import naming_registry as nr
        return {r["productionId"]: r["artworkVersion"].upper()
                for r in nr.load_registry().get("characters") or []
                if str(r.get("artworkVersion", "")).startswith("v")}
    except Exception:
        pass
    try:
        doc = json.loads((LAB / "reports" / "visual-baselines.json").read_text(encoding="utf-8"))
        vm = doc.get("version_map") or {}
        return {v: k for k, v in vm.items()
                if isinstance(v, str) and not k.endswith("note")}
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- workspace
def char_dir(cid: str, root: Path = OUT) -> Path:
    try:
        import naming_registry as nr
        cid = nr.canonical_id(cid)
    except Exception:
        pass
    if not _ID_RE.match(cid or ""):
        raise ValueError("invalid character id")
    d = root / cid
    if not d.exists():
        raise FileNotFoundError(f"unknown character {cid}")
    return d


def current_k2d(cid: str, root: Path = OUT) -> Path:
    return char_dir(cid, root) / f"{cid}.k2d"


def _sha10(path: Path) -> str | None:
    try:
        import hashlib
        return hashlib.sha256(path.read_bytes()).hexdigest()[:10]
    except OSError:
        return None


def version_history(cid: str, root: Path = OUT, studio_root: Path = STUDIO) -> dict:
    """All recoverable k2d versions plus the manifest's own history."""
    d = char_dir(cid, root)
    cur = current_k2d(cid, root)
    entries = []
    for p in sorted(d.glob("*.k2d*"), key=lambda q: q.stat().st_mtime, reverse=True):
        if p == cur or p.suffix == ".json":
            continue
        if ".pre_" not in p.name and ".hairpolished" not in p.name:
            continue
        stamp = p.name.split(".pre_", 1)[1] if ".pre_" in p.name else "staged"
        entries.append({"file": p.name, "stamp": stamp, "kind": "backup" if ".pre_" in p.name else "staged",
                        "bytes": p.stat().st_size, "sha": _sha10(p),
                        "mtime": time.strftime("%Y-%m-%d %H:%M:%S",
                                               time.localtime(p.stat().st_mtime))})
    manifest = {}
    try:
        manifest = json.loads((studio_root / cid / "character.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    hist = [h for h in (manifest.get("history") or [])
            if h.get("stage") in ("hair_polish", "hybrid_bundle_patch", "rollback", "register")]
    return {"current": {"sha": _sha10(cur) if cur.exists() else None,
                        "bytes": cur.stat().st_size if cur.exists() else None},
            "versions": entries, "manifest_history": hist[-20:]}


def _record_recipe(cid: str, action: str, params: dict, result: dict,
                   root: Path = OUT) -> str:
    d = char_dir(cid, root) / "polish" / "recipes"
    d.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    doc = {"schema": "knight_polish_recipe/1", "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "action": action, "character": cid, "params": params,
           "engine": {"hair": "hair-polish-v2-flow-lic",
                      "component": "component-polish-v1"},
           "result": result}
    p = d / f"recipe_{stamp}_{action}.json"
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(p)


def recipes(cid: str, root: Path = OUT) -> list[dict]:
    d = char_dir(cid, root) / "polish" / "recipes"
    out = []
    for p in sorted(d.glob("recipe_*.json"), reverse=True) if d.exists() else []:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            doc["file"] = p.name
            out.append(doc)
        except (OSError, ValueError):
            continue
    return out[:30]


def rollback(cid: str, version_file: str, root: Path = OUT,
             studio_root: Path = STUDIO, register: bool = True) -> dict:
    """Restore a previous k2d.  The current bundle is backed up first."""
    d = char_dir(cid, root)
    src = (d / version_file).resolve()
    if d.resolve() not in src.parents or not src.exists():
        return {"ok": False, "error": "version not found in this character"}
    cur = current_k2d(cid, root)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    safety = cur.with_name(f"{cid}.k2d.pre_rollback_{stamp}")
    if cur.exists():
        safety.write_bytes(cur.read_bytes())
    cur.write_bytes(src.read_bytes())
    sha = _sha10(cur)
    try:
        mp = studio_root / cid / "character.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m.setdefault("rig", {})["sha256"] = sha
        m.setdefault("history", []).append(
            {"stage": "rollback", "when": stamp, "restored": version_file,
             "safety_backup": safety.name, "sha256": sha})
        mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
        if register:
            subprocess.run([sys.executable, str(SCRIPTS / "studio.py"), "register", cid],
                           cwd=str(LAB), capture_output=True, text=True, timeout=600)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"restored bundle but manifest update failed: {exc}"}
    recipe = _record_recipe(cid, "rollback",
                            {"restored": version_file, "safety_backup": safety.name},
                            {"sha": sha}, root)
    return {"ok": True, "restored": version_file, "safety_backup": safety.name,
            "sha": sha, "recipe": recipe}


# ---------------------------------------------------------------- workflow
def workflow_doc(cid: str, root: Path = OUT, registry: Path = REGISTRY) -> dict:
    """Registry + per-character override + what actually ran for this character."""
    import workflow_registry as wr
    doc = wr.load(registry)
    problems = wr.validate(doc)
    override_p = char_dir(cid, root) / "workflow_override.json"
    override = None
    if override_p.exists():
        try:
            override = json.loads(override_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            override = {"error": "unreadable override"}
    executed = []
    try:
        m = json.loads((STUDIO / cid / "character.json").read_text(encoding="utf-8"))
        executed = [{"when": h.get("when"), "stage": h.get("stage"),
                     "detail": {k: v for k, v in h.items() if k not in ("stage", "when")}}
                    for h in (m.get("history") or [])]
    except (OSError, ValueError):
        pass
    return {"ok": True, "id": cid, "registry": doc, "registry_file": str(registry),
            "problems": problems, "override": override,
            "override_file": str(override_p) if override_p.exists() else None,
            "executed": executed,
            "rendered": str(LAB / "reports" / "WORKFLOW.md")}


def save_workflow(doc: dict, registry: Path = REGISTRY, report: Path | None = None) -> dict:
    """Validate and persist an edited registry (a timestamped backup is kept)."""
    import workflow_registry as wr
    if not isinstance(doc, dict) or doc.get("schema") != "knight_pipeline_registry/1":
        return {"ok": False, "error": "expected a knight_pipeline_registry/1 document"}
    problems = wr.validate(doc)
    if problems:
        return {"ok": False, "error": "registry invalid", "problems": problems}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = registry.with_name(f"pipeline_registry.{stamp}.bak.json")
    if registry.exists():
        backup.write_bytes(registry.read_bytes())
    registry.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    render = None
    report = report or (LAB / "reports" / "WORKFLOW.md")
    try:
        report.write_text(wr.render(doc), encoding="utf-8")
        render = str(report)
    except OSError:
        pass
    return {"ok": True, "file": str(registry), "backup": str(backup), "rendered": render,
            "stages": len(doc.get("stages") or [])}


def save_workflow_override(cid: str, override: dict, root: Path = OUT) -> dict:
    """Per-character adjustments without touching the shared registry."""
    d = char_dir(cid, root)
    p = d / "workflow_override.json"
    if override in (None, {}):
        if p.exists():
            p.unlink()
        return {"ok": True, "file": str(p), "removed": True}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if p.exists():
        (d / f"workflow_override.{stamp}.json").write_bytes(p.read_bytes())
    p.write_text(json.dumps(override, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "file": str(p), "removed": False}


# ---------------------------------------------------------------- jobs
def start_job(cid: str, kind: str, params: dict, root: Path = OUT) -> dict:
    d = char_dir(cid, root)
    jid = f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000}"
    log_dir = d / "polish" / "jobs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{jid}.log"
    if kind == "hair":
        cmd = [sys.executable, str(SCRIPTS / "hair_polish.py"), "--id", cid, "--stage",
               "--mode", params.get("mode", "full-hybrid"),
               "--max-side", str(params.get("max_side", 1440))]
        if params.get("model"):
            cmd += ["--model", str(params["model"])]
    elif kind == "component":
        cmd = [sys.executable, str(SCRIPTS / "component_polish.py"), "--id", cid, "--stage"]
        if params.get("layer"):
            cmd += ["--layer", str(params["layer"])]
        if params.get("diffusion"):
            cmd += ["--diffusion"]
    elif kind == "inspect":
        cmd = [sys.executable, str(SCRIPTS / "hair_polish.py"), "--id", cid, "--inspect"]
    elif kind == "sheets":
        cmd = [sys.executable, str(SCRIPTS / "production_sheets.py"), "--id", cid]
    elif kind == "approve":
        staged = params.get("staged")
        if not staged:
            return {"ok": False, "error": "approve needs a staged bundle"}
        cmd = [sys.executable, str(SCRIPTS / "hair_polish.py"), "--id", cid, "--apply",
               "--reuse-staged", str(staged)]
    else:
        return {"ok": False, "error": f"unknown job kind {kind}"}
    f = open(log, "wb")
    proc = subprocess.Popen(cmd, cwd=str(LAB), stdout=f, stderr=subprocess.STDOUT,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    job = {"id": jid, "kind": kind, "cid": cid, "pid": proc.pid, "cmd": cmd,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "status": "running",
           "log": str(log), "params": params}
    with _JOBS_LOCK:
        JOBS[jid] = job
    threading.Thread(target=_watch_job, args=(jid, proc), daemon=True).start()
    return {"ok": True, **job}


def _watch_job(jid: str, proc: subprocess.Popen) -> None:
    rc = proc.wait()
    with _JOBS_LOCK:
        if jid in JOBS:
            JOBS[jid].update({"status": "done" if rc == 0 else "failed",
                              "returncode": rc,
                              "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})


def jobs(cid: str | None = None) -> list[dict]:
    with _JOBS_LOCK:
        rows = list(JOBS.values())
    return [j for j in rows if cid is None or j["cid"] == cid][::-1][:20]


# ---------------------------------------------------------------- status
def _latest_report(cid: str, pattern: str, root: Path = OUT) -> dict | None:
    d = char_dir(cid, root)
    files = sorted((d / "hair_polish").glob(pattern)) if (d / "hair_polish").exists() else []
    if not files:
        return None
    try:
        doc = json.loads(files[-1].read_text(encoding="utf-8"))
        doc["_file"] = files[-1].name
        return doc
    except (OSError, ValueError):
        return None


def workspace_sync_state(cid: str, root: Path = OUT, studio_root: Path = STUDIO) -> dict:
    """Does the generated workspace reflect the active production bundle?"""
    d = root / cid
    manifest = {}
    try:
        manifest = json.loads((studio_root / cid / "character.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    cur_sha = (manifest.get("rig") or {}).get("sha256") or _sha10(d / f"{cid}.k2d")
    sheet_doc = {}
    try:
        sheet_doc = json.loads((d / "sheets" / "data.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    sheet_sha = ((sheet_doc.get("manifest") or {}).get("rig") or {}).get("sha256") \
        or sheet_doc.get("bundle_sha")
    return {"current_bundle_sha": cur_sha, "sheet_bundle_sha": sheet_sha,
            "sheet_generated": sheet_doc.get("when"),
            "fresh": bool(sheet_sha and cur_sha and sheet_sha == cur_sha),
            "exists": bool(sheet_doc)}


def workspace_status(cid: str, root: Path = OUT) -> dict:
    import editors
    d = char_dir(cid, root)
    hair = _latest_report(cid, "hair_polish_*.json", root) or {}
    speech_p = d / "speech" / "verify.json"
    speech = json.loads(speech_p.read_text(encoding="utf-8")) if speech_p.exists() else None
    bench = sorted((d / "polish_bench").glob("*/bench.json")) if (d / "polish_bench").exists() else []
    workspace_sync = workspace_sync_state(cid, root)
    return {
        "id": cid, "editors": editors.editors_status(),
        "workspace_sync": workspace_sync,
        "hair_report": {
            "file": hair.get("_file"), "kept": hair.get("kept"),
            "applied": hair.get("applied"), "mode": hair.get("requested_mode"),
            "model": hair.get("model"),
            "before_bundle": hair.get("before_bundle"),
            "after_bundle": hair.get("after_bundle"),
            "face_identity": hair.get("face_identity"),
            "consistency": hair.get("consistency"),
            "quality": hair.get("quality") or {},
        } if hair else None,
        "speech": speech and {"pass": speech.get("aperture", {}).get("pass"),
                              "flags": speech.get("aperture", {}).get("flags"),
                              "visemes": speech.get("viseme_matrix")},
        "bench": json.loads(bench[-1].read_text(encoding="utf-8")) if bench else None,
        "versions": version_history(cid, root),
        "recipes": recipes(cid, root),
        "jobs": jobs(cid),
        "servers": {"comfyui": "127.0.0.1:8188", "invokeai": "127.0.0.1:9090",
                    "stage": "127.0.0.1:8798"},
    }


# ---------------------------------------------------------------- actions
def characters(root: Path = OUT) -> list[dict]:
    """Every registered character, for the unified workspace switcher."""
    rows = []
    seen = set()
    vmap = version_display_map()
    for mp in sorted((root.parent.parent / "studio").glob("*/character.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cid = m.get("id") or mp.parent.name
        seen.add(cid)
        naming = m.get("naming") or {}
        rows.append({"id": cid, "title": naming.get("displayName") or m.get("title") or cid,
                     "display": m.get("displayVersion") or vmap.get(cid),
                     "internal": m.get("internalId") or cid,
                     "family": naming.get("family"),
                     "artwork": naming.get("artworkVersion"),
                     "revision": naming.get("productionRevision"),
                     "aliases": naming.get("aliases") or [],
                     "rig_sha": (m.get("rig") or {}).get("sha256"),
                     "workspace": (root / cid / "sheets" / "index.html").exists()})
    for d in sorted(root.iterdir()) if root.exists() else []:
        if d.name not in seen and (d / "sheets" / "index.html").exists():
            rows.append({"id": d.name, "title": d.name, "display": None,
                         "internal": None, "rig_sha": None, "workspace": True})
    return rows


def _thumb_dir() -> Path:
    d = LAB / "outputs" / "_workspace_thumbs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def thumbnail(cid: str, root: Path = OUT, cache_dir: Path | None = None) -> Path | None:
    """Cached character thumbnail (art if present, else rendered demo bundle)."""
    base = Path(cache_dir) if cache_dir is not None else _thumb_dir()
    base.mkdir(parents=True, exist_ok=True)
    out = base / f"{cid}.png"
    d = root / cid
    src = next((p for p in (d / "art.png", d / "rgba.png") if p.exists()), None)
    demo = LAB / "forge-src" / "stage" / f"{cid}.k2d"
    source = src or (demo if demo.exists() else None)
    if out.exists() and (source is None or out.stat().st_mtime >= source.stat().st_mtime):
        return out
    if src is not None:
        im = Image.open(src).convert("RGBA")
        im.thumbnail((320, 320), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", im.size, (24, 24, 30, 255))
        bg.alpha_composite(im)
        bg.convert("RGB").save(out, quality=92)
        return out
    if demo.exists():
        try:
            from render_k2d import render_bundle
            canvas, model, _ = render_bundle(demo)
            im = Image.fromarray((canvas * 255).astype(np.uint8))
            im.thumbnail((320, 320), Image.Resampling.LANCZOS)
            bg = Image.new("RGBA", im.size, (24, 24, 30, 255))
            bg.alpha_composite(im)
            bg.convert("RGB").save(out, quality=92)
            return out
        except Exception:
            return None
    return None


def version_preview(cid: str, version: str, root: Path = OUT) -> Path:
    """Render a stored k2d version to a cached preview PNG."""
    d = char_dir(cid, root)
    src = (d / version).resolve()
    if d.resolve() not in src.parents or not src.exists():
        raise FileNotFoundError("version not found in this character")
    cache = LAB / "outputs" / "_version_previews" / cid / f"{version}.png"
    if cache.exists():
        return cache
    from render_k2d import render_bundle
    canvas, model, _ = render_bundle(src)
    cache.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((canvas * 255).astype(np.uint8)).save(cache)
    return cache


def library(root: Path = OUT, include_demo: bool = True) -> list[dict]:
    """Unified character library: every character and its versions."""
    rows = characters(root)
    by_id = {r["id"]: r for r in rows}
    studio_root = root.parent.parent / "studio"
    for r in rows:
        try:
            vh = version_history(r["id"], root, studio_root)
            r["versions"] = [{"file": v["file"], "kind": v["kind"], "sha": v["sha"],
                              "mtime": v["mtime"], "stamp": v["stamp"]}
                             for v in vh["versions"]]
            r["current_sha"] = vh["current"]["sha"]
        except Exception:
            r["versions"] = []
            r["current_sha"] = None
        r["thumbnail"] = f"/api/thumbnail?id={r['id']}"
        r["kind"] = "studio"
    celeste = LAB / "forge-src" / "stage" / "oc_celeste.k2d"
    if include_demo and celeste.exists() and "oc_celeste" not in by_id:
        rows.append({"id": "oc_celeste", "title": "Celeste", "display": "demo",
                     "internal": "oc_celeste", "rig_sha": None, "workspace": False,
                     "kind": "forge-demo", "thumbnail": "/api/thumbnail?id=oc_celeste",
                     "stage_url": "http://127.0.0.1:8798/stage/?char=oc_celeste",
                     "versions": [{"file": "oc_celeste.k2d", "kind": "current",
                                   "sha": None, "mtime": None, "stamp": "current"}],
                     "current_sha": None})
    return rows


def parity_matrix(root: Path = OUT) -> list[dict]:
    """Cross-character parity summary vs the Celeste demo recipe (for UI + agents)."""
    import sys
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    from k2d_bundle import read_bundle
    rows = []
    for r in library(root, include_demo=True):
        cid = r["id"]
        if cid == "oc_celeste":
            p = LAB / "forge-src" / "stage" / "oc_celeste.k2d"
        else:
            p = current_k2d(cid, root)
        if not p.exists():
            continue
        try:
            _, _, m = read_bundle(p)
        except Exception:
            continue
        names = {L.get("name", "") for L in m.get("layers", [])}
        # latest metrics/sheets summary if present
        iou = None
        face_mae = None
        defects = None
        cdir = root / cid
        if cdir.exists():
            rq_files = sorted(cdir.glob("render_qa*.json"), key=lambda f: f.stat().st_mtime)
            if rq_files:
                try:
                    rep = json.loads(rq_files[-1].read_text(encoding="utf-8"))
                    iou = rep.get("silhouette_iou")
                except (OSError, ValueError):
                    pass
        mp = root / cid / "metrics.json"
        if mp.exists():
            try:
                mt = json.loads(mp.read_text(encoding="utf-8"))
                if iou is None:
                    iou = mt.get("iou")
                face_mae = (mt.get("regions") or {}).get("face", {}).get("mae") or mt.get("face_mae")
                defects = mt.get("audit_defects")
            except (OSError, ValueError):
                pass
        sp = root / cid / "sheets" / "data.json"
        if defects is None and sp.exists():
            try:
                sd = json.loads(sp.read_text(encoding="utf-8"))
                audit = sd.get("audit") or {}
                dlist = audit.get("defects") if isinstance(audit, dict) else None
                if isinstance(dlist, list):
                    defects = len(dlist)
            except (OSError, ValueError):
                pass
        rows.append({
            "id": cid,
            "title": r.get("title") or cid,
            "display": r.get("display") or "",
            "kind": r.get("kind") or "studio",
            "sha": _sha10(p) or r.get("current_sha"),
            "layers": len(m.get("layers", [])),
            "paintedBlink": bool(m.get("paintedBlink")),
            "browAmp": m.get("browAmp"),
            "cornealGloss": bool(m.get("cornealGloss")),
            "pupil": ("瞳孔R" in names or "瞳孔L" in names),
            "highlight": ("ハイライト1R" in names or "ハイライト1L" in names),
            "closedLid": ("閉じ目R" in names or "閉じ目L" in names),
            "underJaw": ("顎裏" in names),
            "iou": round(float(iou), 4) if iou is not None else None,
            "faceMae": round(float(face_mae), 2) if face_mae is not None else None,
            "defects": defects,
            "workspace_url": f"/workspace/{cid}" if (r.get("workspace") or r.get("kind") == "studio") else None,
            "compare_url": f"/workspace/{cid}?tab=compare&b=oc_celeste" if cid != "oc_celeste" and (r.get("workspace") or r.get("kind") == "studio") else None,
            "stage_url": f"http://127.0.0.1:8798/stage/?char={cid}",
        })
    return rows


def library_html(root: Path = OUT) -> str:
    """Self-updating character library page with demo parity scoreboard."""
    rows = library(root)
    cards = []
    for r in rows:
        href = f"/workspace/{r['id']}" if r.get("workspace") or r.get("kind") == "studio" else r.get("stage_url") or "#"
        vers = len(r.get("versions") or [])
        cmp_btn = (f'<a class="mini" href="/workspace/{r["id"]}?tab=compare&b=oc_celeste" onclick="event.stopPropagation()">Compare vs Celeste</a>'
                   if r["id"] != "oc_celeste" and (r.get("workspace") or r.get("kind") == "studio") else '')
        stage_btn = f'<a class="mini" href="http://127.0.0.1:8798/stage/?char={r["id"]}" target="_blank" onclick="event.stopPropagation()">Stage</a>'
        cards.append(
            f'<div class="card"><a href="{href}">'
            f'<img loading="lazy" src="{r["thumbnail"]}" alt=""></a>'
            f'<div class="meta"><b>{r["title"]}</b><span>{r.get("display") or ""} '
            f'&middot; {r.get("revision") or ""} &middot; {r["id"]}</span><span>{vers} version(s) &middot; sha '
            f'{r.get("current_sha") or "-"}</span>'
            f'<div class="actions"><a class="mini primary" href="{href}">Inspect</a>{cmp_btn}{stage_btn}</div></div></div>')

    parity = parity_matrix(root)
    def _chk(v):
        return '<span class="ok">Y</span>' if v else '<span class="no">-</span>'
    prows = []
    for p in parity:
        is_demo = p["id"] == "oc_celeste"
        badge = ' <span class="tag">DEMO</span>' if is_demo else ''
        actions = (f'<a class="mini" href="{p["compare_url"]}">vs Celeste</a> ' if p.get("compare_url") else '')
        actions += f'<a class="mini" href="{p["stage_url"]}" target="_blank">Stage</a>'
        prows.append(
            f'<tr class="{"demo" if is_demo else ""}">'
            f'<td><b>{p["title"]}</b>{badge}<br><span class="dim">{p["id"]}</span></td>'
            f'<td><code>{p["sha"] or "-"}</code></td>'
            f'<td>{p["layers"]}</td>'
            f'<td>{_chk(p["paintedBlink"])}</td>'
            f'<td>{p["browAmp"] if p["browAmp"] is not None else "-"}</td>'
            f'<td>{_chk(p["pupil"])}</td>'
            f'<td>{_chk(p["highlight"])}</td>'
            f'<td>{_chk(p["closedLid"])}</td>'
            f'<td>{_chk(p["underJaw"])}</td>'
            f'<td>{_chk(p["cornealGloss"])}</td>'
            f'<td>{p["iou"] if p["iou"] is not None else "-"}</td>'
            f'<td>{("<span class=ok>0</span>" if p["defects"] == 0 else p["defects"]) if p["defects"] is not None else "-"}</td>'
            f'<td>{actions}</td></tr>')
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>KNIGHT Anime Studio - character library</title>
<style>body{{margin:0;background:#0e0e12;color:#e6e6ee;font:13px/1.4 "Segoe UI",system-ui,sans-serif}}
header{{padding:14px 18px;border-bottom:1px solid #2c2c38;font-size:16px;font-weight:600;display:flex;justify-content:space-between;align-items:center}}
header a{{color:#9a9aa8;font-size:12px;font-weight:400;text-decoration:none;border:1px solid #2c2c38;border-radius:8px;padding:4px 10px}}
header a:hover{{border-color:#ff3d6e;color:#fff}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(205px,1fr));gap:12px;padding:16px}}
.card{{background:#17171e;border:1px solid #2c2c38;border-radius:12px;overflow:hidden;color:inherit;display:block}}
.card:hover{{border-color:#ff3d6e}}.card img{{width:100%;aspect-ratio:1/1;object-fit:contain;background:#0a0a0e;display:block}}
.meta{{padding:8px 10px;display:grid;gap:3px}}.meta b{{font-size:13px}}.meta span,.dim{{color:#9a9aa8;font-size:11px}}
.actions{{display:flex;gap:4px;flex-wrap:wrap;margin-top:4px}}
.mini{{font-size:10px;padding:2px 7px;border-radius:6px;border:1px solid #2c2c38;color:#d6d6e2;text-decoration:none;background:#1d1d26}}
.mini:hover{{border-color:#ff3d6e;color:#fff}}.mini.primary{{background:#ff3d6e22;border-color:#ff3d6e88}}
.panel{{margin:0 16px 24px;background:#17171e;border:1px solid #2c2c38;border-radius:12px;padding:12px 14px;overflow-x:auto}}
.panel h2{{margin:0 0 10px;font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:12px}}th,td{{padding:6px 8px;border-bottom:1px solid #262632;text-align:left}}
th{{color:#9a9aa8;font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.03em}}
tr.demo td{{background:#1f1f2b}}.ok{{color:#4ade80;font-weight:700}}.no{{color:#6b6b7b}}
.tag{{background:#ff3d6e33;color:#ff8aa8;font-size:9px;padding:1px 5px;border-radius:4px;margin-left:4px;vertical-align:middle}}
</style></head><body><header><div>KNIGHT Anime Studio &middot; character library
<span style="color:#9a9aa8;font-weight:400;font-size:12px">({len(rows)} characters, auto-discovered)</span></div>
<div style="display:flex;gap:8px"><a href="/api/parity" target="_blank">/api/parity JSON</a>
<a href="http://127.0.0.1:8798/stage/" target="_blank">Live Stage</a></div></header>
<div class="grid">{''.join(cards)}</div>
<div class="panel"><h2>Demo recipe parity matrix (vs oc_celeste)</h2>
<table><tr><th>Character</th><th>Bundle</th><th>Layers</th><th>paintedBlink</th><th>browAmp</th><th>Pupil</th><th>Highlight</th><th>Closed Lid</th><th>Under-Jaw</th><th>Gloss</th><th>Render IoU</th><th>Defects</th><th>Actions</th></tr>
{''.join(prows)}</table></div></body></html>"""


def open_asset(cid: str, editor: str, file: str = "", root: Path = OUT) -> dict:
    import editors
    d = char_dir(cid, root)
    if not file:
        # default: the character's layered PSD if it exists, else its art
        cands = [d / "full" / f"{cid}.psd", d / "art.png", d / "rgba.png"]
        p = next((c for c in cands if c.exists()), None)
    else:
        p = (d / file).resolve()
        if d.resolve() not in p.parents:
            return {"ok": False, "error": "file must be inside the character folder"}
    if p is None or not Path(p).exists():
        return {"ok": False, "error": "no asset to open"}
    if editor == "krita":
        res = editors.launch_krita(p)
    elif editor == "invokeai":
        res = editors.upload_to_invokeai(p)
    else:
        return {"ok": False, "error": f"unknown editor {editor}"}
    if res.get("ok"):
        res["recipe"] = _record_recipe(cid, f"open_{editor}", {"file": str(p)},
                                       {"ok": True}, root)
    return res


def annotations_path(cid: str, root: Path = OUT) -> Path:
    return char_dir(cid, root) / "annotations" / "annotations.json"


def load_annotations(cid: str, root: Path = OUT) -> dict:
    p = annotations_path(cid, root)
    if not p.exists():
        return {"schema": "knight_defect_annotations/1", "id": cid, "items": []}
    return json.loads(p.read_text(encoding="utf-8"))


def add_annotation(body: dict, root: Path = OUT) -> dict:
    """Record a visual defect: character, bundle, layer, coordinates, screenshot."""
    cid = str(body.get("id", ""))
    if not _ID_RE.match(cid):
        raise ValueError("bad character id")
    d = char_dir(cid, root) / "annotations"
    d.mkdir(parents=True, exist_ok=True)
    doc = load_annotations(cid, root)
    ts = time.strftime("%Y%m%d_%H%M%S")
    shot_file = ""
    shot = body.get("screenshot") or ""
    if isinstance(shot, str) and shot.startswith("data:image/") and ";base64," in shot:
        raw = base64.b64decode(shot.split(",", 1)[1], validate=False)
        if len(raw) > 8_000_000:
            raise ValueError("screenshot too large")
        ext = "png" if shot.startswith("data:image/png") else "jpg"
        fp = d / f"shot_{ts}.{ext}"
        fp.write_bytes(raw)
        shot_file = f"annotations/{fp.name}"
    item = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "character": cid,
        "display": str(body.get("display", ""))[:120],
        "bundle": str(body.get("bundle", ""))[:64],
        "version": str(body.get("version", "current"))[:120],
        "kind": str(body.get("kind", "defect"))[:40],
        "layer": str(body.get("layer", ""))[:200],
        "box": body.get("box"),
        "note": str(body.get("note", ""))[:2000],
        "screenshot": shot_file,
    }
    doc["items"].append(item)
    annotations_path(cid, root).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "item": item, "count": len(doc["items"])}


def approve(cid: str, staged: str, root: Path = OUT) -> dict:
    d = char_dir(cid, root)
    p = (d / staged).resolve()
    if d.resolve() not in p.parents or not p.exists():
        return {"ok": False, "error": "staged bundle not found"}
    res = start_job(cid, "approve", {"staged": str(p)}, root)
    if res.get("ok"):
        res["recipe"] = _record_recipe(cid, "approve", {"staged": staged}, {"job": res["id"]}, root)
    return res


# ---------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    root: Path = OUT

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def _json(self, code: int, doc) -> None:
        data = json.dumps(doc, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _html(self, text: str, code: int = 200) -> None:
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            return self._json(404, {"ok": False, "error": "not found"})
        self.send_response(200)
        ctype = {".html": "text/html", ".json": "application/json", ".png": "image/png",
                 ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".css": "text/css",
                 ".js": "text/javascript", ".md": "text/markdown"}.get(
                     path.suffix.lower(), "application/octet-stream")
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control",
                         "no-store" if path.suffix.lower() in (".html", ".json") else "no-cache")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except ValueError:
            return {}

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        u = urlparse(self.path)
        q = parse_qs(u.query)
        cid = (q.get("id") or [""])[0]
        try:
            if u.path in ("/", "/index.html"):
                return self._html(library_html(self.root))
            if u.path == "/api/status":
                return self._json(200, workspace_status(cid, self.root))
            if u.path == "/api/characters":
                return self._json(200, {"characters": characters(self.root)})
            if u.path == "/api/library":
                return self._json(200, {"characters": library(self.root)})
            if u.path == "/api/parity":
                return self._json(200, {"parity": parity_matrix(self.root)})
            if u.path == "/api/thumbnail":
                p = thumbnail(cid, self.root)
                if p is None:
                    return self._json(404, {"ok": False, "error": "no thumbnail"})
                return self._file(p)
            if u.path == "/api/version_preview":
                version = (q.get("version") or [""])[0]
                return self._file(version_preview(cid, version, self.root))
            if u.path == "/api/compare":
                import character_compare as cc
                g = lambda k: (q.get(k) or [""])[0] or None
                return self._json(200, cc.compare(g("a") or "", g("b") or "",
                                                  g("av"), g("bv"), self.root))
            if u.path == "/api/catalog":
                import character_compare as cc
                return self._json(200, cc.component_catalog(
                    cid, (q.get("version") or [""])[0] or None, self.root))
            if u.path == "/api/component":
                import character_compare as cc
                idx = int((q.get("idx") or ["0"])[0])
                alpha = (q.get("alpha") or ["0"])[0] in ("1", "true", "yes")
                return self._file(cc.extract_layer(
                    cid, idx, (q.get("version") or [""])[0] or None,
                    self.root, alpha=alpha))
            if u.path == "/api/versions":
                return self._json(200, version_history(cid, self.root))
            if u.path == "/api/annotations":
                return self._json(200, load_annotations(cid, self.root))
            if u.path == "/api/recipes":
                return self._json(200, recipes(cid, self.root))
            if u.path == "/api/jobs":
                return self._json(200, jobs(cid or None))
            if u.path == "/api/workflow":
                return self._json(200, workflow_doc(cid, self.root))
            if u.path.startswith("/workspace/"):
                cid2 = u.path[len("/workspace/"):].strip("/")
                return self._file(char_dir(cid2, self.root) / "sheets" / "index.html")
            if u.path.startswith("/files/"):
                rel = u.path[len("/files/"):]
                parts = rel.split("/", 1)
                if len(parts) != 2 or not _ID_RE.match(parts[0]):
                    return self._json(400, {"ok": False, "error": "bad path"})
                d = char_dir(parts[0], self.root).resolve()
                p = (d / parts[1]).resolve()
                if d not in p.parents:
                    return self._json(403, {"ok": False, "error": "outside character"})
                return self._file(p)
            return self._json(404, {"ok": False, "error": "unknown path"})
        except FileNotFoundError as exc:
            return self._json(404, {"ok": False, "error": str(exc)})
        except Exception as exc:
            return self._json(500, {"ok": False, "error": str(exc),
                                    "trace": traceback.format_exc()[-800:]})

    def do_POST(self) -> None:
        u = urlparse(self.path)
        body = self._body()
        cid = body.get("id", "")
        try:
            if u.path == "/api/open":
                return self._json(200, open_asset(cid, body.get("editor", "krita"),
                                                  body.get("file", ""), self.root))
            if u.path == "/api/rollback":
                return self._json(200, rollback(cid, body.get("version", ""), self.root))
            if u.path == "/api/regenerate":
                res = start_job(cid, body.get("kind", "hair"), body, self.root)
                if res.get("ok"):
                    res["recipe"] = _record_recipe(cid, "regenerate", body,
                                                   {"job": res["id"]}, self.root)
                return self._json(200, res)
            if u.path == "/api/approve":
                return self._json(200, approve(cid, body.get("staged", ""), self.root))
            if u.path == "/api/annotate":
                return self._json(200, add_annotation(body, self.root))
            if u.path == "/api/workflow/save":
                return self._json(200, save_workflow(body.get("registry") or {}))
            if u.path == "/api/workflow/override":
                return self._json(200, save_workflow_override(cid, body.get("override"), self.root))
            return self._json(404, {"ok": False, "error": "unknown path"})
        except FileNotFoundError as exc:
            return self._json(404, {"ok": False, "error": str(exc)})
        except Exception as exc:
            return self._json(500, {"ok": False, "error": str(exc),
                                    "trace": traceback.format_exc()[-800:]})

    def log_message(self, fmt: str, *args) -> None:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8801)
    ap.add_argument("--out-root", default=str(OUT))
    a = ap.parse_args()
    Handler.root = Path(a.out_root)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"[workspace] http://127.0.0.1:{a.port} -> {Handler.root}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
