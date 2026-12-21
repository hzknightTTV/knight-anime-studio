"""Capability discovery: what we already built, before implementing anything new.

Builds a searchable index over the *operational* knowledge sources:

  workflows/pipeline_registry.json   registered stages + recipes + evidence
  workflows/failed_approaches.json   measured failures ("do not retry blindly")
  workflows/corrections/*.json       per-character correction specs
  reports/*.md                       report headings (where the details live)

``--query`` scores entries by keyword overlap and prints matches with their
executable entry points and evidence.  ``--preflight`` is the enforced form:
the orchestrator calls it before a stage runs and stores the result in the
run record, and it exits non-zero when a task has no registered capability
(so new work must be registered, not improvised).

Usage:
  python scripts/capability_index.py --query "hair flow repaint"
  python scripts/capability_index.py --preflight hair --json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
REG = LAB / "workflows" / "pipeline_registry.json"
FAILED = LAB / "workflows" / "failed_approaches.json"
CORRECTIONS = LAB / "workflows" / "corrections"
REPORTS = LAB / "reports"


def _tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) > 1}


def _stage_entry(s: dict) -> dict:
    text = " ".join(str(s.get(k, "")) for k in
                    ("id", "phase", "title", "script", "trigger", "decision", "evidence"))
    return {"kind": "stage", "id": s.get("id"), "title": s.get("title"),
            "script": s.get("script"), "evidence": (s.get("evidence") or "")[:300],
            "execution": s.get("execution"), "text": text}


def _recipe_entry(r: dict) -> dict:
    text = " ".join([str(r.get("id")), str(r.get("component")),
                     json.dumps(r.get("params") or {}), json.dumps(r.get("measured") or {})])
    return {"kind": "recipe", "id": r.get("id"), "component": r.get("component"),
            "status": r.get("status"), "params": r.get("params"),
            "measured": r.get("measured"), "text": text}


def _failed_entry(f: dict) -> dict:
    text = " ".join(str(f.get(k, "")) for k in ("id", "domain", "approach", "why_failed"))
    return {"kind": "failed", "id": f.get("id"), "approach": f.get("approach"),
            "why_failed": f.get("why_failed"), "evidence": f.get("evidence"),
            "text": text}


def load_index(reg_path: Path | None = None, failed_path: Path | None = None,
               reports_dir: Path | None = None) -> list[dict]:
    entries: list[dict] = []
    reg = json.loads(Path(reg_path or REG).read_text(encoding="utf-8"))
    entries += [_stage_entry(s) for s in reg.get("stages", [])]
    entries += [_recipe_entry(r) for r in reg.get("recipes", [])]
    fb = Path(failed_path or FAILED)
    if fb.exists():
        doc = json.loads(fb.read_text(encoding="utf-8"))
        entries += [_failed_entry(e) for e in doc.get("entries", [])]
    cdir = CORRECTIONS
    if cdir.exists():
        for p in sorted(cdir.glob("*.json")):
            entries.append({"kind": "correction", "id": p.stem, "text": p.stem,
                            "path": str(p)})
    rdir = Path(reports_dir or REPORTS)
    if rdir.exists():
        for p in sorted(rdir.glob("*.md")):
            try:
                heads = [ln.lstrip("# ").strip() for ln in
                         p.read_text(encoding="utf-8", errors="ignore").splitlines()
                         if ln.startswith("#")][:40]
            except OSError:
                heads = []
            entries.append({"kind": "report", "id": p.name, "path": str(p),
                            "headings": heads, "text": p.name + " " + " ".join(heads)})
    return entries


def search(query: str, limit: int = 20, entries: list[dict] | None = None) -> list[dict]:
    q = _tokens(query)
    if not q:
        return []
    idx = entries if entries is not None else load_index()
    scored = []
    for e in idx:
        score = len(q & _tokens(e.get("text", "")))
        if score:
            scored.append((score, e))
    scored.sort(key=lambda t: (-t[0], t[1].get("kind", ""), str(t[1].get("id"))))
    out = []
    for score, e in scored[:limit]:
        e2 = {k: v for k, v in e.items() if k != "text"}
        e2["score"] = score
        out.append(e2)
    return out


def preflight(task: str, entries: list[dict] | None = None) -> dict:
    """Discovery record required before a stage runs; fails when unregistered."""
    hits = search(task, limit=200, entries=entries)
    stages = [h for h in hits if h["kind"] == "stage"]
    recipes = [h for h in hits if h["kind"] == "recipe"]
    failed = [h for h in hits if h["kind"] == "failed"]
    return {"task": task, "ok": bool(stages or recipes),
            "stages": [{"id": s["id"], "script": s.get("script")} for s in stages[:8]],
            "recipes": [{"id": r["id"], "status": r.get("status")} for r in recipes[:8]],
            "known_failures": [{"id": f["id"], "why": f.get("why_failed")}
                               for f in failed[:8]],
            "reports": [h["id"] for h in hits if h["kind"] == "report"][:8]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", default="")
    ap.add_argument("--preflight", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.preflight:
        rec = preflight(a.preflight)
        print(json.dumps(rec, indent=2, ensure_ascii=False) if a.json else
              f"[discover] {a.preflight}: ok={rec['ok']} stages={[s['id'] for s in rec['stages']]} "
              f"failures={[f['id'] for f in rec['known_failures']]}")
        return 0 if rec["ok"] else 2
    if not a.query:
        ap.error("pass --query or --preflight")
    hits = search(a.query)
    if a.json:
        print(json.dumps(hits, indent=2, ensure_ascii=False))
    else:
        for h in hits:
            extra = h.get("script") or h.get("params") or h.get("why_failed") or ""
            print(f"[{h['kind']:10s}] {h['id']} (score {h['score']}) {str(extra)[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
