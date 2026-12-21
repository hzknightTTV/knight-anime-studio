"""Append-only evidence that registered workflows were actually invoked.

Every production tool that promotes a change records one JSONL line:

  {"ts": "...", "stage_id": "enhance.hair_polish", "character": "claymore",
   "preset": {...}, "host": "...", "sha256": "...", "result": {...}}

``scripts/workflow_evidence.py`` reads these files plus each character
manifest's history and cross-checks them against the registry, so
"registered" never silently means "never actually used".

File: outputs/studio/<id>/invocations.jsonl (gitignored runtime evidence).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"


def log_path(cid: str, out_root: Path | None = None) -> Path:
    return Path(out_root or OUT) / cid / "invocations.jsonl"


def record(cid: str, stage_id: str, *, preset: dict | None = None, host: str = "",
           sha256: str = "", result: dict | None = None,
           out_root: Path | None = None) -> dict:
    entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage_id": stage_id,
             "character": cid, "preset": preset or {}, "host": host,
             "sha256": sha256, "result": result or {}}
    p = log_path(cid, out_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def read(cid: str, out_root: Path | None = None) -> list[dict]:
    p = log_path(cid, out_root)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
