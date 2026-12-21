"""Evidence that registered workflows are actually invoked in production.

Cross-checks three sources and never assumes:

  workflows/pipeline_registry.json     what is registered (+ chars_run claims)
  studio/<id>/character.json history    what each character manifest recorded
  outputs/studio/<id>/invocations.jsonl what tools logged at promotion time

History stage names are mapped to registry stage ids; a stage that is
registered but has no invocation evidence anywhere is reported as such
(registration is not usage).  ``--require`` exits non-zero when a requested
stage lacks evidence, so closeout checks can enforce it.

Usage:
  python scripts/workflow_evidence.py --json
  python scripts/workflow_evidence.py --require enhance.hair_polish
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
REG = LAB / "workflows" / "pipeline_registry.json"

# manifest history stage name -> registry stage id
STAGE_MAP = {
    "hair_polish": "enhance.hair_polish",
    "hair_polish_selective": "enhance.hair_polish",
    "crown_split": "enhance.crown_split",
    "facial_layers": "enhance.facial_layers",
    "painted_blink_curve": "enhance.facial_layers",
    "underjawfix": "enhance.facial_layers",
    "mouth_interior": "enhance.mouth_interior",
    "texture_restore": "enhance.texture_restore",
    "reconstruct": "assemble.repair",
    "reconstruct_hair_fill": "assemble.repair",
    "artist_correction": "enhance.artist_correction",
    "register": "publish.register",
    "rig": "rig.forge",
    "decompose": "decompose.seethrough",
    "hybrid": "assemble.hybrid",
    "open_mouth": "assemble.open_mouth",
    "prep": "prepare.prep",
}


def collect(out_root: Path | None = None, studio_root: Path | None = None) -> dict:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    registered = [s["id"] for s in reg.get("stages", [])]
    root = Path(out_root or OUT)
    studio = Path(studio_root or (LAB / "studio"))
    by_stage: dict[str, list[dict]] = {}
    for mp in sorted(studio.glob("*/character.json")):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        cid = mp.parent.name
        for h in m.get("history", []):
            sid = STAGE_MAP.get(h.get("stage", ""))
            if sid:
                by_stage.setdefault(sid, []).append(
                    {"character": cid, "when": h.get("when"), "source": "manifest"})
    for lp in sorted(root.glob("*/invocations.jsonl")):
        cid = lp.parent.name
        for line in lp.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_stage.setdefault(e.get("stage_id", ""), []).append(
                {"character": cid, "when": e.get("ts"), "source": "invocation_log",
                 "host": e.get("host"), "sha256": e.get("sha256")})
    used = {k: v for k, v in by_stage.items() if k}
    return {"registered": registered,
            "invoked": used,
            "registered_not_invoked": [s for s in registered if s not in used],
            "unmapped_history_stages": sorted({
                h.get("stage") for mp in studio.glob("*/character.json")
                for h in (json.loads(mp.read_text(encoding="utf-8")).get("history") or [])
                if h.get("stage") and h.get("stage") not in STAGE_MAP})}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require", default="", help="comma-separated stage ids")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ev = collect()
    if a.json:
        print(json.dumps(ev, indent=2, ensure_ascii=False))
    else:
        print(f"[evidence] invoked stages: {len(ev['invoked'])} / registered {len(ev['registered'])}")
        for sid, rows in sorted(ev["invoked"].items()):
            chars = sorted({r['character'] for r in rows})
            print(f"  {sid}: {len(rows)} records {chars}")
        print(f"  registered-but-never-invoked: {len(ev['registered_not_invoked'])}")
    missing = []
    if a.require:
        missing = [s.strip() for s in a.require.split(",") if s.strip()
                   and s.strip() not in ev["invoked"]]
        if missing:
            print(f"[evidence] MISSING invocation evidence for: {missing}")
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
