"""Render and validate the consolidated character-production workflow registry.

The registry (``workflows/pipeline_registry.json``) is the single machine-readable
source of truth for the KNIGHT Anime Studio pipeline: stages, scripts, execution
mode (automatic / conditional / manual / experimental), parameters, gates,
fallbacks, verified recipes and the findings previous sessions bypassed.

This tool never invents a stage: it renders exactly what the registry contains
and validates its structure. ``--render`` writes ``reports/WORKFLOW.md`` with a
Mermaid diagram and the stage tables; the review workspace reads the same file.

Usage:
  python scripts/workflow_registry.py --check
  python scripts/workflow_registry.py --render
  python scripts/workflow_registry.py --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
REGISTRY = LAB / "workflows" / "pipeline_registry.json"
REPORT = LAB / "reports" / "WORKFLOW.md"

EXECUTION_STYLE = {
    "automatic": ("automatic", "fill:#1f6f43,color:#fff"),
    "conditional": ("conditional", "fill:#8a5a12,color:#fff"),
    "manual": ("manual", "fill:#1d4f77,color:#fff"),
    "manual/utility": ("manual", "fill:#1d4f77,color:#fff"),
    "experimental": ("experimental", "fill:#5b2d6e,color:#fff"),
}


def load(path: Path = REGISTRY) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(doc: dict) -> list[str]:
    """Structural problems; empty means valid."""
    problems: list[str] = []
    if doc.get("schema") != "knight_pipeline_registry/1":
        problems.append(f"unexpected schema {doc.get('schema')!r}")
    stages = doc.get("stages")
    if not isinstance(stages, list) or not stages:
        return problems + ["no stages"]
    seen = set()
    for i, s in enumerate(stages):
        sid = s.get("id")
        if not sid:
            problems.append(f"stage {i} has no id")
        elif sid in seen:
            problems.append(f"duplicate stage id {sid}")
        seen.add(sid)
        if s.get("execution") not in EXECUTION_STYLE:
            problems.append(f"{sid}: unknown execution {s.get('execution')!r}")
        for key in ("title", "phase", "script"):
            if not s.get(key):
                problems.append(f"{sid}: missing {key}")
        if s.get("phase") not in (doc.get("phases") or []):
            problems.append(f"{sid}: phase {s.get('phase')!r} not declared")
    for r in doc.get("recipes") or []:
        if not r.get("id"):
            problems.append("recipe without id")
        if r.get("status") not in ("verified", "candidate", "rejected"):
            problems.append(f"recipe {r.get('id')}: unknown status {r.get('status')!r}")
    return problems


def _node_id(stage_id: str) -> str:
    return "s_" + stage_id.replace(".", "_").replace("-", "_")


def _short(text: str, n: int = 44) -> str:
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def mermaid(doc: dict) -> str:
    phases = doc.get("phases") or []
    stages = doc.get("stages") or []
    lines = ["flowchart TB"]
    by_phase: dict[str, list[dict]] = {p: [] for p in phases}
    for s in stages:
        by_phase.setdefault(s.get("phase"), []).append(s)
    for phase in phases:
        group = by_phase.get(phase) or []
        if not group:
            continue
        lines.append(f"  subgraph P_{phase}[{phase}]")
        for s in group:
            label = _short(s.get("title"), 46).replace('"', "'")
            lines.append(f'    {_node_id(s["id"])}["{label}"]')
        # chain stages inside a phase in registry order
        for a, b in zip(group, group[1:]):
            lines.append(f"    {_node_id(a['id'])} --> {_node_id(b['id'])}")
        lines.append("  end")
    # connect consecutive phases that have stages
    present = [p for p in phases if by_phase.get(p)]
    for a, b in zip(present, present[1:]):
        first_b = by_phase[b][0]
        last_a = by_phase[a][-1]
        lines.append(f"  {_node_id(last_a['id'])} --> {_node_id(first_b['id'])}")
    for kind, (_label, style) in EXECUTION_STYLE.items():
        ids = [_node_id(s["id"]) for s in stages if s.get("execution") == kind]
        if ids:
            cls = "c_" + kind.replace("/", "_").replace("-", "_")
            lines.append(f"  classDef {cls} {style}")
            lines.append(f"  class {','.join(ids)} {cls}")
    return "\n".join(lines)


def _cell(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    return str(value).replace("|", "\\|").replace("\n", " ")


def render(doc: dict) -> str:
    stages = doc.get("stages") or []
    out = []
    out.append(f"# WORKFLOW - KNIGHT Anime Studio production pipeline\n")
    out.append(
        "Generated from `workflows/pipeline_registry.json` by "
        "`scripts/workflow_registry.py --render`. Do not edit by hand: edit the "
        "registry (or the Workflow tab in the review workspace) and re-render.\n")
    out.append(f"Registry version: `{doc.get('version')}` - updated {doc.get('updated')}\n")
    out.append("> Execution fields describe what the code actually runs. A stage marked "
               "`documented` exists only as a capability note, never as executed work.\n")
    out.append("## Pipeline diagram\n")
    out.append("```mermaid")
    out.append(mermaid(doc))
    out.append("```\n")
    counts: dict[str, int] = {}
    for s in stages:
        counts[s.get("execution")] = counts.get(s.get("execution"), 0) + 1
    out.append("Execution mix: " + ", ".join(f"**{k}** {v}" for k, v in sorted(counts.items()))
               + f" ({len(stages)} stages).\n")
    out.append("## Stages\n")
    for phase in doc.get("phases") or []:
        group = [s for s in stages if s.get("phase") == phase]
        if not group:
            continue
        out.append(f"### {phase}\n")
        out.append("| id | stage | script | execution | trigger | evidence |")
        out.append("|---|---|---|---|---|---|")
        for s in group:
            out.append("| `{}` | {} | `{}` | {} | {} | {} |".format(
                s["id"], _cell(s.get("title")), _cell(s.get("script")),
                _cell(s.get("execution")), _cell(s.get("trigger")),
                _cell(s.get("evidence"))))
        out.append("")
    # full per-stage detail for the ones that carry parameters/gates
    out.append("## Stage parameters, decisions and gates\n")
    for s in stages:
        if not (s.get("params") or s.get("decision") or s.get("gate") or s.get("fallback")):
            continue
        out.append(f"#### `{s['id']}` - {s.get('title')}\n")
        if s.get("params"):
            out.append(f"- **Parameters**: `{json.dumps(s['params'], ensure_ascii=False)}`")
        if s.get("decision"):
            out.append(f"- **Decision logic**: {s['decision']}")
        if s.get("gate"):
            out.append(f"- **Gate**: `{json.dumps(s['gate'], ensure_ascii=False)}`")
        if s.get("fallback"):
            out.append(f"- **Fallback**: {s['fallback']}")
        if s.get("limitation"):
            out.append(f"- **Limitation**: {s['limitation']}")
        if s.get("known_issue"):
            out.append(f"- **Known issue**: {s['known_issue']}")
        out.append("")
    out.append("## Verified recipes\n")
    out.append("| id | component | params | measured | status | source |")
    out.append("|---|---|---|---|---|---|")
    for r in doc.get("recipes") or []:
        out.append("| `{}` | {} | `{}` | `{}` | {} | {} |".format(
            r["id"], _cell(r.get("component")), _cell(r.get("params")),
            _cell(r.get("measured")), _cell(r.get("status")), _cell(r.get("source"))))
    out.append("")
    out.append("## Executed sequences (manifest evidence)\n")
    for cid, seq in (doc.get("character_sequences") or {}).items():
        out.append(f"### {cid}\n")
        if seq.get("commit"):
            out.append(f"Commit: `{seq['commit']}` - manifest `{seq.get('manifest')}`\n")
        out.append("Executed: " + " -> ".join(seq.get("executed") or []) + "\n")
        hair = seq.get("hair_commands_recovered") or {}
        if hair.get("commands"):
            out.append("Recovered hair commands:\n")
            out.append("```powershell")
            out.extend(hair["commands"])
            out.append("```\n")
        elif hair.get("described"):
            out.append(f"Hair: {hair['described']}\n")
        if hair.get("note"):
            out.append(f"> {hair['note']}\n")
    out.append("## Findings bypassed or misapplied\n")
    for i, b in enumerate(doc.get("bypassed_findings") or [], 1):
        out.append(f"{i}. **{b.get('finding')}**")
        out.append(f"   - Evidence: {b.get('evidence')}")
        out.append(f"   - Impact: {b.get('impact')}")
    out.append("")
    out.append("## Documented only (not implemented or never exercised)\n")
    for d in doc.get("documented_only") or []:
        out.append(f"- **{d.get('item')}** - {d.get('status')} (`{d.get('source')}`)")
    out.append("")
    out.append("## Quality rules\n")
    for k, v in (doc.get("quality_rules") or {}).items():
        out.append(f"- **{k}**: {v}")
    out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="validate the registry only")
    ap.add_argument("--render", action="store_true", help="write reports/WORKFLOW.md")
    ap.add_argument("--json", action="store_true", help="print the registry")
    ap.add_argument("--file", default=str(REGISTRY))
    a = ap.parse_args()
    doc = load(Path(a.file))
    problems = validate(doc)
    if a.json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    if a.render:
        if problems:
            print("[workflow] refusing to render an invalid registry:", *problems, sep="\n  ")
            return 2
        REPORT.write_text(render(doc), encoding="utf-8")
        print(f"[workflow] rendered {REPORT}")
    if a.check or not (a.render or a.json):
        if problems:
            print("[workflow] INVALID:", *problems, sep="\n  ")
            return 2
        print(f"[workflow] registry OK: {len(doc.get('stages') or [])} stages, "
              f"{len(doc.get('recipes') or [])} recipes, "
              f"{len(doc.get('bypassed_findings') or [])} bypassed findings")
    return 0


if __name__ == "__main__":
    sys.exit(main())
