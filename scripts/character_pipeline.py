"""One-command character stage runner: discovery -> routing -> recipe -> QA -> record.

This is the operational answer to "techniques exist but agents don't reuse
them".  A fresh agent runs ONE command with no technique knowledge:

    python scripts/character_pipeline.py --id <character> --task hair

and the orchestrator does the rest from registered knowledge:

  1. capability discovery (scripts/capability_index.py preflight) - aborts if
     the task has no registered capability, and records known failures;
  2. hardware routing (scripts/gpu_router.py) - verifies the preferred GPU
     live (DreamShaper hair passes -> ALONSO RTX 2060) instead of assuming;
  3. recipe selection from workflows/pipeline_registry.json (validated
     presets, e.g. hair.dreamshaper65.alonso: model/denoise/max_side);
  4. execution through the registered production tool (hair_polish.py);
  5. localized separation QA (scripts/separation_qa.py) on every hair layer
     of the resulting bundle;
  6. an evidence record (run.json + invocations.jsonl) tying the run to the
     registered stage ids, GPU, preset and measurements.

Nothing here re-implements the techniques; it makes the registry the single
source of truth a new session consults automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
sys.path.insert(0, str(SCRIPTS))

from capability_index import preflight  # noqa: E402
from gpu_router import resolve as gpu_resolve  # noqa: E402


def select_recipe(task: str, model: str | None = None,
                  host_key: str | None = None) -> dict | None:
    """Highest-scoring verified recipe for the task from the registry.

    The resolved GPU host is part of the score: when routing sends a pass to
    ALONSO, the recipe validated on ALONSO outranks a same-topic recipe from
    another host.
    """
    reg = json.loads((LAB / "workflows" / "pipeline_registry.json").read_text(encoding="utf-8"))
    host_alias = {"alonso_2060": "alonso", "local_6700xt": "local"}.get(host_key or "", "")
    best, best_score = None, -1
    for r in reg.get("recipes", []):
        if r.get("status") != "verified":
            continue
        text = (r.get("id", "") + " " + r.get("component", "") + " "
                + json.dumps(r.get("params", {}))).lower()
        score = sum(1 for t in task.lower().split() if t in text)
        if host_alias and host_alias in text:
            score += 3
        if model and model not in text:
            continue
        if score > best_score:
            best, best_score = r, score
    return best


def hair_layers(cid: str, bundle: Path | None = None) -> list[dict]:
    from component_reconstruct import bundle_layers
    from k2d_bundle import read_bundle
    k2d = bundle or (OUT / cid / f"{cid}.k2d")
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    return [L for L in bundle_layers(model, payload)
            if any(h in L["name"] for h in ("前髪", "後頭部", "後髪", "横髪"))]


def run_task(cid: str, task: str, stage_only: bool = True,
             allow_local: bool = False, timeout: int = 3600) -> dict:
    from separation_qa import separation_metrics
    started = time.strftime("%Y%m%d_%H%M%S")
    run_dir = OUT / cid / "pipeline_runs" / f"{task}_{started}"
    run_dir.mkdir(parents=True, exist_ok=True)
    record: dict = {"id": cid, "task": task, "when": started, "steps": []}

    disc = preflight(task)
    record["discovery"] = disc
    record["steps"].append({"step": "discovery", "ok": disc["ok"],
                            "stages": [s["id"] for s in disc["stages"]],
                            "known_failures": [f["id"] for f in disc["known_failures"]]})
    if not disc["ok"]:
        record["error"] = f"no registered capability for task {task!r} - register it first"
        (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return record

    route = gpu_resolve("hair_diffusion" if task.startswith("hair") else "general_diffusion")
    record["gpu_route"] = route
    record["steps"].append({"step": "gpu_route", "ok": route["verified"],
                            "host": route["host_key"], "device": route["device"]})
    if not route["verified"] and not allow_local:
        record["error"] = ("no verified preferred GPU and --allow-local not set; "
                           "refusing to silently run on the fallback device")
        (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return record

    recipe = select_recipe(task, model="dreamshaper" if task.startswith("hair") else None,
                           host_key=route.get("host_key"))
    record["recipe"] = recipe
    record["steps"].append({"step": "recipe", "id": recipe and recipe["id"]})
    params = (recipe or {}).get("params") or {}
    env = dict(os.environ)
    if route["verified"]:
        env["COMFY_HOST"] = route["comfy"]
    cmd = [sys.executable, str(SCRIPTS / "hair_polish.py"), "--id", cid,
           "--mode", "full-hybrid",
           "--model", str(params.get("model", "dreamshaper-lightning")),
           "--denoise", str(params.get("denoise", 0.65)),
           "--max-side", str(params.get("max_side", 1440))]
    cmd.append("--stage" if stage_only else "--apply")
    record["command"] = cmd
    r = subprocess.run(cmd, cwd=str(LAB), env=env, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", timeout=timeout)
    tail = (r.stdout or "").strip().splitlines()[-8:]
    record["steps"].append({"step": "execute", "rc": r.returncode, "tail": tail})
    record["execution_ok"] = r.returncode == 0

    bundle = OUT / cid / f"{cid}.hairpolished.k2d"
    if not bundle.exists():
        bundle = OUT / cid / f"{cid}.k2d"
    qa = {}
    for L in hair_layers(cid, bundle):
        qa[L["name"]] = separation_metrics(L["tex"])
    record["separation_qa"] = qa
    record["bundle_used_for_qa"] = str(bundle)
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        import invocation_log
        invocation_log.record(cid, "pipeline.character_pipeline",
                              preset={"task": task, "recipe": recipe and recipe["id"]},
                              host=route.get("host_key") or "",
                              result={"run": str(run_dir), "rc": r.returncode})
    except Exception:  # noqa: BLE001
        pass
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--task", default="hair")
    ap.add_argument("--apply", action="store_true",
                    help="promote the staged bundle (default: stage only)")
    ap.add_argument("--allow-local", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rec = run_task(a.id, a.task, stage_only=not a.apply, allow_local=a.allow_local)
    if a.json:
        print(json.dumps(rec, indent=2, ensure_ascii=False))
    else:
        print(f"[pipeline] {a.id} {a.task}: error={rec.get('error')}")
        for s in rec["steps"]:
            print(" ", s)
    return 0 if (not rec.get("error") and rec.get("execution_ok", True)) else 2


if __name__ == "__main__":
    raise SystemExit(main())
