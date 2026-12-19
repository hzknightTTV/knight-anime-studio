"""Bridge between KNIGHT Anime Studio and the Grijalva Assets Personal Collection.

Coordinates with the integrated collection in `alonsotheg/Grijalva-Assets`
(08-Personal-Collection) - not the standalone archive or the Studio Shared
Library frontend. Follows that library's AGENTS.md:

  - search before create (reuse/adapt existing assets);
  - register through `_tools/personal_collection/register_personal.py`
    (dry run first, `--apply` to append to registry/assets.jsonl);
  - originals/ are never modified - staged files go to imports/;
  - provenance is recorded, never invented.

`bench` replays catalog artwork through this lab's ComfyUI backend
(benchmark_reproduce.py), producing `local-equivalent` evidence.

Usage:
  python scripts/grijalva_bridge.py search "operator armor"
  python scripts/grijalva_bridge.py stage outputs/studio/knight_operator/art.png
  python scripts/grijalva_bridge.py register            # dry run
  python scripts/grijalva_bridge.py register --apply
  python scripts/grijalva_bridge.py bench --theme "gothic fantasy" --limit 3
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

GRIJ = Path(r"D:\ChatGPT-Work\Grijalva-Assets")
PERSONAL = GRIJ / "08-Personal-Collection"
ASSETS_TOOL = GRIJ / "_tools" / "grijalva_assets.py"
REGISTER_TOOL = GRIJ / "_tools" / "personal_collection" / "register_personal.py"
BENCH_TOOL = GRIJ / "_tools" / "personal_collection" / "benchmark_reproduce.py"
STAGE_DIR = PERSONAL / "imports" / "knight-2d-lab"


def run(cmd: list, timeout: int = 3600) -> int:
    print("[grijalva] " + " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=str(GRIJ), timeout=timeout)
    return r.returncode


def cmd_search(args) -> int:
    return run([sys.executable, ASSETS_TOOL, "search", args.query])


def cmd_stage(args) -> int:
    src = Path(args.file)
    if not src.exists():
        print(f"[grijalva] missing {src}")
        return 1
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    dst = STAGE_DIR / src.name
    shutil.copy2(src, dst)
    meta = {"file": str(dst), "origin": str(src.resolve()),
            "prompt": args.prompt, "model": args.model, "seed": args.seed,
            "workflow": args.workflow, "note": "staged by knight-2d-lab grijalva_bridge"}
    dst.with_suffix(dst.suffix + ".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[grijalva] staged {src} -> {dst}")
    print("[grijalva] next: run the Personal Collection ingest/catalog pipeline, then `register`")
    return 0


def cmd_register(args) -> int:
    cmd = [sys.executable, REGISTER_TOOL]
    if args.apply:
        cmd.append("--apply")
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    return run(cmd)


def cmd_bench(args) -> int:
    cmd = [sys.executable, BENCH_TOOL]
    if args.theme:
        cmd += ["--theme", args.theme]
    if args.ids:
        cmd += ["--ids", args.ids]
    if args.template:
        cmd += ["--template", args.template]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    return run(cmd, timeout=args.timeout)


def cmd_status(args) -> int:
    cat = PERSONAL / "_index" / "catalog.json"
    n = 0
    if cat.exists():
        n = len(json.loads(cat.read_text(encoding="utf-8")).get("items", []))
    reg = GRIJ / "registry" / "assets.jsonl"
    personal = 0
    if reg.exists():
        for line in reg.read_text(encoding="utf-8").splitlines():
            if line.strip() and '"Personal-Collection"' in line:
                personal += 1
    print(f"collection: {PERSONAL}")
    print(f"catalog items: {n}")
    print(f"registered personal records: {personal}")
    print(f"staging dir: {STAGE_DIR} ({'exists' if STAGE_DIR.exists() else 'empty'})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("search"); p.add_argument("query"); p.set_defaults(fn=cmd_search)
    p = sub.add_parser("stage"); p.add_argument("file")
    p.add_argument("--prompt", default=""); p.add_argument("--model", default="")
    p.add_argument("--seed", type=int, default=-1); p.add_argument("--workflow", default="")
    p.set_defaults(fn=cmd_stage)
    p = sub.add_parser("register"); p.add_argument("--apply", action="store_true")
    p.add_argument("--limit", type=int, default=0); p.set_defaults(fn=cmd_register)
    p = sub.add_parser("bench"); p.add_argument("--theme", default="")
    p.add_argument("--ids", default=""); p.add_argument("--limit", type=int, default=0)
    p.add_argument("--template", default="", choices=["", "base", "refiner", "evolve", "inpaint", "upscale"])
    p.add_argument("--timeout", type=int, default=3600); p.set_defaults(fn=cmd_bench)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
