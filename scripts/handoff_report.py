"""Generate the development handoff from live repository and service state.

Run after merging.  The report records what is true *now* - commit and sync
status, service ports, ALONSO reachability, per-character workspace freshness -
and appends the current plan so the next session can resume without guessing.

Nothing is invented: a service that is down is written as down, a character
whose sheets are stale is written as stale.  Credentials are never read.

Usage:
  python scripts/handoff_report.py --out reports/HANDOFF-LATEST.md \
      --plan reports/CLAYMORE-FIX-PLAN.md
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

DEFAULT_PORTS = (8188, 8798, 8801, 9090)
ALONSO = "1@100.70.231.35"


def _run(cmd: list[str], cwd: Path, timeout: int = 60) -> str:
    try:
        r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "").strip()
    except Exception as exc:
        return f"<unavailable: {exc}>"


def git_state(lab: Path = LAB) -> dict:
    return {
        "head": _run(["git", "rev-parse", "--short", "HEAD"], lab),
        "head_long": _run(["git", "rev-parse", "HEAD"], lab),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], lab),
        "status": _run(["git", "status", "--porcelain"], lab),
        "ahead_behind": _run(["git", "rev-list", "--left-right", "--count",
                             "origin/main...main"], lab),
        "recent": _run(["git", "log", "--oneline", "-5"], lab).splitlines(),
        "remote": _run(["git", "remote", "get-url", "origin"], lab),
        "branches": _run(["git", "branch", "-a"], lab).splitlines(),
        "worktrees": _run(["git", "worktree", "list"], lab).splitlines(),
    }


def port_open(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def service_state(ports=DEFAULT_PORTS) -> dict:
    names = {8188: "ComfyUI", 8798: "Forge stage", 8801: "Workspace API",
             9090: "InvokeAI", 8099: "HYDRA media", 4222: "NATS"}
    return {names.get(p, str(p)): {"port": p, "up": port_open(p)} for p in ports}


def alonso_state(enabled: bool = True, timeout: int = 12) -> dict:
    if not enabled:
        return {"checked": False}
    try:
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={timeout}",
                            ALONSO, "echo OK"],
                           capture_output=True, text=True, timeout=timeout + 8)
        ok = "OK" in (r.stdout or "")
        return {"checked": True, "host": ALONSO, "reachable": ok,
                "detail": (r.stdout or r.stderr or "").strip()[:200]}
    except Exception as exc:
        return {"checked": True, "host": ALONSO, "reachable": False, "detail": str(exc)}


def character_sync() -> list[dict]:
    try:
        import workspace_server as ws
        root = ws.OUT
        rows = []
        for d in sorted(root.iterdir()) if root.exists() else []:
            if not d.is_dir() or not (d / "sheets").exists():
                continue
            try:
                s = ws.workspace_sync_state(d.name, root)
            except Exception as exc:
                s = {"fresh": None, "error": str(exc)}
            rows.append({"id": d.name, "fresh": s.get("fresh"),
                         "current": s.get("current_bundle_sha"),
                         "sheets": s.get("sheet_bundle_sha")})
        return rows
    except Exception as exc:
        return [{"error": str(exc)}]


def gather_state(check_alonso: bool = True) -> dict:
    return {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_state(),
            "services": service_state(), "alonso": alonso_state(check_alonso),
            "characters": character_sync()}


def render(state: dict, plan_text: str = "") -> str:
    g = state.get("git") or {}
    sync = (g.get("ahead_behind") or "").split()
    sync_txt = "synchronized" if len(sync) == 2 and sync == ["0", "0"] else \
        f"ahead/behind: {g.get('ahead_behind')}"
    lines = [
        "# KNIGHT Anime Studio - development handoff",
        "",
        f"Generated: {state.get('when')}",
        "",
        "## Repository",
        "",
        f"- Branch: `{g.get('branch')}` at **`{g.get('head')}`**",
        f"- Remote: {g.get('remote')}",
        f"- Working tree: {'clean' if not g.get('status') else 'DIRTY'}",
        f"- Local vs origin/main: {sync_txt}",
        "",
        "### Closeout & sync policy (permanent)",
        "",
        "- Merge all validated work into `main` and push to `origin` before concluding any session (see [AGENTS.md](../AGENTS.md)).",
        "- Reconcile all worktrees and branches; never leave completed work stranded in feature branches.",
        "- Preserve development history and all `pre_*` character bundle backups.",
        "- If unfinished work cannot safely be merged, push it separately with explicit recovery instructions here.",
        "",
        "### Branches",
        "",
        *([f"- `{b.strip()}`" for b in (g.get("branches") or [])] or ["- `<unavailable>`"]),
        "",
        "### Worktrees",
        "",
        *([f"- `{w.strip()}`" for w in (g.get("worktrees") or [])] or ["- `<unavailable>`"]),
        "",
        "Recent commits:",
        "",
        *[f"- `{c}`" for c in (g.get("recent") or ["<none>"])],
        "",
        "## Services",
        "",
        "| Service | Port | State |",
        "|---|---|---|",
        *[f"| {k} | {v['port']} | {'UP' if v['up'] else 'down'} |"
          for k, v in (state.get("services") or {}).items()],
        "",
        "## ALONSO",
        "",
    ]
    al = state.get("alonso") or {}
    if not al.get("checked"):
        lines.append("- not checked in this run")
    else:
        lines.append(f"- {al.get('host')}: {'reachable' if al.get('reachable') else 'NOT reachable'}"
                     f" ({al.get('detail') or ''})")
    lines += ["", "## Workspace freshness", "",
              "| Character | Workspace fresh | Current bundle | Sheets bundle |",
              "|---|---|---|---|"]
    for c in state.get("characters") or []:
        if c.get("error"):
            lines.append(f"| error | - | - | {c['error']} |")
        elif not c.get("current"):
            lines.append(f"| {c['id']} | no active bundle | - | - |")
        else:
            lines.append(f"| {c['id']} | {'yes' if c.get('fresh') else 'STALE'} | "
                         f"`{c.get('current')}` | `{c.get('sheets')}` |")
    if plan_text:
        lines += ["", "## Current plan", "", plan_text.strip()]
    lines += ["", "## Resume", "",
              "```powershell",
              "cd D:\\ChatGPT-Work\\knight\\knight-2d-lab",
              "python scripts\\workspace_server.py --port 8801",
              "python scripts\\comfy_client.py start",
              "python -m pytest scripts -q",
              "```",
              "",
              "Workspace: http://127.0.0.1:8801/  · Stage: http://127.0.0.1:8798/stage/",
              ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(LAB / "reports" / "HANDOFF-LATEST.md"))
    ap.add_argument("--plan", default="")
    ap.add_argument("--no-alonso", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    state = gather_state(check_alonso=not a.no_alonso)
    plan = Path(a.plan).read_text(encoding="utf-8") if a.plan and Path(a.plan).exists() else ""
    text = render(state, plan)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text, encoding="utf-8")
    if a.json:
        print(json.dumps(state, indent=2))
    print(f"[handoff] wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
