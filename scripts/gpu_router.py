"""Hardware routing: choose the ComfyUI endpoint for a purpose, verified live.

Policy lives in ``workflows/gpu_policy.json``; this module only *executes* it:
it probes each preferred host (HTTP ``system_stats``), reads the device name
the server actually reports, and returns the first host that is reachable
(and, when the host declares ``expect_device``, matches it).  A host that is
down or reports the wrong GPU is skipped with the reason recorded - routing
is never assumed.

Usage:
  python scripts/gpu_router.py --purpose hair_diffusion --json
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
POLICY = LAB / "workflows" / "gpu_policy.json"


def load_policy(path: Path | None = None) -> dict:
    return json.loads(Path(path or POLICY).read_text(encoding="utf-8"))


def probe_host(spec: dict, timeout: float = 3.0) -> dict:
    url = spec.get("probe") or spec.get("comfy", "").rstrip("/") + "/system_stats"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            stats = json.loads(r.read().decode("utf-8"))
        names = [d.get("name", "") for d in stats.get("devices", [])]
        device = names[0] if names else ""
        expect = spec.get("expect_device") or ""
        ok = (expect in device) if expect else True
        return {"reachable": True, "device": device, "matches_policy": ok,
                "error": "" if ok else f"device {device!r} does not match expected {expect!r}"}
    except Exception as exc:  # noqa: BLE001 - unreachable is a normal outcome
        return {"reachable": False, "device": "", "matches_policy": False,
                "error": f"{type(exc).__name__}: {exc}"}


def resolve(purpose: str, policy: dict | None = None) -> dict:
    """Return {host_key, comfy, device, verified, tried:[...]} for a purpose."""
    pol = policy or load_policy()
    route = (pol.get("routes") or {}).get(purpose) or pol["routes"]["general_diffusion"]
    tried = []
    for key in route["prefer"]:
        spec = pol["hosts"][key]
        p = probe_host(spec)
        tried.append({"host": key, **p})
        if p["reachable"] and p["matches_policy"]:
            return {"purpose": purpose, "host_key": key, "comfy": spec["comfy"],
                    "device": p["device"], "verified": True, "tried": tried,
                    "reason": route.get("reason", "")}
    fallback = pol["hosts"].get("local_6700xt", {})
    return {"purpose": purpose, "host_key": None, "comfy": fallback.get("comfy", ""),
            "device": "", "verified": False, "tried": tried,
            "reason": "no preferred host verified; caller decides whether local is acceptable"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--purpose", default="general_diffusion")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = resolve(a.purpose)
    if a.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        print(f"[gpu] {a.purpose}: host={r['host_key']} device={r['device']!r} "
              f"verified={r['verified']} comfy={r['comfy']}")
        for t in r["tried"]:
            print(f"  tried {t['host']}: reachable={t['reachable']} "
                  f"device={t['device']!r} {t['error']}")
    return 0 if r["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
