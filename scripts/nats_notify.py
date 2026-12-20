"""Publish one JSON event to NATS (coordination between KNIGHT sessions).

Thin wrapper over nats-py: no new bus, no retained state.  Credentials come
from the environment or the per-machine token file and are never printed.

Usage:
  python scripts/nats_notify.py --subject knight.events.connectivity.alonso.recovered \
      --json '{"address": "1@100.70.231.35"}'
  python scripts/nats_notify.py --subject polish.capabilities.available --file note.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

TOKEN_CANDIDATES = [
    Path.home() / ".knight" / "nats.token",
    Path.home() / ".config" / "opencode" / "knight-nats.token",
]


def resolve_token(explicit: str = "") -> tuple[str, str | None]:
    if explicit:
        return explicit, "argument"
    env = os.environ.get("NATS_TOKEN", "").strip()
    if env:
        return env, "environment"
    for p in TOKEN_CANDIDATES:
        try:
            tok = p.read_text(encoding="utf-8-sig").strip()
            if tok:
                return tok, str(p)
        except OSError:
            continue
    return "", None


async def publish(server: str, subject: str, payload: bytes, token: str = "") -> dict:
    import nats
    nc = await nats.connect(server, token=token or None, connect_timeout=8)
    try:
        await nc.publish(subject, payload)
        await nc.flush(timeout=8)
    finally:
        await nc.close()
    return {"ok": True, "server": server, "subject": subject, "bytes": len(payload)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default=os.environ.get("NATS_URL", "nats://127.0.0.1:4222"))
    ap.add_argument("--subject", required=True)
    ap.add_argument("--json", default="")
    ap.add_argument("--file", default="")
    ap.add_argument("--token", default="")
    ap.add_argument("--json-out", action="store_true")
    a = ap.parse_args()
    if a.file:
        payload = Path(a.file).read_bytes()
    elif a.json:
        payload = a.json.encode("utf-8")
    else:
        payload = b"{}"
    token, source = resolve_token(a.token)
    rep = asyncio.run(publish(a.server, a.subject, payload, token))
    rep["tokenSource"] = source
    print(json.dumps(rep) if a.json_out else
          f"[nats] published {rep['bytes']} bytes to {rep['subject']} ({rep['server']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
