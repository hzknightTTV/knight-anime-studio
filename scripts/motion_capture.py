"""Tiny frame-capture server for motion storyboards from the LIVE stage.

The stage page runs in the browser; frames are captured by driving the stage's
deterministic stepping (window.__step1999) and POSTing the canvas pixels here.
Writing files this way keeps large images out of the agent conversation and
guarantees the storyboard shows actual browser rendering, not a re-composite.

Endpoints:
  POST /frame?char=<id>&state=<state>&i=<n>   body: image/png (or jpeg data-url)
       -> outputs/studio/<char>/motion/<state>_<nn>.png
  GET  /  -> {"ok": true, "saved": n}

CORS is open (the page runs from another origin); any method is answered.

Usage:
  python scripts/motion_capture.py --port 8799 [--out-root outputs/studio]
  (then drive the stage from the browser; stop with Ctrl-C)
"""
import argparse
import base64
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

OUT_ROOT = Path("outputs/studio")
SAVED = []
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def decode_body(body: bytes) -> bytes | None:
    """Accept raw PNG/JPEG bytes or a data: URL string."""
    if body[:8] == b"\x89PNG\r\n\x1a\n" or body[:2] == b"\xff\xd8":
        return body
    text = body.decode("ascii", "ignore").strip()
    m = re.match(r"^data:image/(png|jpeg);base64,(.+)$", text, re.S)
    if m:
        return base64.b64decode(m.group(2))
    return None


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "*")

    def _json(self, code, doc):
        data = json.dumps(doc).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        self._json(200, {"ok": True, "saved": len(SAVED), "files": SAVED[-20:]})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/frame":
            return self._json(404, {"ok": False, "error": "unknown path"})
        q = parse_qs(u.query)
        char = (q.get("char") or [""])[0]
        state = (q.get("state") or [""])[0]
        idx = (q.get("i") or ["0"])[0]
        if not _ID_RE.match(char) or not _ID_RE.match(state) or not idx.isdigit():
            return self._json(400, {"ok": False, "error": "bad char/state/i"})
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        data = decode_body(body)
        if not data:
            return self._json(400, {"ok": False, "error": "unsupported body"})
        ext = "png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "jpg"
        d = OUT_ROOT / char / "motion"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{state}_{int(idx):02d}.{ext}"
        p.write_bytes(data)
        SAVED.append(str(p))
        print(f"[motion] saved {p} ({len(data)} bytes)", flush=True)
        return self._json(200, {"ok": True, "path": str(p)})

    def log_message(self, fmt, *args):
        pass


def main() -> int:
    global OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    a = ap.parse_args()
    OUT_ROOT = Path(a.out_root)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"[motion] capture server on http://127.0.0.1:{a.port} -> {OUT_ROOT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
