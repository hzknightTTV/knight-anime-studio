"""Bridge to the professional editors used by the KNIGHT Anime Studio.

Krita  - manual artistic editing.  The AI Diffusion plugin (pykrita) is wired
         to the studio's ComfyUI; we can open a component or the layered PSD
         directly and generate .kra documents for a selected layer set.
InvokeAI - autonomous/agent-driven editing through its REST API: create a
         board, upload a component, and hand back a UI link.

Credentials stay local (``toolchain/invokeai-root/.workspace-auth.json`` and a
short-lived token file); nothing here is committed or printed.
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.parse
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
INVOKE_ROOT = LAB / "toolchain" / "invokeai-root"
INVOKE_URL = "http://127.0.0.1:9090"
AUTH_FILE = INVOKE_ROOT / ".workspace-auth.json"
TOKEN_FILE = INVOKE_ROOT / ".workspace-token"
BOARD_FILE = INVOKE_ROOT / ".polish-board-id"
BOARD_NAME = "KNIGHT POLISH"

KRITA_CANDIDATES = [
    Path(r"C:\Program Files\Krita (x64)\bin\krita.exe"),
    Path(r"C:\Program Files\Krita\bin\krita.exe"),
]


# ---------------------------------------------------------------- Krita
def krita_exe() -> Path | None:
    return next((p for p in KRITA_CANDIDATES if p.exists()), None)


def krita_status() -> dict:
    exe = krita_exe()
    pykrita = Path.home() / "AppData" / "Roaming" / "krita" / "pykrita"
    plugin = pykrita / "ai_diffusion"
    return {"available": exe is not None, "exe": str(exe) if exe else None,
            "ai_diffusion_installed": plugin.exists(),
            "ai_diffusion_version": _plugin_version(plugin) if plugin.exists() else None,
            "comfyui": "127.0.0.1:8188"}


def _plugin_version(path: Path) -> str | None:
    try:
        for line in (path / "__init__.py").read_text(encoding="utf-8").splitlines():
            if line.startswith("__version__"):
                return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return None


def launch_krita(path: str | Path) -> dict:
    """Open a file in Krita (detached; the editor stays for the user)."""
    exe = krita_exe()
    p = Path(path)
    if exe is None:
        return {"ok": False, "error": "Krita is not installed"}
    if not p.exists():
        return {"ok": False, "error": f"missing {p}"}
    proc = subprocess.Popen([str(exe), str(p)], close_fds=True)
    return {"ok": True, "pid": proc.pid, "file": str(p), "editor": "krita"}


# ---------------------------------------------------------------- InvokeAI
def _auth() -> dict:
    try:
        return json.loads(AUTH_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def invokeai_up(timeout: float = 3.0) -> bool:
    try:
        import requests
        r = requests.get(f"{INVOKE_URL}/api/v1/auth/status", timeout=timeout)
        return r.ok
    except Exception:
        return False


def invokeai_status() -> dict:
    if not invokeai_up():
        return {"available": False, "url": INVOKE_URL,
                "note": "server not running (invokeai-web in toolchain/invokeai-venv)"}
    try:
        import requests
        r = requests.get(f"{INVOKE_URL}/api/v1/auth/status", timeout=5).json()
        return {"available": True, "url": INVOKE_URL, **r}
    except Exception as exc:
        return {"available": False, "url": INVOKE_URL, "error": str(exc)}


def invokeai_token(force: bool = False) -> str | None:
    if not force and TOKEN_FILE.exists():
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    auth = _auth()
    if not auth.get("password"):
        return None
    try:
        import requests
        r = requests.post(f"{INVOKE_URL}/api/v1/auth/login",
                          json={"identifier": auth.get("username", "knight"),
                                "password": auth["password"]}, timeout=10)
        r.raise_for_status()
        tok = r.json()["token"]
        TOKEN_FILE.write_text(tok, encoding="utf-8")
        return tok
    except Exception:
        return None


def _headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def polish_board(token: str) -> str | None:
    """Find or create the KNIGHT POLISH board (id cached locally)."""
    import requests
    if BOARD_FILE.exists():
        bid = BOARD_FILE.read_text(encoding="utf-8").strip()
        if bid:
            return bid
    r = requests.get(f"{INVOKE_URL}/api/v1/boards/", params={"offset": 0, "limit": 100},
                     headers=_headers(token), timeout=10)
    if r.ok:
        for b in r.json().get("items", []):
            if b.get("board_name") == BOARD_NAME:
                BOARD_FILE.write_text(b["board_id"], encoding="utf-8")
                return b["board_id"]
    r = requests.post(f"{INVOKE_URL}/api/v1/boards/", params={"board_name": BOARD_NAME},
                      headers=_headers(token), timeout=10)
    if r.ok:
        bid = r.json()["board_id"]
        BOARD_FILE.write_text(bid, encoding="utf-8")
        return bid
    return None


def upload_to_invokeai(path: str | Path, board_id: str | None = None,
                      token: str | None = None) -> dict:
    """Upload a real asset to InvokeAI and return its UI/API links."""
    import requests
    p = Path(path)
    if not p.exists():
        return {"ok": False, "error": f"missing {p}"}
    if not invokeai_up():
        return {"ok": False, "error": "InvokeAI server is not running"}
    token = token or invokeai_token()
    if not token:
        return {"ok": False, "error": "no InvokeAI auth (create an admin user first)"}
    board_id = board_id or polish_board(token)
    with open(p, "rb") as f:
        r = requests.post(f"{INVOKE_URL}/api/v1/images/upload",
                          params={"image_category": "general", "is_intermediate": False,
                                  **({"board_id": board_id} if board_id else {})},
                          headers=_headers(token),
                          files={"file": (p.name, f, "image/png")}, timeout=60)
    if not r.ok:
        return {"ok": False, "error": f"upload failed: HTTP {r.status_code} {r.text[:300]}"}
    d = r.json()
    return {"ok": True, "editor": "invokeai", "image_name": d.get("image_name"),
            "board_id": d.get("board_id"), "url": INVOKE_URL,
            "image_url": f"{INVOKE_URL}/{d.get('image_url')}",
            "board_url": f"{INVOKE_URL}/boards/{d.get('board_id')}" if d.get("board_id")
            else INVOKE_URL}


# ---------------------------------------------------------------- status
def editors_status() -> dict:
    return {"krita": krita_status(), "invokeai": invokeai_status()}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "open-krita", "upload-invokeai"])
    ap.add_argument("--file", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.action == "status":
        doc = editors_status()
    elif a.action == "open-krita":
        doc = launch_krita(a.file)
    else:
        doc = upload_to_invokeai(a.file)
    print(json.dumps(doc, indent=2, ensure_ascii=False) if a.json else doc)
    return 0 if not doc.get("error") else 1


if __name__ == "__main__":
    raise SystemExit(main())
