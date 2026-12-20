"""Semantic visual QA through HYDRA's media router.

Pixel metrics can prove detail and palette but not whether hair *looks* like
hair.  HYDRA's media router exposes a ``vision`` capability (GOAT provider
operational, NVIDIA NIM when configured), so a polished component can be
inspected semantically before it is promoted.

This client is deliberately thin: no second model registry, no second GPU
scheduler.  It talks to the running HYDRA proxy (default 127.0.0.1:8099) with
the shared bearer token from ``HYDRA_PROXY_API_KEY`` or
``~/.config/opencode/hydra-proxy.token`` (never printed).

Usage:
  python scripts/semantic_qa.py --image outputs/studio/<id>/polish/foo.png \
      --prompt "Does this look like natural black anime hair? List artifacts."
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

HYDRA_URL = os.environ.get("HYDRA_MEDIA_URL", "http://127.0.0.1:8099")
TOKEN_FILE = Path.home() / ".config" / "opencode" / "hydra-proxy.token"

HAIR_QA_PROMPT = (
    "You are a senior anime hair artist doing quality review. Look at the isolated "
    "hair component. Answer briefly with: (1) VERDICT: accept or reject; "
    "(2) MATERIAL: is it consistent jet-black anime hair with natural highlights? "
    "(3) STRUCTURE: do strands flow continuously and naturally, or are there flat, "
    "blurry or randomly oriented patches? (4) ARTIFACTS: white patches, skin or "
    "clothing contamination, seams, or unnatural transitions? Be specific and terse."
)


def _token() -> str:
    tok = (os.environ.get("HYDRA_PROXY_API_KEY") or "").strip()
    if tok:
        return tok
    try:
        return TOKEN_FILE.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def _headers() -> dict:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    tok = _token()
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def _post(path: str, payload: dict, timeout: float = 240) -> dict:
    req = urllib.request.Request(HYDRA_URL + path, data=json.dumps(payload).encode("utf-8"),
                                 headers=_headers(), method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def _get(path: str, timeout: float = 30) -> dict:
    req = urllib.request.Request(HYDRA_URL + path, headers=_headers())
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def hydra_capabilities() -> dict:
    """Live capability map from HYDRA (empty dict when the proxy is down)."""
    try:
        return _get("/v1/media/capabilities")
    except Exception as exc:
        return {"error": str(exc)}


def _image_data_url(image) -> str:
    if isinstance(image, np.ndarray):
        ok, buf = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
                              if image.shape[-1] == 4 else cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("could not encode image")
        data = buf.tobytes()
    else:
        data = Path(image).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _extract_text(doc) -> str | None:
    """Find the first useful text field in a HYDRA/OpenAI-shaped response."""
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        for k in ("text", "content", "output_text", "answer", "message", "detail"):
            v = doc.get(k)
            if isinstance(v, str) and v.strip():
                return v
        for k in ("output", "outputs", "data", "choices", "result", "response"):
            v = doc.get(k)
            t = _extract_text(v)
            if t:
                return t
        for v in doc.values():
            t = _extract_text(v)
            if t:
                return t
    if isinstance(doc, list):
        for v in doc:
            t = _extract_text(v)
            if t:
                return t
    return None


def hydra_vision(image, prompt: str = HAIR_QA_PROMPT, backend: str | None = None,
                 timeout: float = 240, model: str | None = None,
                 max_tokens: int = 1500) -> dict:
    """Ask HYDRA's vision capability about one image.

    Returns {ok, text, backend, model, seconds, raw}.  A transport failure is
    reported, never raised, so the caller can keep the pixel-metric decision.
    ``hydra/vision`` lets HYDRA route; ``hydra/goat-vision`` pins the GOAT
    backend.  The model is a reasoning model, so max_tokens must stay well
    above HYDRA's 800 floor (1200-2500 for detailed critique).
    """
    payload = {"capability": "vision", "prompt": prompt,
               "image": _image_data_url(image), "response_format": "text",
               "max_tokens": int(max_tokens)}
    if model:
        payload["model"] = model
    if backend:
        payload["backend"] = backend
    try:
        doc = _post("/v1/media/generations", payload, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    text, backend_id, model, seconds = None, None, None, None
    for item in (doc.get("data") or []) if isinstance(doc, dict) else []:
        if not isinstance(item, dict):
            continue
        backend_id = item.get("backend") or backend_id
        model = item.get("model") or model
        seconds = item.get("seconds") if item.get("seconds") is not None else seconds
        p = item.get("path")
        if p:
            try:
                text = Path(p).read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                text = None
    if not text:
        text = _extract_text(doc)
    return {"ok": bool(text), "text": text, "backend": backend_id, "model": model,
            "seconds": seconds,
            "status": doc.get("status") if isinstance(doc, dict) else None,
            "raw": {k: v for k, v in doc.items() if k != "data"} if isinstance(doc, dict) else doc}


def verdict(text: str | None) -> str | None:
    """Normalise a semantic answer to accept/reject for gating."""
    if not text:
        return None
    low = text.lower()
    if "verdict: reject" in low or low.strip().startswith("reject"):
        return "reject"
    if "verdict: accept" in low or low.strip().startswith("accept"):
        return "accept"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default=HAIR_QA_PROMPT)
    ap.add_argument("--backend", default="")
    ap.add_argument("--model", default="",
                    help="optional model pin forwarded to HYDRA (the media endpoint "
                         "routes vision automatically; a model pin may return 502)")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--caps", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.caps:
        print(json.dumps(hydra_capabilities(), indent=2)[:4000])
        return 0
    rep = hydra_vision(a.image, a.prompt, backend=a.backend or None,
                       model=a.model or None, max_tokens=a.max_tokens)
    rep["verdict"] = verdict(rep.get("text"))
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f"[semantic-qa] backend={rep.get('backend')} verdict={rep.get('verdict')}")
        print(rep.get("text") or rep.get("error"))
    return 0 if rep.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
