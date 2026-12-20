"""Register a Forge demo bundle as an inspection-only workspace entry.

Celeste is a Live2D Forge demo, not a decomposed KNIGHT character.  This tool
prepares *inspection only*:

  - renders a flat composite from her own bundle (derived preview, not new art)
  - hardlinks the bundle into the character output folder when possible
    (same bytes, no copy)
  - writes/merges a manifest that explicitly lists what is inferred and what
    is unavailable

It never modifies the Forge bundle or invents decomposition metadata.

Usage:
  python scripts/forge_demo_workspace.py --id oc_celeste
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
FORGE_STAGE = LAB / "forge-src" / "stage"


def register(cid: str, bundle: Path) -> dict:
    from k2d_bundle import read_bundle
    from render_k2d import render_bundle
    char = OUT / cid
    char.mkdir(parents=True, exist_ok=True)
    canvas, model, _ = render_bundle(bundle)
    rgba = char / "rgba.png"
    Image.fromarray((canvas * 255).astype(np.uint8)).save(rgba)
    Image.open(rgba).save(char / "art.png")
    link = char / bundle.name
    linked = False
    if not link.exists():
        try:
            os.link(bundle, link)
            linked = True
        except OSError:
            linked = False
    manifest_path = STUDIO / cid / "character.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError:
            old = {}
    raw, jl, _ = read_bundle(bundle)
    import hashlib
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()[:10]
    doc = {**old,
           "schema": "knight_anime_studio/1", "id": cid,
           "title": "Celeste (Forge reference)", "source": "forge-demo",
           "inferred": [
               "rgba.png/art.png are flat composites rendered from oc_celeste.k2d",
               "layer semantics come from Forge/engine naming conventions",
               "display version and production metadata are unavailable"],
           "unavailable": [
               "See-through decomposition layers and metrics",
               "PSD source and hybrid-engine reports",
               "motion storyboard captured for this character",
               "studio production history"],
           "rig": {"k2d": str(bundle), "sha256": sha,
                   "when": "forge demo (not rigged by this lab)"},
           "stage": {"registered": True, "when": "forge demo"}}
    manifest_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"id": cid, "bundle": str(bundle), "sha": sha, "rgba": str(rgba),
            "hardlinked": linked, "manifest": str(manifest_path),
            "layers": len(model.get("layers") or []),
            "derived": ["flat composite", "inspection manifest"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", default="oc_celeste")
    ap.add_argument("--bundle", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    bundle = Path(a.bundle) if a.bundle else FORGE_STAGE / f"{a.id}.k2d"
    if not bundle.exists():
        print(f"bundle not found: {bundle}")
        return 2
    rep = register(a.id, bundle)
    print(json.dumps(rep, indent=2, ensure_ascii=False) if a.json else
          f"[demo] {a.id}: {rep['layers']} layers from {bundle} (sha {rep['sha']}), "
          f"hardlinked={rep['hardlinked']} -> {rep['manifest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
