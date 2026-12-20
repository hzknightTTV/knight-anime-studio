"""One multiview ingestion pass: native extraction -> adaptive SR -> re-extraction.

The native views are always written first and kept.  Enhancement is a separate
master-sheet derivative under ``<out>/enhanced``; extracted enhanced views live
under ``<out>/enhanced/views``.  The report records the native/enhanced
correspondence so downstream stages can choose the enhanced front without
losing the source of truth.

Usage:
  python scripts/multiview_ingest.py --input inputs/Claymore.png \
      --identity Claymore --out-dir studio/claymore/views \
      --cache-dir outputs/sr_cache/multiview --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from multiview_enhance import enhance_master
from multiview_extract import extract

SCHEMA = "knight_anime_studio/multiview-ingest/1"


def _correspondence(native: dict, enhanced: dict, scale: float) -> dict:
    rows = {}
    ok = True
    for k in ("front", "three_quarter", "back"):
        a, b = native["views"][k], enhanced["views"][k]
        ratios = [round(b["dimensions"][i] / max(1, a["dimensions"][i]), 3) for i in (0, 1)]
        good = all(abs(r - scale) <= 0.10 for r in ratios)
        ok = ok and good and a["display"] == b["display"]
        rows[k] = {"native_size": a["dimensions"], "enhanced_size": b["dimensions"],
                   "size_ratio": ratios, "expected_scale": scale, "within_tolerance": good}
    return {"views": rows, "all_views_correspond": ok}


def ingest(input_path, identity: str, out_dir, cache_dir,
           enhance: bool = True, models=None, runner=None,
           decompose_resolution: int = 1024, max_scale: float = 2.5,
           target_scale=None, force_sr: bool = False, overwrite: bool = True) -> dict:
    input_path, out_dir, cache_dir = Path(input_path), Path(out_dir), Path(cache_dir)
    native = extract(input_path, out_dir, identity, overwrite=overwrite)
    doc = {
        "schema": SCHEMA, "identity": identity, "input": str(input_path),
        "native": {"registry": str(out_dir / "views.json"),
                   "master_sha256": native["source"]["sha256"],
                   "views": {k: v["file"] for k, v in native["views"].items()}},
        "enhancement": None, "enhanced": None,
    }
    if not enhance:
        doc["result"] = "native-only"
    else:
        enh = enhance_master(input_path, out_dir / "views.json", identity,
                             out_dir / "enhanced", cache_dir, models=models,
                             target_scale=target_scale,
                             decompose_resolution=decompose_resolution,
                             max_scale=max_scale, runner=runner, force=force_sr)
        doc["enhancement"] = {
            "registry": str(out_dir / "enhanced" / "enhancement.json"),
            "result": enh.get("result"),
            "selected": (enh.get("selected") or {}).get("model"),
            "policy": enh.get("policy"),
            "output": enh.get("output"),
        }
        if enh.get("output"):
            ev = extract(Path(enh["output"]["path"]), out_dir / "enhanced" / "views",
                         identity, preserve_master=False, overwrite=True)
            corr = _correspondence(native, ev, float(enh["output"]["scale"]))
            doc["enhanced"] = {
                "registry": str(out_dir / "enhanced" / "views" / "views.json"),
                "views": {k: v["file"] for k, v in ev["views"].items()},
                "correspondence": corr,
                "pipeline_recommendation": {
                    "front": ev["views"]["front"]["file"],
                    "use_for": "refinement and future re-decomposition; do not restart a running native decomposition",
                },
            }
            doc["result"] = "enhanced" if corr["all_views_correspond"] else "enhanced-correspondence-warning"
        else:
            doc["result"] = "native-only-no-eligible-sr"
    (out_dir / "ingest.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="outputs/sr_cache/multiview")
    ap.add_argument("--models", default="")
    ap.add_argument("--no-enhance", action="store_true")
    ap.add_argument("--scale", type=float, default=0)
    ap.add_argument("--decompose-resolution", type=int, default=1024)
    ap.add_argument("--max-scale", type=float, default=2.5)
    ap.add_argument("--force-sr", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()] or None
    doc = ingest(Path(a.input), a.identity, Path(a.out_dir), Path(a.cache_dir),
                 enhance=not a.no_enhance, models=models, target_scale=a.scale or None,
                 decompose_resolution=a.decompose_resolution, max_scale=a.max_scale,
                 force_sr=a.force_sr)
    print(json.dumps(doc, indent=2, ensure_ascii=False) if a.json else
          f"[multiview] {a.identity}: {doc['result']} "
          f"selected={(doc.get('enhancement') or {}).get('selected')}")
    return 0 if doc["result"] in ("native-only", "enhanced") else 2


if __name__ == "__main__":
    raise SystemExit(main())
