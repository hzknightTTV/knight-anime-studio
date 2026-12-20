"""Character naming registry and recoverable source-asset migration.

KNIGHT Anime Studio historically mixed three different things in one name:

  identity        the character family           knight_operator
  artwork         which illustration             artwork v1..v5
  production      which rig/build revision       production rev 1..6
                                                 (directory suffix)

So ``knight_operator_v6`` is production revision 6, artwork v5, displayed as
"KNIGHT Operator V5".  ``knight_operator_v5`` is a *different* character
build (artwork v4, display V4).  This module makes the three dimensions
explicit and migrates the confusing *source picture* filenames while keeping
production ids stable (stage entries, bundles, workspace routes and external
tools depend on them).

Migration is recoverable and idempotent:
  - canonical source name is created by renaming the old file,
  - the old name is kept as a hardlink alias (same bytes, no copy),
  - every old -> new mapping is recorded in
    naming/MIGRATION-2026-12-20.json,
  - manifests gain a ``naming`` block; ids are never renamed.

Usage:
  python scripts/naming_registry.py --audit
  python scripts/naming_registry.py --apply
  python scripts/naming_registry.py --resolve V5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
INPUTS = LAB / "inputs"
STUDIO = LAB / "studio"
STAGE = LAB / "forge-src" / "stage"
NAMING = LAB / "naming"
REGISTRY = NAMING / "character_registry.json"
MIGRATION = NAMING / "MIGRATION-2026-12-20.json"

# production directory id -> canonical facts
CHARACTERS = [
    {"productionId": "knight_operator", "family": "knight_operator",
     "artworkVersion": "v1", "displayName": "KNIGHT Operator V1",
     "productionRevision": "rev1",
     "aliases": ["V1", "knight_operator_v1", "operator-v2-artwork"]},
    {"productionId": "knight_operator_v3", "family": "knight_operator",
     "artworkVersion": "v2", "displayName": "KNIGHT Operator V2",
     "productionRevision": "rev3",
     "aliases": ["V2", "knight_operator_v2_display"]},
    {"productionId": "knight_operator_v4", "family": "knight_operator",
     "artworkVersion": "v3", "displayName": "KNIGHT Operator V3",
     "productionRevision": "rev4", "aliases": ["V3"]},
    {"productionId": "knight_operator_v5", "family": "knight_operator",
     "artworkVersion": "v4", "displayName": "KNIGHT Operator V4",
     "productionRevision": "rev5",
     "aliases": ["V4", "knight_operator_v4_display"]},
    {"productionId": "knight_operator_v6", "family": "knight_operator",
     "artworkVersion": "v5", "displayName": "KNIGHT Operator V5",
     "productionRevision": "rev6",
     "aliases": ["V5", "v5-flagship", "v5-art", "flagship", "knight_operator_art5", "v6"]},
    {"productionId": "knight_operator_v5legacy", "family": "knight_operator",
     "artworkVersion": "v4", "displayName": "KNIGHT Operator V4 (legacy candidate)",
     "productionRevision": "rev5-legacy", "aliases": ["v5legacy"]},
    {"productionId": "claymore", "family": "claymore", "artworkVersion": "v1",
     "displayName": "Claymore", "productionRevision": "rev1", "aliases": []},
    {"productionId": "second_char", "family": "silver_engineer",
     "artworkVersion": "v1", "displayName": "Silver Engineer",
     "productionRevision": "rev1", "aliases": ["silver_engineer"]},
    {"productionId": "oc_celeste", "family": "celeste", "artworkVersion": "reference",
     "displayName": "Celeste (Forge reference)", "productionRevision": "forge-demo",
     "aliases": ["celeste"]},
]

# old source filename -> canonical filename (audited against manifest art shas)
SOURCE_MAP = [
    ("operator-v2-converted.png", "knight_operator_art_v1.png"),
    ("operator-v2.png", "knight_operator_art_v1_raw.png"),
    ("knight_operator_v3.png.png", "knight_operator_art_v2.png"),
    ("knight_operator_v4.png", "knight_operator_art_v3.png"),
    ("knight_operator_v5.png", "knight_operator_art_v4.png"),
    ("v5_converted.png", "knight_operator_art_v4_converted.png"),
    ("v6_converted.png", "knight_operator_art_v5.png"),
    ("v6.png", "knight_operator_art_v5_raw.png"),
    ("Claymore.png", "claymore_master_multiview.png"),
]
# files with no manifest reference: kept untouched and reported, never guessed
UNRESOLVED = ["v5.png", "face_master.png", "female-angels.webp"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _source_info(name: str) -> dict:
    p = INPUTS / name
    if not p.exists():
        return {"exists": False}
    return {"exists": True, "sha256": sha256(p), "bytes": p.stat().st_size}


def build_registry() -> dict:
    chars = []
    for c in CHARACTERS:
        row = dict(c)
        row["aliases"] = list(dict.fromkeys([c["productionId"], *c["aliases"]]))
        row["artwork"] = {}
        for old, new in SOURCE_MAP:
            # attach a source picture to the family/artwork it belongs to
            if new.startswith(c["family"] + "_") and \
                    (f"_art_{c['artworkVersion']}" in new or
                     (c["artworkVersion"] == "v1" and "_master_" in new and c["family"] == "claymore")):
                info = _source_info(old)
                if info.get("exists"):
                    row["artwork"][new] = {"oldName": old, **info}
        chars.append(row)
    return {"schema": "knight_naming/1", "updated": "2026-12-20",
            "scheme": {
                "identity": "family (knight_operator, claymore, silver_engineer, celeste)",
                "artworkVersion": "vN follows the display sequence V1..V5",
                "productionRevision": "directory suffix / bundle sha; never the artwork version",
                "warning": "knight_operator_v5 is production rev5 = artwork v4 = display V4; "
                           "the flagship is knight_operator_v6 = rev6 = artwork v5 = display V5"},
            "characters": chars,
            "unresolvedSources": [{"name": n, **_source_info(n)} for n in UNRESOLVED]}


def write_registry(path: Path = REGISTRY) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_registry(), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def load_registry() -> dict:
    try:
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return build_registry()


def resolve(name: str, doc: dict | None = None) -> dict | None:
    """Resolve an id/alias. An exact production id always wins over an alias."""
    doc = doc or load_registry()
    rows = doc.get("characters") or []
    for r in rows:
        if name == r["productionId"]:
            return r
    low = (name or "").lower()
    for r in rows:
        if low in (a.lower() for a in r.get("aliases") or []):
            return r
    return None


def canonical_id(name: str) -> str:
    r = resolve(name)
    return r["productionId"] if r else name


def display_map() -> dict:
    return {r["productionId"]: r["displayName"]
            for r in load_registry().get("characters") or []}


def _hardlink_alias(new: Path, old: Path) -> bool:
    try:
        if old.exists():
            return False
        os.link(new, old)
        return True
    except OSError:
        return False


def migrate_sources(apply: bool = False, inputs: Path = INPUTS,
                    migration: Path = MIGRATION) -> dict:
    """Rename source pictures to canonical names, keeping old names as aliases."""
    doc = json.loads(migration.read_text(encoding="utf-8")) if migration.exists() else {
        "schema": "knight_naming_migration/1", "when": "2026-12-20", "files": []}
    done = {r["old"]: r for r in doc.get("files") or []}
    report = []
    for old, new in SOURCE_MAP:
        op, np_ = inputs / old, inputs / new
        if old in done and done[old].get("status") in ("migrated", "reused"):
            report.append({**done[old], "status": "reused"})
            continue
        if not op.exists() and not np_.exists():
            row = {"old": old, "new": new, "status": "missing"}
        elif np_.exists() and not op.exists():
            row = {"old": old, "new": new, "status": "already-migrated",
                   "sha256": sha256(np_)}
        elif np_.exists() and op.exists():
            same = sha256(np_) == sha256(op)
            row = {"old": old, "new": new,
                   "status": "alias-present" if same else "conflict",
                   "sha256": sha256(np_) if same else None}
        else:
            src_sha = sha256(op)
            row = {"old": old, "new": new, "sha256": src_sha, "bytes": op.stat().st_size}
            if apply:
                os.rename(op, np_)
                row["alias"] = _hardlink_alias(np_, op)
                row["status"] = "migrated"
            else:
                row["status"] = "would-migrate"
        report.append(row)
    if apply:
        doc["files"] = report
        doc["unresolved"] = [{"name": n, **_source_info(n)} for n in UNRESOLVED]
        migration.parent.mkdir(parents=True, exist_ok=True)
        migration.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    return {"apply": apply, "files": report,
            "counts": {s: sum(1 for r in report if r["status"] == s)
                       for s in sorted({r["status"] for r in report})}}


def update_manifests(apply: bool = False, studio: Path = STUDIO,
                     doc: dict | None = None) -> dict:
    """Merge naming metadata into studio manifests (ids and history untouched)."""
    doc = doc or load_registry()
    by_id = {r["productionId"]: r for r in doc["characters"]}
    changed = []
    for mp in sorted(studio.glob("*/character.json")):
        m = json.loads(mp.read_text(encoding="utf-8"))
        cid = m.get("id") or mp.parent.name
        r = by_id.get(cid)
        if not r:
            continue
        block = {"family": r["family"], "artworkVersion": r["artworkVersion"],
                 "displayName": r["displayName"],
                 "productionRevision": r["productionRevision"],
                 "productionId": r["productionId"], "aliases": r["aliases"],
                 "scheme": "identity/artwork/production (see reports/NAMING.md)"}
        if m.get("naming") != block:
            m["naming"] = block
            m["displayVersion"] = r["artworkVersion"].upper() if r["artworkVersion"].startswith("v") else None
            m["internalId"] = cid
            changed.append(str(mp))
            if apply:
                mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"apply": apply, "changed": changed, "count": len(changed)}


def update_stage_manifest(apply: bool = False, stage: Path = STAGE) -> dict:
    """Add explicit naming fields to the Forge stage entries (no id/path changes)."""
    p = stage / "manifest.json"
    if not p.exists():
        return {"apply": apply, "changed": [], "count": 0, "note": "stage manifest missing"}
    rows = json.loads(p.read_text(encoding="utf-8"))
    by_id = {r["productionId"]: r for r in load_registry()["characters"]}
    changed = []
    for e in rows if isinstance(rows, list) else []:
        r = by_id.get(e.get("id"))
        if not r:
            continue
        add = {"family": r["family"], "artworkVersion": r["artworkVersion"],
               "displayName": r["displayName"],
               "productionRevision": r["productionRevision"],
               "aliases": r["aliases"]}
        if any(e.get(k) != v for k, v in add.items()):
            e.update(add)
            changed.append(e.get("id"))
    if apply and changed:
        p.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"apply": apply, "changed": changed, "count": len(changed)}


def update_baselines(apply: bool = False,
                     path: Path = LAB / "reports" / "visual-baselines.json") -> dict:
    """Add a structured naming block; the legacy version_map keys stay intact."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"apply": apply, "changed": False, "note": "baselines unreadable"}
    reg = load_registry()
    block = {"scheme": reg.get("scheme"),
             "byProductionId": {r["productionId"]: {
                 "family": r["family"], "artworkVersion": r["artworkVersion"],
                 "displayName": r["displayName"],
                 "productionRevision": r["productionRevision"]}
                 for r in reg["characters"]}}
    changed = doc.get("naming") != block
    if apply and changed:
        doc["naming"] = block
        path.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"apply": apply, "changed": changed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--resolve", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.resolve:
        print(json.dumps(resolve(a.resolve), indent=2, ensure_ascii=False))
        return 0
    if not a.audit and not a.apply:
        ap.error("pass --audit, --apply or --resolve")
    if a.apply:
        reg = write_registry()
        files = migrate_sources(apply=True)
        mans = update_manifests(apply=True)
        stg = update_stage_manifest(apply=True)
        bl = update_baselines(apply=True)
        out = {"registry": str(reg), "files": files, "manifests": mans,
               "stage": stg, "baselines": bl}
    else:
        out = {"registry": build_registry(), "files": migrate_sources(apply=False),
               "manifests": update_manifests(apply=False),
               "stage": update_stage_manifest(apply=False),
               "baselines": update_baselines(apply=False)}
    if a.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"source migration: {out['files']['counts']}")
        print(f"manifests needing update: {out['manifests']['count']}")
        print(f"stage entries needing update: {out['stage']['count']}")
        print(f"baselines changed: {out['baselines']['changed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
