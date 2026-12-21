"""Code-enforced approval guard for promoting candidate character bundles.

Active character bundles (`outputs/studio/<id>/<id>.k2d`) may NOT be replaced
without explicit approval tied to the exact candidate SHA-256 prefix (10 hex
chars). Candidate builds are always staged in an isolated directory under
`outputs/studio/<id>/candidates/<tag>/`.

Usage from Python:
    from promotion_guard import stage_candidate, require_approval, promote_candidate

Usage from CLI:
    python scripts/promotion_guard.py status --id vesper
    python scripts/promotion_guard.py list --id vesper
    python scripts/promotion_guard.py approve --id vesper --candidate <tag> --approve-sha <sha10>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"


class PromotionBlockedError(PermissionError):
    """Raised when code attempts to replace an active bundle without approval."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def active_bundle_path(char_id: str) -> Path:
    return OUT / char_id / f"{char_id}.k2d"


def candidates_root(char_id: str) -> Path:
    return OUT / char_id / "candidates"


def stage_candidate(
    char_id: str,
    tag: str,
    bundle_path: Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy a built bundle into an isolated candidate directory without touching active assets."""
    src = Path(bundle_path)
    if not src.exists():
        raise FileNotFoundError(f"Candidate source bundle not found: {src}")
    dest_dir = candidates_root(char_id) / tag
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{char_id}.candidate.k2d"
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    digest = sha256_file(dest)
    meta = {
        "schema": "knight_candidate_bundle/1",
        "char_id": char_id,
        "tag": tag,
        "sha256": digest,
        "sha10": digest[:10],
        "bytes": dest.stat().st_size,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bundle": str(dest),
        "approved": False,
        "metadata": metadata or {},
    }
    (dest_dir / "candidate.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def require_approval(char_id: str, candidate_sha: str, approve_sha: str | None = None) -> None:
    """Enforce explicit SHA-matched approval before replacing an active bundle."""
    sha10 = candidate_sha[:10].lower()
    env_token = os.environ.get("KNIGHT_APPROVE_PROMOTE", "").strip().lower()
    expected_env = f"{char_id.lower()}:{sha10}"
    supplied = (approve_sha or "").strip().lower()
    if supplied == sha10 or env_token == expected_env:
        return
    raise PromotionBlockedError(
        f"Blocked promotion of {char_id} candidate {sha10}: active bundle replacement "
        f"requires explicit user approval (--approve-sha {sha10} or "
        f"KNIGHT_APPROVE_PROMOTE={expected_env})."
    )


def promote_candidate(
    char_id: str,
    tag: str,
    *,
    approve_sha: str | None = None,
) -> dict[str, Any]:
    """Promote an approved candidate bundle to active while preserving a pre_* backup."""
    cand_dir = candidates_root(char_id) / tag
    cand = cand_dir / f"{char_id}.candidate.k2d"
    meta_path = cand_dir / "candidate.json"
    if not cand.exists():
        raise FileNotFoundError(f"Candidate bundle not found: {cand}")
    digest = sha256_file(cand)
    require_approval(char_id, digest, approve_sha=approve_sha)

    active = active_bundle_path(char_id)
    backup_path = None
    if active.exists():
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup_path = OUT / char_id / f"pre_{tag}_{ts}_{char_id}.k2d"
        shutil.copy2(active, backup_path)
    shutil.copy2(cand, active)

    result = {
        "char_id": char_id,
        "tag": tag,
        "promoted_sha256": digest,
        "promoted_sha10": digest[:10],
        "active_bundle": str(active),
        "backup_bundle": str(backup_path) if backup_path else None,
        "promoted_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["approved"] = True
        meta["promoted_at"] = result["promoted_at"]
        meta["backup_bundle"] = result["backup_bundle"]
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return result


def list_candidates(char_id: str) -> list[dict[str, Any]]:
    root = candidates_root(char_id)
    if not root.exists():
        return []
    out = []
    for p in sorted(root.glob("*/candidate.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_stat = sub.add_parser("status")
    p_stat.add_argument("--id", required=True)

    p_list = sub.add_parser("list")
    p_list.add_argument("--id", required=True)

    p_app = sub.add_parser("approve")
    p_app.add_argument("--id", required=True)
    p_app.add_argument("--candidate", required=True)
    p_app.add_argument("--approve-sha", required=True)

    args = ap.parse_args()
    if args.cmd == "status":
        active = active_bundle_path(args.id)
        print(json.dumps({
            "char_id": args.id,
            "active_exists": active.exists(),
            "active_sha10": sha256_file(active)[:10] if active.exists() else None,
            "candidate_count": len(list_candidates(args.id)),
        }, indent=2))
    elif args.cmd == "list":
        print(json.dumps(list_candidates(args.id), indent=2))
    elif args.cmd == "approve":
        print(json.dumps(promote_candidate(args.id, args.candidate, approve_sha=args.approve_sha), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
