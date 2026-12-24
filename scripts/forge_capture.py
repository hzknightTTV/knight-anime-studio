"""Capture the local live2d-forge state into a tracked, recoverable overlay.

``forge-src/`` is gitignored in this lab because it is a full clone of an
upstream project plus local stage/QA modifications.  That means a fresh
machine (or a lost disk) cannot recover those modifications from this repo.
This tool snapshots them under ``forge/``:

  forge/FORGE-STATE.json      upstream URL + pinned commit + local HEAD + binary
  forge/patches/*.patch       every tracked modification as a git patch
  forge/archive/...           untracked assets the build needs (archived probes,
                              QA scripts, QA pages, voice track JSON)
  forge/MANIFEST.json         sha256 of every archived file
  forge/RESTORE.md            how to rebuild on another machine

Run ``python scripts/forge_capture.py`` after changing forge-src, and
``python scripts/forge_capture.py --verify`` to check the overlay still
matches the working tree.  Binary/large model downloads are never archived:
the restore script rebuilds the forge binary from the pinned toolchain.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
FORGE = LAB / "forge-src"
OVERLAY = LAB / "forge"

# untracked paths worth archiving: needed by the stage/QA flow, not reproducible
# from a clean upstream checkout
ARCHIVE_GLOBS = [
    "stage/dev-archive/**/*",
    "stage/expressions/**/*",
    "stage/voice_*.json",
    "stage/compare_v1.html",
    "pages_dist/_qa/**/*",
    "scripts/qa_debug.mjs",
    "scripts/qa_render.mjs",
]

# Tracked files archived verbatim instead of as patch hunks: this generated
# manifest is rewritten constantly and its CRLF content makes hunks fragile.
ARCHIVE_TRACKED = ["stage/manifest.json"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    # Decode explicitly as UTF-8: the stage assets contain bytes that are not
    # valid in the Windows locale code page (cp1252), and text=True would
    # otherwise fail in subprocess's reader thread and return None.
    r = subprocess.run(["git", "-C", str(FORGE), *args], capture_output=True,
                        encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return r.stdout


def capture() -> dict:
    if not (FORGE / ".git").exists():
        raise SystemExit(f"{FORGE} is not a git clone")
    head = git("rev-parse", "HEAD").strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    remote = git("remote", "get-url", "origin").strip()
    status = [ln for ln in git("status", "--porcelain").splitlines() if ln.strip()]
    tracked_mod = [ln[3:] for ln in status if ln[:2].strip() == "M"]
    untracked = [ln[3:] for ln in status if ln[:2] == "??"]
    patchable = [f for f in tracked_mod if f not in ARCHIVE_TRACKED]

    patches = OVERLAY / "patches"
    archive = OVERLAY / "archive"
    for d in (patches, archive):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    diff = git("diff", "--binary", "--", *patchable) if patchable else ""
    patch_file = patches / "0001-local-stage-and-qa.patch"
    patch_file.write_bytes(diff.encode("utf-8"))

    manifest = {}
    for pattern in ARCHIVE_GLOBS:
        for p in sorted(FORGE.glob(pattern)):
            if not p.is_file():
                continue
            rel = p.relative_to(FORGE)
            dst = archive / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            manifest[str(rel).replace("\\", "/")] = {
                "sha256": sha256(dst), "bytes": dst.stat().st_size}
    for rel_s in ARCHIVE_TRACKED:
        p = FORGE / rel_s
        if not p.exists():
            continue
        dst = archive / rel_s
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        manifest[rel_s] = {"sha256": sha256(dst), "bytes": dst.stat().st_size}
    (OVERLAY / "MANIFEST.json").write_text(
        json.dumps({"files": manifest}, indent=2), encoding="utf-8")

    exe = FORGE / "live2d-forge.exe"
    toolchain = (FORGE / "toolchain.toml")
    state = {
        "schema": "knight_forge_overlay/1",
        "upstream": remote,
        "pinned_commit": "5981d0426cc4af6451266b1426f61302fc00c9e2",
        "local_head": head,
        "branch": branch,
        "binary": {"path": "live2d-forge.exe",
                   "sha256": sha256(exe) if exe.exists() else None,
                   "bytes": exe.stat().st_size if exe.exists() else None},
        "toolchain_toml": toolchain.read_text(encoding="utf-8") if toolchain.exists() else None,
        "tracked_modifications": tracked_mod,
        "patched": patchable,
        "archived_tracked": ARCHIVE_TRACKED,
        "untracked": untracked,
        "archived": sorted(manifest),
        "not_archived": {
            "live2d-forge.exe.bak-20261219": "pre-rebuild binary, local backup only",
            "stage/voice_*.wav": "regenerate with scripts/make_voice_track.py",
        },
        "restore": "forge/RESTORE.md",
    }
    (OVERLAY / "FORGE-STATE.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8")
    return state


def verify() -> dict:
    state = json.loads((OVERLAY / "FORGE-STATE.json").read_text(encoding="utf-8"))
    manifest = json.loads((OVERLAY / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    problems = []
    if git("rev-parse", "HEAD").strip() != state["local_head"]:
        problems.append("forge HEAD moved - recapture")
    try:
        upstream_head = git("rev-parse", "origin/main").strip()
    except RuntimeError:
        upstream_head = None
    if state.get("pinned_commit") not in (upstream_head, state["local_head"]):
        problems.append("forge base commit differs from the pinned upstream")
    for rel, info in manifest.items():
        p = FORGE / rel
        if not p.exists():
            problems.append(f"missing {rel}")
        elif sha256(p) != info["sha256"]:
            problems.append(f"changed {rel}")
    patch = OVERLAY / "patches" / "0001-local-stage-and-qa.patch"
    if not patch.exists() or not patch.read_text(encoding="utf-8").strip():
        if state.get("tracked_modifications"):
            problems.append("tracked modifications exist but the patch is empty")
    return {"ok": not problems, "problems": problems,
            "archived": len(manifest), "head": state["local_head"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.verify:
        rep = verify()
        print(json.dumps(rep, indent=2) if a.json else
              ("forge overlay OK: " + str(rep["archived"]) + " archived files") if rep["ok"]
              else "forge overlay DRIFT:\n- " + "\n- ".join(rep["problems"]))
        return 0 if rep["ok"] else 2
    state = capture()
    print(f"captured forge overlay: HEAD {state['local_head'][:10]}, "
          f"{len(state['archived'])} archived files, "
          f"{len(state['tracked_modifications'])} tracked modifications")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
