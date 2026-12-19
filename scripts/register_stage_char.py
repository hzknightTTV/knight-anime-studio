"""Register a built .k2d character in the Forge stage (manifest + site sync data).

Usage: <python> scripts/register_stage_char.py --k2d outputs/knight/knight_operator.k2d \
         --id knight_operator --label "KNIGHT Operator"
Copies bundle to forge-src/stage/<id>.k2d and upserts stage/manifest.json entry
with k2dHash = sha256 hex prefix (10 chars, Forge convention). Idempotent.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

LAB = Path(r"D:\ChatGPT-Work\knight\knight-2d-lab")
FORGE = LAB / "forge-src"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k2d", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    src = Path(args.k2d)
    data = src.read_bytes()
    digest = hashlib.sha256(data).hexdigest()[:10]
    dest = FORGE / "stage" / f"{args.id}.k2d"
    shutil.copy2(src, dest)
    print(f"[register] {src} -> {dest} sha256[:10]={digest} size={len(data)}")

    manifest_path = FORGE / "stage" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prev = next((e for e in manifest if e.get("id") == args.id), {})
    entry = {
        "id": args.id,
        "label": args.label or prev.get("label") or args.id,
        "labelEn": args.label or prev.get("labelEn") or args.id,
        "rigManifest": False,
        # framing/voice are tuned per character (whole-body fit) - never reset them
        "zoom": prev.get("zoom", 1.05),
        "offsetY": prev.get("offsetY", 40),
    }
    for k in ("voiceId", "voiceZh", "voiceEn", "mouthScale", "expressionGuide"):
        if k in prev:
            entry[k] = prev[k]
    entry["k2d"] = f"./{args.id}.k2d"
    entry["k2dHash"] = digest
    manifest = [e for e in manifest if e.get("id") != args.id]
    manifest.append(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[register] manifest now has {[e['id'] for e in manifest]}")
    print("REGISTER_OK")


if __name__ == "__main__":
    main()
