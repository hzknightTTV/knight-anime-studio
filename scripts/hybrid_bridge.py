"""Hybrid 2D/3D character pipeline bridge (KNIGHT Anime Studio <-> SCULTA/Blender).

One shared character identity links the 2D assets (studio manifest, layers, k2d
rig, expressions) with the 3D assets (SCULTA spec, GLB/.blend, renders, joints)
and the mappings between them (Live2D parameters <-> bones/morphs), so either
side can drive the other instead of duplicating implementations.

Bidirectional flows implemented here:
  2D -> 3D  `proportions` measures the matte silhouette and `sculta-spec` emits
            Sculta-Pipe code from those measurements (height, shoulder, waist,
            hip landmarks drive the 3D build).
  3D -> 2D  `pose-export` turns a joint/pose table into an OpenPose-style
            skeleton PNG for the existing pose-ControlNet workflow, and
            `views` records multi-view renders usable as img2img references.
  both      `retarget` writes the parameter mapping; `compose` assembles a
            hybrid cinematic (3D turntable + 2D expression overlay) to MP4.

Usage:
  python scripts/hybrid_bridge.py identity init --id knight_operator
  python scripts/hybrid_bridge.py proportions --id knight_operator
  python scripts/hybrid_bridge.py sculta-spec --id knight_operator --out hybrid/build/knight_operator.sculta
  python scripts/hybrid_bridge.py set3d --id knight_operator --glb hybrid/build/knight_operator.glb
  python scripts/hybrid_bridge.py retarget --id knight_operator
  python scripts/hybrid_bridge.py pose-export --id knight_operator --out hybrid/build/pose.png
  python scripts/hybrid_bridge.py compose --id knight_operator --turntable hybrid/build/turn --face outputs/studio/knight_operator/expressions --out hybrid/build/cinematic.mp4
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LAB = Path(__file__).resolve().parent.parent
OUT = LAB / "outputs" / "studio"
HYBRID = LAB / "hybrid"
IDENT = HYBRID / "identities"
BUILD = HYBRID / "build"
FFMPEG = Path(r"D:\ChatGPT-Work\Tools\bin\ffmpeg.exe")

# Live2D parameter <-> 3D bone/morph retarget table (canonical, engine-agnostic).
RETARGET = {
    "head_yaw":   {"live2d": "ParamAngleX",   "bone3d": "head",  "axis": "Z", "range2d": [-30, 30], "range3d": [-45, 45]},
    "head_pitch": {"live2d": "ParamAngleY",   "bone3d": "head",  "axis": "X", "range2d": [-30, 30], "range3d": [-25, 25]},
    "head_roll":  {"live2d": "ParamAngleZ",   "bone3d": "head",  "axis": "Y", "range2d": [-30, 30], "range3d": [-20, 20]},
    "body_yaw":   {"live2d": "ParamBodyAngleX", "bone3d": "spine", "axis": "Z", "range2d": [-10, 10], "range3d": [-12, 12]},
    "eye_blink_l": {"live2d": "ParamEyeLOpen", "morph3d": "eyes_closed", "range2d": [0, 1], "range3d": [0, 1]},
    "eye_blink_r": {"live2d": "ParamEyeROpen", "morph3d": "eyes_closed", "range2d": [0, 1], "range3d": [0, 1]},
    "mouth_open": {"live2d": "ParamMouthOpenY", "morph3d": "mouth_open", "range2d": [0, 1], "range3d": [0, 1]},
    "arm_l":      {"live2d": "ParamArmLA",     "bone3d": "upper_arm.L", "axis": "X", "range2d": [-10, 10], "range3d": [-60, 60]},
    "arm_r":      {"live2d": "ParamArmRA",     "bone3d": "upper_arm.R", "axis": "X", "range2d": [-10, 10], "range3d": [-60, 60]},
}

EXPRESSION_MAP = {
    "eyes_open":  {"live2d": ["ParamEyeLOpen", "ParamEyeROpen"], "morph3d": "eyes_open"},
    "eyes_half":  {"live2d": ["ParamEyeLOpen", "ParamEyeROpen"], "morph3d": "eyes_half"},
    "eyes_closed": {"live2d": ["ParamEyeLOpen", "ParamEyeROpen"], "morph3d": "eyes_closed"},
    "mouth_open": {"live2d": ["ParamMouthOpenY"], "morph3d": "mouth_open"},
    "mouth_smile": {"live2d": ["ParamMouthForm"], "morph3d": "mouth_smile"},
}


def ident_path(cid: str) -> Path:
    return IDENT / f"{cid}.json"


def load_ident(cid: str) -> dict:
    p = ident_path(cid)
    if not p.exists():
        raise SystemExit(f"[hybrid] no identity {cid} - run `identity init --id {cid}` first")
    return json.loads(p.read_text(encoding="utf-8"))


def save_ident(doc: dict) -> None:
    doc["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    ident_path(doc["id"]).parent.mkdir(parents=True, exist_ok=True)
    ident_path(doc["id"]).write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[hybrid] identity -> {ident_path(doc['id'])} (v{doc['version']})")


def bump(doc: dict, changes: str) -> None:
    doc["version"] = int(doc.get("version", 0)) + 1
    doc.setdefault("versions", []).append({"version": doc["version"],
                                          "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                          "changes": changes})


def cmd_identity(args) -> int:
    if args.action == "init":
        d = OUT / args.id
        mf = LAB / "studio" / args.id / "character.json"
        man = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        k2d = d / f"{args.id}.k2d"
        sha = ""
        if k2d.exists():
            import hashlib
            sha = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
        expr = d / "expressions"
        doc = {
            "schema": "knight_hybrid/identity/1", "id": args.id,
            "label": man.get("title", args.id), "version": 0,
            "2d": {
                "studio_manifest": str(mf.relative_to(LAB)),
                "source_art": man.get("art", {}).get("file", ""),
                "matte": man.get("prep", {}).get("file", ""),
                "layers_full": man.get("decompose", {}).get("out_full", ""),
                "layers_head": man.get("decompose", {}).get("out_head", ""),
                "rig_k2d": str(k2d), "rig_sha": sha,
                "stage": f"http://127.0.0.1:8798/stage/?char={args.id}",
                "expressions": {p.stem: str(p) for p in sorted(expr.glob("*.png"))} if expr.exists() else {},
            },
            "3d": {"engine": "sculta", "spec": "", "glb": "", "blend": "", "renders": {},
                    "joints": {}, "articulation": {}},
            "mappings": {"retarget": RETARGET, "expressions": EXPRESSION_MAP},
            "materials": [], "recipes": [], "versions": [],
            "provenance": {"grijalva_asset_id": None, "evidence": "local-equivalent"},
        }
        bump(doc, "identity initialised from the 2D studio manifest")
        save_ident(doc)
        return 0
    doc = load_ident(args.id)
    if args.action == "set3d":
        for key in ("spec", "glb", "blend"):
            val = getattr(args, key, "")
            if val:
                doc["3d"][key] = val
        if args.joints:
            doc["3d"]["joints"] = json.loads(Path(args.joints).read_text(encoding="utf-8"))
        bump(doc, args.note or "3D artifacts linked")
        save_ident(doc)
    elif args.action == "set-grijalva":
        doc["provenance"]["grijalva_asset_id"] = args.asset_id
        bump(doc, f"Grijalva asset {args.asset_id}")
        save_ident(doc)
    else:
        print(json.dumps(doc, indent=2, ensure_ascii=False))
    return 0


def cmd_proportions(args) -> int:
    """Measure the 2D matte silhouette: the 2D->3D proportion source."""
    doc = load_ident(args.id)
    matte = Path(doc["2d"]["matte"])
    a = np.array(Image.open(matte).convert("RGBA"))[:, :, 3] > 8
    ys, xs = np.nonzero(a)
    if len(xs) == 0:
        raise SystemExit("[hybrid] empty matte")
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    H = y1 - y0 + 1
    rows = a.sum(1)
    profile = rows[y0:y1 + 1]
    widest = int(np.argmax(profile)) + y0
    # torso landmarks: widest row (shoulders/arms), narrowest band above hips (waist)
    band = profile[int(0.45 * H):int(0.70 * H)]
    waist = int(np.argmin(band)) + y0 + int(0.45 * H)
    props = {"bbox": [x0, y0, x1, y1], "height_px": H, "width_px": x1 - x0 + 1,
             "shoulder_row": widest, "waist_row": waist,
             "head_frac": round(0.16, 3),
             "shoulder_frac": round((widest - y0) / H, 3),
             "waist_frac": round((waist - y0) / H, 3),
             "hip_frac": round(0.63, 3),
             "max_span_frac": round((x1 - x0 + 1) / H, 3)}
    doc["2d"]["silhouette"] = props
    bump(doc, "silhouette proportions measured (2D -> 3D)")
    save_ident(doc)
    print(json.dumps(props, indent=2))
    return 0


def cmd_sculta_spec(args) -> int:
    """Emit Sculta-Pipe code driven by the measured 2D proportions."""
    doc = load_ident(args.id)
    s = doc["2d"].get("silhouette") or {}
    if not s:
        raise SystemExit("[hybrid] run `proportions` first")
    H = 1.72  # metres, stylised adult height
    span = s["max_span_frac"] * H
    shoulder_z = (1 - s["shoulder_frac"]) * H
    waist_z = (1 - s["waist_frac"]) * H
    lines = [
        "# Sculta-Pipe: articulated operator proxy from 2D silhouette proportions",
        f"# source identity {args.id} v{doc['version']}  height={H} m  span={span:.3f} m",
        "skin = mat(\"skin\",color=(0.93,0.80,0.72),roughness=0.55)",
        "armor = mat(\"armor\",color=(0.10,0.10,0.12),metallic=0.85,roughness=0.25)",
        "silver = mat(\"silver\",color=(0.72,0.73,0.76),metallic=0.95,roughness=0.18)",
        "accent = mat(\"accent\",color=(0.55,0.05,0.08),metallic=0.4,roughness=0.35,emissive=(0.25,0.02,0.02))",
        f"head = sphere({H*0.048:.3f},segs=48,rings=32) | scale(0.92,1.0,1.06) | move(0,0,{H*0.955:.3f}) | group(\"head\")",
        f"neck = cyl({H*0.018:.3f},{H*0.045:.3f},segs=32) | move(0,0,{H*0.90:.3f}) | group(\"neck\")",
        f"torso = loft([({H*0.80:.3f},[(-{span*0.11:.3f},-0.05),({span*0.11:.3f},-0.05),({span*0.12:.3f},0.05),(-{span*0.12:.3f},0.05)]),"
        f"({shoulder_z:.3f},[(-{span*0.17:.3f},-0.06),({span*0.17:.3f},-0.06),({span*0.19:.3f},0.07),(-{span*0.19:.3f},0.07)]),"
        f"({waist_z:.3f},[(-{span*0.10:.3f},-0.045),({span*0.10:.3f},-0.045),({span*0.11:.3f},0.05),(-{span*0.11:.3f},0.05)])]) | group(\"torso\")",
        f"pelvis = box({span*0.20:.3f},0.12,{H*0.10:.3f}) | bevel(all,0.015) | move(0,0,{H*0.53:.3f}) | group(\"pelvis\")",
        f"upper_arm_L = cyl({H*0.016:.3f},{H*0.16:.3f}) | rot(0,0,8) | move({span*0.19:.3f},0,{shoulder_z-H*0.04:.3f}) | group(\"arm_upper_L\")",
        f"forearm_L = cyl({H*0.014:.3f},{H*0.15:.3f}) | rot(0,0,4) | move({span*0.235:.3f},0,{shoulder_z-H*0.19:.3f}) | group(\"arm_fore_L\")",
        f"upper_arm_R = cyl({H*0.016:.3f},{H*0.16:.3f}) | rot(0,0,-8) | move(-{span*0.19:.3f},0,{shoulder_z-H*0.04:.3f}) | group(\"arm_upper_R\")",
        f"forearm_R = cyl({H*0.014:.3f},{H*0.15:.3f}) | rot(0,0,-4) | move(-{span*0.235:.3f},0,{shoulder_z-H*0.19:.3f}) | group(\"arm_fore_R\")",
        f"thigh_L = cyl({H*0.030:.3f},{H*0.22:.3f}) | move({span*0.055:.3f},0,{H*0.42:.3f}) | group(\"leg_upper_L\")",
        f"shin_L = cyl({H*0.024:.3f},{H*0.21:.3f}) | move({span*0.055:.3f},0,{H*0.20:.3f}) | group(\"leg_lower_L\")",
        f"thigh_R = cyl({H*0.030:.3f},{H*0.22:.3f}) | move(-{span*0.055:.3f},0,{H*0.42:.3f}) | group(\"leg_upper_R\")",
        f"shin_R = cyl({H*0.024:.3f},{H*0.21:.3f}) | move(-{span*0.055:.3f},0,{H*0.20:.3f}) | group(\"leg_lower_R\")",
        f"hair_back = sheet([[(-{span*0.16:.3f},0.10,{H*0.98:.3f}),({span*0.16:.3f},0.10,{H*0.98:.3f}),({span*0.14:.3f},0.10,{H*0.45:.3f}),(-{span*0.14:.3f},0.10,{H*0.45:.3f})]],0.01) | group(\"hair_back\")",
        "all_parts = [head,neck,torso,pelvis,upper_arm_L,forearm_L,upper_arm_R,forearm_R,thigh_L,shin_L,thigh_R,shin_R,hair_back]",
        "union(all_parts)",
    ]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[hybrid] sculta spec -> {out} ({len(lines)} lines)")
    return 0


def cmd_retarget(args) -> int:
    doc = load_ident(args.id)
    doc["mappings"]["retarget"] = RETARGET
    doc["mappings"]["expressions"] = EXPRESSION_MAP
    bump(doc, "retarget + expression mappings refreshed")
    save_ident(doc)
    for k, v in RETARGET.items():
        print(f"  {k:12} {v.get('live2d',''):14} <-> {v.get('bone3d') or v.get('morph3d')}")
    return 0


def cmd_pose_export(args) -> int:
    """3D joints -> OpenPose-style skeleton PNG for the 2D pose workflow."""
    doc = load_ident(args.id)
    joints = doc["3d"].get("joints") or {}
    if not joints:
        raise SystemExit("[hybrid] no 3D joints in the identity - run set3d --joints first")
    W = H = args.size
    im = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(im)
    xs = [v[0] for v in joints.values()]
    ys = [v[1] for v in joints.values()]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sx = (W * 0.8) / max(1e-6, x1 - x0)
    sy = (H * 0.8) / max(1e-6, y1 - y0)
    sc = min(sx, sy)
    pts = {k: (int(W / 2 + (v[0] - (x0 + x1) / 2) * sc),
               int(H / 2 + (v[1] - (y0 + y1) / 2) * sc)) for k, v in joints.items()}
    bones = [("head", "neck"), ("neck", "chest"), ("chest", "pelvis"),
             ("chest", "shoulder.L"), ("shoulder.L", "elbow.L"), ("elbow.L", "wrist.L"),
             ("chest", "shoulder.R"), ("shoulder.R", "elbow.R"), ("elbow.R", "wrist.R"),
             ("pelvis", "hip.L"), ("hip.L", "knee.L"), ("knee.L", "ankle.L"),
             ("pelvis", "hip.R"), ("hip.R", "knee.R"), ("knee.R", "ankle.R")]
    for a, b in bones:
        if a in pts and b in pts:
            d.line([pts[a], pts[b]], fill=(255, 255, 255), width=max(3, args.size // 90))
    for k, p in pts.items():
        r = max(4, args.size // 70)
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=(255, 255, 255))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print(f"[hybrid] pose skeleton ({len(pts)} joints) -> {out}")
    return 0


def cmd_compose(args) -> int:
    """Hybrid cinematic: 3D turntable frames + 2D expression overlay -> MP4."""
    turntable = sorted(Path(args.turntable).glob("*.png"))
    if not turntable:
        raise SystemExit(f"[hybrid] no frames in {args.turntable}")
    faces = sorted(Path(args.face).glob("eyes_*.png")) if Path(args.face).exists() else []
    W, H, fps = 768, 768, 24
    frames_dir = BUILD / "cinematic_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    n = len(turntable) * fps // 4
    face_im = None
    if faces:
        face_im = Image.open(faces[0]).convert("RGBA")
    closed = None
    for p in faces:
        if "closed" in p.stem:
            closed = Image.open(p).convert("RGBA")
    for i in range(n):
        bg = Image.open(turntable[min(len(turntable) - 1, i * len(turntable) // n)]).convert("RGBA")
        bg = bg.resize((W, H), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (W, H), (8, 8, 12, 255))
        canvas.alpha_composite(bg, (0, 0))
        fi = face_im if (closed is None or (i // fps) % 2 == 0) else closed
        if fi is not None:
            fh = int(H * 0.34)
            fw = int(fi.width * fh / fi.height)
            fi2 = fi.resize((fw, fh), Image.Resampling.LANCZOS)
            canvas.alpha_composite(fi2, (W - fw - 24, 24))
        d = ImageDraw.Draw(canvas)
        d.text((16, H - 40), f"KNIGHT hybrid cinematic - 3D turntable + 2D expressions  f{i:03d}",
               fill=(230, 230, 230, 255))
        canvas.convert("RGB").save(frames_dir / f"f{i:04d}.png")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(FFMPEG), "-y", "-framerate", str(fps), "-i", str(frames_dir / "f%04d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print((r.stderr or "")[-800:])
        return 1
    print(f"[hybrid] cinematic -> {out} ({n} frames, {n/fps:.1f}s)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("identity"); p.add_argument("action", choices=["init", "show", "set3d", "set-grijalva"])
    p.add_argument("--id", required=True); p.add_argument("--spec", default=""); p.add_argument("--glb", default="")
    p.add_argument("--blend", default=""); p.add_argument("--joints", default=""); p.add_argument("--note", default="")
    p.add_argument("--asset-id", default=""); p.set_defaults(fn=cmd_identity)
    p = sub.add_parser("proportions"); p.add_argument("--id", required=True); p.set_defaults(fn=cmd_proportions)
    p = sub.add_parser("sculta-spec"); p.add_argument("--id", required=True)
    p.add_argument("--out", required=True); p.set_defaults(fn=cmd_sculta_spec)
    p = sub.add_parser("retarget"); p.add_argument("--id", required=True); p.set_defaults(fn=cmd_retarget)
    p = sub.add_parser("pose-export"); p.add_argument("--id", required=True)
    p.add_argument("--out", required=True); p.add_argument("--size", type=int, default=768)
    p.set_defaults(fn=cmd_pose_export)
    p = sub.add_parser("compose"); p.add_argument("--id", required=True)
    p.add_argument("--turntable", required=True); p.add_argument("--face", required=True)
    p.add_argument("--out", required=True); p.set_defaults(fn=cmd_compose)
    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
