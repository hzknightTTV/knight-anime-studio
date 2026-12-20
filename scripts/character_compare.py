"""Universal character comparison for KNIGHT Anime Studio.

Builds a semantic catalog of every component in a character bundle (studio
character or Forge demo such as Celeste), matches components by meaning rather
than by filename, and exposes per-layer textures and alpha masks for a
side-by-side workspace.

Categories are ordered specific -> generic; the first rule that matches a
layer name/path wins.  A category that only one side has is reported as such
- never silently paired with an unrelated part.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
OUT = LAB / "outputs" / "studio"
FORGE_STAGE = LAB / "forge-src" / "stage"
CACHE = LAB / "outputs" / "_compare_cache"

# (category, human label, regex) - specific rules first
RULES = [
    ("eye.pupil", "Pupil", r"瞳孔|pupil"),
    ("eye.highlight", "Eye highlight", r"^ハイライト|highlight|glint|キャッチライト"),
    ("eye.closed", "Closed eyelid", r"閉じ目|笑い目|closed.?eye|wink"),
    ("eye.iris", "Iris", r"瞳ベース|irides|iris|虹彩|瞳"),
    ("eye.white", "Sclera", r"白目|eyewhite|sclera"),
    ("eye.lid", "Eyelid skin", r"上まぶた|まぶた|eyelid|lid.?skin"),
    ("eye.lash.upper", "Upper eyelash", r"上まつ毛|upper.?lash"),
    ("eye.lash.lower", "Lower eyelash", r"下まつ毛|lower.?lash"),
    ("brow", "Eyebrow", r"眉|brow"),
    ("mouth.interior", "Mouth interior", r"口P2L_[123]|mouth.?inner|口内|歯|舌|tongue|teeth"),
    ("mouth.base", "Mouth / lips", r"口P2L_0|^口$|mouth|くちびる|唇|lips"),
    ("nose", "Nose", r"鼻|nose"),
    ("face.contour", "Face contour", r"輪郭|face.?contour|face$|顔"),
    ("face.skin", "Facial skin", r"頬|cheek|head$|肌|skin"),
    ("hair.front", "Front hair", r"前髪|front.?hair|bangs"),
    ("hair.back", "Back hair", r"後頭部|後ろ髪|後髪|back.?hair|rear.?hair"),
    ("hair.side", "Side lock", r"中髪|横髪|side.?hair|side.?lock"),
    ("hair.generic", "Hair", r"hair|髪"),
    ("ear", "Ear", r"耳|(?<![a-z])ear(?![a-z])"),
    ("neck", "Neck", r"首|neck|顎裏|jaw"),
    ("cloth.top", "Top clothing", r"上衣|topwear|outerwear|sleeve|placket|袖|上着|リボン"),
    ("cloth.bottom", "Lower clothing", r"下装|bottomwear|legwear|skirt|スカート|dress"),
    ("cloth.foot", "Footwear", r"footwear|靴|boot"),
    ("hand", "Hand / arm", r"腕|hand|手|glove|手袋"),
    ("accessory", "Accessory", r"accessory|耳飾|ピン|飾|earring|headwear|necklace|ネックレス"),
    ("body", "Body", r"leg|脚|body|torso|上半身|下半身"),
]

VERSION_MAP = None


def display_map() -> dict:
    global VERSION_MAP
    if VERSION_MAP is None:
        try:
            import naming_registry as nr
            VERSION_MAP = {r["productionId"]: r["artworkVersion"].upper()
                           for r in nr.load_registry().get("characters") or []
                           if str(r.get("artworkVersion", "")).startswith("v")}
        except Exception:
            VERSION_MAP = {}
        if not VERSION_MAP:
            try:
                doc = json.loads((LAB / "reports" / "visual-baselines.json").read_text(encoding="utf-8"))
                vm = doc.get("version_map") or {}
                VERSION_MAP = {v: k for k, v in vm.items()
                               if isinstance(v, str) and not k.endswith("note")}
            except (OSError, ValueError):
                VERSION_MAP = {}
    return VERSION_MAP


def classify(name: str, path: str = "") -> tuple[str, str]:
    """(category, label) for a layer name/path; semantic, ordered rules.

    The name wins over the path: an eyelash stored under ``.../瞳R`` is still an
    eyelash, not an iris.  The path is only consulted when the name is generic.
    """
    for text in (name or "", path or ""):
        for cat, label, pattern in RULES:
            if re.search(pattern, text, re.IGNORECASE):
                return cat, label
    return "other", "Other"


def resolve_bundle(cid: str, version: str | None = None, root: Path = OUT) -> Path:
    """Active or stored version bundle for a character (demo included)."""
    if cid == "oc_celeste" and not (root / cid / f"{cid}.k2d").exists():
        return FORGE_STAGE / "oc_celeste.k2d"
    if version and version not in ("", "current", "active"):
        p = (root / cid / version).resolve()
        if (root / cid).resolve() not in p.parents or not p.exists():
            raise FileNotFoundError(f"version not found: {version}")
        return p
    p = root / cid / f"{cid}.k2d"
    if not p.exists():
        raise FileNotFoundError(f"no active bundle for {cid}")
    return p


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:10]


def _layer_meta(tex: np.ndarray) -> dict:
    a = tex[..., 3]
    vis = a > 20
    rgb = tex[..., :3]
    if not vis.any():
        return {"alpha_px": 0, "alpha_frac": 0.0, "mean_rgb": None,
                "bbox": None, "aspect": None}
    ys, xs = np.where(vis)
    mean = rgb[vis].mean(0)
    return {"alpha_px": int(vis.sum()), "alpha_frac": round(float(vis.mean()), 4),
            "mean_rgb": [int(v) for v in mean.round()],
            "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "aspect": round(float((xs.max() - xs.min() + 1) /
                                  max(1, ys.max() - ys.min() + 1)), 3)}


def model_summary(model: dict) -> dict:
    """Recovered rig facts (directly present in the bundle JSON)."""
    import base64
    layers = model.get("layers") or []
    meshes = ((model.get("p2lMouth") or {}).get("meshes") or [])
    verts, tris = 0, 0
    for m in meshes:
        verts += int(m.get("nv") or 0)
        try:
            tris += len(np.frombuffer(base64.b64decode(m["idx"]), dtype="<u2")) // 3
        except Exception:
            pass
    return {
        "layers": len(layers),
        "hidden_layers": sum(1 for L in layers if L.get("hidden")),
        "pipeline": model.get("pipeline"),
        "paintedBlink": model.get("paintedBlink"),
        "faceOutlineless": model.get("faceOutlineless"),
        "faceCenterUV": model.get("faceCenterUV"),
        "browAmp": model.get("browAmp"),
        "head3dMode": model.get("head3dMode"),
        "cornealGloss": model.get("cornealGloss"),
        "cheekBulge": model.get("cheekBulge"),
        "params": model.get("params"),
        "curves": sorted((model.get("curves") or {}).keys()),
        "p2lMeshes": len(meshes),
        "p2lMeshVertices": verts,
        "p2lMeshTriangles": tris,
        "physics": len(model.get("physics") or []),
        "physicsIds": [p.get("id") or p.get("label") for p in (model.get("physics") or [])],
        "blendModes": sorted({str(L.get("blend") or "normal") for L in layers}),
        "hairClumps": sorted((model.get("hairClumps") or {}).keys()),
        "hairRigid": model.get("hairRigid") or [],
        "eyeTune": model.get("eyeTune"),
        "tune": model.get("tune"),
        "waistY": model.get("waistY"),
        "size": model.get("size"),
    }


def component_catalog(cid: str, version: str | None = None,
                      root: Path = OUT) -> dict:
    """Semantic catalog of every layer in one bundle."""
    from k2d_bundle import read_bundle
    bundle = resolve_bundle(cid, version, root)
    raw, jl, model = read_bundle(bundle)
    payload = raw[8 + jl:]
    entries = []
    for i, L in enumerate(model.get("layers") or []):
        try:
            tex = np.asarray(Image.open(io.BytesIO(
                payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"))
        except Exception:
            continue
        cat, label = classify(L.get("name") or "", L.get("path") or "")
        entries.append({
            "idx": i, "name": L.get("name"), "path": L.get("path"),
            "category": cat, "category_label": label,
            "box": [int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])],
            "hidden": bool(L.get("hidden")), "opacity": L.get("opacity"),
            "blend": L.get("blend"), "clip": L.get("clip"),
            "mime": L.get("mime"), **_layer_meta(tex)})
    return {"id": cid, "version": version or "current",
            "display": display_map().get(cid), "bundle": str(bundle),
            "bundle_sha": _sha(bundle),
            "source": "forge-demo" if cid == "oc_celeste" else "studio",
            "summary": model_summary(model), "layers": entries}


def _side(name: str) -> str | None:
    n = name or ""
    if re.search(r"(^|[^A-Za-z])R([^A-Za-z]|$)|右", n):
        return "R"
    if re.search(r"(^|[^A-Za-z])L([^A-Za-z]|$)|左", n):
        return "L"
    return None


def _pair_score(a: dict, b: dict) -> float:
    score = 0.0
    if a.get("aspect") and b.get("aspect"):
        score += abs(np.log(max(a["aspect"], 1e-3) / max(b["aspect"], 1e-3)))
    score += abs((a.get("alpha_frac") or 0) - (b.get("alpha_frac") or 0)) * 2
    score += 0.5 if a.get("hidden") != b.get("hidden") else 0.0
    sa, sb = _side(a.get("name") or ""), _side(b.get("name") or "")
    if sa and sb and sa != sb:
        score += 0.8
    if a.get("mean_rgb") and b.get("mean_rgb"):
        score += float(np.abs(np.array(a["mean_rgb"]) - np.array(b["mean_rgb"])).mean()) / 255.0
    return float(score)


def match_components(cat_a: dict, cat_b: dict) -> list[dict]:
    """Category-first semantic matching with greedy pairing inside a category."""
    ga: dict[str, list] = {}
    gb: dict[str, list] = {}
    for e in cat_a.get("layers") or []:
        ga.setdefault(e["category"], []).append(e)
    for e in cat_b.get("layers") or []:
        gb.setdefault(e["category"], []).append(e)
    cats = sorted(set(ga) | set(gb), key=lambda c: (
        next((i for i, r in enumerate(RULES) if r[0] == c), len(RULES)), c))
    out = []
    for cat in cats:
        aa = list(ga.get(cat) or [])
        bb = list(gb.get(cat) or [])
        pairs = []
        for a in aa:
            if not bb:
                pairs.append({"a": a, "b": None, "score": None, "inferred": False})
                continue
            b = min(bb, key=lambda x: _pair_score(a, x))
            bb.remove(b)
            pairs.append({"a": a, "b": b, "score": round(_pair_score(a, b), 3),
                          "inferred": len(aa) > 1 or len(gb.get(cat) or []) > 1})
        for b in bb:
            pairs.append({"a": None, "b": b, "score": None, "inferred": False})
        label = next((r[1] for r in RULES if r[0] == cat), cat)
        out.append({"category": cat, "label": label,
                    "status": "both" if (aa and gb.get(cat)) else ("a-only" if aa else "b-only"),
                    "pairs": pairs})
    return out


def compare(a: str, b: str, a_version: str | None = None,
            b_version: str | None = None, root: Path = OUT) -> dict:
    cat_a = component_catalog(a, a_version, root)
    cat_b = component_catalog(b, b_version, root)
    sa, sb = cat_a["summary"], cat_b["summary"]
    fields = sorted(set(sa) | set(sb))
    rig_diff = {}
    for f in fields:
        va, vb = sa.get(f), sb.get(f)
        if va != vb:
            rig_diff[f] = {"a": va, "b": vb}
    return {"schema": "knight_character_compare/1",
            "a": {k: cat_a[k] for k in ("id", "version", "display", "bundle_sha", "source", "summary")},
            "b": {k: cat_b[k] for k in ("id", "version", "display", "bundle_sha", "source", "summary")},
            "summary_diff": rig_diff,
            "matches": match_components(cat_a, cat_b),
            "counts": {"a_layers": len(cat_a["layers"]), "b_layers": len(cat_b["layers"]),
                       "matched_categories": sum(1 for m in match_components(cat_a, cat_b)
                                                 if m["status"] == "both")}}


def extract_layer(cid: str, idx: int, version: str | None = None,
                  root: Path = OUT, alpha: bool = False,
                  cache_dir: Path | None = None) -> Path:
    """Canvas-space RGBA (or alpha mask) for one layer, cached on disk."""
    from k2d_bundle import read_bundle
    bundle = resolve_bundle(cid, version, root)
    tag = hashlib.sha256(f"{bundle}|{bundle.stat().st_mtime_ns}|{idx}|{alpha}".encode()).hexdigest()[:16]
    base = Path(cache_dir) if cache_dir is not None else CACHE
    out = base / cid / f"{tag}.png"
    if out.exists():
        return out
    raw, jl, model = read_bundle(bundle)
    payload = raw[8 + jl:]
    L = model["layers"][idx]
    W, H = model.get("size") or [2048, 2048]
    tex = np.asarray(Image.open(io.BytesIO(
        payload[L["off"]:L["off"] + L["len"]])).convert("RGBA"))
    canvas = np.zeros((H, W, 4), np.uint8)
    x, y = int(L["x"]), int(L["y"])
    canvas[y:y + tex.shape[0], x:x + tex.shape[1]] = tex
    if alpha:
        canvas[..., :3] = 255
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out)
    return out
