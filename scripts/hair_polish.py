"""Flow-guided hair reconstruction and polishing for KNIGHT Anime Studio.

The flagship's back-hair textures look correct at rest but collapse into flat
gray masses as soon as strands move: the decomposition emitted large smooth
regions with no strand structure, and earlier repairs only recoloured them.
This engine rebuilds structure, either only where it is missing (partial) or
across the entire hairstyle (full), so every component reads as one artist's
work.

  analyse -> infer flow -> propagate flow -> synthesise -> (optional) diffusion
  refine -> material match -> evaluate -> patch/gate/promote

Flow inference uses a multi-scale structure tensor on the intact hair.  The
resulting strand direction is propagated through the missing region as a
harmonic field (double-angle representation, so opposite directions agree),
which follows the hairstyle's curvature instead of copying noisy local
directions.  Synthesis is line-integral-convolution of multi-octave noise
along that flow, mapped through the donor hair's luminance/chroma palette, so
the new strands keep the original thickness, colour, highlight and density
statistics.  An optional ComfyUI pass refines the procedural result with the
studio's own Illustrious XL checkpoint at low denoise; the procedural flow
keeps it from inventing a different hairstyle.

Full reconstruction treats every opaque interior pixel as target, not just
the measured defect, and uses Laplacian blending so there is no artificial
transition between rebuilt and original areas.  All components of one
character share a single reference (palette, strand width, detail target), and
a consistency pass reports pairwise material distances so a front/back/side
mismatch is measured instead of assumed.  Partial repair remains available and
the two are compared on the same metrics; the best measured method is kept.

Every step is measurable: continuity, curvature agreement, material distance,
detail energy, orientation alignment and seam step are recorded per component,
and a polished candidate is only promoted when it improves those metrics
without regressing the rest-pose bundle.

Usage:
  python scripts/hair_polish.py --id knight_operator_v6 --audit
  python scripts/hair_polish.py --id knight_operator_v6 --stage --mode full
  python scripts/hair_polish.py --id knight_operator_v6 --stage --compare
  python scripts/hair_polish.py --id knight_operator_v6 --stage --mode full --apply
  python scripts/hair_polish.py --id knight_operator_v6 --layers --out-dir <dir>
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import polish_core as pc  # noqa: E402

OUT = LAB / "outputs" / "studio"
STUDIO = LAB / "studio"
COMFY_IN = LAB / "comfy-src" / "input"
ENGINE_VERSION = "hair-polish-v2-flow-lic-full"

HAIR_BUNDLE_NAMES = ("後頭部", "後髪右束", "後髪左束", "前髪")
BACK_HAIR_BUNDLE = ("後頭部", "後髪右束", "後髪左束")
HAIR_LAYER_NAMES = ("back hair.png", "front hair.png")

MODES = ("partial", "full-procedural", "full-hybrid", "full-diffusion")

HAIR_PROMPT = ("masterpiece, best quality, long black anime hair, detailed individual hair "
               "strands, glossy highlights, soft shadows, flowing dark hair, dark fantasy "
               "anime illustration, consistent lighting")
HAIR_NEGATIVE = ("flat, blurry, gray, white patches, skin, face, clothing, armor, background, "
                 "text, watermark, low quality, inconsistent style")


def hair_prompt(ref: "HairReference") -> tuple[str, str]:
    """Adapt the generative prompt to the character's actual hair palette.

    The original prompt was written for the dark-haired flagship ("long black
    anime hair", negative "white patches").  Applied to a silver-haired
    character both clauses fight the artwork: the negative suppresses exactly
    the highlights silver hair is made of.  Colour comes from the measured
    reference, never from a hardcoded character name.
    """
    l = float(ref.med[0])
    chroma = float(np.hypot(ref.med[1] - 128.0, ref.med[2] - 128.0))
    if l >= 105 and chroma < 14:
        colour, light = "silver white", True
    elif l >= 80:
        colour, light = "light", True
    elif l <= 45:
        colour, light = "black", False
    else:
        colour, light = "dark", False
    prompt = ("masterpiece, best quality, long " + colour + " anime hair, detailed individual "
              "hair strands, glossy highlights, soft shadows, flowing hair, dark fantasy anime "
              "illustration, consistent lighting")
    negative = HAIR_NEGATIVE
    if light:
        # near-white hair is the subject, not an artifact
        negative = negative.replace("white patches, ", "")
    return prompt, negative


REGISTRY = LAB / "workflows" / "pipeline_registry.json"


def _selection_recipes(domain: str) -> list[dict]:
    """Verified registry recipes that declare an automatic selection, by priority."""
    try:
        import workflow_registry as wr
        doc = wr.load(REGISTRY)
    except (OSError, ValueError, ImportError):
        return []
    rows = []
    for r in doc.get("recipes") or []:
        sel = r.get("selection") or {}
        if sel.get("domain") == domain and r.get("status") == "verified":
            rows.append(r)
    return sorted(rows, key=lambda r: (r.get("selection") or {}).get("priority", 100))


def _cond_match(cond: dict, ctx: dict) -> bool:
    for key, spec in (cond or {}).items():
        if key == "any":
            return True
        val = ctx.get(key)
        if not isinstance(spec, dict):
            if val != spec:
                return False
            continue
        if val is None:
            return False
        if "lt" in spec and not val < spec["lt"]:
            return False
        if "gt" in spec and not val > spec["gt"]:
            return False
        if "min" in spec and not val >= spec["min"]:
            return False
        if "max" in spec and not val <= spec["max"]:
            return False
    return True


def select_hair_recipe(ctx: dict) -> dict | None:
    """First verified registry recipe whose selection conditions match.

    This is what makes the registry influence execution: the chosen recipe
    supplies the diffusion model and denoise instead of the hardcoded CLI
    default.  ``ctx`` carries measured component facts (detail_ratio,
    flat_frac, hair_lightness, ...).
    """
    for r in _selection_recipes("hair"):
        if _cond_match((r.get("selection") or {}).get("applies_when") or {}, ctx):
            return r
    return None


# ---------------------------------------------------------------- reference
@dataclass
class HairReference:
    """Statistics of the intact hair, shared by every component of a character."""

    lab: np.ndarray                 # Lab samples of intact hair
    med: np.ndarray                # robust colour manifold centre
    scale: np.ndarray              # robust per-channel spread
    detail: float                  # median texture energy of intact hair
    coherence: float               # mean structure-tensor coherence
    tensor_scale: int              # chosen structure-tensor blur
    strand_width: float            # estimated strand thickness (px)
    lic_length: int                # synthesis kernel length
    palette: np.ndarray            # luminance-bin -> median a/b (16 x 2)
    highlight_l: float             # 95th percentile luminance of intact hair
    components: int = 0
    lab_all: np.ndarray | None = None   # every opaque hair pixel (evaluation)
    l_range: tuple = (0.0, 255.0)       # plausible luminance range
    materials: list[dict] | None = None  # multi-material Lab clusters (e.g. black + platinum)

    def min_material_distance(self, lab: np.ndarray) -> np.ndarray:
        """Per-pixel distance to the nearest known hair material cluster."""
        if not self.materials:
            return pc.lab_distance(lab, self.med, self.scale)
        best = None
        for m in self.materials:
            d = pc.lab_distance(lab, m["med"], m["scale"])
            best = d if best is None else np.minimum(best, d)
        return best

    def has_light_material(self) -> bool:
        """True if any material cluster represents light/silver/platinum hair."""
        if self.materials:
            return any(float(m["med"][0]) >= 145.0 for m in self.materials)
        return float(self.med[0]) >= 105.0

    def as_dict(self) -> dict:
        out = {"detail": round(self.detail, 2), "coherence": round(self.coherence, 3),
               "tensor_scale": self.tensor_scale, "strand_width": round(self.strand_width, 2),
               "lic_length": self.lic_length, "highlight_l": round(self.highlight_l, 1),
               "lab_median": [round(float(v), 1) for v in self.med],
               "samples": int(len(self.lab)), "components": self.components,
               "l_range": [round(float(v), 1) for v in self.l_range]}
        if self.materials:
            out["materials"] = [
                {"med": [round(float(v), 1) for v in m["med"]],
                 "frac": round(float(m["frac"]), 3)}
                for m in self.materials
            ]
        return out


def _gauss(x: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)


def _strand_width(rgb: np.ndarray, donor: np.ndarray, theta: np.ndarray) -> float:
    """Estimate strand thickness from the across-flow intensity profile."""
    g = pc.luminance(rgb)
    hi = g - _gauss(g, 3.0)
    ys, xs = np.where(donor)
    if len(xs) < 200:
        return 3.0
    idx = np.linspace(0, len(xs) - 1, min(400, len(xs))).astype(int)
    profiles = []
    for k in idx:
        x0, y0 = int(xs[k]), int(ys[k])
        nx, ny = -np.sin(theta[y0, x0]), np.cos(theta[y0, x0])
        vals = []
        for t in range(-12, 13):
            x, y = int(round(x0 + nx * t)), int(round(y0 + ny * t))
            if 0 <= x < hi.shape[1] and 0 <= y < hi.shape[0] and donor[y, x]:
                vals.append(hi[y, x])
            else:
                vals.append(0.0)
        p = np.asarray(vals, np.float32)
        if p.std() > 1e-3:
            profiles.append((p - p.mean()) / p.std())
    if not profiles:
        return 3.0
    ac = np.mean([np.correlate(p, p, "full")[len(p) - 1:] for p in profiles], axis=0)
    ac /= max(ac[0], 1e-6)
    zero = 12
    for t in range(1, len(ac)):
        if ac[t] <= 0:
            zero = t
            break
    return float(max(1.5, min(12.0, zero)))


def _palette(lab: np.ndarray) -> np.ndarray:
    bins = np.linspace(0, 255, 17)
    out = np.zeros((16, 2), np.float32)
    med_ab = np.median(lab[:, 1:], axis=0) if len(lab) else np.zeros(2, np.float32)
    for i in range(16):
        m = (lab[:, 0] >= bins[i]) & (lab[:, 0] < bins[i + 1])
        out[i] = np.median(lab[m][:, 1:], axis=0) if m.sum() > 20 else med_ab
    return out


def _build_materials(lab: np.ndarray, max_clusters: int = 3) -> list[dict]:
    """Cluster Lab samples into distinct hair materials (e.g. black + platinum)."""
    if len(lab) < 120:
        med, scale = pc.robust_stats(lab)
        return [{"med": med, "scale": scale, "frac": 1.0}]
    k = min(max_clusters, max(1, len(lab) // 200))
    if k == 1:
        med, scale = pc.robust_stats(lab)
        return [{"med": med, "scale": scale, "frac": 1.0}]
    pts = lab.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, labels, _ = cv2.kmeans(pts, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    clusters: list[dict] = []
    for i in range(k):
        sub = pts[labels == i]
        frac = len(sub) / max(1, len(pts))
        if frac < 0.08 or len(sub) < 30:
            continue
        med, scale = pc.robust_stats(sub)
        clusters.append({"med": med, "scale": np.maximum(scale, 6.0), "frac": float(frac)})
    if not clusters:
        med, scale = pc.robust_stats(lab)
        return [{"med": med, "scale": scale, "frac": 1.0}]
    return sorted(clusters, key=lambda c: -c["frac"])


def build_reference(textures: list[np.ndarray],
                    weights: list[float] | None = None,
                    exclude: list[np.ndarray | None] | None = None) -> HairReference:
    """Collect intact-hair statistics from every hair texture of a character.

    Front hair is weighted higher when available: it is the most visible,
    most detailed part of the artwork and therefore the style anchor.
    ``exclude`` masks (per texture, e.g. face/neck skin) are never treated as
    hair reference, so strand direction and palette cannot be learned from
    facial or clothing pixels.
    """
    weights = weights or [1.0] * len(textures)
    samples, details, coherences = [], [], []
    all_samples = []
    best_scale, best_coh = 7, -1.0
    rgb_best = donor_best = theta_best = None
    for ti, (tex, weight) in enumerate(zip(textures, weights)):
        rgb = tex[..., :3].astype(np.float32)
        a = tex[..., 3]
        alpha = a > 20
        det = pc.detail_map(rgb)
        donor = alpha & (det > 5.0) & (a > 180)
        if exclude and ti < len(exclude) and exclude[ti] is not None:
            ex = exclude[ti]
            if ex.shape == donor.shape:
                donor &= ~ex
        if donor.sum() < 100:
            continue
        lab = pc.to_lab(rgb)
        step = max(1, int(donor.sum() // max(1000, int(6000 * weight))))
        samples.append(lab[donor][::step])
        opaque = a > 80
        if exclude and ti < len(exclude) and exclude[ti] is not None:
            ex = exclude[ti]
            if ex.shape == opaque.shape:
                opaque &= ~ex
        all_samples.append(lab[opaque][:: max(1, int(opaque.sum() // 6000))])
        details.append(float(np.median(det[donor])))
        for scale in (3, 7, 15):
            th, coh = pc.orientation_field(rgb, blur=scale)
            c = float(np.median(coh[donor]))
            if c > best_coh:
                best_scale, best_coh = scale, c
                rgb_best, donor_best, theta_best = rgb, donor, th
    lab = np.concatenate(samples) if samples else np.zeros((0, 3), np.float32)
    lab_all = np.concatenate(all_samples) if all_samples else lab
    med, scale = pc.robust_stats(lab)
    detail = float(np.median(details)) if details else 5.0
    width = _strand_width(rgb_best, donor_best, theta_best) if rgb_best is not None else 3.0
    lic_len = int(np.clip(round(38 * 3.0 / max(width, 1.5)), 24, 120))
    hl = float(np.percentile(lab[:, 0], 95)) if len(lab) else 120.0
    lo = float(np.percentile(lab_all[:, 0], 0.5)) if len(lab_all) else 0.0
    hi = float(np.percentile(lab_all[:, 0], 99.5)) if len(lab_all) else 255.0
    pad = 0.15 * (hi - lo)
    return HairReference(lab=lab, med=med, scale=scale, detail=detail,
                         coherence=best_coh, tensor_scale=best_scale,
                         strand_width=width, lic_length=lic_len,
                         palette=_palette(lab), highlight_l=hl,
                         components=len(textures), lab_all=lab_all,
                         l_range=(max(0.0, lo - pad), min(255.0, hi + pad)),
                         materials=_build_materials(lab))


# ---------------------------------------------------------------- defect mask
def detect_structural_defect(tex: np.ndarray, ref: HairReference,
                             source: np.ndarray | None = None,
                             min_detail_frac: float = 0.35) -> np.ndarray:
    """Mask of regions that lack strand structure relative to the reference.

    Deliberately includes large smooth *black* areas: the test is local
    texture energy, not colour.  A region only qualifies when it is opaque
    hair mass (not a soft tip) and large enough to be a real defect.
    """
    rgb = tex[..., :3].astype(np.float32)
    a = tex[..., 3]
    alpha = a > 20
    det = pc.detail_map(rgb, k=11)
    thr = max(1.6, ref.detail * min_detail_frac)
    seed = alpha & (det < thr) & (a > 120)
    mask = pc.clean_mask(seed, min_area=500, open_k=5, close_k=21) & alpha
    sil = alpha.astype(np.uint8)
    edge = (sil - cv2.erode(sil, np.ones((9, 9), np.uint8))).astype(bool)
    mask &= ~edge
    return mask


def contamination_mask(tex: np.ndarray, ref: HairReference,
                       source: np.ndarray | None = None) -> np.ndarray:
    """Foreign-material pixels inside hair alpha using multi-material ownership.

    Unlike the legacy detector, near-white low-chroma pixels are only flagged
    when the character's hair reference contains NO light/platinum material,
    and source hair ownership is evaluated against the nearest material cluster
    rather than assuming dark hair.
    """
    rgb = tex[..., :3].astype(np.float32)
    a = tex[..., 3]
    alpha = a > 20
    lab = pc.to_lab(rgb)
    dist = ref.min_material_distance(lab)
    foreign = alpha & (dist > 3.2) & (a > 80)
    white = np.zeros(alpha.shape, bool)
    if not ref.has_light_material():
        white = alpha & (lab[..., 0] > 185) & (np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 25) & (dist > 2.5)
    if source is not None and source.shape[:2] == tex.shape[:2]:
        sa = source[..., 3] > 20
        sl = pc.to_lab(source[..., :3])
        src_dist = ref.min_material_distance(sl)
        src_hair = sa & (src_dist <= 3.0)
        foreign |= alpha & sa & ~src_hair & (dist > 2.5)
    return pc.clean_mask(foreign | white, min_area=120, open_k=3, close_k=7)


def reconstruction_target(tex: np.ndarray, ref: HairReference, mode: str,
                          source: np.ndarray | None = None) -> np.ndarray:
    """Pixels to rebuild for a mode.  Partial = measured defects only."""
    alpha = tex[..., 3] > 20
    if mode == "partial":
        target = detect_structural_defect(tex, ref, source)
        target |= contamination_mask(tex, ref, source)
        return target
    # full: every opaque interior pixel except a thin silhouette outline
    sil = alpha.astype(np.uint8)
    edge = (sil - cv2.erode(sil, np.ones((7, 7), np.uint8))).astype(bool)
    return alpha & ~edge


# ---------------------------------------------------------------- flow field
def _harmonic_fill(values: np.ndarray, donor: np.ndarray,
                   target: np.ndarray) -> np.ndarray:
    """Smooth continuation of a scalar field into a hole from its boundary.

    Unlike ``cv2.inpaint`` on a very large hole, this never invents a global
    average: the hole starts from the nearest donor value and is relaxed with
    the donor re-imposed at every scale, so shading follows the surrounding
    hair volume.
    """
    out = values.astype(np.float32).copy()
    if not target.any():
        return out
    iy, ix = pc.nearest_indices(donor, target)
    ys, xs = np.where(target)
    if len(ys):
        out[ys, xs] = values[iy, ix]
    for sigma in (12.0, 6.0, 3.0, 1.5):
        for _ in range(10):
            out = _gauss(out, sigma)
            out[donor] = values[donor]
    return out


def harmonic_orientation(theta: np.ndarray, coherence: np.ndarray,
                         donor: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Propagate strand orientation through a hole as a harmonic field.

    Orientation is the double-angle vector (cos 2θ, sin 2θ) weighted by
    coherence.  Boundary values come from intact hair; inside the hole the
    field is diffused at coarse-to-fine scales, which continues curvature
    smoothly and makes opposite strand directions agree.
    """
    u0 = (np.cos(2 * theta) * coherence).astype(np.float32)
    v0 = (np.sin(2 * theta) * coherence).astype(np.float32)
    known = donor & (coherence > 0.03)
    if not known.any():
        return theta.copy(), coherence.copy()
    u = cv2.inpaint(u0, target.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    v = cv2.inpaint(v0, target.astype(np.uint8), 7, cv2.INPAINT_TELEA)
    for sigma in (16.0, 8.0, 4.0, 2.0, 1.0):
        for _ in range(12):
            u = _gauss(u, sigma)
            v = _gauss(v, sigma)
            u[known] = u0[known]
            v[known] = v0[known]
    return (0.5 * np.arctan2(v, u)).astype(np.float32), np.sqrt(u * u + v * v)


def infer_flow(rgb: np.ndarray, donor: np.ndarray, target: np.ndarray,
               ref: HairReference) -> dict:
    """Multi-scale structure tensor -> harmonic strand flow through the target."""
    theta, coh = pc.orientation_field(rgb, blur=ref.tensor_scale)
    theta, coh = pc.smooth_orientation(theta, coh * donor.astype(np.float32), sigma=3.0)
    theta_h, coh_h = harmonic_orientation(theta, coh, donor, target)
    dx, dy = np.cos(theta_h).astype(np.float32), np.sin(theta_h).astype(np.float32)
    curv = float(np.mean(np.abs(np.diff(np.angle(np.exp(1j * theta_h[target])))))) \
        if target.any() else 0.0
    return {"theta": theta_h, "coherence": coh_h, "dx": dx, "dy": dy,
            "curvature": round(curv, 4), "tensor_scale": ref.tensor_scale}


# ---------------------------------------------------------------- synthesis
def lic(signal: np.ndarray, flow: dict, mask: np.ndarray,
        length: int = 64, weight_pow: float = 1.0,
        step_size: float = 1.0) -> np.ndarray:
    """Bidirectional streamline line-integral convolution through the flow field.

    Integrates curved streamlines forward and backward with orientation
    continuity (flipping the sampled vector whenever its dot product with the
    previous step is negative, since double-angle orientation is undirected).
    """
    h, w = signal.shape
    sig_f = signal.astype(np.float32)
    dx_f = flow["dx"].astype(np.float32)
    dy_f = flow["dy"].astype(np.float32)
    valid = mask.astype(np.float32)
    X0, Y0 = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    acc = sig_f.copy()
    wgt = np.ones_like(acc)
    for sign in (1.0, -1.0):
        px = X0.copy()
        py = Y0.copy()
        vx = sign * dx_f.copy()
        vy = sign * dy_f.copy()
        for t in range(1, length + 1):
            weight = (1.0 - t / (length + 1.0)) ** weight_pow
            nx = cv2.remap(dx_f, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ny = cv2.remap(dy_f, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            dot = nx * vx + ny * vy
            flip = np.where(dot < 0.0, -1.0, 1.0).astype(np.float32)
            vx = nx * flip
            vy = ny * flip
            px = np.clip(px + vx * step_size, 0.0, float(w - 1))
            py = np.clip(py + vy * step_size, 0.0, float(h - 1))
            s = cv2.remap(sig_f, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            m = cv2.remap(valid, px, py, cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            acc += weight * s * m
            wgt += weight * m
    return acc / np.maximum(wgt, 1e-6)


def synthesize(tex: np.ndarray, target: np.ndarray, ref: HairReference,
               flow: dict, seed: int = 42,
               protect: np.ndarray | None = None) -> np.ndarray:
    """Procedural flow-guided hair structure (no diffusion).

    Multi-octave noise is smeared along the flow (LIC) and matched to the
    donor's strand statistics; low-frequency shading is continued from the
    surrounding hair; colour is mapped through the donor's luminance->chroma
    palette.  Existing valid strand detail is preserved: synthesis only takes
    over where the source is flat, contaminated or missing, so a well-painted
    silver strand is never churned into a softer one.
    """
    rng = np.random.default_rng(seed)
    rgb = tex[..., :3].astype(np.float32)
    a = tex[..., 3]
    alpha = a > 20
    det = pc.detail_map(rgb)
    manifold = pc.lab_distance(pc.to_lab(rgb), ref.med, ref.scale) < 3.5
    if protect is not None:
        manifold &= ~protect
    donor = alpha & manifold & (det > 5.0) & (a > 180)
    lab = pc.to_lab(rgb)
    base = _harmonic_fill(_gauss(lab[..., 0], 6), donor, target)
    strand = np.zeros_like(base)
    width = max(ref.strand_width, 1.2)
    octaves = ((max(0.8, width * 0.35), 1.0, int(ref.lic_length * 0.55)),
               (max(1.5, width * 0.8), 0.85, int(ref.lic_length * 0.9)),
               (max(3.0, width * 1.8), 0.55, int(ref.lic_length * 1.3)))
    for sigma, amp, ln in octaves:
        noise = _gauss(rng.normal(0, 1, rgb.shape[:2]).astype(np.float32), sigma)
        n = lic(noise, flow, alpha, length=ln)
        if n[alpha].std() > 1e-6:
            n = (n - n[alpha].mean()) / n[alpha].std()
        strand += amp * n
    donor_std = float(np.std(lab[..., 0][donor])) if donor.any() else 1.0
    if target.any() and strand[target].std() > 1e-6:
        strand *= donor_std / strand[target].std()
    new_l = base + 0.5 * strand
    new_l = np.clip(new_l, ref.l_range[0], ref.l_range[1])
    idx = np.clip(np.digitize(new_l, np.linspace(0, 255, 17)) - 1, 0, 15)
    new_lab = np.stack([new_l, ref.palette[idx, 0], ref.palette[idx, 1]], -1)
    out = pc.from_lab(new_lab)
    # keep authentic detail: only flat / foreign / missing pixels are replaced
    quality = _gauss((alpha & manifold & (det > 3.0)).astype(np.float32), 2.0)
    w = np.clip(target.astype(np.float32) * (1.0 - np.clip(quality, 0, 1)), 0, 1)
    w = _gauss(w, 1.0)[..., None]
    out = np.clip(rgb * (1 - w) + out * w, 0, 255)
    if protect is not None:
        out[protect] = rgb[protect]
    res = tex.copy()
    res[..., :3] = out.astype(np.uint8)
    return res


# ---------------------------------------------------------------- diffusion
MODEL_PRESETS = {
    "dreamshaper-lightning": {"ckpt": "dreamshaper-xl-lightning.safetensors",
                              "steps": 6, "cfg": 2.0, "sampler": "dpmpp_2m",
                              "scheduler": "karras", "denoise": 0.5},
    "illustrious-xl": {"ckpt": "Illustrious-XL-v2.0.safetensors",
                       "steps": 24, "cfg": 6.0, "sampler": "dpmpp_2m",
                       "scheduler": "karras", "denoise": 0.55},
    "sdxl-base": {"ckpt": "sd_xl_base_1.0.safetensors",
                  "steps": 24, "cfg": 6.0, "sampler": "dpmpp_2m",
                  "scheduler": "karras", "denoise": 0.45},
    "crystal-clear-xl": {"ckpt": "crystalClearXL_ccxl.safetensors",
                         "steps": 24, "cfg": 5.5, "sampler": "dpmpp_2m",
                         "scheduler": "karras", "denoise": 0.5},
    "sdxl-base-refiner": {"ckpt": "sd_xl_base_1.0.safetensors",
                          "steps": 24, "cfg": 6.0, "sampler": "dpmpp_2m",
                          "scheduler": "karras", "denoise": 0.5,
                          "workflow": "sdxl_base_refiner_masked_api.json"},
}


def diffusion_refine(image: np.ndarray, mask: np.ndarray, out_path: Path,
                     ckpt: str | None = None, denoise: float | None = None,
                     steps: int | None = None,
                     cfg: float | None = None, seed: int = 42,
                     prompt: str = HAIR_PROMPT, negative: str = HAIR_NEGATIVE,
                     timeout: int = 1800, max_side: int = 1024,
                     model: str | None = None) -> tuple[Path | None, dict]:
    """Optional ComfyUI refinement of a procedural result (masked img2img).

    Reuses the studio's ComfyUI client and masked-refine workflow; the
    procedural image is the initialisation, so low denoise only adds strand
    detail instead of redesigning the hairstyle.  Returns (path, timing) with
    path None when ComfyUI is unavailable - the procedural result is always a
    complete fallback.  Model presets cover the installed checkpoints
    (DreamShaper XL Lightning for fast passes, Illustrious for anime detail,
    SDXL base and Crystal Clear XL for comparison).
    """
    preset = MODEL_PRESETS.get(model, MODEL_PRESETS["illustrious-xl"])
    ckpt = ckpt or preset["ckpt"]
    denoise = preset["denoise"] if denoise is None else denoise
    steps = steps or preset["steps"]
    cfg = preset["cfg"] if cfg is None else cfg
    try:
        import comfy_client as cc
    except Exception:
        return None, {}
    if not cc.is_up():
        print("[hair] ComfyUI not running - procedural result kept", flush=True)
        return None, {}
    # Hardware routing BEFORE the upload: the inputs must land on the same
    # server that receives the prompt.  Uploading to the local ComfyUI while
    # prompting the remote one makes LoadImage report "Invalid image file".
    if not os.environ.get("COMFY_HOST"):
        try:
            import gpu_router
            route = gpu_router.resolve("hair_diffusion")
            if route["verified"]:
                cc.HOST = route["comfy"]
                print(f"[hair] gpu route -> {route['host_key']} ({route['device']})",
                      flush=True)
            else:
                print("[hair] no verified preferred GPU; using local ComfyUI", flush=True)
        except Exception as exc:  # noqa: BLE001 - routing is best-effort, never fatal
            print(f"[hair] gpu routing unavailable ({exc!r}); using local ComfyUI",
                  flush=True)
    COMFY_IN.mkdir(parents=True, exist_ok=True)
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    w1 = max(64, int(round(w * scale / 8) * 8))
    h1 = max(64, int(round(h * scale / 8) * 8))
    big = cv2.resize(image[..., :3], (w1, h1), interpolation=cv2.INTER_LANCZOS4)
    bm = cv2.resize(mask.astype(np.uint8) * 255, (w1, h1), interpolation=cv2.INTER_NEAREST)
    bm = cv2.dilate(bm, np.ones((13, 13), np.uint8))
    stem = f"knight_hair_{abs(hash(str(out_path))) % 10 ** 8}"
    a = image[..., 3] if image.shape[-1] == 4 else None
    ba = cv2.resize(a, (w1, h1), interpolation=cv2.INTER_AREA) if a is not None else None
    rgb = big
    if ba is not None:
        hair = rgb[ba > 200]
        med = np.median(hair, axis=0) if len(hair) else np.array([25, 20, 28])
        rgb = np.where(ba[..., None] > 20, rgb, med).astype(np.uint8)
    Image.fromarray(rgb.astype(np.uint8)).save(COMFY_IN / f"{stem}.png")
    Image.fromarray(bm).save(COMFY_IN / f"{stem}_mask.png")
    # remote ComfyUI (COMFY_HOST, e.g. ssh-forwarded ALONSO RTX 2060) cannot
    # see the local input dir - upload the two inputs through the API
    img_name, mask_name = f"{stem}.png", f"{stem}_mask.png"
    try:
        img_name = cc.upload_image(COMFY_IN / img_name)
        mask_name = cc.upload_image(COMFY_IN / mask_name)
    except Exception as exc:  # noqa: BLE001 - local server reads files directly
        print(f"[hair] input upload skipped ({exc!r}); using local filenames", flush=True)
    wf = LAB / "workflows" / preset.get("workflow", "sdxl_masked_refine_api.json")
    if not wf.exists():
        return None, {}
    args = argparse.Namespace(
        workflow=str(wf),
        set=[f"1.inputs.ckpt_name={ckpt}",
             f"2.inputs.text={prompt}", f"3.inputs.text={negative}",
             f"4.inputs.image={img_name}", f"14.inputs.image={mask_name}",
             f"6.inputs.denoise={denoise}", f"6.inputs.steps={steps}",
             f"6.inputs.cfg={cfg}", f"6.inputs.seed={seed}",
             f"6.inputs.sampler_name={preset['sampler']}",
             f"6.inputs.scheduler={preset['scheduler']}"],
        out=str(out_path), timeout=timeout)
    print(f"[hair] diffusion refine model={model} denoise={denoise} steps={steps} "
          f"cfg={cfg} {w1}x{h1} ckpt={ckpt} host={cc.HOST}", flush=True)
    t0 = time.perf_counter()
    rc = cc.cmd_run(args)
    seconds = round(time.perf_counter() - t0, 1)
    timing = {"model": model, "seconds": seconds, "steps": steps, "cfg": cfg,
              "denoise": denoise, "resolution": [w1, h1], "ckpt": ckpt,
              "comfy_host": cc.HOST}
    print(f"[hair] diffusion refine took {seconds}s", flush=True)
    return (out_path if rc == 0 and out_path.exists() else None), timing


# ---------------------------------------------------------------- composition
def material_match(src_rgb: np.ndarray, mask: np.ndarray, donor_lab: np.ndarray) -> np.ndarray:
    """Match the repaired region's Lab distribution to the donor hair palette.

    Quantile matching is applied to the low-frequency component only; the
    high-frequency strand detail is added back at full strength so the
    material matches without flattening the reconstructed strands.
    """
    lab = pc.to_lab(src_rgb)
    low = np.stack([_gauss(lab[..., c], 3.0) for c in range(3)], -1)
    hi = lab - low
    for c in range(3):
        vals = low[..., c][mask]
        ref = donor_lab[:, c]
        if len(vals) < 50 or len(ref) < 50:
            continue
        ss, rs = np.sort(vals), np.sort(ref)
        q = np.searchsorted(ss, vals) / max(1, len(ss) - 1)
        low[..., c][mask] = np.interp(q, np.linspace(0, 1, len(rs)), rs)
    return pc.from_lab(low + hi)


def laplacian_blend(original: np.ndarray, reconstructed: np.ndarray,
                    mask: np.ndarray, levels: int = 5) -> np.ndarray:
    """Seamless multi-band composite (no artificial transition line)."""
    a = original[..., :3].astype(np.float32)
    b = reconstructed[..., :3].astype(np.float32)
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0)[..., None]
    gp_a, gp_b, gp_m = [a], [b], [m]
    for _ in range(levels):
        gp_a.append(cv2.pyrDown(gp_a[-1]))
        gp_b.append(cv2.pyrDown(gp_b[-1]))
        gm = cv2.pyrDown(gp_m[-1])
        gp_m.append(gm if gm.ndim == 3 else gm[..., None])
    out = gp_b[-1] * gp_m[-1] + gp_a[-1] * (1 - gp_m[-1])
    for i in range(levels - 1, -1, -1):
        la = gp_a[i] - cv2.pyrUp(gp_a[i + 1], dstsize=(gp_a[i].shape[1], gp_a[i].shape[0]))
        lb = gp_b[i] - cv2.pyrUp(gp_b[i + 1], dstsize=(gp_b[i].shape[1], gp_b[i].shape[0]))
        mi = gp_m[i] if gp_m[i].ndim == 3 else gp_m[i][..., None]
        out = cv2.pyrUp(out, dstsize=(la.shape[1], la.shape[0])) \
            + lb * mi + la * (1 - mi)
    res = original.copy()
    res[..., :3] = np.clip(out, 0, 255).astype(np.uint8)
    # guarantee byte-identical pixels outside the repair: a pyramid blend can
    # leak a few units into the neighbourhood, which would churn untouched art
    outside = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    res[outside] = original[outside]
    return res


def semantic_audit(tex: np.ndarray, ref: HairReference, region: np.ndarray) -> dict:
    """Detect non-hair semantics inside a hair component region.

    Colour alone cannot prove "no face", but skin and off-palette material are
    strong, cheap signals that a hair texture has absorbed facial, clothing or
    armour pixels.  Combined with the HYDRA vision check and the face-identity
    gate, this catches the failure where a generative model paints a face into
    an isolated hair component.
    """
    alpha = tex[..., 3] > 20
    m = region & alpha
    n = max(1, int(m.sum()))
    lab = pc.to_lab(tex[..., :3])
    dist = pc.lab_distance(lab, ref.med, ref.scale)
    warm = (lab[..., 1] > 134) & (lab[..., 2] > 134) & (lab[..., 0] > 80)
    very_dark = lab[..., 0] < max(20.0, float(np.percentile(ref.lab_all[:, 0], 1))
                                 if ref.lab_all is not None and len(ref.lab_all) else 20.0)
    return {"region_px": int(m.sum()),
            "skin_frac": round(float((m & warm).sum() / n), 4),
            "off_palette_frac": round(float((m & (dist > 3.5)).sum() / n), 4),
            "very_dark_frac": round(float((m & very_dark).sum() / n), 4),
            "palette_distance_mean": round(float(dist[m].mean()), 2) if m.any() else None}


def semantic_ok(before: dict, after: dict) -> bool:
    """A polished hair component must not gain skin or foreign material."""
    if not before or not after:
        return True
    return bool(after.get("skin_frac", 0) <= max(0.01, (before.get("skin_frac") or 0) * 1.2)
                and after.get("off_palette_frac", 0) <= (before.get("off_palette_frac") or 0) + 0.05)


def deartifact(tex: np.ndarray, ref: HairReference,
               region: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Remove pale slivers / blown highlights that are off the hair palette.

    Diffusion occasionally paints a near-white strand at a silhouette edge.
    Those pixels are far outside the hair colour manifold and have no chroma;
    they are replaced by the nearest valid hair colour.  Only pixels inside
    ``region`` (when given) are touched, so the rest of the texture is
    byte-identical.
    """
    alpha = tex[..., 3] > 20
    lab = pc.to_lab(tex[..., :3])
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    dist = pc.lab_distance(lab, ref.med, ref.scale)
    bright = alpha & (dist > 3.0) & (
        (lab[..., 0] > max(205.0, ref.highlight_l + 25)) & (chroma < 24))
    warm = alpha & (dist > 3.5) & (lab[..., 1] > 142) & (lab[..., 2] > 147)
    dark_foreign = alpha & (dist > 4.0) & (lab[..., 0] < ref.med[0] - 2.5 * ref.scale[0])
    bright |= warm | dark_foreign
    if region is not None:
        bright &= cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    bright = pc.clean_mask(bright, min_area=8, open_k=1, close_k=3)
    if bright.sum() < 8:
        return tex, {"removed_px": 0}
    known = alpha & ~bright
    if known.sum() < 20:
        return tex, {"removed_px": int(bright.sum()), "replaced": False}
    iy, ix = pc.nearest_indices(known, bright)
    out = tex.copy()
    out[..., :3][bright] = tex[..., :3][iy, ix]
    return out, {"removed_px": int(bright.sum()),
                 "frac_of_alpha": round(float(bright.sum() / max(1, alpha.sum())), 4),
                 "replaced": True}


def palette_match_full(tex: np.ndarray, ref_lab: np.ndarray, mask: np.ndarray,
                       blend_strength: float = 0.5) -> np.ndarray:
    """Localized quantile-match of hair pixels blended with original gradients.

    ``blend_strength`` (0..1) preserves original highlights, shading and
    multi-material color ownership instead of indiscriminately overwriting
    every opaque pixel with a single global distribution.
    """
    if len(ref_lab) < 50 or mask.sum() < 50 or blend_strength <= 0.0:
        return tex
    lab = pc.to_lab(tex[..., :3])
    matched = lab.copy()
    for c in range(3):
        vals = matched[..., c][mask]
        rs = np.sort(ref_lab[:, c])
        ss = np.sort(vals)
        q = np.searchsorted(ss, vals) / max(1, len(ss) - 1)
        matched[..., c][mask] = np.interp(q, np.linspace(0, 1, len(rs)), rs)
    alpha = float(np.clip(blend_strength, 0.0, 1.0))
    out_lab = lab.copy()
    out_lab[mask] = lab[mask] * (1.0 - alpha) + matched[mask] * alpha
    out = tex.copy()
    out[..., :3] = pc.from_lab(out_lab).astype(np.uint8)
    return out


def compose(original: np.ndarray, refined: np.ndarray, target: np.ndarray,
            ref: HairReference, donor: np.ndarray, blend: str = "laplacian",
            match_samples: np.ndarray | None = None) -> np.ndarray:
    h, w = original.shape[:2]
    r = cv2.resize(refined[..., :3], (w, h), interpolation=cv2.INTER_AREA)
    samples = match_samples if match_samples is not None else pc.to_lab(original[..., :3])[donor]
    matched = material_match(r, target, samples)
    if blend == "laplacian":
        return laplacian_blend(original, matched, target)
    feather = cv2.GaussianBlur(target.astype(np.float32), (0, 0), 2.5)[..., None]
    out = original.copy()
    rgb = original[..., :3].astype(np.float32)
    out[..., :3] = np.clip(rgb * (1 - feather) + matched * feather, 0, 255).astype(np.uint8)
    return out


# ---------------------------------------------------------------- evaluation
def evaluate(tex: np.ndarray, ref: HairReference, target: np.ndarray,
             donor: np.ndarray) -> dict:
    """Structural and material quality of a hair texture.

    detail_defect - texture energy inside the rebuilt region
    flat_frac     - fraction of that region with no visible strand structure
    p5_detail     - 5th percentile of local detail (worst-case animation reveal)
    material_w1   - Wasserstein distance of Lab channels to the donor palette
    alignment     - gradient energy perpendicular to the inferred flow
    curvature     - orientation change along the flow (lower = smoother)
    """
    rgb = tex[..., :3].astype(np.float32)
    a = tex[..., 3]
    alpha = a > 20
    lab = pc.to_lab(rgb)
    det = pc.detail_map(rgb)
    metrics = {"detail_defect": round(float(det[target].mean()), 3) if target.any() else None,
               "detail_donor": round(float(det[donor].mean()), 3) if donor.any() else None,
               "flat_frac_defect": round(float((det[target] < 1.2).mean()), 3) if target.any() else None,
               "p5_detail": round(float(np.percentile(det[target], 5)), 3) if target.any() else None}
    mm = pc.material_metrics(lab, target, ref.lab_all if ref.lab_all is not None else ref.lab)
    metrics["material_w1"] = mm.get("w1_sum")
    mmd = pc.material_metrics(lab, target, ref.lab)
    metrics["material_w1_donor"] = mmd.get("w1_sum")
    if not target.any():
        return metrics
    theta, coh = pc.orientation_field(rgb, blur=ref.tensor_scale)
    gx = cv2.Sobel(pc.luminance(rgb), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(pc.luminance(rgb), cv2.CV_32F, 0, 1, ksize=3)
    align = np.abs(gx * np.cos(theta) + gy * np.sin(theta))
    metrics["alignment"] = round(float(align[target].mean() /
                                       max(1e-6, align[alpha & ~target].mean())), 3)
    metrics["curvature"] = round(float(np.mean(np.abs(np.diff(theta[target])))), 4)
    metrics["coherence_defect"] = round(float(coh[target].mean()), 3)
    metrics["coherence_donor"] = round(float(coh[donor].mean()), 3)
    return metrics


# ---------------------------------------------------------------- one texture
def polish_texture(tex: np.ndarray, ref: HairReference, mode: str = "partial",
                   use_diffusion: bool = True,
                   ckpt: str | None = None,
                   denoise: float = 0.45, seed: int = 42,
                   work_dir: Path | None = None, tag: str = "tex",
                   source: np.ndarray | None = None,
                   diff_max_side: int = 1024,
                   protect: np.ndarray | None = None,
                   material_ref: np.ndarray | None = None,
                   model: str | None = None,
                   use_sr: bool = False, sr_model: str | None = None) -> tuple[np.ndarray, dict]:
    """Polish one hair texture through the full pipeline; returns (image, report)."""
    rgb = tex[..., :3].astype(np.float32)
    a = tex[..., 3]
    alpha = a > 20
    target = reconstruction_target(tex, ref, mode, source)
    if protect is not None:
        if protect.shape[:2] != tex.shape[:2]:
            protect = cv2.resize(protect.astype(np.uint8), (tex.shape[1], tex.shape[0]),
                                 interpolation=cv2.INTER_NEAREST).astype(bool)
        target &= ~protect
    manifold = pc.lab_distance(pc.to_lab(rgb), ref.med, ref.scale) < 3.5
    donor = alpha & manifold & (pc.detail_map(rgb) > 5.0) & (a > 180)
    if protect is not None:
        donor &= ~protect
    report = {"mode": mode, "target_px": int(target.sum()),
              "target_frac": round(float(target.sum() / max(1, alpha.sum())), 3),
              "before": evaluate(tex, ref, target, donor),
              "semantic_before": semantic_audit(tex, ref, target)}
    flow = infer_flow(rgb, donor, target, ref)
    report["flow"] = {"tensor_scale": flow["tensor_scale"],
                      "curvature": flow["curvature"],
                      "coherence_target": round(float(flow["coherence"][target].mean()), 3)
                      if target.any() else None}
    proc = synthesize(tex, target, ref, flow, seed=seed, protect=protect)
    sr_rep = None
    if use_sr:
        from super_resolve import super_resolve
        proc, sr_rep = super_resolve(proc, model=sr_model, keep_size=True)
        report["sr"] = sr_rep
    report["procedural"] = evaluate(proc, ref, target, donor)
    final = proc
    diff_path = None
    want_diff = use_diffusion and mode in ("partial", "full-hybrid", "full-diffusion")
    if want_diff and target.any():
        wd = work_dir or (OUT / "_hair_tmp")
        wd.mkdir(parents=True, exist_ok=True)
        # adaptive recipe selection from the workflow registry (measured facts)
        pm = report["procedural"]
        ratio = float(pm.get("detail_defect") or 0.0) / max(float(pm.get("detail_donor") or 1e-6), 1e-6)
        sel = select_hair_recipe({"detail_ratio": ratio,
                                  "flat_frac": float(pm.get("flat_frac_defect") or 0.0),
                                  "hair_lightness": float(ref.med[0])})
        if sel is not None:
            rp = sel.get("params") or {}
            chosen_model = model or rp.get("model")
            if denoise is None:
                denoise = rp.get("denoise")
            report["recipe"] = {"id": sel.get("id"), "params": rp,
                                "context": {"detail_ratio": round(ratio, 3)}}
            if chosen_model is None:
                want_diff = False  # the registry says procedural is sufficient here
        else:
            chosen_model = model or "illustrious-xl"
        if denoise is None:
            denoise = 0.55 if mode.startswith("full") else 0.45
        if want_diff:
            d = denoise if mode != "full-diffusion" else max(denoise or 0.55, 0.55)
            max_side = diff_max_side if alpha.sum() >= 100_000 else min(diff_max_side, 1024)
            prompt, negative = hair_prompt(ref)
            diff_path, diff_timing = diffusion_refine(
                proc, target, wd / f"{tag}_diffused.png", ckpt, denoise=d, seed=seed,
                max_side=max_side, model=chosen_model or "illustrious-xl",
                prompt=prompt, negative=negative)
    if diff_path is not None:
        refined = np.asarray(Image.open(diff_path).convert("RGB"))
        degenerate = bool(refined.std() < 2.0 or refined.mean() < 2.0)
        if degenerate:
            report["diffusion"] = {"path": str(diff_path), "rejected": "degenerate output",
                                   **diff_timing}
        else:
            if material_ref is not None:
                match_samples = material_ref
            else:
                match_samples = ref.lab_all if (mode.startswith("full") and ref.lab_all is not None) else None
            candidate = compose(tex, refined, target, ref, donor, match_samples=match_samples)
            cand_metrics = evaluate(candidate, ref, target, donor)
            cand_sem = semantic_audit(candidate, ref, target)
            report["semantic_candidate"] = cand_sem
            if _score(cand_metrics, cand_sem) >= _score(report["procedural"],
                                                       report["semantic_before"]):
                final = candidate
                report["diffusion"] = {"path": str(diff_path), "kept": True,
                                       **diff_timing}
            else:
                report["diffusion"] = {"path": str(diff_path), "kept": False,
                                       "rejected": "worse than procedural (quality or semantics)",
                                       **diff_timing}
    if mode.startswith("full") and ref.lab_all is not None:
        final = palette_match_full(final, ref.lab_all, final[..., 3] > 80)
    final, art_rep = deartifact(final, ref, region=target)
    report["deartifact"] = art_rep
    if protect is not None:
        # the protected core is byte-identical: no pyramid or feather leak
        final = final.copy()
        final[protect] = tex[protect]
    report["after"] = evaluate(final, ref, target, donor)
    report["semantic_after"] = semantic_audit(final, ref, target)
    report["semantic_ok"] = semantic_ok(report["semantic_before"], report["semantic_after"])
    report["improved"] = bool(_improved(report["before"], report["after"])
                              and report["semantic_ok"])
    return final, report


def _metric_or(d: dict, key: str, default: float) -> float:
    """Return numeric metric value, treating 0.0 as valid (unlike ``or``)."""
    val = d.get(key)
    return float(default) if val is None else float(val)


def _improved(before: dict, after: dict) -> bool:
    if not before or not after or after.get("detail_defect") is None:
        return False
    if before.get("detail_defect") is None:
        return True
    detail_gain = float(after["detail_defect"]) / max(float(before["detail_defect"]), 1e-6)
    flat_better = _metric_or(after, "flat_frac_defect", 1.0) <= _metric_or(before, "flat_frac_defect", 1.0)
    material_better = _metric_or(after, "material_w1", 999.0) <= _metric_or(before, "material_w1", 999.0) * 1.1
    return bool(detail_gain >= 1.35 and flat_better and material_better)


def _score(metrics: dict, semantic: dict | None = None) -> float:
    """Multi-factor hair quality score.

    Rewards detail matching the donor energy (rather than unbounded noise),
    strand coherence, lower curvature, and penalizes flat regions, material
    drift, and skin/off-palette contamination.
    """
    detail = _metric_or(metrics, "detail_defect", 0.0)
    donor_detail = metrics.get("detail_donor")
    if donor_detail is not None and float(donor_detail) > 1.0:
        target = float(donor_detail)
        # Reward approaching donor detail; penalize excessive high-frequency noise overshoot
        overshoot = max(0.0, detail - target * 1.35)
        detail_term = min(detail, target * 1.35) - 0.5 * overshoot
    else:
        detail_term = min(detail, 40.0)
    flat = _metric_or(metrics, "flat_frac_defect", 0.0)
    mat = _metric_or(metrics, "material_w1", 0.0)
    coh = _metric_or(metrics, "coherence_defect", 0.0)
    curv = _metric_or(metrics, "curvature", 0.0)
    score = float(detail_term + 2.5 * coh - 4.0 * flat - 0.15 * mat - 1.5 * curv)
    if semantic:
        score -= 12.0 * _metric_or(semantic, "skin_frac", 0.0)
        score -= 2.0 * _metric_or(semantic, "off_palette_frac", 0.0)
    return score


# ---------------------------------------------------------------- bundle flow
def _hair_textures(k2d: Path) -> dict[int, tuple[str, np.ndarray, tuple]]:
    from k2d_bundle import read_bundle
    raw, jl, model = read_bundle(k2d)
    payload = raw[8 + jl:]
    out = {}
    for i, L in enumerate(model["layers"]):
        if L.get("name") in HAIR_BUNDLE_NAMES:
            tex = np.asarray(Image.open(io.BytesIO(
                payload[L["off"]:L["off"] + L["len"]])).convert("RGBA")).copy()
            out[i] = (L["name"], tex, (int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"])))
    return out


def _character_source(cid: str) -> np.ndarray:
    return pc.load_rgba(OUT / cid / "rgba.png")


def face_protect_mask(k2d: Path, grow: float = 0.9) -> np.ndarray | None:
    """Canvas-space ellipse around the face that hair polishing must not repaint.

    The face and the bangs immediately framing it are the character's identity.
    Reconstructing hair there changes visible pixels without improving anything
    and makes the face-region fidelity metric meaningless.  The ellipse comes
    from the rig's contour layer, so it follows the actual character
    proportions.
    """
    from k2d_bundle import read_bundle
    raw, jl, model = read_bundle(k2d)
    W, H = model.get("size") or [2048, 2048]
    box = None
    for L in model["layers"]:
        if L.get("name") == "輪郭ベース":
            box = (int(L["x"]), int(L["y"]), int(L["w"]), int(L["h"]))
            break
    if box is None:
        return None
    x, y, w, h = box
    mask = np.zeros((H, W), bool)
    cv2.ellipse(mask, (int(x + w / 2), int(y + h / 2)),
                (int(w * grow), int(h * grow)), 0, 0, 360, 1, -1)
    return mask


def face_skin_mask(cid: str, shape: tuple[int, int], box: tuple,
                   canvas: tuple[int, int], dilate: int = 4) -> np.ndarray:
    """Skin owned by the face/neck layers, cropped into one hair texture's box.

    Hair components can contain the whole face (the back-head texture often
    does).  Repainting those pixels as hair destroys identity, while the hair
    around them still needs reconstruction - so skin is protected, not the
    whole component.
    """
    W, H = canvas
    x, y, w, h = box
    m = np.zeros((H, W), bool)
    for n in ("face.png", "head.png", "neck.png", "ears.png"):
        p = OUT / cid / "full" / cid / n
        if not p.exists():
            continue
        a = np.asarray(Image.open(p).convert("RGBA"))[..., 3]
        m |= cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST) > 20
    crop = m[y:y + h, x:x + w]
    if crop.shape != shape:
        crop = cv2.resize(crop.astype(np.uint8), (shape[1], shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
    if dilate:
        crop = cv2.dilate(crop.astype(np.uint8), np.ones((2 * dilate + 1,) * 2,
                                                        np.uint8)).astype(bool)
    return crop


def face_identity(before_k2d: Path, after_k2d: Path,
                  protect: np.ndarray | None) -> dict:
    """How much the visible face itself changed between two bundles.

    Compares the two rendered canvases only inside the protected face ellipse.
    The existing face-region MAE also counts hair around the face, so a hair
    repaint could look like a face regression; this separates the two.
    """
    if protect is None:
        return {"available": False}
    try:
        from render_k2d import render_bundle
        a, _, _ = render_bundle(before_k2d)
        b, _, _ = render_bundle(after_k2d)
        a, b = a * 255.0, b * 255.0
        # judge the face itself, not the hair framing it: the face/head layer
        # alpha is the skin mask; dark bangs over it are excluded by luminance
        char, cid = before_k2d.parent, before_k2d.parent.name
        face = np.zeros(protect.shape, bool)
        for n in ("face.png", "head.png"):
            p = char / "full" / cid / n
            if p.exists():
                al = np.asarray(Image.open(p).convert("RGBA"))[..., 3]
                face |= cv2.resize(al, (protect.shape[1], protect.shape[0]),
                                   interpolation=cv2.INTER_NEAREST) > 20
        if face.sum() < 50:
            face = cv2.erode(protect.astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
        skin = pc.to_lab(a[..., :3])[..., 0] > 100
        vis = (a[..., 3] > 20) & (b[..., 3] > 20) & face & skin
        if vis.sum() < 50:
            return {"available": False}
        d = np.abs(a[..., :3] - b[..., :3]).mean(-1)
        return {"available": True, "mean_diff": round(float(d[vis].mean()), 3),
                "p99_diff": round(float(np.percentile(d[vis], 99)), 2),
                "changed_gt5_frac": round(float((d[vis] > 5).mean()), 4),
                "pixels": int(vis.sum())}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def consistency_report(reports: dict) -> dict:
    """Cross-component material/style consistency of the polished hairstyle.

    For every polished component we keep its Lab samples; pairwise Wasserstein
    distances and the spread of detail ratios tell whether front/back/side hair
    still look like different artists.  Lower distance / spread is better.
    """
    keys = sorted(reports)
    out = {"components": keys, "pairwise_w1": {}, "detail_ratio_spread": None}
    if len(keys) < 2:
        return out
    ratios = []
    for i, k in enumerate(keys):
        for j in range(i + 1, len(keys)):
            k2 = keys[j]
            a = reports[k].get("after", {}).get("material_w1")
            b = reports[k2].get("after", {}).get("material_w1")
            if a is not None and b is not None:
                out["pairwise_w1"][f"{k}|{k2}"] = round(abs(a - b), 3)
        r = reports[k].get("after", {}).get("detail_defect")
        d = reports[k].get("after", {}).get("detail_donor")
        if r and d:
            ratios.append(r / d)
    if ratios:
        out["detail_ratio_spread"] = round(float(max(ratios) - min(ratios)), 3)
        out["detail_ratio_mean"] = round(float(np.mean(ratios)), 3)
    return out


def _hair_quality_pair(k2d: Path, staged: Path, ref: HairReference) -> dict:
    """Per-component quality of the staged bundle vs the original textures.

    Reads the actual bundle textures on both sides, so it also works when a
    previously staged bundle is reused instead of re-polishing.
    """
    t0 = _hair_textures(k2d)
    t1 = _hair_textures(staged)
    out = {}
    for idx in sorted(set(t0) & set(t1)):
        name = t0[idx][0]
        a, b = t0[idx][1], t1[idx][1]
        target = b[..., 3] > 120
        donor = (a[..., 3] > 180) & (pc.detail_map(a[..., :3].astype(np.float32)) > 5)
        out[name] = {"before": evaluate(a, ref, target, donor),
                     "after": evaluate(b, ref, target, donor),
                     "semantic_before": semantic_audit(a, ref, target),
                     "semantic_after": semantic_audit(b, ref, target),
                     "changed": bool(np.abs(a[..., :3].astype(np.float32)
                                            - b[..., :3].astype(np.float32)).mean() > 0.5)}
        out[name]["semantic_ok"] = semantic_ok(out[name]["semantic_before"],
                                               out[name]["semantic_after"])
    return out


def polish_bundle(cid: str, apply: bool = False, use_diffusion: bool = True,
                  denoise: float = 0.45, ckpt: str | None = None,
                  seed: int = 42, mode: str = "partial", compare: bool = False,
                  diff_max_side: int = 1024, model: str | None = None,
                  reuse_staged: str | None = None) -> dict:
    """Polish every hair texture of a bundle, gate it, optionally promote it."""
    import hybrid_engine as he
    from k2d_bundle import patch_bundle

    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    if not k2d.exists():
        return {"error": f"missing {k2d}"}
    textures = _hair_textures(k2d)
    protect = face_protect_mask(k2d)
    from k2d_bundle import read_bundle
    _raw, _jl, _model = read_bundle(k2d)
    CANVAS = tuple(_model.get("size") or [2048, 2048])
    # front hair first: it is the style anchor of the shared reference
    ordered = sorted(textures.items(), key=lambda kv: 0 if kv[1][0] == "前髪" else 1)
    excludes = [face_skin_mask(cid, (t[2][3], t[2][2]), t[2], CANVAS)
                for _, t in ordered]
    ref = build_reference([t for _, (_, t, _) in ordered],
                          weights=[2.0 if n == "前髪" else 1.0 for _, (n, _, _) in ordered],
                          exclude=excludes)
    before_bundle = he.bundle_metrics(k2d, char / "rgba.png")
    if reuse_staged:
        staged = Path(reuse_staged)
        if not staged.is_absolute():
            staged = LAB / staged
        if not staged.exists():
            return {"error": f"reuse-staged bundle not found: {staged}"}
        repl: dict[int, Path] = {}
        reports: dict = {}
        variants: dict = {}
        print(f"[hair] reusing staged bundle {staged}", flush=True)
    else:
        stage = char / "hair_polish" / f"stage_{time.strftime('%Y%m%d_%H%M%S')}"
        stage.mkdir(parents=True, exist_ok=True)
        repl = {}
        reports = {}
        variants = {}
        modes = MODES if compare else (mode,)
        for idx, (name, tex, box) in textures.items():
            include = compare or mode.startswith("full") or name in BACK_HAIR_BUNDLE
            if not include:
                continue
            x, y, w, h = box
            # Never repaint skin that belongs to the face/neck layers, whatever
            # the hair component contains. The front hair also protects the
            # face oval (bangs framing the features).
            protect_crop = face_skin_mask(cid, (h, w), box, CANVAS)
            if protect is not None and name == "前髪":
                protect_crop = protect_crop | protect[y:y + h, x:x + w]
            # the style anchor keeps its own palette; other components match the set
            own_ref = pc.to_lab(tex[..., :3])[tex[..., 3] > 80] if name == "前髪" else None
            best, best_rep, best_mode = None, None, None
            for m in modes:
                if m == "full-diffusion" and not use_diffusion:
                    continue
                out, rep = polish_texture(tex, ref, mode=m, use_diffusion=use_diffusion,
                                          ckpt=ckpt, denoise=denoise, seed=seed,
                                          work_dir=stage, tag=f"{idx}_{m}",
                                          diff_max_side=diff_max_side,
                                          protect=protect_crop, material_ref=own_ref,
                                          model=model)
                variants.setdefault(name, {})[m] = {"score": round(_score(rep["after"]), 3),
                                                   "after": rep["after"]}
                if best_rep is None or _score(rep["after"]) > _score(best_rep["after"]):
                    best, best_rep, best_mode = out, rep, m
            reports[name] = best_rep | {"selected_mode": best_mode}
            if best is not None:
                fp = stage / f"bundle_{idx}_{name}.png"
                Image.fromarray(best).save(fp)
                repl[idx] = fp
        if not repl:
            return {"error": "no hair textures polished", "reports": reports}
        staged = k2d.with_name(k2d.stem + ".hairpolished.k2d")
        patch_bundle(k2d, repl, staged)
    quality = _hair_quality_pair(k2d, staged, ref)
    after_bundle = he.bundle_metrics(staged, char / "rgba.png")
    identity = face_identity(k2d, staged, protect)
    identity_ok = (not identity.get("available")) or (
        identity["mean_diff"] <= 1.0 and identity["changed_gt5_frac"] <= 0.05)
    # the face band also contains hair, so its MAE may move when hair is
    # repainted; only count it as a regression if the face itself changed
    worse = any(after_bundle["regions"][r]["mae"] > before_bundle["regions"][r]["mae"] * 1.25 + 2
                or after_bundle["regions"][r]["coverage"] < before_bundle["regions"][r]["coverage"] - 0.05
                for r in before_bundle["regions"] if r != "face" or not identity_ok)
    changed_q = [q for q in quality.values() if q.get("changed")]
    gains = [q["after"]["detail_defect"] / max(q["before"]["detail_defect"] or 1e-6, 1e-6)
             for q in changed_q
             if q["after"].get("detail_defect") is not None
             and q["before"].get("detail_defect") is not None]
    flats = [q["after"].get("flat_frac_defect") or 0 for q in changed_q]
    mats = [(q["after"].get("material_w1") or 0) / max(q["before"].get("material_w1") or 1e-6, 1e-6)
            for q in changed_q if q["after"].get("material_w1") is not None
            and q["before"].get("material_w1") is not None]
    semantic_all = all(q.get("semantic_ok", True) for q in changed_q)
    hair_improved = bool(gains and float(np.median(gains)) >= 1.15
                         and float(np.mean(flats)) <= 0.05
                         and (not mats or float(np.median(mats)) <= 1.1)
                         and semantic_all)
    kept = bool(after_bundle["iou"] >= before_bundle["iou"] - 0.002 and not worse
                and identity_ok and hair_improved)
    result = {"schema": "knight_hair_polish/2", "id": cid, "engine": ENGINE_VERSION,
              "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
              "requested_mode": mode, "compare": compare, "model": model,
              "reference": ref.as_dict(), "reports": reports, "variants": variants,
              "quality": quality, "reused_staged": bool(reuse_staged),
              "consistency": consistency_report(
                  reports or {k: {"after": q["after"], "before": q["before"]}
                              for k, q in quality.items()}),
              "face_identity": identity, "hair_improved": hair_improved,
              "before_bundle": before_bundle, "after_bundle": after_bundle,
              "patched": sorted(repl), "kept": kept, "applied": False,
              "staged_k2d": str(staged)}
    print(f"[hair] {cid}: {len(repl)} textures polished, bundle iou "
          f"{before_bundle['iou']:.4f} -> {after_bundle['iou']:.4f}, kept={kept}", flush=True)
    for n, r in reports.items():
        b, af = r["before"], r["after"]
        print(f"  {n:10s} mode={r.get('selected_mode'):14s} detail {b.get('detail_defect')} -> "
              f"{af.get('detail_defect')} flat {b.get('flat_frac_defect')} -> "
              f"{af.get('flat_frac_defect')} material {b.get('material_w1')} -> "
              f"{af.get('material_w1')}", flush=True)
    if not reports:
        for n, q in quality.items():
            b, af = q["before"], q["after"]
            print(f"  {n:10s} reused detail {b.get('detail_defect')} -> "
                  f"{af.get('detail_defect')} flat {b.get('flat_frac_defect')} -> "
                  f"{af.get('flat_frac_defect')} material {b.get('material_w1')} -> "
                  f"{af.get('material_w1')}", flush=True)
    cons = result["consistency"]
    if cons.get("pairwise_w1"):
        print(f"  consistency: max pairwise W1 {max(cons['pairwise_w1'].values()):.2f} "
              f"detail-ratio spread {cons.get('detail_ratio_spread')}", flush=True)
    if apply and kept:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        bak = k2d.with_name(f"{cid}.k2d.pre_hairpolish_{stamp}")
        shutil.copy2(k2d, bak)
        shutil.copy2(staged, k2d)
        result["applied"] = True
        result["k2d_backup"] = str(bak)
        try:
            import hashlib
            h = hashlib.sha256(k2d.read_bytes()).hexdigest()[:10]
            mp = STUDIO / cid / "character.json"
            m = json.loads(mp.read_text(encoding="utf-8"))
            m.setdefault("rig", {})["sha256"] = h
            m.setdefault("history", []).append(
                {"stage": "hair_polish", "when": stamp, "patched": sorted(repl),
                 "mode": mode, "compare": compare, "iou": after_bundle["iou"]})
            mp.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
            subprocess.run([sys.executable, str(SCRIPTS / "studio.py"), "register", cid],
                           cwd=str(LAB), capture_output=True, text=True, timeout=600)
            result["sha256"] = h
            try:
                import invocation_log
                invocation_log.record(
                    cid, "enhance.hair_polish",
                    preset={"mode": mode, "model": result.get("model"), "denoise": denoise,
                            "max_side": diff_max_side},
                    host=os.environ.get("COMFY_HOST", "gpu_policy"),
                    sha256=h, result={"patched": sorted(repl), "iou": after_bundle["iou"]})
            except Exception as exc:  # noqa: BLE001 - evidence must not break production
                result["evidence_error"] = repr(exc)
        except (OSError, ValueError) as exc:
            result["manifest_error"] = str(exc)
    rep = char / "hair_polish" / f"hair_polish_{cid}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    result["report"] = str(rep)
    return result


# ---------------------------------------------------------------- layers
def polish_layers(cid: str, out_dir: Path | None = None, use_diffusion: bool = True,
                  denoise: float = 0.45, ckpt: str | None = None,
                  seed: int = 42, mode: str = "partial", diff_max_side: int = 1024,
                  model: str | None = None) -> dict:
    """Polish hair layer files non-destructively into a staging directory."""
    char = OUT / cid
    files = []
    for label in ("full", "head"):
        d = char / label / cid
        if d.exists():
            for n in HAIR_LAYER_NAMES:
                if (d / n).exists():
                    files.append((label, n, d / n))
    if not files:
        return {"error": "no hair layers"}
    textures = [pc.load_rgba(p) for _, _, p in files]
    ref = build_reference(textures)
    stage = out_dir or (char / "hair_polish" / f"layers_{time.strftime('%Y%m%d_%H%M%S')}")
    stage.mkdir(parents=True, exist_ok=True)
    report = {"schema": "knight_hair_polish_layers/2", "id": cid, "engine": ENGINE_VERSION,
              "reference": ref.as_dict(), "layers": {}}
    for label, name, path in files:
        tex = pc.load_rgba(path)
        out, rep = polish_texture(tex, ref, mode=mode, use_diffusion=use_diffusion,
                                  denoise=denoise, ckpt=ckpt, seed=seed, work_dir=stage,
                                  tag=f"{label}_{name.replace(' ', '_').replace('.', '_')}",
                                  diff_max_side=diff_max_side, model=model)
        dst = stage / label / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out).save(dst)
        report["layers"][f"{label}/{name}"] = rep | {"out": str(dst)}
        print(f"[hair] layer {label}/{name}: detail {rep['before'].get('detail_defect')} -> "
              f"{rep['after'].get('detail_defect')} material {rep['before'].get('material_w1')} -> "
              f"{rep['after'].get('material_w1')}", flush=True)
    rep_p = stage / "hair_polish_layers.json"
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report"] = str(rep_p)
    return report


# ---------------------------------------------------------------- inspection
def inspect_hair(cid: str, out_dir: Path | None = None) -> dict:
    """Diagnose every hair component: defects, flow, semantics, preview.

    Read-only: nothing is written back to the bundle.  The output is the
    evidence pack an artist or agent reviews before choosing a reconstruction.
    """
    from k2d_bundle import read_bundle
    char = OUT / cid
    k2d = char / f"{cid}.k2d"
    if not k2d.exists():
        return {"error": f"missing {k2d}"}
    out = Path(out_dir) if out_dir else (char / "hair_inspect" /
                                        time.strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=True)
    textures = _hair_textures(k2d)
    _, _, model = read_bundle(k2d)
    canvas = tuple(model.get("size") or [2048, 2048])
    ordered = sorted(textures.items(), key=lambda kv: 0 if kv[1][0] == "前髪" else 1)
    excludes = [face_skin_mask(cid, (t[2][3], t[2][2]), t[2], canvas) for _, t in ordered]
    ref = build_reference([t for _, (_, t, _) in ordered],
                          weights=[2.0 if n == "前髪" else 1.0 for _, (n, _, _) in ordered],
                          exclude=excludes)
    doc = {"schema": "knight_hair_inspect/1", "id": cid, "engine": ENGINE_VERSION,
           "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "reference": ref.as_dict(),
           "components": {}}
    for idx, (name, tex, box) in textures.items():
        h, w = tex.shape[:2]
        protect = face_skin_mask(cid, (h, w), box, canvas)
        target = reconstruction_target(tex, ref, "full-hybrid") & ~protect
        manifold = pc.lab_distance(pc.to_lab(tex[..., :3]), ref.med, ref.scale) < 3.5
        donor = ((tex[..., 3] > 180) & manifold
                 & (pc.detail_map(tex[..., :3].astype(np.float32)) > 5) & ~protect)
        flow = infer_flow(tex[..., :3].astype(np.float32), donor, target, ref)
        proc = synthesize(tex, target, ref, flow, protect=protect)
        d = out / f"{idx}_{name}"
        d.mkdir(exist_ok=True)
        overlay = tex.copy()
        overlay[target] = [255, 40, 80, 255]
        Image.fromarray(overlay).save(d / "target_overlay.png")
        quiver = tex[..., :3].copy()
        step = max(10, min(h, w) // 24)
        for yy in range(step // 2, h, step):
            for xx in range(step // 2, w, step):
                if not target[yy, xx] and not donor[yy, xx]:
                    continue
                dx, dy = flow["dx"][yy, xx], flow["dy"][yy, xx]
                cv2.line(quiver, (xx, yy), (int(xx + dx * step * .7), int(yy + dy * step * .7)),
                         (40, 255, 120), 1)
        Image.fromarray(quiver).save(d / "flow.png")
        Image.fromarray(proc).save(d / "procedural.png")
        comp = {"box": list(box), "target_px": int(target.sum()),
                "donor_px": int(donor.sum()),
                "flow": {"tensor_scale": flow["tensor_scale"],
                         "curvature": flow["curvature"],
                         "coherence": round(float(flow["coherence"][target].mean()), 3)
                         if target.any() else None},
                "before": evaluate(tex, ref, target, donor),
                "procedural": evaluate(proc, ref, target, donor),
                "semantic_before": semantic_audit(tex, ref, target),
                "semantic_after": semantic_audit(proc, ref, target)}
        comp["semantic_ok"] = semantic_ok(comp["semantic_before"], comp["semantic_after"])
        doc["components"][name] = comp
        print(f"[inspect] {name:10s} target {comp['target_px']:6d} donor {comp['donor_px']:6d} "
              f"detail {comp['before'].get('detail_defect')} -> "
              f"{comp['procedural'].get('detail_defect')} "
              f"skin {comp['semantic_before'].get('skin_frac')} -> "
              f"{comp['semantic_after'].get('skin_frac')} ok={comp['semantic_ok']}", flush=True)
    (out / "inspect.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False),
                                     encoding="utf-8")
    doc["dir"] = str(out)
    return doc


# ---------------------------------------------------------------- CLI
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--audit", action="store_true", help="measure only, no writes")
    ap.add_argument("--inspect", action="store_true",
                    help="diagnose components (defects, flow, semantics, preview) without writes")
    ap.add_argument("--stage", action="store_true", help="polish and gate a staged bundle")
    ap.add_argument("--apply", action="store_true", help="promote the gated bundle")
    ap.add_argument("--layers", action="store_true", help="polish layer files non-destructively")
    ap.add_argument("--mode", default="partial", choices=MODES)
    ap.add_argument("--compare", action="store_true", help="compare every mode")
    ap.add_argument("--no-diffusion", action="store_true", help="procedural synthesis only")
    ap.add_argument("--denoise", type=float, default=None)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--model", default=None,
                    help="diffusion preset (default: automatic from the workflow registry): "
                         + ", ".join(MODEL_PRESETS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--reuse-staged", default="",
                    help="gate/promote an already polished bundle instead of re-running")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    use_diff = not a.no_diffusion
    # None -> the registry recipe decides; the mode default is the last resort
    denoise = a.denoise
    if a.layers:
        rep = polish_layers(a.id, Path(a.out_dir) if a.out_dir else None,
                            use_diffusion=use_diff, denoise=denoise, ckpt=a.ckpt or None,
                            seed=a.seed, mode=a.mode, diff_max_side=a.max_side,
                            model=a.model)
    elif a.inspect:
        rep = inspect_hair(a.id, Path(a.out_dir) if a.out_dir else None)
    elif a.stage or a.apply or a.audit:
        rep = polish_bundle(a.id, apply=a.apply, use_diffusion=use_diff,
                            denoise=denoise, ckpt=a.ckpt or None, seed=a.seed,
                            mode=a.mode, compare=a.compare, diff_max_side=a.max_side,
                            model=a.model, reuse_staged=a.reuse_staged or None)
    else:
        ap.error("pass --audit, --stage, --apply or --layers")
    if a.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if not rep.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())

