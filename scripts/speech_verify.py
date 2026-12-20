"""Numerical speech-frame and mouth-aperture verification.

The stage drives the mouth from a viseme track (``open`` plus vowel weights).
This tool verifies that the track is actually animated and internally
consistent, builds the viseme comparison matrix, and - when captured stage
frames exist - compares the track's aperture envelope with the measured pixel
change in the mouth region of the real frames.

Checks:
  aperture      open track: peak, mean, std, zero frames, per-frame deltas
  sync          correlation / RMS between |open| and the summed vowel weights
  visemes       per-vowel max, mean, active frames, peak frame, dominance
  frames        measured mouth-region change per captured speech frame
                (temporal-variance bbox below the eyes, dark-pixel aperture)

Usage:
  python scripts/speech_verify.py --id knight_operator_v6
  python scripts/speech_verify.py --id knight_operator_v6 --voice forge-src/stage/voice_knight_operator_v6_en.json --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
LAB = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

OUT = LAB / "outputs" / "studio"
VOWELS = ("A", "I", "U", "E", "O")


def load_voice(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _track(doc: dict, name: str) -> np.ndarray:
    return np.asarray((doc.get("tracks") or {}).get(name) or [], np.float32)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def aperture_report(doc: dict, min_peak: float = 0.5) -> dict:
    """Numeric mouth-aperture verification of the viseme track."""
    op = _track(doc, "open")
    if len(op) == 0:
        return {"available": False, "reason": "no open track"}
    vowels = {v: _track(doc, v) for v in VOWELS}
    n = min([len(op)] + [len(v) for v in vowels.values() if len(v)])
    op = op[:n]
    stack = np.stack([v[:n] for v in vowels.values() if len(v)]) if n else np.zeros((1, 0))
    expected = stack.max(0) if n else np.zeros(0)
    corr = _pearson(op, expected)
    rms = float(np.sqrt(np.mean((op - expected) ** 2))) if n else 0.0
    deltas = np.abs(np.diff(op))
    fps = float(doc.get("fps") or 30)
    peak = int(np.argmax(op))
    flags = []
    if float(op.std()) < 0.02:
        flags.append("open_track_flat")
    if float(op.max()) < min_peak:
        flags.append(f"no_frame_reaches_{min_peak}")
    if corr < 0.5:
        flags.append("open_not_correlated_with_vowels")
    if rms > 0.5:
        flags.append("open_vowel_rms_high")
    if int((op <= 0.01).sum()) > 0.9 * n:
        flags.append("mouth_closed_for_most_frames")
    return {"available": True, "frames": int(n), "fps": fps,
            "duration_sec": round(n / fps, 2),
            "open": {"peak": round(float(op.max()), 3), "mean": round(float(op.mean()), 3),
                     "std": round(float(op.std()), 3),
                     "zero_frames": int((op <= 0.01).sum()),
                     "peak_frame": peak, "peak_time_sec": round(peak / fps, 2),
                     "max_delta": round(float(deltas.max()), 3) if len(deltas) else 0.0,
                     "mean_delta": round(float(deltas.mean()), 3) if len(deltas) else 0.0},
            "sync": {"vowel_max_corr": round(corr, 3), "vowel_max_rms": round(rms, 3)},
            "flags": flags, "pass": not flags}


def viseme_matrix(doc: dict, active: float = 0.2) -> list[dict]:
    """Per-vowel comparison matrix from the track (sparsity, peaks, dominance)."""
    mats = []
    tracks = {v: _track(doc, v) for v in VOWELS}
    n = min([len(v) for v in tracks.values() if len(v)] or [0])
    if n == 0:
        return mats
    stack = np.stack([tracks[v][:n] for v in VOWELS])
    total = np.maximum(stack.sum(0), 1e-6)
    for i, v in enumerate(VOWELS):
        t = tracks[v][:n]
        mats.append({"viseme": v, "max": round(float(t.max()), 3),
                     "mean": round(float(t.mean()), 3),
                     "active_frames": int((t > active).sum()),
                     "active_frac": round(float((t > active).mean()), 3),
                     "peak_frame": int(np.argmax(t)),
                     "dominant_frames": int((stack.argmax(0) == i).sum())})
    return mats


# ---------------------------------------------------------------- frame side
def _mouth_region(frames: list[np.ndarray]) -> tuple | None:
    """Temporal-variance bbox of the mouth from real captured frames.

    The mouth is the largest strongly animated blob in the lower half of the
    frame; eyes blink too, so the lower half is the discriminator.
    """
    if len(frames) < 3:
        return None
    small = [cv2.resize(f, (f.shape[1] // 2, f.shape[0] // 2)) for f in frames]
    stack = np.stack([f.astype(np.float32) for f in small])
    var = stack.std(0).mean(-1)
    var[:int(var.shape[0] * 0.35)] = 0  # ignore eyes/forehead
    var = cv2.GaussianBlur(var, (0, 0), 3)
    thr = max(4.0, float(np.percentile(var, 99.0)))
    m = (var >= thr).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if best is None or area > best[0]:
            best = (area, stats[i])
    if best is None:
        return None
    _, s = best
    pad = 6
    x0 = max(0, (s[cv2.CC_STAT_LEFT] - pad)) * 2
    y0 = max(0, (s[cv2.CC_STAT_TOP] - pad)) * 2
    x1 = min(small[0].shape[1], s[cv2.CC_STAT_LEFT] + s[cv2.CC_STAT_WIDTH] + pad) * 2
    y1 = min(small[0].shape[0], s[cv2.CC_STAT_TOP] + s[cv2.CC_STAT_HEIGHT] + pad) * 2
    return (x0, y0, x1, y1)


def frame_aperture(frames: list[np.ndarray], open_track: np.ndarray | None = None) -> dict:
    """Measured mouth-region change per captured frame vs the rig track."""
    if not frames:
        return {"available": False, "reason": "no captured frames"}
    box = _mouth_region(frames)
    if box is None:
        return {"available": False, "reason": "no animated mouth region found"}
    x0, y0, x1, y1 = box
    gray = [cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
    ref = gray[0]
    change = [float(np.abs(g - ref).mean()) for g in gray]
    dark = [float((g < 90).mean()) for g in gray]
    doc = {"available": True, "bbox": [int(x0), int(y0), int(x1), int(y1)],
           "frames": len(frames),
           "region_change": [round(v, 2) for v in change],
           "dark_frac": [round(v, 4) for v in dark],
           "change_range": [round(min(change), 2), round(max(change), 2)]}
    if open_track is not None and len(open_track) >= len(frames):
        idx = np.linspace(0, len(open_track) - 1, len(frames)).astype(int)
        doc["track_corr_change"] = round(_pearson(np.asarray(change), open_track[idx]), 3)
        doc["track_corr_dark"] = round(_pearson(np.asarray(dark), open_track[idx]), 3)
    return doc


def _motion_frames(cid: str, state: str = "speech") -> list[np.ndarray]:
    d = OUT / cid / "motion"
    if not d.exists():
        return []
    frames = []
    for p in sorted(d.glob(f"{state}_*")):
        arr = cv2.imread(str(p))
        if arr is not None:
            frames.append(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    return frames


def verify_character(cid: str, voice_path: Path | None = None,
                     use_motion: bool = True) -> dict:
    if voice_path is None:
        cands = sorted((LAB / "forge-src" / "stage").glob(f"voice_{cid}*_en.json"))
        if not cands:
            cands = sorted((LAB / "forge-src" / "stage").glob(f"voice_{cid}*.json"))
        voice_path = cands[0] if cands else None
    if voice_path is None or not Path(voice_path).exists():
        return {"error": f"no voice track for {cid}"}
    doc = load_voice(voice_path)
    rep = {"schema": "knight_speech_verify/1", "id": cid, "voice": str(voice_path),
           "text": doc.get("text"), "fps": doc.get("fps"), "duration": doc.get("duration"),
           "aperture": aperture_report(doc), "viseme_matrix": viseme_matrix(doc)}
    if use_motion:
        frames = _motion_frames(cid)
        rep["frames"] = frame_aperture(frames, _track(doc, "open"))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", required=True)
    ap.add_argument("--voice", default="")
    ap.add_argument("--motion-dir", default="")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rep = verify_character(a.id, Path(a.voice) if a.voice else None,
                           use_motion=not a.motion_dir)
    if a.write and not rep.get("error"):
        d = OUT / a.id / "speech"
        d.mkdir(parents=True, exist_ok=True)
        (d / "verify.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False),
                                      encoding="utf-8")
        rep["written"] = str(d / "verify.json")
    print(json.dumps(rep, indent=2, ensure_ascii=False) if a.json else
          f"[speech] {a.id}: pass={rep.get('aperture', {}).get('pass')} "
          f"peak={rep.get('aperture', {}).get('open', {}).get('peak')} "
          f"corr={rep.get('aperture', {}).get('sync', {}).get('vowel_max_corr')} "
          f"flags={rep.get('aperture', {}).get('flags')}")
    return 0 if not rep.get("error") else 2


if __name__ == "__main__":
    raise SystemExit(main())
