"""Generate a stage voice track (visemes + eye blinks) from any audio, fully locally.

The Forge stage plays `voice_<id>.json` (per-frame `open`, `A`,`I`,`U`,`E`,`O`,
`eyeOpen` at a fixed fps, plus the audio path). Hosted TTS/viseme generation is
excluded in this lab, so this tool derives the tracks from the waveform itself:

  - RMS envelope -> mouth `open`
  - LPC formants F1/F2 per frame -> vowel weights A/I/U/E/O (Gaussian distance
    to canonical anime-vowel formant targets)
  - scheduled blinks -> `eyeOpen` (the stage's own blinking is randomized; a
    baked track keeps demo captures deterministic)

Usage:
  python scripts/make_voice_track.py --audio voice.mp3 --char-id knight_operator \
    --out-json forge-src/stage/voice_knight_operator.json --out-audio forge-src/stage/voice_knight_operator.mp3
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

FPS = 30
VOWELS = {
    # canonical F1/F2 (Hz) for a sung/spoken anime vowel
    "A": (800.0, 1200.0),
    "I": (300.0, 2300.0),
    "U": (350.0, 600.0),
    "E": (500.0, 1800.0),
    "O": (500.0, 900.0),
}


def decode_to_wav(src: Path, dst: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
        check=True,
    )


def lpc_formants(frame: np.ndarray, sr: int, order: int = 12):
    """Return (F1, F2) in Hz via LPC root analysis, or None."""
    frame = frame * np.hamming(len(frame))
    frame = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])  # pre-emphasis
    r = np.correlate(frame, frame, "full")[len(frame) - 1:]
    if r[0] <= 0:
        return None
    r = r / r[0]
    r[0] += 1e-9
    a = np.array([1.0])
    err = r[0]
    for _ in range(order):
        k = -(r[len(a)] + np.dot(a[1:], r[1:len(a)][::-1])) / err if len(a) > 1 else -r[1] / err
        a_new = np.append(a, 0.0)
        a_new[1:] += k * a[::-1]
        a = a_new
        err *= (1 - k * k)
        if err <= 0:
            break
    roots = np.roots(a)
    roots = roots[np.imag(roots) >= 0]
    freqs = sorted(np.angle(roots) / (2 * np.pi) * sr)
    formants = [f for f in freqs if 90 < f < sr / 2 - 100]
    if len(formants) < 2:
        return None
    return formants[0], formants[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--char-id", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-audio", default="", help="copy audio next to the stage json")
    ap.add_argument("--text", default="")
    ap.add_argument("--voice", default="local formant analysis")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="knight_voice_")) / "in.wav"
    decode_to_wav(Path(args.audio), tmp)
    sr, data = wavfile.read(tmp)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if data.max() > 1.5:  # int16-scaled
        data /= 32768.0

    hop = sr // FPS
    win = hop * 2
    n_frames = max(1, len(data) // hop)
    open_track, vtrack = [], {k: [] for k in VOWELS}

    rms_all = []
    feats = []
    for i in range(n_frames):
        seg = data[i * hop: i * hop + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        rms_all.append(rms)
        feats.append(lpc_formants(seg, sr) if rms > 1e-3 else None)

    rms_all = np.array(rms_all)
    peak = np.percentile(rms_all[rms_all > 0], 95) if np.any(rms_all > 0) else 1.0
    gate = peak * 0.08
    for i in range(n_frames):
        r = rms_all[i]
        if r < gate or feats[i] is None:
            open_track.append(0.0)
            for k in vtrack:
                vtrack[k].append(0.0)
            continue
        f1, f2 = feats[i]
        w = {}
        for k, (t1, t2) in VOWELS.items():
            d = ((f1 - t1) / 350.0) ** 2 + ((f2 - t2) / 500.0) ** 2
            w[k] = float(np.exp(-0.5 * d))
        mx = max(w.values()) or 1.0
        open_v = float(np.clip(r / peak, 0.0, 1.0)) ** 0.8
        open_track.append(round(open_v, 3))
        for k in vtrack:
            vtrack[k].append(round(w[k] / mx * open_v, 3))

    # light smoothing so the mouth does not jitter between frames
    def smooth(x, k=3):
        x = np.array(x, np.float32)
        ker = np.hanning(k * 2 + 1)
        ker /= ker.sum()
        return np.convolve(x, ker, mode="same").round(3).tolist()

    open_track = smooth(open_track)
    for k in vtrack:
        vtrack[k] = smooth(vtrack[k])

    # deterministic blinks every ~3.4s
    eye = [1.0] * n_frames
    period = int(3.4 * FPS)
    for start in range(FPS * 2, n_frames - 6, period):
        for j, v in enumerate((0.5, 0.0, 0.0, 0.5)):
            eye[start + j] = v

    # derived acting channels the Forge stage samples (see stage_app.js stepDirector)
    def clamp01(x):
        return max(0.0, min(1.0, x))

    tr = {k: np.array(v) for k, v in vtrack.items()}
    op = np.array(open_track)
    derived = {
        "jaw": op * 0.85,
        "form": np.clip(tr["A"] * 0.6 + tr["O"] * 0.3 - tr["I"] * 0.45 - tr["U"] * 0.3, -0.35, 0.35),
        "funnel": tr["U"] * 0.55,
        "pucker": tr["U"] * 0.40 + tr["O"] * 0.22,
        "press": np.zeros_like(op),
        "nodY": op * 0.08,
        "tiltZ": np.sin(np.arange(len(op)) / FPS * 1.7) * op * 0.12,
        "yawX": np.sin(np.arange(len(op)) / FPS * 0.9) * op * 0.10,
        "browY": op * 0.10,
        "browForm": np.clip(tr["A"] * 0.25 - tr["I"] * 0.15, -0.2, 0.2),
        "squint": op * 0.08,
        "smile": np.clip(tr["A"] * 0.20 + tr["E"] * 0.10, 0, 0.3),
    }
    tracks = {"open": open_track, "eyeOpen": eye, **vtrack}
    for k, v in derived.items():
        tracks[k] = [round(float(x), 3) for x in v]

    doc = {
        "char_id": args.char_id,
        "text": args.text,
        "voice": args.voice,
        "audio": ("./" + Path(args.out_audio).name) if args.out_audio else f"./voice_{args.char_id}.mp3",
        "tts_engine": "local-formant-analysis",
        "fps": FPS,
        "lead_in": 0,
        "duration": round(n_frames / FPS, 2),
        "n_frames": n_frames,
        "emotions": [],
        "tracks": tracks,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    if args.out_audio and Path(args.out_audio).resolve() != Path(args.audio).resolve():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", args.audio, "-b:a", "160k", args.out_audio], check=True)
    print(f"[voice-track] {out} frames={n_frames} duration={doc['duration']}s")


if __name__ == "__main__":
    main()
