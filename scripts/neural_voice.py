"""Synthesize a speech line with Kokoro-82M ONNX - expressive, fully local.

Runs under knight-voice's venv (it owns the Kokoro model + voices):
  D:\\ChatGPT-Work\\KNIGHT-Ecosystem\\repos\\knight-voice\\.venv\\Scripts\\python.exe
  scripts\\neural_voice.py --text "..." --out line.wav [--voice af_heart] [--speed 1.0]

The resulting WAV feeds make_voice_track.py (formant visemes) exactly like SAPI,
so the stage lip-sync works unchanged - but the audio is a neural voice instead
of the robotic SAPI one.
"""
import argparse
from pathlib import Path

import soundfile as sf
from kokoro_onnx import Kokoro

KV = Path(r"D:\ChatGPT-Work\KNIGHT-Ecosystem\repos\knight-voice")
MODEL = KV / "data" / "models" / "kokoro" / "kokoro-v1.0.onnx"
VOICES = KV / "data" / "models" / "kokoro" / "voices-v1.0.bin"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lang", default="en-us")
    ap.add_argument("--list-voices", action="store_true")
    args = ap.parse_args()

    kokoro = Kokoro(str(MODEL), str(VOICES))
    if args.list_voices:
        try:
            print(sorted(kokoro.get_voices()))
        except Exception as e:  # older API
            print("voices API unavailable:", e)
        return
    samples, sr = kokoro.create(args.text, voice=args.voice, speed=args.speed, lang=args.lang)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), samples, sr)
    print(f"[neural-voice] {out} {len(samples)/sr:.2f}s sr={sr} voice={args.voice}")


if __name__ == "__main__":
    main()
