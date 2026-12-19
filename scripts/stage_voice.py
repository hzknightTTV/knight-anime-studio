"""Give a stage character a locally generated voice + lip-sync track.

Chain (fully local, no hosted TTS):
  Kokoro-82M neural TTS (knight-voice's local model) or Windows SAPI -> WAV
  -> make_voice_track.py (RMS + LPC formants -> open/A/I/U/E/O + acting tracks)
  -> forge-src/stage/voice_<id>.json + the wav
  -> stage manifest entry gets voiceId/voiceZh/voiceEn so the stage plays it.

Usage:
  python scripts/stage_voice.py --id knight_operator --lang en \
      --text "KNIGHT Operator online." [--tts kokoro|sapi] [--voice af_heart]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
STAGE = LAB / "forge-src" / "stage"
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"
KV_PY = Path(r"D:\ChatGPT-Work\KNIGHT-Ecosystem\repos\knight-voice\.venv\Scripts\python.exe")


def sapi_tts(text: str, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SetOutputToWaveFile('{out_wav}'); "
        f"$s.Speak('{text.replace(chr(39), chr(39) * 2)}'); "
        "$s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def kokoro_tts(text: str, out_wav: Path, voice: str, speed: float) -> None:
    if not KV_PY.exists():
        sys.exit("[stage-voice] knight-voice venv not found for Kokoro TTS")
    subprocess.run([str(KV_PY), str(LAB / "scripts" / "neural_voice.py"),
                    "--text", text, "--out", str(out_wav), "--voice", voice,
                    "--speed", str(speed)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    ap.add_argument("--tts", default="kokoro", choices=["kokoro", "sapi"])
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.05)
    args = ap.parse_args()

    suffix = "" if args.lang == "zh" else "_en"
    wav = STAGE / f"voice_{args.id}{suffix}.wav"
    jsonp = STAGE / f"voice_{args.id}{suffix}.json"
    if args.tts == "kokoro":
        kokoro_tts(args.text, wav, args.voice, args.speed)
    else:
        sapi_tts(args.text, wav)
    print(f"[stage-voice] tts({args.tts}) -> {wav}", flush=True)
    rc = subprocess.call([str(VENV_PY), str(LAB / "scripts" / "make_voice_track.py"),
                          "--audio", str(wav), "--char-id", args.id,
                          "--out-json", str(jsonp), "--out-audio", str(wav),
                          "--text", args.text,
                          "--voice", f"{args.id} - {args.tts} {args.voice}"])
    if rc != 0:
        sys.exit(f"[stage-voice] track failed rc={rc}")

    manifest_p = STAGE / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    key = "voiceZh" if args.lang == "zh" else "voiceEn"
    for entry in manifest:
        if entry.get("id") == args.id:
            entry["voiceId"] = args.id
            entry[key] = True
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[stage-voice] installed {jsonp.name} + manifest entry updated")


if __name__ == "__main__":
    main()
