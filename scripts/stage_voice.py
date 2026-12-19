"""Give a stage character a locally generated voice + lip-sync track.

Chain (fully local, no hosted TTS):
  Windows SAPI TTS (PowerShell System.Speech) -> WAV
  -> make_voice_track.py (RMS + LPC formants -> open/A/I/U/E/O + blink track)
  -> forge-src/stage/voice_<id>.json + voice_<id>.wav
  -> stage manifest entry gets voiceId/voiceZh so the stage's 配音 button plays it.

Usage:
  python scripts/stage_voice.py --id knight_operator --text "Hello, I am KNIGHT."
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent.parent
FORGE = LAB / "forge-src"
STAGE = FORGE / "stage"
VENV_PY = LAB / "env-seethrough" / "Scripts" / "python.exe"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    args = ap.parse_args()

    suffix = "" if args.lang == "zh" else "_en"
    wav = STAGE / f"voice_{args.id}{suffix}.wav"
    jsonp = STAGE / f"voice_{args.id}{suffix}.json"
    sapi_tts(args.text, wav)
    print(f"[stage-voice] tts -> {wav}", flush=True)
    rc = subprocess.call([str(VENV_PY), str(LAB / "scripts" / "make_voice_track.py"),
                          "--audio", str(wav), "--char-id", args.id,
                          "--out-json", str(jsonp), "--out-audio", str(wav),
                          "--text", args.text])
    if rc != 0:
        sys.exit(f"[stage-voice] track failed rc={rc}")

    manifest_p = STAGE / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    for entry in manifest:
        if entry.get("id") == args.id:
            entry["voiceId"] = args.id
            entry["voiceZh" if args.lang == "zh" else "voiceEn"] = True
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[stage-voice] installed {jsonp.name} + manifest entry updated")


if __name__ == "__main__":
    main()
