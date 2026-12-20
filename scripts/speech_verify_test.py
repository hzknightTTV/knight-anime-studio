"""Tests for numerical speech / mouth-aperture verification (no GPU)."""
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import speech_verify as sv  # noqa: E402


def track(n=30, peaks=(5, 15, 25)):
    a = np.zeros(n, np.float32)
    for p in peaks:
        a[p] = 1.0
    a = np.convolve(a, np.hanning(5), "same").astype(np.float32)
    return a


def voice_doc():
    A = track()
    I = np.roll(A, 3) * 0.6
    U = np.roll(A, 6) * 0.3
    E = np.roll(A, 9) * 0.8
    O = np.roll(A, 12) * 0.5
    open_ = np.maximum.reduce([A, I, U, E, O])
    return {"fps": 30, "text": "test", "tracks": {
        "open": open_.tolist(), "A": A.tolist(), "I": I.tolist(), "U": U.tolist(),
        "E": E.tolist(), "O": O.tolist(), "eyeOpen": [1.0] * len(A)}}


def test_aperture_pass_for_coherent_track():
    rep = sv.aperture_report(voice_doc())
    assert rep["available"] and rep["pass"], rep["flags"]
    assert rep["sync"]["vowel_max_corr"] > 0.9
    assert rep["open"]["peak_frame"] in (5, 15, 25)


def test_aperture_flags_flat_open():
    doc = voice_doc()
    doc["tracks"]["open"] = [0.0] * len(doc["tracks"]["A"])
    rep = sv.aperture_report(doc)
    assert not rep["pass"]
    assert "open_track_flat" in rep["flags"]
    assert "no_frame_reaches_0.5" in rep["flags"]


def test_viseme_matrix_counts_dominance():
    mats = sv.viseme_matrix(voice_doc())
    assert [m["viseme"] for m in mats] == ["A", "I", "U", "E", "O"]
    assert sum(m["dominant_frames"] for m in mats) == len(voice_doc()["tracks"]["A"])
    assert all(m["max"] <= 1.0 for m in mats)


def test_frame_aperture_measures_mouth_change():
    frames = []
    for i, r in enumerate((2, 10, 16)):
        f = np.full((240, 200, 3), 230, np.uint8)
        cv2 = __import__("cv2")
        cv2.ellipse(f, (100, 170), (8 + r, 2 + r // 2), 0, 0, 360, (40, 20, 20), -1)
        frames.append(f)
    rep = sv.frame_aperture(frames, open_track=np.array([0.0, 0.6, 1.0]))
    assert rep["available"]
    assert rep["region_change"][0] == 0.0
    assert rep["region_change"][2] > rep["region_change"][1] > 0
    assert rep["bbox"][2] > rep["bbox"][0]
    assert rep["track_corr_change"] > 0.8


def test_verify_character_reads_voice_file(tmp_path):
    p = tmp_path / "voice_test_en.json"
    p.write_text(json.dumps(voice_doc()), encoding="utf-8")
    rep = sv.verify_character("no_such_character", p, use_motion=False)
    assert rep["id"] == "no_such_character"
    assert rep["aperture"]["pass"]
    assert len(rep["viseme_matrix"]) == 5
    assert "frames" not in rep or not rep["frames"].get("available")
