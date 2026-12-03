"""Make demo/example_vocal.wav: a synthetic "sung" line over a known chord progression, so the demo can be checked
against a right answer without copyrighted recordings.

A voice-like tone (fundamental + harmonics, 5.5 Hz vibrato, soft attack) sings the chord tones of each bar on the
beats (root, third, fifth, third), 90 bpm, 4/4, 16 bars, A minor with the major V (E) as in much Arabic music.
The true chords go to demo/example_chords.json. Usage: python demo/make_example.py
"""
import json
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
SR, BPM = 22050, 90
PROG = ["Am", "Am", "Dm", "Dm", "G", "G", "C", "C", "F", "F", "E", "E", "Am", "Am", "E", "Am"]
PCS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def tones(ch):
    root = PCS.index(ch.rstrip("m"))
    third = 3 if ch.endswith("m") else 4
    return [root, root + third, root + 7, root + third]          # sung on beats 1-4


def note(midi, dur, rng):
    t = np.arange(int(dur * SR)) / SR
    f = 440.0 * 2 ** ((midi - 69) / 12) * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t + rng.uniform(0, 6)))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum(a * np.sin(k * ph) for k, a in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)))
    env = np.minimum(1, t / 0.04) * np.minimum(1, (dur - t) / 0.08)
    return 0.2 * y * env


def main():
    rng = np.random.default_rng(0)
    beat = 60.0 / BPM
    out = []
    for ch in PROG:
        for pc in tones(ch):
            out.append(note(57 + (pc - 9) % 12, beat, rng))       # A3..G#4, a male reciter's range
    y = np.concatenate(out)
    y = y + 0.003 * rng.standard_normal(len(y))                   # a little room noise
    sf.write(HERE / "example_vocal.wav", y.astype(np.float32), SR, subtype="PCM_16")
    (HERE / "example_chords.json").write_text(json.dumps({"bpm": BPM, "beats_per_bar": 4, "first_beat_s": 0.0,
                                                           "chords": PROG}, indent=1), encoding="utf-8")
    print(f"-> demo/example_vocal.wav ({len(y) / SR:.1f} s), demo/example_chords.json ({len(PROG)} bars)")


if __name__ == "__main__":
    main()
