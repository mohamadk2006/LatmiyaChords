"""Check src/beats.py without a human listener.

Test 1 (synthetic, known answer): real latm hits cut from a drums stem are laid out at a
  known tempo with drift, timing jitter, ghost hits and noise. Scores tempo error and the
  share of true beats found within 70 ms.
Test 2 (real tracks, no known answer): share of pad/keyboard note starts (a stem the
  tracker never saw) that fall within 50 ms of a detected beat, against (a) what a random
  grid would give and (b) librosa's default tracker, which the project used before.

Usage: python src/verify_beats.py [--tracks 106]
"""
import argparse
import json
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beats as B

rng = np.random.default_rng(0)


def hits_from(stem_dir, n=6):
    y = librosa.load(next(Path(stem_dir).glob("drums.*")), sr=B.SR, offset=120, duration=120)[0]
    o = librosa.onset.onset_strength(y=y, sr=B.SR, hop_length=B.HOP)
    pk = librosa.onset.onset_detect(onset_envelope=o, sr=B.SR, hop_length=B.HOP, units="samples", delta=0.3)
    pk = sorted(pk, key=lambda s: -np.abs(y[s:s + 2000]).max())[:n]
    return [y[s:s + int(0.18 * B.SR)] * np.hanning(2 * int(0.18 * B.SR))[int(0.18 * B.SR):] for s in pk]


def synth(hits, bpm, pattern, drift=0.05, dur=180.0, jitter=0.012):
    """pattern: list of (position in beats within a bar, gain); bar length = pattern['beats']."""
    t, beats = 0.0, []
    while t < dur:                                   # tempo drifts slowly around bpm
        beats.append(t)
        t += 60.0 / (bpm * (1 + drift * np.sin(2 * np.pi * t / 70.0)))
    beats = np.array(beats)
    y = np.zeros(int((dur + 2) * B.SR))
    for bar in range(0, len(beats) - pattern["beats"], pattern["beats"]):
        for pos, gain in pattern["hits"]:
            i = bar + int(pos)
            when = beats[i] + (pos - int(pos)) * (beats[i + 1] - beats[i]) + rng.normal(0, jitter)
            h = hits[rng.integers(len(hits))] * gain * rng.uniform(0.7, 1.0)
            s = max(0, int(when * B.SR))
            y[s:s + len(h)] += h[:len(y) - s]
    return y + rng.normal(0, 0.01 * np.abs(y).max(), len(y)), beats


PATTERNS = {
    "4/4 every beat":      {"beats": 4, "hits": [(0, 1), (1, .7), (2, .9), (3, .7)]},
    "4/4 beats 1 and 3":   {"beats": 4, "hits": [(0, 1), (2, .9), (3.5, .4)]},
    "4/4 with off-beats":  {"beats": 4, "hits": [(0, 1), (1, .6), (1.5, .5), (2, .9), (3, .6), (3.5, .5)]},
    "6/8 (2 pulses of 3)": {"beats": 2, "hits": [(0, 1), (1 / 3, .4), (2 / 3, .5), (1, .9), (1 + 1 / 3, .4), (1 + 2 / 3, .5)]},
}


def ratio_name(est, true):
    for name, r in (("exact", 1), ("double", 2), ("half", .5), ("3:2", 1.5), ("2:3", 2 / 3), ("4:3", 4 / 3), ("3:4", .75)):
        if abs(est / true / r - 1) < 0.04:
            return name
    return "WRONG"


def test_synthetic(hits):
    print("TEST 1  synthetic drums with a known tempo (5% drift, 12 ms jitter)")
    counts = {}
    for pname, pat in PATTERNS.items():
        for bpm in (64, 72, 80, 88, 96, 104, 112, 120):
            y, true = synth(hits, bpm, pat)
            r = B.track(y)
            est = np.array(r["beats"])
            found = np.mean([np.abs(est - t).min() < 0.07 for t in true[2:-2]])
            kind = ratio_name(r["tempo"], bpm)
            counts[kind] = counts.get(kind, 0) + 1
            print(f"  {pname:20s} true {bpm:3d}  est {r['tempo']:6.1f}  {kind:6s}  true beats found {found:.0%}  reliable={B.reliable(r)}")
    print("  summary:", counts)


def near(onsets, grid, tol):
    if len(grid) < 2 or len(onsets) == 0:
        return np.nan
    i = np.clip(np.searchsorted(grid, onsets), 1, len(grid) - 1)
    return float(np.mean(np.minimum(np.abs(onsets - grid[i - 1]), np.abs(grid[i] - onsets)) < tol))


def pad_alignment(pad_on, beat_times, tol=0.05):
    """Share of pad/keyboard note starts within tol of a beat, and the chance level.
    The pads stem was never shown to the tracker, so this is an independent check."""
    on = pad_on[(pad_on > beat_times[0]) & (pad_on < beat_times[-1])]
    return near(on, beat_times, tol), min(1.0, 2 * tol / np.median(np.diff(beat_times)))


def test_real(n):
    print("\nTEST 2  real tracks: do the pad chords (a stem the tracker never saw) start on the detected beats?")
    rows = []
    for jf in sorted((B.ROOT / "data" / "beats").glob("*.json"))[:n]:
        d = B.STEMS / jf.stem
        if not d.exists():
            continue
        pads, drums = B.load_stem(d, "other"), B.load_stem(d, "drums")
        if np.sqrt(np.mean(pads ** 2)) < 0.004:          # no chord instruments in this track
            continue
        o = librosa.onset.onset_strength(y=pads, sr=B.SR, hop_length=B.HOP)
        on = librosa.onset.onset_detect(onset_envelope=o, sr=B.SR, hop_length=B.HOP, units="frames", delta=0.2)
        if len(on) < 80:
            continue
        strong = on[o[on] >= np.percentile(o[on], 50)] / B.FPS
        j = json.loads(jf.read_text())
        new, ch_new = pad_alignment(strong, np.array(j["beats"]))
        _, ob = librosa.beat.beat_track(y=drums, sr=B.SR, hop_length=512)   # the old method
        old, ch_old = pad_alignment(strong, librosa.frames_to_time(ob, sr=B.SR, hop_length=512))
        rows.append((jf.stem, j["tempo"], j["reliable"], new, ch_new, old, ch_old))
        print(f"  new {new:.0%} (chance {ch_new:.0%})  old {old:.0%} (chance {ch_old:.0%})  tempo {j['tempo']:5.1f} {'ok ' if j['reliable'] else 'LOW'} {jf.stem[:40]}", flush=True)
    a = np.array([[r[3], r[4], r[5], r[6]] for r in rows])
    rel = np.array([r[2] for r in rows])
    ln, lo = a[:, 0] / a[:, 1], a[:, 2] / a[:, 3]
    print(f"  {len(rows)} tracks with pads | new: median {np.nanmedian(a[:,0]):.0%} on the beat vs chance {np.nanmedian(a[:,1]):.0%}"
          f" | old: {np.nanmedian(a[:,2]):.0%} vs chance {np.nanmedian(a[:,3]):.0%}")
    print(f"  times better than chance: new median {np.nanmedian(ln):.2f}, old median {np.nanmedian(lo):.2f} | new beats old on {int(np.nansum(ln > lo))} of {len(rows)}")
    print(f"  tracks at least 2x chance: new {int(np.sum(ln >= 2))}, old {int(np.sum(lo >= 2))} | under 1.3x chance: new {int(np.sum(ln < 1.3))}, old {int(np.sum(lo < 1.3))}")
    print(f"  reliable-flag tracks: lift {np.nanmedian(ln[rel]):.2f} | flagged-LOW tracks: lift {np.nanmedian(ln[~rel]) if (~rel).any() else float('nan'):.2f}")
    print("  weakest:", [(r[0][:22], r[1], round(r[3] / r[4], 2)) for r in sorted(rows, key=lambda r: r[3] / r[4])[:10]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=106)
    ap.add_argument("--skip-synthetic", action="store_true")
    a = ap.parse_args()
    src = next(d for d in sorted(B.STEMS.iterdir()) if (d / "drums.mp3").exists())
    if not a.skip_synthetic:
        test_synthetic(hits_from(src))
    test_real(a.tracks)
