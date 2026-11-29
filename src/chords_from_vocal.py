"""Baseline: predict chords from a vocal stem alone (no training data).

Pipeline
  1. pYIN pitch tracking on the vocal.
  2. Quarter-tone aware pitch-class histogram (a note 50 cents off is split
     between the two neighbouring semitones).
  3. Key estimate (Krumhansl-Schmuckler profiles) -> candidate diatonic chords.
  4. Per-beat emission score: how well the sung notes in that beat fit each chord.
  5. Viterbi smoothing (chords tend to last several beats).
  6. Writes a MIDI file with the chords and returns per-beat labels.

Usage:
  python chords_from_vocal.py vocal.wav --bpm 90 --first-beat 0.16 [--out chords.mid]
"""
import argparse

import librosa
import numpy as np
import pretty_midi

PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJ_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
QUAL = {"": (0, 4, 7), "m": (0, 3, 7)}


def pitch_track(y, sr, hop):
    f0, voiced, prob = librosa.pyin(y, fmin=70, fmax=1000, sr=sr, hop_length=hop, frame_length=2048)
    ok = voiced & ~np.isnan(f0)
    midi = np.where(ok, librosa.hz_to_midi(np.nan_to_num(f0, nan=100.0)), np.nan)
    return midi, ok, np.nan_to_num(prob)


def pc_hist(midi, weights):
    """Soft 12-bin histogram: each frame split between the two nearest semitones."""
    h = np.zeros(12)
    m = midi[~np.isnan(midi)]
    w = weights[~np.isnan(midi)]
    lo = np.floor(m).astype(int)
    frac = m - lo
    np.add.at(h, lo % 12, w * (1 - frac))
    np.add.at(h, (lo + 1) % 12, w * frac)
    return h


def estimate_key(h):
    best = None
    for r in range(12):
        for name, prof in (("", MAJ_PROFILE), ("m", MIN_PROFILE)):
            c = np.corrcoef(h, np.roll(prof, r))[0, 1]
            if best is None or c > best[0]:
                best = (c, r, name)
    return best[1], best[2]


def candidate_chords(root, mode):
    if mode == "m":  # natural minor + major V (harmonic minor)
        degs = [(0, "m"), (3, ""), (5, "m"), (7, "m"), (7, ""), (8, ""), (10, "")]
    else:
        degs = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m")]
    return [((root + d) % 12, q) for d, q in degs]


def chord_name(c):
    return PCS[c[0]] + c[1]


def diatonic_seventh(r, key_root, key_mode):
    scale = [0, 2, 3, 5, 7, 8, 10] if key_mode == "m" else [0, 2, 4, 5, 7, 9, 11]
    pcs = [(key_root + d) % 12 for d in scale]
    for iv in (10, 11):  # minor or major 7th, whichever is in the key
        if (r + iv) % 12 in pcs:
            return (r + iv) % 12
    return None


def emission(h, chords, key=None, sevenths=False):
    s = []
    tot = h.sum()
    for r, q in chords:
        tones = [(r + i) % 12 for i in QUAL[q]]
        w = [1.0, 0.8, 0.8]
        if sevenths and key is not None:
            sev = diatonic_seventh(r, *key)
            if sev is not None:
                tones.append(sev)
                w.append(0.6)
        w = np.array(w)
        fit = sum(h[t] * wi for t, wi in zip(tones, w))
        miss = tot - sum(h[t] for t in tones)
        s.append(fit - 0.5 * miss)
    s = np.array(s)
    if tot <= 0:
        return np.zeros(len(chords))
    return s / (tot + 1e-9)


def viterbi(E, stay=0.8, tonic_bonus=0.15, temp=0.15):
    n, k = E.shape
    logp = E / temp
    logp[:, 0] += tonic_bonus / temp  # slight preference for the tonic chord
    T = np.full((k, k), np.log((1 - stay) / (k - 1)))
    np.fill_diagonal(T, np.log(stay))
    D = np.zeros((n, k)); B = np.zeros((n, k), int)
    D[0] = logp[0]
    for t in range(1, n):
        M = D[t - 1][:, None] + T
        B[t] = M.argmax(0)
        D[t] = M.max(0) + logp[t]
    path = [int(D[-1].argmax())]
    for t in range(n - 1, 0, -1):
        path.append(B[t, path[-1]])
    return path[::-1]


def predict(vocal_path, bpm, first_beat, context=0.5, sr=22050, hop=256, key=None, sevenths=False):
    y, _ = librosa.load(vocal_path, sr=sr, mono=True)
    midi, ok, prob = pitch_track(y, sr, hop)
    t = librosa.frames_to_time(np.arange(len(midi)), sr=sr, hop_length=hop)
    if key is None:
        key_root, key_mode = estimate_key(pc_hist(midi, prob))
    else:  # e.g. "C#m" or "E"
        key_mode = "m" if key.endswith("m") else ""
        key_root = PCS.index(key.rstrip("m").replace("G#", "Ab").replace("D#", "Eb").replace("A#", "Bb"))
    chords = candidate_chords(key_root, key_mode)
    beat = 60.0 / bpm
    starts = np.arange(first_beat, len(y) / sr - beat / 2, beat)
    E = []
    for s in starts:
        sel = (t >= s - context * beat) & (t < s + beat + context * beat)
        E.append(emission(pc_hist(midi[sel], prob[sel]), chords, (key_root, key_mode), sevenths))
    path = viterbi(np.array(E))
    labels = [chord_name(chords[i]) for i in path]
    return PCS[key_root] + key_mode, starts, labels, chords, path


def write_midi(starts, path, chords, bpm, out):
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    pad = pretty_midi.Instrument(program=89, name="chords")
    bass = pretty_midi.Instrument(program=33, name="bass")
    beat = 60.0 / bpm
    i = 0
    while i < len(path):
        j = i
        while j + 1 < len(path) and path[j + 1] == path[i]:
            j += 1
        r, q = chords[path[i]]
        s, e = starts[i], starts[j] + beat
        for iv in QUAL[q]:
            pad.notes.append(pretty_midi.Note(80, 48 + (r + iv - 48) % 12 + 12 * ((r + iv) % 12 < 4), s, e))
        bass.notes.append(pretty_midi.Note(90, 36 + r, s, e))
        i = j + 1
    pm.instruments += [pad, bass]
    pm.write(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("vocal")
    ap.add_argument("--bpm", type=float, required=True)
    ap.add_argument("--first-beat", type=float, default=0.0, help="time (s) of the first beat in the file")
    ap.add_argument("--out", default="predicted_chords.mid")
    ap.add_argument("--key", help="force the key, e.g. C#m (default: estimate from the vocal)")
    ap.add_argument("--sevenths", action="store_true", help="let chord sevenths count as chord tones")
    a = ap.parse_args()
    key, starts, labels, chords, path = predict(a.vocal, a.bpm, a.first_beat, key=a.key, sevenths=a.sevenths)
    print("Estimated key:", key, "| candidates:", ", ".join(chord_name(c) for c in chords))
    print(" ".join(labels))
    write_midi(starts, path, chords, a.bpm, a.out)
    print("MIDI written:", a.out)
