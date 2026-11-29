"""POP909 (Wang et al. 2020, 909 Chinese pop songs, melody + chord annotations) as pretraining data,
in exactly the input format of our model: per beat a 24-bin pitch-class histogram of the melody
(notes land on the semitone bins 0, 2, 4 ...; quarter-tone bins stay empty), the share of the beat
with a melody note ("voiced") and its loudness (velocity / song mean, times voiced, capped at 2).
Labels per beat = the annotated chord at the beat's middle (chord_midi.txt): maj, maj7, 7, maj6 ->
major; min, min7, min6, minmaj7 -> minor; sus, dim, aug -> root only; N -> no label.
Beats = beat_midi.txt. Melody = the MELODY track of <id>.mid.
Usage: python src/pop909.py -> data/pop909_tracks.pkl
"""
import pickle, sys
from pathlib import Path
import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

DIR = T.ROOT / "ext" / "pop909" / "POP909-Dataset" / "POP909"
OUT = T.ROOT / "data" / "pop909_tracks.pkl"
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MAJ = {"maj", "maj7", "7", "maj6"}
MIN = {"min", "min7", "min6", "minmaj7"}


def root_of(s):
    r = PC[s[0]] + s[1:].count("#") - s[1:].count("b")
    return r % 12


def track(d):
    i = d.name
    beats = np.array([float(l.split()[0]) for l in (d / "beat_midi.txt").read_text().split("\n") if l.strip()])
    chords = [l.split("\t") for l in (d / "chord_midi.txt").read_text().split("\n") if l.strip()]
    mel = next(x for x in pretty_midi.PrettyMIDI(str(d / f"{i}.mid")).instruments if x.name.upper() == "MELODY")
    B = len(beats); ends = np.append(beats[1:], beats[-1] + np.median(np.diff(beats)))
    h = np.zeros((B, 24), np.float32); voiced = np.zeros(B, np.float32); vel = np.zeros(B, np.float32)
    mv = np.mean([n.velocity for n in mel.notes]) if mel.notes else 1.0
    for n in mel.notes:
        for b in range(np.searchsorted(ends, n.start, "right"), min(B, np.searchsorted(beats, n.end, "left"))):
            ov = min(n.end, ends[b]) - max(n.start, beats[b])
            if ov > 0:
                h[b, (n.pitch % 12) * 2] += ov
                voiced[b] += ov / (ends[b] - beats[b]); vel[b] += ov * n.velocity
    s = h.sum(1)
    lvl = np.where(s > 0, vel / np.maximum(s, 1e-9) / mv, 0) * np.minimum(voiced, 1)
    h = h / (s[:, None] + 1e-6)
    root = np.full(B, -1); qual = np.full(B, 2)
    mids = (beats + ends) / 2
    for a, b, lab in chords:
        a, b = float(a), float(b)
        if lab == "N":
            continue
        rs, q = lab.split(":")
        q = q.split("(")[0].split("/")[0]
        m = (mids >= a) & (mids < b)
        root[m] = root_of(rs); qual[m] = 0 if q in MAJ else 1 if q in MIN else 2
    ok = root >= 0
    x = np.concatenate([h, np.minimum(voiced, 1)[:, None], np.minimum(lvl, 2)[:, None]], 1).astype(np.float32)
    return {"name": f"pop909_{i}", "x": x, "xin": x, "root": root, "qual": qual, "ok_root": ok, "ok_chord": ok & (qual < 2), "reciter": "pop909"}


def main():
    ts = []
    for d in sorted(p for p in DIR.iterdir() if p.is_dir()):
        try:
            ts.append(track(d))
        except Exception as e:
            print("skip", d.name, e)
    OUT.write_bytes(pickle.dumps(ts))
    nb = sum(len(t["root"]) for t in ts); nc = sum(t["ok_chord"].sum() for t in ts)
    print(f"{len(ts)} songs, {nb} beats, {nc} labelled maj/min beats ({nc / nb:.0%}), voiced {np.mean([t['x'][:, 24].mean() for t in ts]):.0%}")


if __name__ == "__main__":
    main()
