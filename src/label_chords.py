"""Chord labels per beat from Demucs stems (pads = "other" stem, plus the bass stem).

Replaces the quick detector in analyze_stems.py, which only knew major/minor, labelled
half-bars independently and ignored the bass.

  vocabulary : maj, min, sus2, sus4, 5 (power chord), N (no chord), on all 12 roots
  evidence   : beat-synchronous chroma of the pads stem against chord templates,
               plus the bass stem's strongest note as a vote for the root
               (sus2 on C and sus4 on G are the same three notes: only the bass can tell)
  smoothing  : Viterbi over beats, so a chord needs real evidence to change

Usage: python src/label_chords.py data/stems/htdemucs/<track> [...]   # prints a summary
       python src/label_chords.py --all [--jobs 4]                    # -> data/labels/<track>.csv
Needs data/beats/<track>.json (src/beats.py --all).
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STEMS = ROOT / "data" / "stems" / "htdemucs"
BEATS = ROOT / "data" / "beats"
OUT = ROOT / "data" / "labels"
SR, HOP = 22050, 512
PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUALS = {"": (0, 4, 7), "m": (0, 3, 7), "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7)}

# Tuned on the dev half of the synthetic benchmark (src/synth_benchmark.py), nothing else.
PARAMS = {"repeat": {"win": 16, "top": 2, "min_sim": 0.5},   # tuned on the dev half of data/synth_rep
          "bass_weight": 0.25, "change_penalty": 0.3, "bias": {"": 0.0, "m": 0.0, "sus2": -0.03, "sus4": -0.03, "5": -0.05},
          "n_threshold": 0.08}

CHORDS = [(r, q) for r in range(12) for q in QUALS]
NAMES = [PCS[r] + q for r, q in CHORDS] + ["N"]


def templates():
    T = np.zeros((len(CHORDS), 12))
    for i, (r, q) in enumerate(CHORDS):
        T[i, [(r + k) % 12 for k in QUALS[q]]] = 1
    return T / np.linalg.norm(T, axis=1, keepdims=True)


def load_stem(d, name):
    for ext in (".wav", ".mp3", ".flac"):
        p = Path(d) / f"{name}{ext}"
        if p.exists():
            return librosa.load(p, sr=SR)[0]
    raise FileNotFoundError(f"{d}/{name}.*")


def beat_sync(feat, bounds, agg=np.median):
    """One column per interval [bounds[i], bounds[i+1])."""
    return np.stack([agg(feat[:, a:b], axis=1) for a, b in zip(bounds[:-1], bounds[1:])], axis=1)


def features(pads, bass, beat_times):
    """Per-beat pads chroma (12 x B), bass chroma (12 x B), pads level (B), bass level (B),
    and the start time of every column. Column 0 runs from 0 s to the first beat."""
    cp = librosa.feature.chroma_cqt(y=pads, sr=SR, hop_length=HOP, bins_per_octave=36,
                                    fmin=librosa.note_to_hz("C2"), n_octaves=5)
    cb = librosa.feature.chroma_cqt(y=bass, sr=SR, hop_length=HOP, bins_per_octave=36,
                                    fmin=librosa.note_to_hz("C1"), n_octaves=3)
    ep = librosa.feature.rms(y=pads, hop_length=HOP)
    eb = librosa.feature.rms(y=bass, hop_length=HOP)
    n = min(cp.shape[1], cb.shape[1], ep.shape[1], eb.shape[1])
    fr = librosa.time_to_frames(np.asarray(beat_times), sr=SR, hop_length=HOP)
    fr = np.unique(fr[(fr > 0) & (fr < n - 1)])
    bounds = np.concatenate([[0], fr, [n]])
    starts = librosa.frames_to_time(bounds[:-1], sr=SR, hop_length=HOP)
    return (beat_sync(cp[:, :n], bounds), beat_sync(cb[:, :n], bounds),
            beat_sync(ep[:, :n], bounds, np.mean)[0], beat_sync(eb[:, :n], bounds, np.mean)[0], starts)


def repeat_smooth(P, Bc, win=8, top=4, min_sim=0.5):
    """Clean the chroma using the repetition inside the track.

    Latmiyat loop the same progression many times. For every beat we look for the other places
    in the track whose surrounding `win` beats of pads chroma look the same, and average the
    chroma over those repeats. Separation noise differs from repeat to repeat (the voice sings
    different words), the chord does not, so the average keeps the chord and drops the noise.
    """
    B = P.shape[1]
    if B < 4 * win:
        return P, Bc
    X = P - P.mean(0, keepdims=True)                         # centred, so unrelated beats score near 0
    X = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-9)
    pad = np.pad(X, ((0, 0), (win // 2, win - win // 2 - 1)), mode="edge")
    W = np.stack([pad[:, i:i + B] for i in range(win)], 0).reshape(12 * win, B).T      # (B, 12*win)
    W = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-9)
    S = W @ W.T
    idx = np.arange(B)
    S[np.abs(idx[:, None] - idx[None, :]) < win] = -1          # not the beat itself or its neighbours
    nb = np.argpartition(-S, top, axis=1)[:, :top]
    w = np.take_along_axis(S, nb, 1)
    w = np.where(w >= min_sim, w, 0.0)
    Pn = P + np.einsum("bt,cbt->cb", w, P[:, nb])
    Bn = Bc + np.einsum("bt,cbt->cb", w, Bc[:, nb])
    return Pn / (1 + w.sum(1)), Bn / (1 + w.sum(1))


def decode(P, Bc, ep, eb, params=PARAMS, return_scores=False):
    """Viterbi over beats. Returns label index per beat and a confidence per beat
    (and, with return_scores, the per-beat chord scores the Viterbi ran on)."""
    if params.get("repeat"):
        P, Bc = repeat_smooth(P, Bc, **params["repeat"])
    T = templates()
    X = P / (np.linalg.norm(P, axis=0, keepdims=True) + 1e-9)
    S = T @ X                                              # cosine score, chords x beats
    S += np.array([params["bias"][q] for _, q in CHORDS])[:, None]
    bass_on = eb > 0.15 * (np.percentile(eb, 90) + 1e-9)
    if np.percentile(eb, 90) > 0.2 * np.percentile(ep, 90):  # track really has a bass part
        Bn = Bc / (Bc.max(0, keepdims=True) + 1e-9)
        roots = np.array([r for r, _ in CHORDS])
        S += params["bass_weight"] * Bn[roots, :] * bass_on[None, :]
    silent = ep < params["n_threshold"] * (np.percentile(ep, 90) + 1e-9)
    S[:, silent] = 0.0                    # no evidence: Viterbi holds the last chord (decaying keys)
    long_gap = np.zeros(len(ep), dtype=bool)   # ...but 8+ silent beats in a row really is "no chord"
    run = 0
    for i, q in enumerate(np.append(silent, False)):
        if q:
            run += 1
        else:
            if run >= 8:
                long_gap[i - run:i] = True
            run = 0
    n_row = np.where(long_gap, 2.0, -1.0)[None, :]
    E = np.vstack([S, n_row])
    K, B = E.shape
    pen = params["change_penalty"]
    D = E[:, 0].copy()
    back = np.zeros((B, K), dtype=int)
    for b in range(1, B):
        best = int(D.argmax())
        stay = D
        move = D[best] - pen
        back[b] = np.where(stay >= move, np.arange(K), best)
        D = np.maximum(stay, move) + E[:, b]
    path = [int(D.argmax())]
    for b in range(B - 1, 0, -1):
        path.append(int(back[b, path[-1]]))
    path = np.array(path[::-1])
    # confidence: margin of the chosen chord over the best chord with a different root
    conf = np.zeros(B)
    for b in range(B):
        k = path[b]
        if k == K - 1:
            conf[b] = 1.0
            continue
        other = [i for i, (r, _) in enumerate(CHORDS) if r != CHORDS[k][0]]
        conf[b] = E[k, b] - E[other, b].max()
    if return_scores:
        return path, conf, E
    return path, conf


def label(stem_dir, beat_times, params=PARAMS):
    pads, bass = load_stem(stem_dir, "other"), load_stem(stem_dir, "bass")
    P, Bc, ep, eb, starts = features(pads, bass, beat_times)
    path, conf = decode(P, Bc, ep, eb, params)
    n = len(path)
    rows = []
    for i in range(n):
        k = path[i]
        root, qual = (CHORDS[k] if k < len(CHORDS) else (-1, "N"))
        bass_pc = int(Bc[:, i].argmax()) if eb[i] > 0.15 * (np.percentile(eb, 90) + 1e-9) else -1
        rows.append({"beat": i, "time": round(float(starts[i]), 3), "chord": NAMES[k], "root": root,
                     "quality": qual if qual else "maj", "confidence": round(float(conf[i]), 3),
                     "bass": PCS[bass_pc] if bass_pc >= 0 else ""})
    return rows


def summarise(rows):
    played = [r for r in rows if r["chord"] != "N"]
    if not played:
        return {"n_beats": len(rows), "chords": "", "mean_confidence": 0.0, "n_share": 1.0}
    names = [r["chord"] for r in played]
    top = sorted(set(names), key=lambda c: -names.count(c))[:6]
    changes = sum(a["chord"] != b["chord"] for a, b in zip(rows, rows[1:]))
    return {"n_beats": len(rows), "n_share": round(1 - len(played) / len(rows), 2),
            "mean_confidence": round(float(np.mean([r["confidence"] for r in played])), 3),
            "beats_per_chord": round(len(rows) / (changes + 1), 1),
            "chords": " ".join(f"{c}:{names.count(c) / len(names):.0%}" for c in top)}


def run_dir(d, skip_done=False):
    d = Path(d)
    bj = BEATS / (d.name + ".json")
    if not bj.exists():
        return d.name, None
    if skip_done and (OUT / (d.name + ".csv")).exists():
        return d.name, "skip"
    try:
        rows = label(d, json.loads(bj.read_text())["beats"])
    except Exception as e:   # 28 Nov: one unreadable stem used to abort the whole run; log it and go on
        with (ROOT / "data" / "label_errors.txt").open("a", encoding="utf-8") as f:
            f.write(f"{d.name}\t{type(e).__name__}: {e}\n")
        return d.name, None
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (d.name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d.name, summarise(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--new-only", action="store_true", help="skip tracks that already have labels")
    a = ap.parse_args()
    dirs = sorted(d for d in STEMS.iterdir() if (d / "other.mp3").exists()) if a.all else [Path(x) for x in a.dirs]
    with ProcessPoolExecutor(a.jobs) as ex:
        for name, s in ex.map(run_dir, dirs, [a.new_only] * len(dirs)):
            print(name[:40], s, flush=True)
    print("LABELS_DONE")
