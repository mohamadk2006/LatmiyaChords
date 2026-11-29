"""Beat tracking for latmiyat, on the Demucs drums stem.

Librosa's default tracker on these tracks jumps between 49 and 287 BPM. This one:
  1. builds an onset envelope from the drums stem (the latm / percussion),
  2. scores every tempo inside 60-125 BPM in 20 s windows, from the envelope's
     autocorrelation at 1x..4x the beat period (a tempo only wins if its bars line up),
  3. picks a smooth tempo path over time (drift allowed, sudden 1.5x / 2x jumps not),
  4. runs the dynamic-programming beat tracker following that tempo path,
  5. reports how trustworthy the result is (pulse clarity, stability, coverage).

Usage: python src/beats.py data/stems/htdemucs/<track> [...]     # prints one line per track
       python src/beats.py --all [--jobs 4]                       # every track -> data/beats/<track>.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STEMS = ROOT / "data" / "stems" / "htdemucs"
OUT = ROOT / "data" / "beats"
SR, HOP = 22050, 256
FPS = SR / HOP
BPM_MIN, BPM_MAX = 60.0, 125.0


def load_stem(d, name):
    for ext in (".wav", ".mp3", ".flac"):
        p = Path(d) / f"{name}{ext}"
        if p.exists():
            return librosa.load(p, sr=SR)[0]
    raise FileNotFoundError(f"{d}/{name}.*")


def tempo_curve(oenv):
    """Comb score for every candidate tempo: autocorrelation at 1..4 beat periods."""
    max_lag = int(4 * FPS * 60 / BPM_MIN) + 2
    x = oenv - oenv.mean()
    ac = librosa.autocorrelate(x, max_size=max_lag)
    ac = ac / (ac[0] + 1e-9)
    bpms = np.arange(BPM_MIN, BPM_MAX, 0.05)
    lags = np.arange(len(ac))
    score = np.zeros_like(bpms)
    for k in (1, 2, 3, 4):
        score += np.interp(k * FPS * 60 / bpms, lags, ac)
    return bpms, score / 4


def global_tempo(oenv):
    bpms, score = tempo_curve(oenv)
    prior = np.exp(-0.5 * (np.log2(bpms / 92.0) / 0.6) ** 2)  # mild preference for ~92 BPM
    i = int(np.argmax(score * prior))
    return float(bpms[i]), float(score[i])


def tempo_path(oenv, win_s=20.0, hop_s=10.0):
    """Tempo over time. Many latmiyat drift by several BPM or speed up, so one global
    tempo is not enough. Scores every tempo in overlapping windows, then Viterbi picks
    a smooth path: slow drift is cheap, a jump to 1.5x or 2x is expensive."""
    win, hop = int(win_s * FPS), int(hop_s * FPS)
    starts = list(range(0, max(1, len(oenv) - win + 1), hop)) or [0]
    grid = np.arange(BPM_MIN, BPM_MAX, 0.5)
    prior = np.exp(-0.5 * (np.log2(grid / 92.0) / 0.6) ** 2)
    floor = 0.05 * (oenv.std() + 1e-9)
    E, raw_best, raw_clar = [], [], []
    for s in starts:
        seg = oenv[s:s + win]
        if seg.std() < floor:                      # no percussion here: no opinion
            E.append(np.zeros_like(grid)); raw_best.append(np.nan); raw_clar.append(0.0)
            continue
        bpms, score = tempo_curve(seg)
        sc = np.interp(grid, bpms, score) * prior
        E.append(np.clip(sc, 0, None) / (sc.max() + 1e-9) if sc.max() > 0 else np.zeros_like(grid))
        raw_best.append(grid[int(np.argmax(sc))]); raw_clar.append(float(np.interp(raw_best[-1], bpms, score)))
    E = np.array(E)
    trans = -3.0 * np.abs(np.log2(grid[:, None] / grid[None, :]))   # [from, to]
    D = E[0].copy(); back = []
    for e in E[1:]:
        m = D[:, None] + trans
        back.append(m.argmax(0)); D = m.max(0) + e
    path = [int(D.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    path = grid[np.array(path[::-1])]
    centers = (np.array(starts) + win / 2) / FPS
    return centers, path, np.array(raw_best), np.array(raw_clar)


def beat_tempo(times, fallback):
    """Tempo from the tracked beats themselves (middle 80% of the beat intervals).
    The window scores read ~2% fast when the tempo drifts; the beat intervals do not."""
    ibi = np.diff(np.asarray(times))
    if len(ibi) < 8:
        return round(fallback, 1)
    lo, hi = np.percentile(ibi, [10, 90])
    return round(float(60.0 / ibi[(ibi >= lo) & (ibi <= hi)].mean()), 1)


def track(drums):
    """Returns dict: tempo (median), tempo range, beat times (s), clarity, stability, contrast."""
    oenv = librosa.onset.onset_strength(y=drums, sr=SR, hop_length=HOP)
    centers, path, raw_best, raw_clar = tempo_path(oenv)
    frame_t = np.arange(len(oenv)) / FPS
    bpm_frames = np.interp(frame_t, centers, path)
    _, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP,
                                       bpm=bpm_frames, tightness=200, trim=False)
    times = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    has = ~np.isnan(raw_best)
    # share of windows whose own best tempo agrees with the smoothed path
    stability = float(np.mean(np.abs(raw_best[has] / path[has] - 1) < 0.04)) if has.any() else 0.0
    clarity = float(np.median(raw_clar[has])) if has.any() else 0.0
    on = oenv[beats].mean() if len(beats) else 0.0
    mid = ((beats[:-1] + beats[1:]) // 2) if len(beats) > 1 else beats
    off = oenv[mid].mean() if len(mid) else 0.0
    return {"tempo": beat_tempo(times, float(np.median(path))),
            "tempo_min": round(float(path.min()), 1), "tempo_max": round(float(path.max()), 1),
            "clarity": round(clarity, 3), "stability": round(stability, 2),
            "contrast": round(float(on / (off + 1e-9)), 2),
            "percussion_coverage": round(float(has.mean()), 2),
            "tempo_spread": round(float(np.percentile(path, 90) / np.percentile(path, 10)), 2),
            "n_beats": int(len(times)), "beats": [round(float(t), 3) for t in times]}


def reliable(r):
    # thresholds are a judgement call: there is no reference tempo for these tracks yet
    return r["stability"] >= 0.7 and r["percussion_coverage"] >= 0.5 and r["tempo_spread"] <= 1.25


def run_dir(d):
    d = Path(d)
    out = OUT / (d.name + ".json")
    if out.exists():
        return d.name, json.loads(out.read_text())
    r = track(load_stem(d, "drums"))
    r["reliable"] = reliable(r)
    out.write_text(json.dumps(r, ensure_ascii=False))
    return d.name, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.all:
        OUT.mkdir(parents=True, exist_ok=True)
        dirs = sorted(d for d in STEMS.iterdir() if (d / "drums.mp3").exists())
        with ProcessPoolExecutor(a.jobs) as ex:
            for name, r in ex.map(run_dir, dirs):
                print(f"{r['tempo']:7.2f} clarity {r['clarity']:.2f} stab {r['stability']:.2f} "
                      f"contrast {r['contrast']:5.2f} {'ok ' if r['reliable'] else 'LOW'} {name}", flush=True)
        print("BEATS_DONE")
    else:
        for d in a.dirs:
            r = track(load_stem(d, "drums"))
            b = np.array(r.pop("beats"))
            print(Path(d).name, r, "first beats:", np.round(b[:6], 3))
