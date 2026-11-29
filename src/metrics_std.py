"""Standard metrics for the chord model, so the numbers sit next to published ones.

For a predictor (per-beat root, quality) on the confident labelled beats:
  beat_exact      : our usual per-beat exact accuracy (root + maj/min)
  mir_majmin      : mir_eval duration-weighted majmin (seconds), beats as intervals, unconfident
                    or sus/power beats marked 'X' in the reference (ignored by mir_eval)
  mir_root        : mir_eval duration-weighted root
  seg             : mir_eval segmentation (1 - max(over-, under-segmentation)); 1 = same chord
                    boundaries as the labels
  function        : tonic / subdominant / dominant / other accuracy relative to the song's home chord
                    (from the labels), as in Yeh et al. 2021 (3 function classes + other)
  note_in_chord   : share of the sung pitch mass (per beat, quarter tones split half/half between
                    the two neighbouring semitones) that falls in the chord's three notes,
                    for the prediction and for the labels (ReaLchords-style)
Usage: imported by night_final.py; `python src/metrics_std.py` scores the current plugin model.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import mir_eval
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T
from night import FUNC_MAJ, FUNC_MIN

BEATS = T.ROOT / "data" / "beats"
PCS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_bt = {}


def beat_times(t):
    if t["name"] not in _bt:
        cand = {T.nf(p.stem): p for p in BEATS.glob("*.json")}
        _bt[t["name"]] = np.array(json.loads(cand[T.nf(t["name"])].read_text())["beats"])
    return _bt[t["name"]]


def lab(r, q):
    return f"{PCS[r]}:{'min' if q else 'maj'}"


def pc_mass(x):
    h = x[:, :24]
    return h[:, 0::2] + 0.5 * h[:, 1::2] + 0.5 * np.roll(h[:, 1::2], 1, 1)   # bin 2k+1 between k and k+1


def triad(r, q):
    return [r % 12, (r + (3 if q else 4)) % 12, (r + 7) % 12]


def metrics(tracks, predict):
    acc = Counter()
    for t in tracks:
        pr, pq = predict(t)
        mc = t["ok_chord"]
        n = len(t["root"])
        bt = beat_times(t)[:n + 1]
        if len(bt) < n + 1:
            bt = np.append(bt, bt[-1] + np.median(np.diff(bt)) * np.arange(1, n + 2 - len(bt)))
        iv = np.stack([bt[:n], bt[1:n + 1]], 1)
        ref = [lab(t["root"][i], t["qual"][i]) if mc[i] else "X" for i in range(n)]
        est = [lab(pr[i], pq[i]) for i in range(n)]
        dur = iv[:, 1] - iv[:, 0]
        w = np.where(mc, dur, 0)
        acc["dur"] += w.sum()
        acc["majmin"] += (w * mir_eval.chord.majmin(ref, est).clip(0)).sum()
        acc["root"] += (w * mir_eval.chord.root(ref, est).clip(0)).sum()
        acc["beat_ok"] += ((pr == t["root"]) & (pq == t["qual"]) & mc).sum(); acc["beat_n"] += mc.sum()
        # segmentation on the labelled stretch only (merged intervals)
        try:
            from mir_eval.chord import directional_hamming_distance as dhd
            ref_all = [lab(t["root"][i], min(t["qual"][i], 1)) if t["root"][i] >= 0 else "N" for i in range(n)]
            ref_b, est_b = _merge(iv, ref_all), _merge(iv, est)
            seg = 1 - max(dhd(ref_b, est_b), dhd(est_b, ref_b))
            acc["seg"] += seg * dur.sum(); acc["seg_d"] += dur.sum()
        except Exception:
            pass
        # function
        home = Counter(zip(t["root"][mc], t["qual"][mc])).most_common(1)
        if home:
            (hr, hq), _ = home[0]
            tab = FUNC_MAJ if hq == 0 else FUNC_MIN
            f = lambda r, q: tab.get(((r - hr) % 12, int(q)), 3)
            for i in np.where(mc)[0]:
                acc["func_ok"] += f(pr[i], pq[i]) == f(t["root"][i], t["qual"][i]); acc["func_n"] += 1
        # note-in-chord
        pm = pc_mass(t["x"])
        for i in np.where(mc)[0]:
            s = pm[i].sum()
            if s > 0:
                acc["nic_pred"] += pm[i, triad(pr[i], pq[i])].sum() / s
                acc["nic_ref"] += pm[i, triad(t["root"][i], t["qual"][i])].sum() / s
                acc["nic_n"] += 1
    return {k: float(v) for k, v in {"beat_exact": acc["beat_ok"] / acc["beat_n"], "mir_majmin": acc["majmin"] / acc["dur"],
            "mir_root": acc["root"] / acc["dur"], "seg": acc["seg"] / max(acc["seg_d"], 1e-9),
            "function": acc["func_ok"] / acc["func_n"], "note_in_chord_pred": acc["nic_pred"] / acc["nic_n"],
            "note_in_chord_labels": acc["nic_ref"] / acc["nic_n"]}.items()}


def _merge(iv, labels):
    """Boundaries of runs of identical labels -> intervals array."""
    starts = [0] + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
    ends = starts[1:] + [len(labels)]
    return np.array([[iv[s, 0], iv[e - 1, 1]] for s, e in zip(starts, ends)])


if __name__ == "__main__":
    import progression as G
    from evaluate import load_model
    data = T.load_split()
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    logM = G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"]))
    f = G.make_predictor(load_model("gru"), cal["major_offset"], logM, cal["progression_lambda"])
    out = {}
    for part in ("val", "test"):
        out[part] = metrics(data[part], f)
        print(part, {k: round(v, 3) for k, v in out[part].items()})
    (T.ROOT / "outputs" / "metrics_std_current.json").write_text(json.dumps(out, indent=1))
