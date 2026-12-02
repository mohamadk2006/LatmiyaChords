"""Repeat-aware decoding, scored by reciter cross-validation (2 Dec).

Latmiyat repeat their lines. The network already hears the melody a few beats around each beat, but it never
connects distant occurrences of the same phrase. Here each bar's chord scores are blended with the scores of
the bars whose melody repeats it:
    E'[b] = (1 - alpha) * E[b] + alpha * mean(E[repeats of b])        (bars without a repeat: unchanged)
always from the original scores E, so the result does not depend on the order of the bars.
Repeats come from the detector the plugin ships (models/repeats.json, as in src/repeats.py: melody context of
bars b-2..b+2, cosine >= threshold, at least 4 bars apart).

Baseline = outputs/cv2034_eval.json exactly: same 15 fold networks (models/exp/night_cv2034_f<k>_s<s>.pt),
each fold's saved major offset and progression weight (all 5 folds chose weight 0), our own trusted labels.
Step 1 (default): reproduce it, song by song.  Step 2 (--repeat): alpha (0 included, so a fold may keep the
baseline) and threshold chosen on each fold's validation reciters; test scored once, overall and paired on the
beats of bars that have a repeat (same beats for both methods), with 95% ranges by resampling reciters.
The network scores are cached per fold (--cache), so step 2 reuses step 1's.
Usage: PYTHONUTF8=1 LATMIYA_DRIVE=<drive> python src/repeat_decode.py [--repeat] [--folds 0,1,2,3,4]
"""
import argparse
import csv
import itertools
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import night_final as F
import progression as G
import repeats as R
import train_chords as T

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
THRS = [0.5, 0.6, 0.7, 0.8, 0.9]      # 0.5 and 0.6 added after every fold picked 0.7, the loosest of the first run
REP = json.loads((T.ROOT / "models" / "repeats.json").read_text(encoding="utf-8"))
OFFICIAL = json.loads((T.ROOT / "outputs" / "cv2034_eval.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ data (same tracks as train_chords.load_track)
_IDX = {}


def index(folder):
    """{NFC name: path}, each folder listed once (train_chords.load_track lists it for every song)."""
    if folder not in _IDX:
        d = T.ROOT / "data" / folder
        _IDX[folder] = {T.nf(Path(f).stem): d / f for f in os.listdir(d)}
    return _IDX[folder]


def load_track(name, reciter):
    d = np.load(index("features")[T.nf(name)])
    rows = list(csv.DictReader(index("labels")[T.nf(name)].open(encoding="utf-8")))
    n = min(len(rows), len(d["hist24"]))
    h = d["hist24"][:n].astype(np.float32)
    h = h / (h.sum(1, keepdims=True) + 1e-6)
    x = np.concatenate([h, d["voiced"][:n, None], d["level"][:n, None]], 1).astype(np.float32)
    root = np.array([int(r["root"]) for r in rows[:n]])
    qual = np.array([T.QUAL.get(r["quality"], 2) for r in rows[:n]])
    conf = np.array([float(r["confidence"]) for r in rows[:n]], np.float32)
    ok_root = (root >= 0) & (conf > T.CONF_CUT)
    return {"name": name, "reciter": reciter, "x": x, "xin": x, "root": root, "qual": qual,
            "ok_root": ok_root, "ok_chord": ok_root & (qual < 2)}


def load_fold(k, parts):
    f = json.loads((T.ROOT / "data" / "cv" / f"fold{k}_v5.json").read_text(encoding="utf-8"))
    have = set(index("labels")) & set(index("features"))
    return {p: [load_track(t["track"], t["reciter"]) for t in f[p] if T.nf(t["track"]) in have] for p in parts}


def net_logits(k, tracks, cache_dir):
    """Mean log-softmax of the fold's 3 networks per song (beats, 24), as night_final.ens; cached on disk."""
    f = Path(cache_dir) / f"cv2034_f{k}.npz"
    have = dict(np.load(f)) if f.exists() else {}
    need = [t for t in tracks if T.nf(t["name"]) not in have]
    if need:
        ens = F.ens(F.models(f"cv2034_f{k}"))
        for i, t in enumerate(need):
            have[T.nf(t["name"])] = ens.logits(t).reshape(-1, 24).astype(np.float32)
            if (i + 1) % 25 == 0 or i + 1 == len(need):
                print(f"    network scores: {i + 1}/{len(need)} songs", flush=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **have)
    return {T.nf(t["name"]): have[T.nf(t["name"])] for t in tracks}


# ------------------------------------------------------------------ decoding
class Song:
    def __init__(self, t, lg, off):
        self.t = t
        self.bounds = G.bar_bounds(t)
        lp = lg.copy(); lp[:, 0::2] += off                                   # as progression.model_logp
        lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
        self.E = np.stack([lp[s:e].mean(0) for s, e in self.bounds])         # (bars, 24)
        C = R.bar_context(t, self.bounds, REP["window_bars"])
        S = C @ C.T
        idx = np.arange(len(S))
        self.S = np.where(np.abs(idx[:, None] - idx[None]) >= REP["min_gap_bars"], S, -1.0)
        self.target = t["root"] * 2 + np.minimum(t["qual"], 1)
        self.mask = t["ok_chord"]

    def emissions(self, alpha, thr):
        if alpha == 0:
            return self.E
        W = (self.S >= thr).astype(float)
        n = W.sum(1, keepdims=True)
        rep = W @ self.E / np.maximum(n, 1)
        return np.where(n > 0, (1 - alpha) * self.E + alpha * rep, self.E)

    def has_repeat(self, thr):
        return (self.S >= thr).any(1)

    def beats(self, bar_values):
        out = np.zeros(len(self.target), type(bar_values[0]) if len(bar_values) else int)
        for (s, e), v in zip(self.bounds, bar_values):
            out[s:e] = v
        return out

    def decode(self, logM, lam, alpha=0.0, thr=0.8):
        E = self.emissions(alpha, thr)
        D, back = E[0].copy(), []
        for e in E[1:]:
            S = D[:, None] + lam * logM
            back.append(S.argmax(0)); D = S.max(0) + e
        path = [int(D.argmax())]
        for bk in reversed(back):
            path.append(int(bk[path[-1]]))
        return np.array(path[::-1])


def hits(song, path, beats_mask=None):
    m = song.mask if beats_mask is None else song.mask & beats_mask
    k = song.beats(path)
    return int(((k == song.target) & m).sum()), int(m.sum())


def total(songs, f):
    h = n = 0
    for s in songs:
        a, b = f(s); h += a; n += b
    return h / max(n, 1)


def paired_ci(rows, key_a, key_b, nkey, rng, n=5000):
    """95% range of (b - a) / beats, resampling reciters."""
    rec = defaultdict(lambda: np.zeros(3))
    for r in rows:
        rec[r["reciter"]] += (r[key_a], r[key_b], r[nkey])
    H = np.array(list(rec.values()))
    boots = []
    for _ in range(n):
        x = H[rng.integers(0, len(H), len(H))].sum(0)
        boots.append((x[1] - x[0]) / max(x[2], 1))
    return np.percentile(boots, [2.5, 97.5])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", action="store_true", help="step 2: also run repeat-aware decoding")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "latmiya_logits"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    official = {r["name"]: r for r in OFFICIAL["songs"]}
    saved = {f["fold"]: f for f in OFFICIAL["folds"]}
    rows, meta, mism = [], [], []
    for k in map(int, a.folds.split(",")):
        t0 = time.time()
        off, lam = saved[k]["offset"], saved[k]["lambda"]
        parts = ("val", "test") + (("train",) if lam > 0 else ())
        print(f"fold {k}: loading songs (offset {off}, progression weight {lam})", flush=True)
        d = load_fold(k, parts)
        logM = G.matrix(G.fit(d["train"])) if lam > 0 else np.zeros((24, 24))
        L = net_logits(k, d["val"] + d["test"], a.cache)
        songs = {p: [Song(t, L[T.nf(t["name"])], off) for t in d[p]] for p in ("val", "test")}
        fold = {"fold": k, "offset": off, "lambda": lam, "songs": {p: len(v) for p, v in d.items()}}
        if a.repeat:
            grid = list(itertools.product(ALPHAS, THRS))
            alpha, thr = max(grid, key=lambda g: (total(songs["val"], lambda s: hits(s, s.decode(logM, lam, *g))), -g[0]))
            fold |= {"alpha": alpha, "thr": thr,
                     "val_base": total(songs["val"], lambda s: hits(s, s.decode(logM, lam))),
                     "val_repeat": total(songs["val"], lambda s: hits(s, s.decode(logM, lam, alpha, thr)))}
        else:
            alpha, thr = 0.0, REP["threshold"]
        bars = bars_rep = changed = 0
        for s in songs["test"]:
            if not s.mask.any():
                continue
            pb = s.decode(logM, lam)
            pr = s.decode(logM, lam, alpha, thr)
            rep_beats = s.beats(s.has_repeat(thr).astype(int)).astype(bool)
            bars += len(pb); bars_rep += int(s.has_repeat(thr).sum()); changed += int((pb != pr).sum())
            hb, nb = hits(s, pb); hr, _ = hits(s, pr)
            sb, ns = hits(s, pb, rep_beats); sr, _ = hits(s, pr, rep_beats)
            name = T.nf(s.t["name"])
            o = official.get(name)
            if o is None or o["exact"] != hb or o["beats"] != nb:
                mism.append((name, hb, nb, o and o["exact"], o and o["beats"]))
            rows.append({"name": name, "reciter": s.t["reciter"], "fold": k, "beats": nb, "base": hb, "repeat": hr,
                         "rep_beats": ns, "rep_base": sb, "rep_repeat": sr})
        fold |= {"test_bars": bars, "test_bars_with_repeat": bars_rep, "test_bars_changed": changed}
        meta.append(fold)
        print(f"fold {k} done ({time.time() - t0:.0f} s): {fold}", flush=True)

    rng = np.random.default_rng(0)
    nb = sum(r["beats"] for r in rows)
    base = sum(r["base"] for r in rows) / nb
    print(f"\n{len(rows)} test songs, {len({r['reciter'] for r in rows})} reciters, {nb} labelled beats")
    print(f"baseline exact: {base * 100:.2f}%   (official outputs/cv2034_eval.json: "
          f"{OFFICIAL['all_trusted']['exact']['model+progression'] * 100:.2f}%)")
    print(f"songs that differ from the official file: {len(mism)} of {len(rows)}")
    for x in mism[:10]:
        print("   ", x)
    out = {"folds": meta, "detector": REP, "baseline": base, "official": OFFICIAL["all_trusted"]["exact"]["model+progression"],
           "mismatched_songs": len(mism)}
    if a.repeat:
        ns = sum(r["rep_beats"] for r in rows)
        rep = sum(r["repeat"] for r in rows) / nb
        sb, sr = sum(r["rep_base"] for r in rows) / ns, sum(r["rep_repeat"] for r in rows) / ns
        ci_all = paired_ci(rows, "base", "repeat", "beats", rng)
        ci_sub = paired_ci(rows, "rep_base", "rep_repeat", "rep_beats", rng)
        bars = sum(f["test_bars"] for f in meta); br = sum(f["test_bars_with_repeat"] for f in meta)
        ch = sum(f["test_bars_changed"] for f in meta)
        print(f"\n{'':28s}{'baseline':>10s}{'repeat':>10s}{'gain':>8s}{'95% range (reciters)':>24s}")
        print(f"{'all labelled beats':28s}{base * 100:9.2f}%{rep * 100:9.2f}%{(rep - base) * 100:+7.2f}  "
              f"[{ci_all[0] * 100:+5.2f}, {ci_all[1] * 100:+5.2f}] pts  ({nb} beats)")
        print(f"{'beats in bars with a repeat':28s}{sb * 100:9.2f}%{sr * 100:9.2f}%{(sr - sb) * 100:+7.2f}  "
              f"[{ci_sub[0] * 100:+5.2f}, {ci_sub[1] * 100:+5.2f}] pts  ({ns} beats)")
        print(f"test bars: {bars}; with a repeat {br} ({br / bars:.0%}); chord changed by the repeats {ch} ({ch / bars:.1%})")
        print("per fold (chosen on validation):", [(f["fold"], f["alpha"], f["thr"]) for f in meta])
        out |= {"repeat": rep, "gain": rep - base, "gain_ci_reciters": list(ci_all),
                "repeat_subset": {"beats": ns, "baseline": sb, "repeat": sr, "gain": sr - sb, "gain_ci_reciters": list(ci_sub)},
                "bars": bars, "bars_with_repeat": br, "bars_changed": ch}
    out["rows"] = rows
    p = T.ROOT / "outputs" / ("repeat_decode.json" if a.repeat else "repeat_decode_baseline.json")
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {p.relative_to(T.ROOT)}")


if __name__ == "__main__":
    main()
