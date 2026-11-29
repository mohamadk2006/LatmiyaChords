"""Bar-level version of train_chords.py: one chord per 4-beat bar.

Why: the per-beat labels put chord changes at essentially random beat positions (they do not
follow the bars), so a per-beat model cannot learn when chords change. Here every bar gets
one label by majority vote of its confident beats, and the model predicts one chord per bar,
so chords can only change on a bar line. Bar starts come from the drums (src/make_bars.py).

Usage: python src/train_bars.py baselines | train --model gru | compare
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

BARS = json.loads((T.ROOT / "data" / "bars.json").read_text())
T.MODELS.mkdir(exist_ok=True)


def to_bars(t):
    """Beat-level track dict -> bar-level track dict with the same keys (so T's code is reused)."""
    n = len(t["root"])
    starts = np.array([s for s in BARS[T.nf(t["name"])]["starts"] if s < n - 2])
    ends = np.append(starts[1:], n)
    x = np.zeros((len(starts), 26), np.float32)
    root, qual = np.full(len(starts), -1), np.full(len(starts), 2)
    ok_root, ok_chord = np.zeros(len(starts), bool), np.zeros(len(starts), bool)
    for i, (s, e) in enumerate(zip(starts, ends)):
        sl = slice(s, e)
        h = t["x"][sl, :24] * t["x"][sl, 24:25]             # weight each beat by how much is sung
        x[i, :24] = h.sum(0) / (h.sum() + 1e-6)
        x[i, 24:] = t["x"][sl, 24:].mean(0)
        m = t["ok_root"][sl]
        if m.sum() >= 2:
            r, c = Counter(t["root"][sl][m]).most_common(1)[0]
            if c >= 0.5 * m.sum() and c >= 2:
                root[i], ok_root[i] = r, True
                mq = m & (t["root"][sl] == r) & (t["qual"][sl] < 2)
                if mq.sum() >= 2:
                    q, cq = Counter(t["qual"][sl][mq]).most_common(1)[0]
                    if cq >= 0.5 * mq.sum():
                        qual[i], ok_chord[i] = q, True
    return {"name": t["name"], "reciter": t.get("reciter", ""), "x": x, "root": root, "qual": qual,
            "ok_root": ok_root, "ok_chord": ok_chord, "starts": starts}


def beat_model_at_bar_level(kind, beat_tracks):
    """The existing per-beat model, pooled over each bar, so both models face the same bar labels."""
    ck = torch.load(T.MODELS / f"beat_{kind}.pt")
    model = T.SeqNet() if ck["kind"] == "seq" else T.Net(ck["kind"])
    model.load_state_dict(ck["state"])
    pb = T.predictor(model, "cpu")
    cache = {}

    def predict(bar_t):
        if bar_t["name"] not in cache:
            bt = next(t for t in beat_tracks if t["name"] == bar_t["name"])
            lg = pb.logits(bt).reshape(len(bt["root"]), 24)
            lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
            ends = np.append(bar_t["starts"][1:], len(lp))
            cache[bar_t["name"]] = np.stack([lp[s:e].sum(0) for s, e in zip(bar_t["starts"], ends)])
        k = cache[bar_t["name"]].argmax(1)
        return k // 2, k % 2
    return predict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baselines", "train", "compare"])
    ap.add_argument("--model", default="gru", choices=["window", "gru", "seq"])
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    beat = T.load_split()
    data = {k: [to_bars(t) for t in v] for k, v in beat.items()}
    for k, v in data.items():
        nb = sum(len(t["root"]) for t in v)
        print(f"{k}: {len(v)} tracks, {nb} bars, {sum(int(t['ok_chord'].sum()) for t in v)} with a trusted chord "
              f"({sum(int(t['ok_chord'].sum()) for t in v) / nb:.0%}), {sum(int((t['ok_root'] & ~t['ok_chord']).sum()) for t in v)} root-only")
    if a.cmd == "baselines":
        T.show("oracle track majority*", data, T.base_oracle_majority, ("val", "test"))
        T.show("vocal tonic, minor", data, T.base_vocal_tonic, ("val", "test"))
        T.show("beat-level gru, pooled", data, beat_model_at_bar_level("gru", beat["val"] + beat["test"]), ("val", "test"))
    else:
        if a.cmd == "train":
            orig = T.MODELS
            model = T.train(a.model, data, a.epochs)
            (orig / f"{a.model}.pt").rename(orig / f"bar_{a.model}.pt") if False else None
        ck = torch.load(T.MODELS / f"bar_{a.model}.pt") if (T.MODELS / f"bar_{a.model}.pt").exists() and a.cmd == "compare" else None
        if a.cmd == "train":
            r = T.show("bar " + a.model, data, T.predictor(model, "cpu"))
            torch.save({"kind": a.model, "state": model.state_dict()}, T.MODELS / f"bar_{a.model}.pt")
            print("  test by reciter:", {k: round(float(v), 3) for k, v in r["by_reciter"].items()})
