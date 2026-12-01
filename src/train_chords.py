"""Train and evaluate vocal -> chord models on the frozen split (data/split.json).

Input per beat : 24-bin quarter-tone pitch-class histogram of the vocal + voiced share + level
Target per beat: chord root (12) and quality (major / minor) from data/labels/, used only
                 where the label confidence is above the cut-off. sus/power labels train the
                 root only (the labeller is unreliable on their quality).

All learned models are transposition-equivariant by construction: the same network scores
"is the chord rooted on r?" for each of the 12 roots, seeing the histogram rotated so that
r sits at position 0. So no tonic or key estimate is needed, and every key is treated alike.

Usage: python src/train_chords.py baselines
       python src/train_chords.py train --model gru [--epochs 40]
       python src/train_chords.py eval --model gru
"""
import argparse
import csv
import json
import os
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
FEAT, LABELS, MODELS = ROOT / "data" / "features", ROOT / "data" / "labels", ROOT / "models"
PCS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
CONF_CUT = 0.08
QUAL = {"maj": 0, "m": 1}
nf = lambda t: unicodedata.normalize("NFC", t)


def bars_file():
    """data/bars.json, or the copy on the external drive (LATMIYA_DRIVE=<drive>/LatmiyaChords) when it is not
    linked into data/ (Windows cannot link a single file without admin rights). Read-only."""
    local = ROOT / "data" / "bars.json"
    if local.exists() or not os.environ.get("LATMIYA_DRIVE"):
        return local
    return Path(os.environ["LATMIYA_DRIVE"]) / "project_data" / "bars.json"


def load_bars():
    """Bar starts per song; empty when bars.json is not available (the plugin helper does not need it)."""
    f = bars_file()
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# ------------------------------------------------------------------ data
def load_track(name):
    files = {nf(p.stem): p for p in FEAT.glob("*.npz")}
    labs = {nf(p.stem): p for p in LABELS.glob("*.csv")}
    d = np.load(files[nf(name)])
    rows = list(csv.DictReader(labs[nf(name)].open(encoding="utf-8")))
    n = min(len(rows), len(d["hist24"]))
    h = d["hist24"][:n].astype(np.float32)
    h = h / (h.sum(1, keepdims=True) + 1e-6)
    x = np.concatenate([h, d["voiced"][:n, None], d["level"][:n, None]], 1).astype(np.float32)
    root = np.array([int(r["root"]) for r in rows[:n]])
    qual = np.array([QUAL.get(r["quality"], 2) for r in rows[:n]])       # 2 = sus/power: quality not trusted
    conf = np.array([float(r["confidence"]) for r in rows[:n]], np.float32)
    ok_root = (root >= 0) & (conf > CONF_CUT)
    return {"name": name, "x": x, "root": root, "qual": qual, "ok_root": ok_root, "ok_chord": ok_root & (qual < 2)}


def load_split():
    split = json.loads((ROOT / "data" / os.environ.get("SPLIT", "split.json")).read_text())  # split_v2.json: + new reciters in train
    return {k: [dict(load_track(t["track"]), reciter=t["reciter"]) for t in v] for k, v in split.items()}


# ------------------------------------------------------------------ metrics
def score(tracks, predict):
    """predict(track) -> (root[B], qual[B]). Scored only on confident beats."""
    r_ok = r_n = c_ok = c_n = ch_ok = ch_n = 0
    per_reciter = {}
    for t in tracks:
        pr, pq = predict(t)
        m, mc = t["ok_root"], t["ok_chord"]
        if not m.any():
            continue
        hit_r = (pr == t["root"])
        hit_c = hit_r & (pq == t["qual"])
        # beats where the label differs from the track's most common chord: the "hard" beats
        maj = Counter(zip(t["root"][mc], t["qual"][mc])).most_common(1)
        hard = mc & ~((t["root"] == maj[0][0][0]) & (t["qual"] == maj[0][0][1])) if maj else mc & False
        r_ok += hit_r[m].sum(); r_n += m.sum()
        c_ok += hit_c[mc].sum(); c_n += mc.sum()
        ch_ok += hit_c[hard].sum(); ch_n += hard.sum()
        a = per_reciter.setdefault(t["reciter"], [0, 0])
        a[0] += hit_c[mc].sum(); a[1] += mc.sum()
    return {"root": r_ok / max(r_n, 1), "chord": c_ok / max(c_n, 1), "non_majority": ch_ok / max(ch_n, 1),
            "beats": int(c_n), "by_reciter": {k: v[0] / max(v[1], 1) for k, v in per_reciter.items()}}


def hist12(x):
    h = x[:, :24]
    return h[:, 0::2] + h[:, 1::2]          # a half-sharp bin is counted with the note below it


# ------------------------------------------------------------------ baselines (no learning)
def base_oracle_majority(t):
    """Always the track's most common labelled chord. Uses the answers: an upper bound for any
    model that ignores the melody, not a real baseline."""
    mc = t["ok_chord"]
    (r, q), _ = Counter(zip(t["root"][mc], t["qual"][mc])).most_common(1)[0] if mc.any() else ((0, 1), 0)
    return np.full(len(t["root"]), r), np.full(len(t["root"]), q)


def base_vocal_tonic(t):
    """Minor chord on the note the reciter sings most over the whole track."""
    r = int(hist12(t["x"]).sum(0).argmax())
    return np.full(len(t["root"]), r), np.full(len(t["root"]), 1)


def base_local_melody(t, half=4):
    """Minor chord on the most-sung note in a window of +-4 beats."""
    h = hist12(t["x"])
    c = np.cumsum(np.vstack([np.zeros((1, 12)), h]), 0)
    n = len(h)
    lo, hi = np.clip(np.arange(n) - half, 0, n), np.clip(np.arange(n) + half + 1, 0, n)
    return (c[hi] - c[lo]).argmax(1), np.full(n, 1)


# ------------------------------------------------------------------ learned models
def rotations(x):
    """(B, T, 26) -> (B, 12, T, 26): histogram rotated so that candidate root r is at bin 0."""
    h, rest = x[..., :24], x[..., 24:]
    return torch.stack([torch.cat([torch.roll(h, -2 * r, -1), rest], -1) for r in range(12)], 1)


class SeqNet(nn.Module):
    """Plain sequence model: sees the histogram as sung and outputs all 24 chords at once, so it
    can learn progressions (the equivariant Net scores each root on its own and cannot).
    Key-independence comes from training on random transpositions instead."""

    def __init__(self, hidden=96, dropout=0.3):
        super().__init__()
        self.kind = "seq"
        self.inp = nn.Sequential(nn.Linear(26, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 24))

    def forward(self, x):
        B, T, _ = x.shape
        return self.out(self.gru(self.inp(x))[0]).reshape(B, T, 12, 2)


def transpose_batch(x, y, k):
    """Shift a batch up by k semitones: rotate the histogram, move the roots."""
    x = torch.cat([torch.roll(x[..., :24], 2 * k, -1), x[..., 24:]], -1)
    y = dict(y); y["root"] = torch.where(y["root"] >= 0, (y["root"] + k) % 12, y["root"])
    return x, y


class Net(nn.Module):
    """kind: 'beat' (one beat, linear), 'window' (+-8 beat average added, small MLP), 'gru' (sequence)."""

    def __init__(self, kind, hidden=64):
        super().__init__()
        self.kind = kind
        if kind == "beat":
            self.f = nn.Linear(26, 2)
        elif kind == "window":
            self.f = nn.Sequential(nn.Linear(26 * 3, hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 2))
        else:
            self.inp = nn.Sequential(nn.Linear(26, hidden), nn.ReLU())
            self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                         # x (B, T, 26) -> logits (B, T, 12 roots, 2 qualities)
        B, T, _ = x.shape
        z = rotations(x).reshape(B * 12, T, 26)
        if self.kind == "window":
            def avg(k):                           # centred moving average over 2k+1 beats
                p = torch.nn.functional.pad(z.transpose(1, 2), (k, k), mode="replicate")
                return torch.nn.functional.avg_pool1d(p, 2 * k + 1, 1).transpose(1, 2)
            y = self.f(torch.cat([z, avg(2), avg(8)], -1))
        elif self.kind == "beat":
            y = self.f(z)
        else:
            y = self.out(self.gru(self.inp(z))[0])
        return y.reshape(B, 12, T, 2).permute(0, 2, 1, 3)


def loss_fn(logits, root, qual, ok_root, ok_chord):
    """Cross-entropy over the 24 (root, quality) classes on trusted beats; where only the root is
    trusted (sus/power labels), the two qualities of each root are summed."""
    B, T = root.shape
    flat = logits.reshape(B, T, 24)
    logp = torch.log_softmax(flat, -1)
    tgt = (root.clamp(min=0) * 2 + qual.clamp(max=1))
    l_chord = -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    logp_root = torch.logsumexp(logp.reshape(B, T, 12, 2), -1)
    l_root = -logp_root.gather(-1, root.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    only_root = ok_root & ~ok_chord
    total = (l_chord * ok_chord).sum() + (l_root * only_root).sum()
    return total / (ok_root.sum() + 1e-6)


def batches(tracks, length, batch, rng):
    items = []
    for t in tracks:
        n = len(t["root"])
        for s in range(0, max(1, n - length // 2), length // 2):
            if t["ok_root"][s:s + length].sum() >= 8:
                items.append((t, s))
    rng.shuffle(items)
    for i in range(0, len(items), batch):
        xs = np.zeros((batch, length, 26), np.float32)
        out = {k: np.zeros((batch, length), np.int64 if k in ("root", "qual") else bool) for k in ("root", "qual", "ok_root", "ok_chord")}
        chunk = items[i:i + batch]
        for j, (t, s) in enumerate(chunk):
            n = min(length, len(t["root"]) - s)
            xs[j, :n] = t["x"][s:s + n]
            for k in out:
                out[k][j, :n] = t[k][s:s + n]
        yield torch.from_numpy(xs[:len(chunk)]), {k: torch.from_numpy(v[:len(chunk)]) for k, v in out.items()}


def predictor(model, dev):
    def logits(t):
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(t["x"])[None].to(dev)
            if model.kind != "seq":
                return model(x)[0].cpu().numpy()                                  # (T, 12, 2)
            # average over all 12 transpositions so the answer cannot depend on the key
            acc = 0
            for k in range(12):
                xk = torch.cat([torch.roll(x[..., :24], 2 * k, -1), x[..., 24:]], -1)
                acc = acc + torch.roll(torch.log_softmax(model(xk)[0].reshape(-1, 24), -1).reshape(-1, 12, 2), -k, 1)
            return (acc / 12).cpu().numpy()

    def predict(t):
        k = logits(t).reshape(len(t["root"]), 24).argmax(1)
        return k // 2, k % 2
    predict.logits = logits
    return predict


def train(kind, data, epochs, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cpu"                                    # models are tiny; CPU avoids MPS GRU quirks
    model = (SeqNet() if kind == "seq" else Net(kind)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, best_state, wait = -1, None, 0
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for x, y in batches(data["train"], 128, 16, rng):
            opt.zero_grad()
            if kind == "seq":
                x, y = transpose_batch(x, y, int(rng.integers(12)))
            l = loss_fn(model(x.to(dev)), y["root"], y["qual"], y["ok_root"], y["ok_chord"])
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += l.item(); n += 1
        v = score(data["val"], predictor(model, dev))
        print(f"  epoch {ep:2d} loss {tot / max(n, 1):.3f} | val chord {v['chord']:.3f} root {v['root']:.3f}", flush=True)
        if v["chord"] > best:
            best, wait = v["chord"], 0
            best_state = {k: w.clone() for k, w in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    MODELS.mkdir(exist_ok=True)
    torch.save({"kind": kind, "state": best_state}, MODELS / f"{kind}.pt")
    return model


def top_k(tracks, predict, k=3):
    ok = n = 0
    for t in tracks:
        lg = predict.logits(t).reshape(len(t["root"]), 24)
        top = np.argsort(-lg, 1)[:, :k]
        tgt = t["root"] * 2 + np.minimum(t["qual"], 1)
        m = t["ok_chord"]
        ok += (top[m] == tgt[m, None]).any(1).sum(); n += m.sum()
    return ok / max(n, 1)


def show(name, data, predict, splits=("train", "val", "test")):
    for s in splits:
        r = score(data[s], predict)
        extra = f"  top-3 {top_k(data[s], predict):.1%}" if hasattr(predict, "logits") else ""
        print(f"{name:26s} {s:5s} chord {r['chord']:.1%}  root {r['root']:.1%}  non-majority beats {r['non_majority']:.1%}{extra}  ({r['beats']} beats)")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baselines", "train", "eval"])
    ap.add_argument("--model", default="gru", choices=["beat", "window", "gru", "seq"])
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    data = load_split()
    for k, v in data.items():
        print(f"{k}: {len(v)} tracks, {sum(int(t['ok_chord'].sum()) for t in v)} trusted maj/min beats, "
              f"{sum(int((t['ok_root'] & ~t['ok_chord']).sum()) for t in v)} root-only beats")
    if a.cmd == "baselines":
        show("oracle track majority*", data, base_oracle_majority, ("val", "test"))
        show("vocal tonic, minor", data, base_vocal_tonic, ("val", "test"))
        show("local melody note, minor", data, base_local_melody, ("val", "test"))
        print("* uses the test answers; shown as the ceiling for models that ignore the melody")
    elif a.cmd == "train":
        model = train(a.model, data, a.epochs)
        r = show(a.model, data, predictor(model, "cpu"))
        print("  test by reciter:", {k: round(float(v), 3) for k, v in r["by_reciter"].items()})
    else:
        ck = torch.load(MODELS / f"{a.model}.pt")
        model = SeqNet() if ck["kind"] == "seq" else Net(ck["kind"]); model.load_state_dict(ck["state"])
        r = show(a.model, data, predictor(model, "cpu"))
        print("  test by reciter:", {k: round(float(v), 3) for k, v in r["by_reciter"].items()})
