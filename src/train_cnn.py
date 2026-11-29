"""CNN front end on the vocal spectrogram + the same GRU (EECE 490 chapters 2 and 7).

The hand-made input (a 24-bin note histogram per beat) is replaced, or joined, by features the
network learns itself from a 120 x 8 constant-Q image per beat (data/cqt, src/extract_cqt.py).

  1. CNN over (pitch, time-in-beat): two 5x3 convolution layers, 16 filters each. Filters can
     learn held notes, glides, onsets and harmonic patterns.
  2. Pool over time (mean and max) -> 32 channels for each of the 120 pitch bins.
  3. Fold the 5 octaves together -> 32 channels x 24 pitch classes, then a 1x1 layer to 8.
     Folding makes the features key-free in the same way as the histogram: transposing the
     song shifts them along the 24 bins (apart from the edges of the 5-octave range).
  4. For each candidate root r, rotate the 24 bins so r is at 0 and run the shared GRU,
     exactly as in the current model (T.Net 'gru'), which stays transposition-equivariant.

Variants: cnn (spectrogram only) and cnn+hist (spectrogram features + the old 26 inputs).
Same split, loss, optimiser, early stopping and calibration as improve.py, so results are
directly comparable with the 4-seed baseline (45.9% validation).

Usage: python src/train_cnn.py run --variant cnn+hist --seeds 3
       python src/train_cnn.py final --variant cnn+hist
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import train_chords as T

CQT = T.ROOT / "data" / "cqt"


def add_cqt(data):
    files = {T.nf(p.stem): p for p in CQT.glob("*.npy")}
    for ts in data.values():
        for t in ts:
            X = np.load(files[T.nf(t["name"])])
            n = len(t["root"])
            c = np.zeros((n, 120, 8), np.float16)
            c[:min(n, len(X))] = X[:n]
            t["cqt"] = c
            t["xin"] = t["x"]
    return data


def pitch_roll(f0, vprob, beat_times, sr=22050, hop=512, sub=8, bins=120):
    """The singer's pitch track drawn as a (beats, 120, 8) image on the CQT grid (bin 0 = C2,
    24 bins per octave), weighted by pYIN voicing probability. Contains only the tracked melody,
    so accompaniment bleed in the vocal stem cannot reach the model (unlike the raw spectrogram)."""
    import librosa
    t = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
    ok = np.isfinite(f0) & (f0 > 0)
    b = np.full(len(f0), -1)
    b[ok] = np.round(24 * np.log2(f0[ok] / librosa.note_to_hz("C2"))).astype(int)
    ok &= (b >= 0) & (b < bins)
    edges = np.append(beat_times, beat_times[-1] + (beat_times[-1] - beat_times[-2]))
    R = np.zeros((len(beat_times), bins, sub), np.float32)
    for i in range(len(beat_times)):
        sb = np.linspace(edges[i], edges[i + 1], sub + 1)
        idx = np.searchsorted(t, sb)
        for s in range(sub):
            fr = np.arange(idx[s], max(idx[s + 1], idx[s] + 1))
            fr = fr[(fr < len(f0))]
            fr = fr[ok[fr]]
            if len(fr):
                np.add.at(R[i, :, s], b[fr], vprob[fr].astype(np.float32) / max(idx[s + 1] - idx[s], 1))
    return R.astype(np.float16)


def add_roll(data):
    """Replaces t["cqt"] by the pitch-track image (same shape, so the same network)."""
    files = {T.nf(p.stem): p for p in T.FEAT.glob("*.npz")}
    cache = T.ROOT / "data" / "roll"
    cache.mkdir(exist_ok=True)
    for ts in data.values():
        for t in ts:
            c = cache / (t["name"] + ".npy")
            if c.exists():
                R = np.load(c)
            else:
                d = np.load(files[T.nf(t["name"])])
                R = pitch_roll(d["f0"], d["vprob"], d["beat_times"].astype(float))
                np.save(c, R)
            n = len(t["root"])
            r = np.zeros((n, 120, 8), np.float16)
            r[:min(n, len(R))] = R[:n]
            t["cqt"] = r
            t["xin"] = t["x"]
    return data


class CNNGRU(nn.Module):
    def __init__(self, use_hist, ch=16, red=8, hidden=64):
        super().__init__()
        self.kind, self.use_hist = "cnn", use_hist
        self.cnn = nn.Sequential(nn.Conv2d(1, ch, (5, 3), padding=(2, 1)), nn.ReLU(),
                                 nn.Conv2d(ch, ch, (5, 3), padding=(2, 1)), nn.ReLU())
        self.red = nn.Sequential(nn.Conv1d(2 * ch, red, 1), nn.ReLU(), nn.Dropout(0.2))
        dim = red * 24 + (26 if use_hist else 0)
        self.inp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, 2)

    def pc_features(self, cqt):                       # (B, T, 120, 8) -> (B, T, red, 24)
        B, Tn = cqt.shape[:2]
        z = self.cnn(cqt.reshape(B * Tn, 1, 120, 8).float())
        z = torch.cat([z.mean(-1), z.amax(-1)], 1)    # (N, 2ch, 120)
        z = z.reshape(B * Tn, -1, 5, 24).mean(2)      # fold octaves
        return self.red(z).reshape(B, Tn, -1, 24)

    def forward(self, x, cqt):
        B, Tn, _ = x.shape
        f = self.pc_features(cqt)
        per_root = []
        for r in range(12):
            parts = [torch.roll(f, -2 * r, -1).reshape(B, Tn, -1)]
            if self.use_hist:
                parts += [torch.roll(x[..., :24], -2 * r, -1), x[..., 24:26]]
            per_root.append(torch.cat(parts, -1))
        z = torch.stack(per_root, 1).reshape(B * 12, Tn, -1)
        y = self.out(self.gru(self.inp(z))[0])
        return y.reshape(B, 12, Tn, 2).permute(0, 2, 1, 3)


def batches(tracks, length, batch, rng):
    items = [(t, s) for t in tracks for s in range(0, max(1, len(t["root"]) - length // 2), length // 2)
             if t["ok_root"][s:s + length].sum() >= 8]
    rng.shuffle(items)
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        nb = len(chunk)
        xs = np.zeros((nb, length, 26), np.float32)
        cq = np.zeros((nb, length, 120, 8), np.float16)
        y = {"root": np.zeros((nb, length), np.int64), "qual": np.zeros((nb, length), np.int64),
             "ok_root": np.zeros((nb, length), bool), "ok_chord": np.zeros((nb, length), bool),
             "conf": np.zeros((nb, length), np.float32), "s24": np.zeros((nb, length, 24), np.float32)}
        for j, (t, s) in enumerate(chunk):
            n = min(length, len(t["root"]) - s)
            xs[j, :n] = t["x"][s:s + n]
            cq[j, :n] = t["cqt"][s:s + n]
            for k in ("root", "qual", "ok_root", "ok_chord"):
                y[k][j, :n] = t[k][s:s + n]
        yield torch.from_numpy(xs), torch.from_numpy(cq), {k: torch.from_numpy(v) for k, v in y.items()}


def predictor(models, chunk=512):
    def logits(t):
        acc = 0
        with torch.no_grad():
            for m in models:
                m.eval()
                dev = next(m.parameters()).device
                # CNN in chunks (memory), then the whole track through the GRU
                f = torch.cat([m.pc_features(torch.from_numpy(t["cqt"][s:s + chunk])[None].to(dev))
                               for s in range(0, len(t["root"]), chunk)], 1)
                x = torch.from_numpy(t["x"])[None].to(dev)
                B, Tn = 1, x.shape[1]
                per_root = []
                for r in range(12):
                    parts = [torch.roll(f, -2 * r, -1).reshape(B, Tn, -1)]
                    if m.use_hist:
                        parts += [torch.roll(x[..., :24], -2 * r, -1), x[..., 24:26]]
                    per_root.append(torch.cat(parts, -1))
                z = torch.stack(per_root, 1).reshape(12, Tn, -1)
                y = m.out(m.gru(m.inp(z))[0]).reshape(1, 12, Tn, 2).permute(0, 2, 1, 3)[0]
                acc = acc + torch.log_softmax(y.reshape(-1, 24), -1).cpu()
        return (acc / len(models)).reshape(-1, 12, 2).numpy()

    def predict(t):
        k = logits(t).reshape(len(t["root"]), 24).argmax(1)
        return k // 2, k % 2
    predict.logits = logits
    return predict


def train(data, variant, seed, epochs=40):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"     # checked: matches CPU to 1e-7
    model = CNNGRU(use_hist=variant.endswith("+hist")).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, best_state, wait, curve = -1, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        t0 = time.time()
        for x, cq, y in batches(data["train"], 128, 16, rng):
            opt.zero_grad()
            y = {k: v.to(dev) for k, v in y.items()}
            l = I.loss_soft(model(x.to(dev), cq.to(dev)), y, 0.0, 0.05, 0.0)      # plain cross-entropy, as the baseline
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += l.item(); n += 1
        v = T.score(data["val"], predictor([model]))["chord"]
        curve.append((round(tot / max(n, 1), 4), round(float(v), 4)))
        print(f"  {variant} seed {seed} epoch {ep:2d} loss {tot / max(n, 1):.3f} val chord {v:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if v > best:
            best, wait = v, 0
            best_state = {k: w.clone() for k, w in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    I.EXP.mkdir(parents=True, exist_ok=True)
    best_state = {k: w.cpu() for k, w in best_state.items()}
    torch.save({"variant": variant, "state": best_state, "seed": seed}, I.EXP / f"{variant}_s{seed}.pt")
    return model, best, curve


def load(path):
    ck = torch.load(path, weights_only=False)
    m = CNNGRU(use_hist=ck["variant"].endswith("+hist")); m.load_state_dict(ck["state"])
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "final"])
    ap.add_argument("--variant", default="cnn+hist", choices=["cnn", "cnn+hist", "roll", "roll+hist"])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(8)
    data = I.add_conf(T.load_split())
    data = add_roll(data) if a.variant.startswith("roll") else add_cqt(data)
    if a.cmd == "run":
        vals = []
        for s in range(a.seeds):
            t0 = time.time()
            model, v, curve = train(data, a.variant, s)
            tr = T.score(data["train"][::4], predictor([model]))["chord"]      # training fit, on a quarter of the train tracks
            vals.append(v)
            print(f"{a.variant} seed {s}: val chord {v:.3f}  train chord {tr:.3f}  ({len(curve)} epochs, {time.time() - t0:.0f}s)", flush=True)
            I.record(f"{a.variant}_s{s}", {"val": v, "train_quarter": tr, "curve": curve})
        print(f"{a.variant} val chord mean {np.mean(vals):.3f} sd {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f}", flush=True)
    print("CNN_DONE")
