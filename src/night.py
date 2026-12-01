"""Overnight experiments (24 Nov), from the related-work report's improvement list.

Same data, split, batches, optimiser and early stopping as improve.py (base GRU), one change at a time:
  control : the base model again with this code (sanity check against improve.py's base runs)
  func    : + auxiliary chord-function head (tonic / subdominant / dominant / other, relative to the
            song's home chord), key-free because it reads features averaged over the 12 rotations
            (Yeh et al. 2021 MTHarmonizer: +3 points on symbolic data)
  rew     : class-reweighted loss, weight ~ frequency^-0.5 (ChordFormer: better per-class accuracy)
  blur    : augmentation: each training histogram spreads a random 0-50% of its mass to the
            neighbouring quarter-tone bins (intonation drift)
  merge12 : quarter-tone bins folded into the semitone below (12 pitch classes, as Western tools see it)
  gce     : generalized cross-entropy (Lq, q=0.7), robust to wrong labels (Zhang & Sabuncu 2018)
  tf      : Transformer encoder over beats instead of the GRU (TFNet)
  cap     : capacity test: hidden 256, 3 layers, no dropout, 60 epochs, no early stop; training
            accuracy logged every 5 epochs (can the model fit the labels at all?)
Validation picks; test is never touched here.

Usage: python src/night.py <variant> [--seeds 0,1,2] [--threads 2] [--device cpu]
Results appended to outputs/night_results.json (one key per variant+seed).
"""
import argparse
try:
    import fcntl                      # file lock; not available on Windows
except ImportError:
    fcntl = None
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import train_chords as T

OUT = T.ROOT / "outputs" / "night_results.json"
FUNC_MAJ = {(0, 0): 0, (9, 1): 0, (4, 1): 0, (5, 0): 1, (2, 1): 1, (7, 0): 2, (11, 1): 2}
FUNC_MIN = {(0, 1): 0, (3, 0): 0, (5, 1): 1, (8, 0): 1, (2, 1): 1, (7, 0): 2, (7, 1): 2, (10, 0): 2}


def record(key, value):
    OUT.touch()
    with OUT.open("r+") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        txt = f.read()
        res = json.loads(txt) if txt.strip() else {}
        res[key] = value
        f.seek(0); f.truncate(); f.write(json.dumps(res, indent=1))
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_UN)


def add_func(tracks):
    for t in tracks:
        mc = t["ok_chord"]
        home = Counter(zip(t["root"][mc], t["qual"][mc])).most_common(1)
        f = np.full(len(t["root"]), -1, np.int64)
        if home:
            (hr, hq), _ = home[0]
            table = FUNC_MAJ if hq == 0 else FUNC_MIN
            for i in np.where(mc)[0]:
                f[i] = table.get(((t["root"][i] - hr) % 12, int(t["qual"][i])), 3)
        t["func"] = f


def add_sub(data):
    """xin = [hist24 | first-half | second-half | held] (4 x 24, rotated together) + [voiced, level]."""
    files = {T.nf(q.stem): q for q in (T.ROOT / "data" / "features_sub").glob("*.npz")}
    for ts in data.values():
        for t in ts:
            sub = np.load(files[T.nf(t["name"])])["sub"][:len(t["root"])]
            t["xin"] = np.concatenate([t["x"][:, :24], sub, t["x"][:, 24:26]], 1).astype(np.float32)
            t["n_hist"] = 4


class Net(nn.Module):
    def __init__(self, dim, n_hist=1, hidden=64, layers=2, dropout=0.2, func=False):
        super().__init__()
        self.dim, self.n_hist = dim, n_hist
        self.inp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True, dropout=dropout)
        self.out = nn.Linear(2 * hidden, 2)
        self.fh = nn.Linear(2 * hidden, 4) if func else None

    rot = I.GRUNet.rot

    def forward(self, x, with_func=False):
        B, Tn, D = x.shape
        z = self.rot(x).reshape(B * 12, Tn, D)
        h = self.gru(self.inp(z))[0]
        y = self.out(h).reshape(B, 12, Tn, 2).permute(0, 2, 1, 3)
        if with_func:
            return y, self.fh(h.reshape(B, 12, Tn, -1).mean(1))
        return y


class TFNet(nn.Module):
    """Transformer encoder over beats, same transposition trick as Net (one root-0 scorer applied to
    the 12 rotations). A width-5 convolution gives relative position (no absolute position code), and
    songs are decoded in 128-beat windows with 64-beat hop (the training length), logits averaged."""
    def __init__(self, dim, hidden=64, layers=2, heads=4, dropout=0.2, win=128):
        super().__init__()
        self.win, self.dim, self.n_hist = win, dim, 1
        self.inp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.conv = nn.Conv1d(hidden, hidden, 5, padding=2)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(hidden, 2)

    rot = I.GRUNet.rot

    def _run(self, x):
        B, Tn, D = x.shape
        z = self.inp(self.rot(x).reshape(B * 12, Tn, D))
        z = z + torch.relu(self.conv(z.transpose(1, 2))).transpose(1, 2)
        return self.out(self.enc(z)).reshape(B, 12, Tn, 2).permute(0, 2, 1, 3)

    def forward(self, x, with_func=False):
        Tn = x.shape[1]
        if self.training or Tn <= self.win:
            return self._run(x)
        acc = torch.zeros(x.shape[0], Tn, 12, 2, device=x.device); cnt = torch.zeros(Tn, device=x.device)
        starts = list(range(0, Tn - self.win, self.win // 2)) + [Tn - self.win]
        for s in starts:
            acc[:, s:s + self.win] += torch.log_softmax(self._run(x[:, s:s + self.win]).reshape(x.shape[0], self.win, 24), -1).reshape(x.shape[0], self.win, 12, 2)
            cnt[s:s + self.win] += 1
        return acc / cnt[None, :, None, None]


def predictor(model, device):
    def logits(t):
        model.eval()
        with torch.no_grad():
            return torch.log_softmax(model(torch.from_numpy(t["xin"])[None].to(device))[0].reshape(-1, 24), -1).cpu().reshape(-1, 12, 2).numpy()

    def predict(t):
        k = logits(t).reshape(len(t["root"]), 24).argmax(1)
        return k // 2, k % 2
    predict.logits = logits
    return predict


def loss_fn(logits, y, cw=None, gce_q=0.0):
    B, Tn = y["root"].shape
    logp = torch.log_softmax(logits.reshape(B, Tn, 24), -1)
    tgt = y["root"].clamp(min=0) * 2 + y["qual"].clamp(max=1)
    lp_c = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lp_r = torch.logsumexp(logp.reshape(B, Tn, 12, 2), -1).gather(-1, y["root"].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    if gce_q > 0:
        l_c, l_r = (1 - torch.exp(gce_q * lp_c)) / gce_q, (1 - torch.exp(gce_q * lp_r)) / gce_q
    else:
        l_c, l_r = -lp_c, -lp_r
    oc, orr = y["ok_chord"].float(), (y["ok_root"] & ~y["ok_chord"]).float()
    if cw is not None:
        oc = oc * cw[tgt]
    return ((l_c * oc).sum() + (l_r * orr).sum()) / (oc.sum() + orr.sum()).clamp(min=1e-6)


def batches(tracks, length, batch, rng):
    """improve.batches (same windows, same order for a seed) plus the function targets when present."""
    items = [(t, s) for t in tracks for s in range(0, max(1, len(t["root"]) - length // 2), length // 2)
             if t["ok_root"][s:s + length].sum() >= 8]
    rng.shuffle(items)
    D = tracks[0]["xin"].shape[1]
    has_f = "func" in tracks[0]
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        nb = len(chunk)
        xs = np.zeros((nb, length, D), np.float32)
        y = {"root": np.zeros((nb, length), np.int64), "qual": np.zeros((nb, length), np.int64),
             "ok_root": np.zeros((nb, length), bool), "ok_chord": np.zeros((nb, length), bool)}
        if has_f:
            y["func"] = np.full((nb, length), -1, np.int64)
        for j, (t, s) in enumerate(chunk):
            n = min(length, len(t["root"]) - s)
            xs[j, :n] = t["xin"][s:s + n]
            for k in y:
                y[k][j, :n] = t[k][s:s + n]
        yield torch.from_numpy(xs), {k: torch.from_numpy(v) for k, v in y.items()}


def blur(x, rng, n_hist):
    """Spread a random share of each histogram's mass to its two neighbouring bins."""
    a = torch.from_numpy(rng.uniform(0, 0.5, (x.shape[0], 1, 1)).astype(np.float32))
    h = x[..., :24]
    hb = (1 - a) * h + a / 2 * (torch.roll(h, 1, -1) + torch.roll(h, -1, -1))
    return torch.cat([hb, x[..., 24:]], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--labels", default="labels")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    v, dev = a.variant, torch.device(a.device)
    T.LABELS = T.ROOT / "data" / a.labels
    tag = a.tag or v
    data = I.prepare(I.add_conf(T.load_split()), "base")
    flags = set(v.split("+"))
    nh, D = 1, 26
    if "sub" in flags:   # 29 Nov: + first-half, second-half and held-note histograms (src/subbeat_features.py)
        add_sub(data); nh, D = 4, 98
    gq = next((float(f[5:]) for f in flags if f.startswith("gce_q")), 0.7 if "gce" in flags else 0.0)
    if "merge12" in flags:
        for ts in data.values():
            for t in ts:
                x = t["xin"].copy()
                x[:, 0:24:2] += x[:, 1:24:2]; x[:, 1:24:2] = 0
                t["xin"] = x
    if "func" in flags:
        for ts in data.values():
            add_func(ts)
    cw = None
    if v == "rew":
        cnt = np.ones(24)
        for t in data["train"]:
            k = t["root"][t["ok_chord"]] * 2 + t["qual"][t["ok_chord"]]
            cnt += np.bincount(k, minlength=24)
        w = (cnt / cnt.mean()) ** -0.5
        cw = torch.tensor(w / (w * cnt).sum() * cnt.sum(), dtype=torch.float32, device=dev)
    cap = v == "cap"
    epochs, patience = (60, 10 ** 9) if cap else (40, 6)
    for seed in [int(s) for s in a.seeds.split(",")]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if "tf" in flags:
            model = TFNet(26).to(dev)
        else:
            wide = "wide" in flags   # 27 Nov: hidden 128, 3 layers, regular training (more data -> more capacity?)
            model = Net(D, n_hist=nh, hidden=256 if cap else 128 if wide else 64, layers=3 if cap or wide else 2,
                        dropout=0.0 if cap else 0.2, func="func" in flags).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3 if cap or "wide" in flags else 2e-3, weight_decay=0 if cap else 1e-5)
        f = predictor(model, dev)
        best, best_state, wait, curve, t0 = -1, None, 0, [], time.time()
        for ep in range(1, epochs + 1):
            model.train()
            tot = n = 0
            for x, y in batches(data["train"], 128, 16, rng):
                if "blur" in flags:
                    x = blur(x, rng, 1)
                x = x.to(dev); y = {k: w.to(dev) for k, w in y.items()}
                opt.zero_grad()
                if "func" in flags:
                    out, fl = model(x, with_func=True)
                    l = loss_fn(out, y, None, gq)
                    l = l + 0.3 * func_loss(fl, y)
                else:
                    l = loss_fn(model(x), y, cw, gq)
                l.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += l.item(); n += 1
            val = T.score(data["val"], f)["chord"]
            row = [ep, round(tot / max(n, 1), 4), round(float(val), 4)]
            if cap and ep % 5 == 0:
                row.append(round(float(T.score(data["train"], f)["chord"]), 4))
                print(f"cap seed {seed} ep {ep}: loss {row[1]} val {val:.3f} train {row[3]:.3f} ({time.time() - t0:.0f}s)", flush=True)
            curve.append(row)
            if val > best:
                best, wait = val, 0
                best_state = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
            else:
                wait += 1
            # 29 Nov: one line per epoch, read by src/cv_progress.py (progress viewer)
            print(f"PROGRESS epoch {ep}/{epochs} val {val:.4f} best {best:.4f} wait {wait}/{patience} "
                  f"secs {time.time() - t0:.0f}", flush=True)
            if wait >= patience:
                break
        model.load_state_dict(best_state)
        tr = T.score(data["train"], f)["chord"]
        I.EXP.mkdir(parents=True, exist_ok=True)
        torch.save({"variant": v, "state": best_state, "seed": seed, "cap": cap}, I.EXP / f"night_{tag}_s{seed}.pt")
        res = {"val": float(best), "train_at_best": float(tr), "epochs": len(curve), "secs": round(time.time() - t0), "curve": curve}
        record(f"{tag}_s{seed}", res)
        print(f"{tag} seed {seed}: val {best:.3f} train {tr:.3f} ({len(curve)} epochs, {time.time() - t0:.0f}s)", flush=True)
    print("NIGHT_DONE", v)


def func_loss(fl, y):
    if "func" not in y:
        return fl.sum() * 0
    f = y["func"]
    m = f >= 0
    if not m.any():
        return fl.sum() * 0
    return nn.functional.cross_entropy(fl[m], f[m])


if __name__ == "__main__":
    main()
