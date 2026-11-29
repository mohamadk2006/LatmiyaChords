"""Improvement experiments on the frozen split (quick wins 1-3).

Variants, each a 2-layer bidirectional GRU of the same size as models/gru.pt:
  base  : the current inputs (24-bin histogram + voiced share + level), hard labels
  pos   : + where the beat sits in its bar (one-hot position 1/2/3/4+, "last beat of bar")
  bar   : pos + the vocal histogram averaged over the whole current bar
  soft  : bar inputs, trained on soft targets from the labeller's scores, weighted by confidence
Then an ensemble (chapter 6 bagging-style averaging) of 5 seeds of the best variant.

Every variant is trained with several seeds so that a difference between variants can be told
apart from seed-to-seed noise. Choices (variant, soft-label settings, major offset, progression
weight) are made on the validation reciters only; the test reciters are scored once at the end.

Usage: python src/improve.py run [--seeds 3]      # train all variants, report validation
       python src/improve.py ensemble --variant soft
       python src/improve.py final --variant soft  # test, McNemar vs current model, calibration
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
import train_chords as T

BARS = json.loads((T.ROOT / "data" / "bars.json").read_text())
SCORES = T.ROOT / "data" / "label_scores"
EXP = T.MODELS / "exp"
LOG = T.ROOT / "outputs" / "improve_results.json"


# ------------------------------------------------------------------ inputs
def bar_inputs(t):
    """Per beat: position one-hot (4), last-beat flag (1), and bar-mean histogram (24)."""
    n = len(t["root"])
    st = sorted({0, *[s for s in BARS[T.nf(t["name"])]["starts"] if 0 < s < n]})
    edges = st + [n]
    pos = np.zeros((n, 5), np.float32)
    bh = np.zeros((n, 24), np.float32)
    h = t["x"][:, :24]
    for a, b in zip(edges[:-1], edges[1:]):
        k = np.arange(b - a)
        pos[a + k, np.minimum(k, 3)] = 1
        pos[b - 1, 4] = 1
        m = h[a:b].mean(0)
        bh[a:b] = m / (m.sum() + 1e-6)
    return pos, bh


def soft_targets(t):
    """Labeller scores for the 24 maj/min classes and the stored confidence, aligned to the track."""
    p = SCORES / (t["name"] + ".npz")
    if not p.exists():
        cand = {T.nf(q.stem): q for q in SCORES.glob("*.npz")}
        p = cand.get(T.nf(t["name"]))
    d = np.load(p)
    n = len(t["root"])
    s = np.zeros((n, 24), np.float32)
    m = min(n, len(d["s24"]))
    s[:m] = d["s24"][:m]
    return s


def prepare(data, variant):
    """Builds t["xin"] (model input) and, for the soft variant, t["s24"]."""
    for ts in data.values():
        for t in ts:
            hist, rest = t["x"][:, :24], t["x"][:, 24:26]
            if variant == "base":
                t["xin"] = t["x"]
            elif variant == "song":
                # whole-song vocal histogram (key / maqam fingerprint), same for every beat;
                # rotated with the beat histogram, so the model stays key-independent
                m = hist.mean(0)
                sh = np.broadcast_to(m / (m.sum() + 1e-6), hist.shape)
                t["xin"] = np.concatenate([hist, sh, rest], 1).astype(np.float32)
            else:
                pos, bh = bar_inputs(t)
                blocks = [hist] + ([bh] if variant in ("bar", "soft") else []) + [rest, pos]
                t["xin"] = np.concatenate(blocks, 1).astype(np.float32)
            t["n_hist"] = 2 if variant in ("bar", "soft", "song") else 1
            if variant == "soft" and "s24" not in t:
                t["s24"] = soft_targets(t)
    return data


# ------------------------------------------------------------------ model
class GRUNet(nn.Module):
    """Transposition-equivariant GRU like T.Net('gru'), for inputs with n_hist 24-bin histograms
    (all rotated together for each candidate root) followed by key-free extras."""

    def __init__(self, dim, n_hist, hidden=64):
        super().__init__()
        self.kind, self.dim, self.n_hist = "gru", dim, n_hist
        self.inp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, 2)

    def rot(self, x):
        nh = 24 * self.n_hist
        hs, rest = x[..., :nh], x[..., nh:]
        out = []
        for r in range(12):
            parts = [torch.roll(hs[..., 24 * i:24 * (i + 1)], -2 * r, -1) for i in range(self.n_hist)]
            out.append(torch.cat(parts + [rest], -1))
        return torch.stack(out, 1)

    def forward(self, x):
        B, Tn, D = x.shape
        z = self.rot(x).reshape(B * 12, Tn, D)
        y = self.out(self.gru(self.inp(z))[0])
        return y.reshape(B, 12, Tn, 2).permute(0, 2, 1, 3)


def loss_soft(logits, y, alpha, tau, wconf):
    """Cross-entropy to target q = (1-alpha)*one-hot(label) + alpha*softmax(scores/tau),
    each beat weighted by min(1, confidence/wconf) (wconf=0: equal weights).
    Root-only beats (sus/power labels) train the root, as in T.loss_fn."""
    B, Tn = y["root"].shape
    logp = torch.log_softmax(logits.reshape(B, Tn, 24), -1)
    tgt = y["root"].clamp(min=0) * 2 + y["qual"].clamp(max=1)
    q = torch.nn.functional.one_hot(tgt, 24).float()
    if alpha > 0:
        q = (1 - alpha) * q + alpha * torch.softmax(y["s24"] / tau, -1)
    l_chord = -(q * logp).sum(-1)
    logp_root = torch.logsumexp(logp.reshape(B, Tn, 12, 2), -1)
    l_root = -logp_root.gather(-1, y["root"].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    w = torch.clamp(y["conf"] / wconf, max=1.0) if wconf > 0 else torch.ones_like(y["conf"])
    oc, orr = y["ok_chord"].float() * w, (y["ok_root"] & ~y["ok_chord"]).float() * w
    return ((l_chord * oc).sum() + (l_root * orr).sum()) / (y["ok_root"].float() * w).sum().clamp(min=1e-6)


def batches(tracks, length, batch, rng, soft):
    items = [(t, s) for t in tracks for s in range(0, max(1, len(t["root"]) - length // 2), length // 2)
             if t["ok_root"][s:s + length].sum() >= 8]
    rng.shuffle(items)
    D = tracks[0]["xin"].shape[1]
    for i in range(0, len(items), batch):
        chunk = items[i:i + batch]
        nb = len(chunk)
        xs = np.zeros((nb, length, D), np.float32)
        y = {"root": np.zeros((nb, length), np.int64), "qual": np.zeros((nb, length), np.int64),
             "ok_root": np.zeros((nb, length), bool), "ok_chord": np.zeros((nb, length), bool),
             "conf": np.zeros((nb, length), np.float32), "s24": np.zeros((nb, length, 24), np.float32)}
        for j, (t, s) in enumerate(chunk):
            n = min(length, len(t["root"]) - s)
            xs[j, :n] = t["xin"][s:s + n]
            for k in ("root", "qual", "ok_root", "ok_chord"):
                y[k][j, :n] = t[k][s:s + n]
            y["conf"][j, :n] = t["conf"][s:s + n]
            if soft:
                y["s24"][j, :n] = t["s24"][s:s + n]
        yield torch.from_numpy(xs), {k: torch.from_numpy(v) for k, v in y.items()}


def predictor(models):
    """Average of the members' log-softmax over the 24 chords (one member = a single model)."""
    def logits(t):
        x = torch.from_numpy(t["xin"])[None]
        acc = 0
        with torch.no_grad():
            for m in models:
                m.eval()
                acc = acc + torch.log_softmax(m(x)[0].reshape(-1, 24), -1)
        return (acc / len(models)).reshape(-1, 12, 2).numpy()

    def predict(t):
        k = logits(t).reshape(len(t["root"]), 24).argmax(1)
        return k // 2, k % 2
    predict.logits = logits
    return predict


def train(data, variant, seed, alpha=0.0, tau=0.05, wconf=0.0, epochs=40, tag=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = data["train"][0]
    model = GRUNet(t0["xin"].shape[1], t0["n_hist"])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, best_state, wait, curve = -1, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        tot = n = 0
        for x, y in batches(data["train"], 128, 16, rng, soft=alpha > 0):
            opt.zero_grad()
            l = loss_soft(model(x), y, alpha, tau, wconf)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += l.item(); n += 1
        v = T.score(data["val"], predictor([model]))["chord"]
        curve.append((round(tot / max(n, 1), 4), round(float(v), 4)))
        if v > best:
            best, wait = v, 0
            best_state = {k: w.clone() for k, w in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(best_state)
    EXP.mkdir(parents=True, exist_ok=True)
    torch.save({"variant": variant, "dim": t0["xin"].shape[1], "n_hist": t0["n_hist"], "state": best_state,
                "alpha": alpha, "tau": tau, "wconf": wconf, "seed": seed}, EXP / f"{tag or variant}_s{seed}.pt")
    return model, best, curve


def load(path):
    ck = torch.load(path, weights_only=False)
    m = GRUNet(ck["dim"], ck["n_hist"]); m.load_state_dict(ck["state"])
    return m


def add_conf(data):
    import csv
    labs = {T.nf(p.stem): p for p in T.LABELS.glob("*.csv")}
    for ts in data.values():
        for t in ts:
            rows = list(csv.DictReader(labs[T.nf(t["name"])].open(encoding="utf-8")))
            c = np.zeros(len(t["root"]), np.float32)
            v = [float(r["confidence"]) for r in rows[:len(c)]]
            c[:len(v)] = v
            t["conf"] = c
    return data


def macro_f1(tracks, predict):
    from evaluate import collect
    yt, yp, _ = collect(tracks, predict)
    F = []
    for c in np.unique(yt):
        tp = np.sum((yt == c) & (yp == c)); fp = np.sum((yt != c) & (yp == c)); fn = np.sum((yt == c) & (yp != c))
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        F.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(F))


def with_offset(predict, d):
    def logits(t):
        lg = predict.logits(t).reshape(len(t["root"]), 24).copy()
        lg[:, 0::2] += d
        return lg.reshape(-1, 12, 2)

    def f(t):
        k = logits(t).reshape(len(t["root"]), 24).argmax(1)
        return k // 2, k % 2
    f.logits = logits
    return f


def final(data, tag):
    """Calibrate on validation (major offset by macro F1, then progression weight by accuracy),
    then score the test reciters once and compare with the current model, same pipeline."""
    import progression as G
    from evaluate import collect, load_model, mcnemar
    members = [load(p) for p in sorted(EXP.glob(f"{tag}_s*.pt"))]
    singles = {f"single seed {i}": predictor([m]) for i, m in enumerate(members)}
    ens = predictor(members)
    logM = G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"]))
    offs = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    best_off = max(offs, key=lambda d: macro_f1(data["val"], with_offset(ens, d)))
    lams = [0.0, 0.25, 0.5, 1.0]
    best_lam = max(lams, key=lambda l: T.score(data["val"], G.make_predictor(ens, best_off, logM, l))["chord"])
    cur = load_model("gru")
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    # the current model needs its own inputs: score it on a copy of the split with the base features
    base = {k: [dict(t, xin=t["x"]) for t in v] for k, v in data.items()}
    rows = {}
    for name, f, ts in [("current: gru + balance + progression", G.make_predictor(cur, cal["major_offset"], logM, cal["progression_lambda"]), base),
                        ("current: gru + balance (per beat)", with_offset(cur, cal["major_offset"]), base),
                        (f"new: {tag} x{len(members)} + balance + progression", G.make_predictor(ens, best_off, logM, best_lam), data),
                        (f"new: {tag} x{len(members)} + balance (per beat)", with_offset(ens, best_off), data)] + \
                       [(f"new: {k} + balance (per beat)", with_offset(p, best_off), data) for k, p in singles.items()]:
        v, te = T.score(ts["val"], f), T.score(ts["test"], f)
        rows[name] = {"val": v["chord"], "test": te["chord"], "test_root": te["root"], "test_macro_f1": macro_f1(ts["test"], f),
                      "by_reciter": {k: float(x) for k, x in te["by_reciter"].items()}, "ok": collect(ts["test"], f)}
        print(f"{name:52s} val {v['chord']:.3f} | test chord {te['chord']:.3f} root {te['root']:.3f} macro-F1 {rows[name]['test_macro_f1']:.3f}", flush=True)
    print(f"chosen on validation: major offset {best_off}, progression weight {best_lam}")
    for a_, b_ in [("current: gru + balance + progression", f"new: {tag} x{len(members)} + balance + progression"),
                   ("current: gru + balance (per beat)", f"new: {tag} x{len(members)} + balance (per beat)")]:
        yt, yp_a, tr = rows[a_]["ok"]; _, yp_b, _ = rows[b_]["ok"]
        ok_a, ok_b = yt == yp_a, yt == yp_b
        b, c, chi2, p = mcnemar(ok_b, ok_a)
        wins = sum(ok_b[tr == i].mean() > ok_a[tr == i].mean() for i in np.unique(tr))
        loses = sum(ok_b[tr == i].mean() < ok_a[tr == i].mean() for i in np.unique(tr))
        print(f"{b_} vs {a_}: new right/old wrong {b}, old right/new wrong {c}, p {p:.4f}, tracks won/lost {wins}/{loses}")
        rows[b_]["vs_current"] = {"b": b, "c": c, "p": p, "wins": int(wins), "losses": int(loses)}
    for r in rows.values():
        r.pop("ok")
    record(f"final_{tag}", {"major_offset": best_off, "progression_lambda": best_lam, "rows": rows})


def record(key, value):
    res = json.loads(LOG.read_text()) if LOG.exists() else {}
    res[key] = value
    LOG.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "soft", "ensemble"])
    ap.add_argument("--variants", default="base,pos,bar")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variant", default="bar")
    a = ap.parse_args()
    data = add_conf(T.load_split())
    if a.cmd == "run":
        for variant in a.variants.split(","):
            prepare(data, variant)
            vals = []
            for s in range(a.seeds):
                t0 = time.time()
                _, v, curve = train(data, variant, s)
                vals.append(v)
                print(f"{variant:5s} seed {s}: val chord {v:.3f}  ({len(curve)} epochs, {time.time() - t0:.0f}s)", flush=True)
                record(f"{variant}_s{s}", {"val": v, "curve": curve})
            print(f"{variant:5s} val chord mean {np.mean(vals):.3f} sd {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f}", flush=True)
    elif a.cmd == "soft":
        prepare(data, "soft")
        for alpha, tau, wconf in [(0.0, 0.05, 0.3), (0.5, 0.05, 0.0), (0.5, 0.05, 0.3), (0.5, 0.02, 0.3), (1.0, 0.05, 0.3)]:
            tag = f"soft_a{alpha}_t{tau}_w{wconf}"
            vals = []
            for s in range(a.seeds):
                t0 = time.time()
                _, v, curve = train(data, "soft", s, alpha, tau, wconf, tag=tag)
                vals.append(v)
                print(f"{tag} seed {s}: val chord {v:.3f}  ({len(curve)} epochs, {time.time() - t0:.0f}s)", flush=True)
                record(f"{tag}_s{s}", {"val": v, "curve": curve})
            print(f"{tag} val chord mean {np.mean(vals):.3f} sd {np.std(vals, ddof=1) if len(vals) > 1 else 0:.3f}", flush=True)
    elif a.cmd == "ensemble":
        prepare(data, a.variant.split("_")[0])
        for s in range(5):
            if not (EXP / f"{a.variant}_s{s}.pt").exists():
                t0 = time.time()
                ck = torch.load(EXP / f"{a.variant}_s0.pt", weights_only=False)
                _, v, curve = train(data, ck["variant"], s, ck["alpha"], ck["tau"], ck["wconf"], tag=a.variant)
                print(f"{a.variant} seed {s}: val chord {v:.3f}  ({len(curve)} epochs, {time.time() - t0:.0f}s)", flush=True)
                record(f"{a.variant}_s{s}", {"val": v, "curve": curve})
        final(data, a.variant)
    print("IMPROVE_DONE")
