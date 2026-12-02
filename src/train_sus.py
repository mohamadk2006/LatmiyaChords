"""36-chord model: major, minor and one "sus" chord on each of the 12 notes (1 Dec).

Why: about 16% of the trusted label beats are sus2 / sus4 / power chords (600-song sample: sus4 7.2%,
sus2 5.8%, 5 3.3%). The 24-chord model can never name them, and the scores so far skipped those beats.

One sus type, not two: Csus2 (C D G) and Gsus4 (G C D) are the same three notes; only the bass tells them
apart, and the model hears only the voice. So every sus chord is stored as a sus4: sus2 on r becomes sus4 on
r + 7 (Csus2 -> Gsus4). Power chords (5) stay off the menu: their beats keep only the root target, as before.

Built on the existing model, not trained from zero: each 36-chord network starts as a copy of the matching
24-chord network (same fold, same seed; the plugin's gcev5 for the final model). Everything it learned about
major and minor is kept (network weights and the major/minor outputs); only a third output per note, "sus", is
added (started as the mean of the major and minor outputs, at about the share sus has in the labels), and the network then keeps
practising on the same songs with the sus labels included. Same recipe otherwise as `night.py gce`:
generalized cross-entropy q = 0.7, Adam (lr 1e-3 for this continued training), windows of 128 beats, early
stopping on validation. Fair: the starting network never heard the fold's test reciters either.
Models are written into the repository (never to the data drive):
  cross-validation: models/exp_sus/sus_f<k>_s<seed>.pt   (5 folds x 3 seeds, data/cv/fold<k>_v5.json)
  plugin candidate: models/sus_s<seed>.pt                 (3 seeds, data/split_v5.json, from models/gcev5_s<seed>.pt)

  python src/train_sus.py all [--jobs 6] [--threads 2] [--device cpu|mps]   train all 18 (skips finished ones),
                                                                            live progress, then eval
  python src/train_sus.py train --folds 0 --seeds 0 [--max-epochs 1]      one or a few networks
  python src/train_sus.py train --final --seeds 0,1,2                     the plugin candidate
  python src/train_sus.py eval [--seeds 0,1,2]                            -> outputs/sus_eval.json

Evaluation, per fold, against the 24-chord fold models with the same seeds (models/exp/night_cv2034_f<k>_s<seed>.pt),
each menu as an ensemble of its seeds: both get a major offset and a progression weight chosen on the fold's validation reciters (the progression table
of each is fit on the fold's training labels), then the test songs are scored once on three rules:
  majmin : exact chord on beats labelled major / minor (the score used so far; does sus cost accuracy there?)
  all    : exact chord on all major / minor / sus beats (the 24-chord model can never get a sus beat)
  close  : the chord shares at least 2 of its 3 notes with the label (on the same beats as "all")
On Windows run with PYTHONUTF8=1 and LATMIYA_DRIVE=<drive>/LatmiyaChords.
"""
import argparse
import csv
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import night as N
import progression as G
import train_chords as T

ROOT = T.ROOT
NQ = 3                                   # chord types per root: 0 major, 1 minor, 2 sus (stored as sus4)
QNAME = ["", "m", "sus4"]
NOTES = {0: (0, 4, 7), 1: (0, 3, 7), 2: (0, 5, 7)}
nf = lambda s: unicodedata.normalize("NFC", s)


# ------------------------------------------------------------------ data
_INDEX = {}


def index(folder):
    """{NFC name: path} for a data folder, listed once (the folders hold ~7,400 files on a USB drive)."""
    if folder not in _INDEX:
        d = ROOT / "data" / folder
        _INDEX[folder] = {nf(Path(f).stem): d / f for f in os.listdir(d)}
    return _INDEX[folder]


def load_track(name, reciter):
    d = np.load(index("features")[nf(name)])
    rows = list(csv.DictReader(index("labels")[nf(name)].open(encoding="utf-8")))
    n = min(len(rows), len(d["hist24"]))
    h = d["hist24"][:n].astype(np.float32)
    h = h / (h.sum(1, keepdims=True) + 1e-6)
    x = np.concatenate([h, d["voiced"][:n, None], d["level"][:n, None]], 1).astype(np.float32)
    root = np.array([int(r["root"]) for r in rows[:n]])
    qs = [r["quality"] for r in rows[:n]]
    conf = np.array([float(r["confidence"]) for r in rows[:n]], np.float32)
    q36 = np.full(n, 3)                                   # 3 = not on the 36-chord menu (power chord, no chord)
    bass = root.copy()                                    # the labeller's own root (Csus2 stays C), for the naming rule
    for i, q in enumerate(qs):
        if q in ("maj", ""):
            q36[i] = 0
        elif q == "m":
            q36[i] = 1
        elif q == "sus4":
            q36[i] = 2
        elif q == "sus2" and root[i] >= 0:
            q36[i] = 2; root[i] = (root[i] + 7) % 12      # Csus2 = Gsus4
    ok_root = (root >= 0) & (conf > T.CONF_CUT)
    t = {"name": name, "reciter": reciter, "x": x, "xin": x, "root": root, "qual": q36, "bass": bass,
         "ok_root": ok_root, "ok_chord": ok_root & (q36 < 3)}
    # the 24-chord view of the same beats (sus and power chords: root only), for the old model's scoring
    t["ok_majmin"] = ok_root & (q36 < 2)
    return t


# Smoke test (--smoke N): N songs per part, everything written under *_smoke names, so the whole pipeline
# (train, save, resume, evaluate) can be checked in minutes without touching the real models or results.
SMOKE = int(os.environ.get("SUS_SMOKE", "0"))
TAG = "_smoke" if SMOKE else ""


def load_fold(k, parts=("train", "val", "test")):
    """Songs of cross-validation fold k, or of the plugin model's split (data/split_v5.json) when k is "final"."""
    split = "split_v5.json" if k == "final" else f"cv/fold{k}_v5.json"
    f = json.loads((ROOT / "data" / split).read_text(encoding="utf-8"))
    have = set(index("labels")) & set(index("features"))
    return {p: [load_track(t["track"], t["reciter"]) for t in f[p] if nf(t["track"]) in have][:SMOKE or None]
            for p in parts}


def start_path(k, seed):
    """The 24-chord network a 36-chord network starts from."""
    return ROOT / "models" / ("gcev5_s%d.pt" % seed if k == "final" else f"exp/night_cv2034_f{k}_s{seed}.pt")


def out_path(k, seed):
    if SMOKE:                          # every smoke-test file in one folder, never matched by the real file names
        return ROOT / "models" / "exp_sus_smoke" / f"sus_f{k}_s{seed}.pt"
    return ROOT / "models" / (f"sus_s{seed}.pt" if k == "final" else f"exp_sus/sus_f{k}_s{seed}.pt")


# ------------------------------------------------------------------ model
class Net36(N.Net):
    """night.Net with 3 chord types per root: output (B, T, 12, 3)."""

    def __init__(self, dim=26, hidden=64, layers=2, dropout=0.2):
        super().__init__(dim, hidden=hidden, layers=layers, dropout=dropout)
        self.out = nn.Linear(2 * hidden, NQ)

    def start_from(self, path24):
        """Copy a trained 24-chord network: all its weights, its major and minor outputs unchanged; the new sus
        output starts as the mean of the two, with its bias raised by 3 so that the network starts out giving sus
        about the share it has in the labels (measured on 40 fold-0 training songs, 1 Dec: bias +3 -> 8.5% of
        the probability on sus, vs ~7% sus among trusted training beats; -2 -> 0.1%, 0 -> 0.6%, +2 -> 3.8%).
        Too small a start would stall learning: the noise-robust loss (GCE) gives little weight to targets the
        network finds very unlikely."""
        st = torch.load(path24, weights_only=False)["state"]
        own = self.state_dict()
        for name, w in st.items():
            if not name.startswith("out."):
                own[name] = w.clone()
        W, b = st["out.weight"], st["out.bias"]
        own["out.weight"][:2] = W; own["out.bias"][:2] = b
        own["out.weight"][2] = W.mean(0); own["out.bias"][2] = b.mean() + 3.0
        self.load_state_dict(own)
        return self

    def forward(self, x, with_func=False):
        B, Tn, D = x.shape
        z = self.rot(x).reshape(B * 12, Tn, D)
        h = self.gru(self.inp(z))[0]
        return self.out(h).reshape(B, 12, Tn, NQ).permute(0, 2, 1, 3)


def loss_fn(logits, y, gce_q=0.7):
    """night.loss_fn for 36 classes: full chord target on menu beats, root-only target on the others."""
    B, Tn = y["root"].shape
    logp = torch.log_softmax(logits.reshape(B, Tn, 12 * NQ), -1)
    tgt = y["root"].clamp(min=0) * NQ + y["qual"].clamp(max=NQ - 1)
    lp_c = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lp_r = torch.logsumexp(logp.reshape(B, Tn, 12, NQ), -1).gather(-1, y["root"].clamp(min=0).unsqueeze(-1)).squeeze(-1)
    l_c, l_r = (1 - torch.exp(gce_q * lp_c)) / gce_q, (1 - torch.exp(gce_q * lp_r)) / gce_q
    oc, orr = y["ok_chord"].float(), (y["ok_root"] & ~y["ok_chord"]).float()
    return ((l_c * oc).sum() + (l_r * orr).sum()) / (oc.sum() + orr.sum()).clamp(min=1e-6)


def logp36(model, t):
    model.eval()
    with torch.no_grad():
        return torch.log_softmax(model(torch.from_numpy(t["xin"])[None])[0].reshape(-1, 12 * NQ), -1).numpy()


def val_exact(model, tracks):
    h = n = 0
    for t in tracks:
        k = logp36(model, t).argmax(1)
        m = t["ok_chord"]
        h += ((k == t["root"] * NQ + t["qual"]) & m).sum(); n += m.sum()
    return h / max(n, 1)


def train(k, seed, max_epochs=20, patience=4, threads=4, device="cpu"):
    """Continue training from the matching 24-chord network; keep the best epoch on validation."""
    torch.set_num_threads(threads)
    dev = torch.device(device)
    t0 = time.time()
    d = load_fold(k, ("train", "val"))
    print(f"fold {k} seed {seed}: {len(d['train'])} train / {len(d['val'])} val songs loaded in {time.time() - t0:.0f} s", flush=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net36().start_from(start_path(k, seed)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    model.cpu()
    v0 = float(val_exact(model, d["val"]))
    model.to(dev)
    print(f"fold {k} seed {seed} epoch 0 (copied 24-chord network, sus not learned yet): val {v0:.4f}", flush=True)
    best, state, wait, curve = v0, {a: w.detach().cpu().clone() for a, w in model.state_dict().items()}, 0, [[0, None, round(v0, 4)]]
    for ep in range(1, max_epochs + 1):
        te = time.time()
        model.train()
        tot = nb = 0
        for x, y in N.batches(d["train"], 128, 16, rng):
            x = x.to(dev); y = {a: w.to(dev) for a, w in y.items()}
            opt.zero_grad()
            l = loss_fn(model(x), y)
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += l.item(); nb += 1
        model.cpu()
        v = float(val_exact(model, d["val"]))
        model.to(dev)
        curve.append([ep, round(tot / max(nb, 1), 4), round(v, 4)])
        if v > best:
            best, wait, state = v, 0, {a: w.detach().cpu().clone() for a, w in model.state_dict().items()}
        else:
            wait += 1
        print(f"fold {k} seed {seed} epoch {ep}: loss {tot / max(nb, 1):.4f} val {v:.4f} best {best:.4f} "
              f"({time.time() - te:.0f} s this epoch)", flush=True)
        if wait >= patience:
            break
    path = out_path(k, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": state, "fold": k, "seed": seed, "val": best, "val_start": v0, "curve": curve,
                "started_from": str(start_path(k, seed).relative_to(ROOT)),
                "recipe": "night.py gce continued from the 24-chord network, 36 chords (sus2 stored as sus4 on root+7)"}, path)
    print(f"DONE saved {path.relative_to(ROOT)}: val {v0:.4f} -> {best:.4f}, {len(curve) - 1} epochs, {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ evaluation
def fit_moves(tracks, nq, label):
    """Key-independent chord moves P[q_now, interval, q_next] between consecutive labelled bars."""
    C = np.ones((nq, 12, nq))
    for t in tracks:
        lab = bar_labels(t, label(t))
        for a, b in zip(lab, lab[1:]):
            if a >= 0 and b >= 0:
                C[a % nq, (b // nq - a // nq) % 12, b % nq] += 1
    P = C / C.sum((1, 2), keepdims=True)
    M = np.zeros((12 * nq, 12 * nq))
    for a in range(12 * nq):
        for b in range(12 * nq):
            M[a, b] = np.log(P[a % nq, (b // nq - a // nq) % 12, b % nq])
    return M


def bar_labels(t, lab):
    out = []
    for s, e in G.bar_bounds(t):
        v = lab[s:e][lab[s:e] >= 0]
        if len(v) >= 2:
            c, n = np.unique(v, return_counts=True)
            out.append(int(c[n.argmax()]) if n.max() >= 0.5 * len(v) else -1)
        else:
            out.append(-1)
    return out


def decode(logp, t, M, lam):
    bounds = G.bar_bounds(t)
    E = np.stack([logp[s:e].mean(0) for s, e in bounds])
    D, back = E[0].copy(), []
    for e in E[1:]:
        S = D[:, None] + lam * M
        back.append(S.argmax(0)); D = S.max(0) + e
    path = [int(D.argmax())]
    for bk in reversed(back):
        path.append(int(bk[path[-1]]))
    k = np.zeros(len(logp), int)
    for (s, e), c in zip(bounds, path[::-1]):
        k[s:e] = c
    return k


def boost(lp, off, nq):
    lp = lp.copy(); lp[:, 0::nq] += off
    return lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)


def notes(root, q):
    return {(root + i) % 12 for i in NOTES[q]}


def sus_names(pr, pq):
    """Naming rule for the bass: a sus chord stored as sus4 on R has the same notes as sus2 on R+5
    (Gsus4 = G C D = Csus2). Per run of the same decoded chord, call it by the root that equals the root of the
    nearest major/minor chord before or after it (the closer one; before wins a tie); if neither matches, sus4.
    Returns the bass root per beat (-1 where the chord is not sus)."""
    runs, s = [], 0
    for i in range(1, len(pr) + 1):
        if i == len(pr) or pr[i] != pr[s] or pq[i] != pq[s]:
            runs.append((s, i, int(pr[s]), int(pq[s]))); s = i
    out = np.full(len(pr), -1)
    for j, (s, e, r, q) in enumerate(runs):
        if q != 2:
            continue
        cand = {r, (r + 5) % 12}
        prev = next(((s - b[1], b[2]) for b in reversed(runs[:j]) if b[3] < 2), None)
        nxt = next(((b[0] - e, b[2]) for b in runs[j + 1:] if b[3] < 2), None)
        name = r
        for _, root in sorted([x for x in (prev, nxt) if x], key=lambda x: x[0]):
            if root in cand:
                name = root; break
        out[s:e] = name
    return out


def rules(t, pr, pq):
    """Per beat (hits, beats) for each score (pq in 0/1/2 = major/minor/sus).
      majmin, all, close : the three accuracy rules (see the module docstring)
      sus_prec  : when the model says sus, how often the label is that sus chord
      sus_rec   : of the beats labelled sus, how many the model gets exactly
      sus_root  : on beats labelled sus, the model's root is one of the chord's two names (Gsus4 / Csus2);
                  fair to the 24-chord model too, which cannot say sus but can still find the root
      bass_rule : on beats labelled sus and predicted exactly, the naming rule gives the labeller's root
      bass_sus4 : the same, when every sus chord is simply called sus4 (the rule has to beat this)"""
    m_all, m_mm = t["ok_chord"], t["ok_majmin"]
    exact = (pr == t["root"]) & (pq == t["qual"])
    close = np.array([len(notes(a, b) & notes(c, d)) >= 2 if m else False
                      for a, b, c, d, m in zip(pr, pq, t["root"], np.minimum(t["qual"], 2), m_all)])
    lab_sus = m_all & (t["qual"] == 2)
    said_sus = m_all & (pq == 2)
    either = (pr == t["root"]) | (pr == (t["root"] + 5) % 12)
    named = sus_names(pr, pq)
    hit = exact & lab_sus
    c = lambda h, m: (int((h & m).sum()), int(m.sum()))
    return {"majmin": c(exact, m_mm), "all": c(exact, m_all), "close": c(close, m_all),
            "sus_prec": c(exact, said_sus), "sus_rec": c(exact, lab_sus), "sus_root": c(either, lab_sus),
            "bass_rule": c(named == t["bass"], hit), "bass_sus4": c(pr == t["bass"], hit)}


def evaluate(folds, seeds):
    """Each menu as the mean of its networks' log-probabilities over the given seeds (3 = as in the plugin)."""
    rows = {"24": [], "36": []}
    meta = []
    for k in folds:
        t0 = time.time()
        d = load_fold(k)
        olds, news = [], []
        for sd in seeds:
            m = N.Net(26); m.load_state_dict(torch.load(start_path(k, sd), weights_only=False)["state"]); m.eval(); olds.append(m)
            m = Net36(); m.load_state_dict(torch.load(out_path(k, sd), weights_only=False)["state"]); m.eval(); news.append(m)
        with torch.no_grad():
            L24 = {t["name"]: sum(torch.log_softmax(m(torch.from_numpy(t["xin"])[None])[0].reshape(-1, 24), -1) for m in olds).numpy() / len(olds)
                   for p in ("val", "test") for t in d[p]}
        L36 = {t["name"]: sum(logp36(m, t) for m in news) / len(news) for p in ("val", "test") for t in d[p]}
        M24 = fit_moves(d["train"], 2, lambda t: np.where(t["ok_majmin"], t["root"] * 2 + np.minimum(t["qual"], 1), -1))
        M36 = fit_moves(d["train"], 3, lambda t: np.where(t["ok_chord"], t["root"] * 3 + np.minimum(t["qual"], 2), -1))
        fold = {"fold": k}
        for name, L, M, nq, score_rule in (("24", L24, M24, 2, "majmin"), ("36", L36, M36, 3, "all")):
            def run(t, off, lam):
                c = decode(boost(L[t["name"]], off, nq), t, M, lam)
                return c // nq, c % nq

            def val_score(off, lam):
                h = n = 0
                for t in d["val"]:
                    a, b = rules(t, *run(t, off, lam))[score_rule]; h += a; n += b
                return h / max(n, 1)
            off, lam = max(((o, l) for o in (0.0, 0.25, 0.5, 0.75, 1.0) for l in (0.0, 0.25, 0.5, 1.0)),
                           key=lambda p: val_score(*p))
            fold[name] = {"offset": off, "lambda": lam}
            for t in d["test"]:
                r = rules(t, *run(t, off, lam))
                rows[name].append({"name": nf(t["name"]), "reciter": t["reciter"], **{a: list(b) for a, b in r.items()}})
        meta.append(fold)
        print(f"fold {k} ({time.time() - t0:.0f} s): {fold}", flush=True)
    rng = np.random.default_rng(0)
    out = {"seeds": list(seeds), "folds": meta, "rules": {}}
    print(f"\n{len(rows['24'])} test songs, {len(seeds)} network(s) per fold (seeds {list(seeds)}) for both menus")
    print(f"{'rule':8s}{'24 chords':>11s}{'36 chords':>11s}{'diff':>8s}{'95% range (reciters)':>24s}{'beats':>9s}")
    for rule in ("majmin", "all", "close"):
        a = {nm: (sum(r[rule][0] for r in rows[nm]), sum(r[rule][1] for r in rows[nm])) for nm in rows}
        rec = {}
        for r24, r36 in zip(rows["24"], rows["36"]):
            x = rec.setdefault(r24["reciter"], [0, 0, 0]); x[0] += r24[rule][0]; x[1] += r36[rule][0]; x[2] += r24[rule][1]
        H = np.array(list(rec.values()))
        boots = [(lambda i: (H[i, 1].sum() - H[i, 0].sum()) / max(H[i, 2].sum(), 1))(rng.integers(0, len(H), len(H)))
                 for _ in range(5000)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        acc24, acc36 = a["24"][0] / a["24"][1], a["36"][0] / a["36"][1]
        print(f"{rule:8s}{acc24 * 100:10.1f}%{acc36 * 100:10.1f}%{(acc36 - acc24) * 100:+7.1f}  [{lo * 100:+5.1f}, {hi * 100:+5.1f}] pts{a['24'][1]:9d}")
        out["rules"][rule] = {"24": acc24, "36": acc36, "diff": acc36 - acc24, "ci_reciters": [lo, hi], "beats": a["24"][1]}
    print(f"\nsus chords{'24 chords':>21s}{'36 chords':>21s}")
    for rule, label in (("sus_prec", "precision (says sus)"), ("sus_rec", "recall (labelled sus)"),
                        ("sus_root", "root on sus beats"), ("bass_rule", "bass: naming rule"),
                        ("bass_sus4", "bass: always sus4")):
        res, cells = {}, ""
        for nm in rows:
            h, n = sum(r[rule][0] for r in rows[nm]), sum(r[rule][1] for r in rows[nm])
            res[nm] = {"rate": h / n if n else None, "beats": n}
            cells += f"{h / n * 100:9.1f}% of {n:7d}" if n else f"{'-':>21s}"
        print(f"{label:22s}{cells}")
        out["rules"][rule] = res
    out["rows"] = rows
    path = ROOT / "outputs" / f"sus_eval{TAG}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {path.relative_to(ROOT)}")


def run_all(jobs, threads, device, max_epochs, seeds):
    """Train every missing network (5 folds x seeds, then the plugin candidate) several at a time, with a
    progress table every 30 s, then run the evaluation. Logs: models/exp_sus/logs/<job>.log."""
    import subprocess
    todo = [(k, sd) for k in list(range(5)) + ["final"] for sd in seeds]
    logs = ROOT / "models" / f"exp_sus{TAG}" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1")
    running, queue, t0 = {}, [j for j in todo if not out_path(*j).exists()], time.time()
    print(f"{len(todo) - len(queue)} of {len(todo)} networks already trained; training {len(queue)}, {jobs} at a time", flush=True)
    while queue or running:
        while queue and len(running) < jobs:
            k, sd = queue.pop(0)
            args = [sys.executable, str(Path(__file__)), "train", "--seeds", str(sd), "--threads", str(threads),
                    "--device", device, "--max-epochs", str(max_epochs)] + (["--final"] if k == "final" else ["--folds", str(k)])
            f = open(logs / f"f{k}_s{sd}.log", "w", encoding="utf-8")
            running[(k, sd)] = (subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, env=env), f)
        time.sleep(30)
        print(f"--- {time.strftime('%H:%M')} ({(time.time() - t0) / 60:.0f} min) ---", flush=True)
        for j in todo:
            lf = logs / f"f{j[0]}_s{j[1]}.log"
            last = lf.read_text(encoding="utf-8").strip().splitlines()[-1:] if lf.exists() else []
            state = "done" if out_path(*j).exists() else ("running" if j in running else "waiting")
            print(f"  fold {j[0]!s:5s} seed {j[1]}  {state:8s} {last[0][:110] if last and state != 'waiting' else ''}", flush=True)
        for j, (p, f) in list(running.items()):
            if p.poll() is not None:
                f.close(); del running[j]
                if p.returncode != 0:
                    print(f"!! fold {j[0]} seed {j[1]} failed (exit {p.returncode}); see {logs / f'f{j[0]}_s{j[1]}.log'}", flush=True)
    missing = [j for j in todo if not out_path(*j).exists()]
    if missing:
        sys.exit(f"not trained: {missing}; fix the error in the logs and run the same command again (finished ones are kept)")
    print(f"all {len(todo)} networks trained in {(time.time() - t0) / 60:.0f} min; evaluating", flush=True)
    evaluate(range(5), seeds)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "all"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--final", action="store_true", help="train the plugin candidate (data/split_v5.json) instead of folds")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=6, help="networks trained at the same time (all)")
    ap.add_argument("--device", default="cpu", help="cpu, or mps on a Mac")
    ap.add_argument("--smoke", type=int, default=0,
                    help="quick check of the whole pipeline: N songs per part, outputs under *_smoke names")
    a = ap.parse_args()
    if a.smoke and not SMOKE:          # re-run with the setting in the environment, so the training subprocesses get it too
        import subprocess
        sys.exit(subprocess.call([sys.executable] + sys.argv, env=dict(os.environ, SUS_SMOKE=str(a.smoke))))
    folds = ["final"] if a.final else [int(f) for f in a.folds.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    if a.cmd == "train":
        for k in folds:
            for sd in seeds:
                train(k, sd, a.max_epochs, threads=a.threads, device=a.device)
    elif a.cmd == "eval":
        evaluate(folds, seeds)
    else:
        run_all(a.jobs, a.threads, a.device, a.max_epochs, seeds)
