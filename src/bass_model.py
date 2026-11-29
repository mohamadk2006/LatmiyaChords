"""Is a dedicated bass-line model better than "play the root of the predicted chord"?

Data: tracks whose Demucs bass stem is clearly a real bass part (data/bass_gate.json ratio > 0.4;
synthetic check: the gate separated bass / no-bass items 12 of 12), beats with a confident chord
label and a bass note. Target: the bass note (12 pitch classes). Labels are 98% correct where a
bass exists (synthetic benchmark).

Model: the same transposition-equivariant GRU as the chord model (improve.GRUNet), trained only on
the bass note (loss on the 12 roots), early stopping on validation bass accuracy, 3 seeds.
Baseline: the root of the chord our pipeline predicts (GRU + balance + progression model).
Choice on validation only; test scored once.

Usage: python src/bass_model.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import progression as G
import train_chords as T
from evaluate import load_model

GATE = {T.nf(k): v for k, v in json.loads((T.ROOT / "data" / "bass_gate.json").read_text()).items()}


def bass_tracks(tracks):
    out = []
    for t in tracks:
        if GATE[T.nf(t["name"])]["ratio"] <= 0.4:
            continue
        rows = list(csv.DictReader((T.LABELS / (t["name"] + ".csv")).open(encoding="utf-8")))[:len(t["root"])]
        b = np.array([T.PCS.index(r["bass"]) if r["bass"] else -1 for r in rows] + [-1] * (len(t["root"]) - len(rows)))
        u = dict(t)
        u["chord_root"] = t["root"]
        u["root"] = np.where(b >= 0, b, -1)
        u["qual"] = np.full(len(b), 2)                 # quality unused: root-only loss
        u["ok_root"] = (b >= 0) & t["ok_root"]
        u["ok_chord"] = np.zeros(len(b), bool)
        out.append(u)
    return out


def accuracy(tracks, bass_of):
    ok = n = 0
    for t in tracks:
        p = bass_of(t)
        m = t["ok_root"]
        ok += (p == t["root"])[m].sum(); n += m.sum()
    return ok / max(n, 1)


def model_bass(models):
    pr = I.predictor(models)
    return lambda t: pr.logits(t).reshape(len(t["root"]), 12, 2).max(-1).argmax(1)   # best root over both slots


def train(data, seed, epochs=40):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = I.GRUNet(26, 1)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best, state, wait = -1, None, 0
    for ep in range(epochs):
        model.train()
        for x, y in I.batches(data["train"], 128, 16, rng, soft=False):
            opt.zero_grad()
            l = I.loss_soft(model(x), y, 0.0, 0.05, 0.0)
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = accuracy(data["val"], model_bass([model]))
        if v > best:
            best, wait, state = v, 0, {k: w.clone() for k, w in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(state)
    I.EXP.mkdir(parents=True, exist_ok=True)
    torch.save({"variant": "bass", "dim": 26, "n_hist": 1, "state": state, "seed": seed}, I.EXP / f"bass_s{seed}.pt")
    return model, best


if __name__ == "__main__":
    full = I.add_conf(T.load_split())
    data = {k: bass_tracks(v) for k, v in full.items()}
    I.prepare(data, "base")
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    chord = G.make_predictor(load_model("gru"), cal["major_offset"],
                             G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"])),
                             cal["progression_lambda"])
    root_of_chord = lambda t: chord(t)[0]
    for k in data:
        print(f"{k}: {len(data[k])} tracks, {sum(int(t['ok_root'].sum()) for t in data[k])} bass beats", flush=True)
    base_val = accuracy(data["val"], root_of_chord)
    print(f"baseline (root of our predicted chord): val {base_val:.1%}", flush=True)
    models, vals = [], []
    for s in range(3):
        t0 = time.time()
        m, v = train(data, s)
        models.append(m); vals.append(v)
        print(f"bass model seed {s}: val {v:.1%}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"bass model: val mean {np.mean(vals):.1%} sd {np.std(vals, ddof=1):.1%}")
    ens = model_bass(models)
    res = {"baseline_val": base_val, "model_val_seeds": vals, "ensemble_val": accuracy(data["val"], ens)}
    print(f"3-seed average model: val {res['ensemble_val']:.1%}")
    # test once, both methods, and the label ceiling "root of the labelled chord"
    res["baseline_test"] = accuracy(data["test"], root_of_chord)
    res["model_test"] = accuracy(data["test"], ens)
    res["oracle_test"] = accuracy(data["test"], lambda t: t["chord_root"])
    print(f"TEST: root of predicted chord {res['baseline_test']:.1%} | bass model {res['model_test']:.1%} | "
          f"root of the LABELLED chord (uses answers) {res['oracle_test']:.1%}")
    I.record("bass_line", res)
