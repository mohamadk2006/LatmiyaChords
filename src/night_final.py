"""Compare models trained overnight on a common yardstick.

Label sets (same beats, same features, only the labels differ):
  old        : data/labels (our labeller, confidence > 0.08, maj/min)  -- what every earlier number used
  v3         : data/labels_v3 (Chordino, trusted where Chordino == BTC)
  consensus  : data/labels_consensus (Chordino == BTC == old confident label): 96-99.7% right on the
               synthetic benchmark, the cleanest labels we have, but biased to clear beats
Each model: ensemble of its seeds (mean log-softmax); per beat with the major offset chosen on
validation (macro F1 against the model's own training labels), then + progression model (transitions
fit on the same training labels, lambda chosen on validation).
Usage: python src/night_final.py val                 # validation only, all candidate tags
       python src/night_final.py test <tag> [<tag>]  # once, for the chosen models (+ McNemar)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import night as N
import progression as G
import train_chords as T
import metrics_std as M

SETS = {"old": "labels", "v3": "labels_v3", "consensus": "labels_consensus"}
TAGS = {   # tag -> (label set it was trained on, variant)
    "control": ("old", "control"), "func": ("old", "func"), "rew": ("old", "rew"), "blur": ("old", "blur"),
    "merge12": ("old", "merge12"), "gce": ("old", "gce"), "v3": ("v3", "control"), "v3func": ("v3", "func"),
    "gce+func": ("old", "gce+func"), "gce+blur": ("old", "gce+blur"), "gce_q0.5": ("old", "gce_q0.5"),
    "gce_q0.9": ("old", "gce_q0.9"), "v3gce": ("v3", "gce"), "tf": ("old", "tf+gce"),
    "ftsmall": ("old", "ft+small"), "ftbig": ("old", "ft+big"), "gcev2": ("old_v2", "gce"),
    "gcev3": ("old_v3", "gce"),
    "gcev4": ("old_v4", "gce"), "widev4": ("old_v4", "gce+wide"),
    "gcev5": ("old_v5", "gce"),
    "widev5": ("old_v5", "gce+wide"), "subv3": ("old_sub", "gce+sub"), "gcef72": ("old_f72", "gce"), "gcef76": ("old_f76", "gce"), "gceyes": ("old_yes", "gce"),
}


def load_sets():
    out = {}
    for k, d in SETS.items():
        T.LABELS = T.ROOT / "data" / d
        out[k] = I.prepare(T.load_split(), "base")
    T.LABELS = T.ROOT / "data" / "labels"
    import os  # 26 Nov: same val/test, training set + 128 songs of 22 new reciters (data/split_v2.json)
    os.environ["SPLIT"] = "split_v2.json"
    out["old_v2"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v3.json"   # 27 Nov: + 493 more new songs, 30 reciters (723 train songs)
    out["old_v3"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v4.json"   # 27 Nov evening: 992 train songs
    out["old_v4"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v5.json"   # 28 Nov: 2034 train songs (all analysis done)
    out["old_v5"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v5f72.json"   # 28 Nov: stricter label filters on the 2034 songs
    out["old_f72"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v5f76.json"   # 28 Nov: stricter label filters on the 2034 songs
    out["old_f76"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v5yes.json"   # 28 Nov: stricter label filters on the 2034 songs
    out["old_yes"] = I.prepare(T.load_split(), "base")
    os.environ["SPLIT"] = "split_v3.json"   # 29 Nov: same songs as gcev3, + sub-beat/held-note inputs
    out["old_sub"] = I.prepare(T.load_split(), "base"); N.add_sub(out["old_sub"])
    os.environ["SPLIT"] = "split.json"
    return out


def models(tag):
    ms = []
    for p in sorted(I.EXP.glob(f"night_{tag}_s*.pt")):
        ck = torch.load(p, weights_only=False)
        fl = ck["variant"].split("+")
        m = (N.TFNet(26) if "tf" in fl else N.Net(26, hidden=256, layers=3) if "big" in fl
             else N.Net(98, n_hist=4) if "sub" in fl
             else N.Net(26, hidden=128, layers=3) if "wide" in fl
             else N.Net(26, func="func" in fl))
        m.load_state_dict(ck["state"]); m.eval()
        ms.append(m)
    return ms


_SUB = {}


def sub_input(t):
    """[hist24 | first | second | held | voiced, level] for a track loaded with the plain 26 inputs."""
    if not _SUB:
        _SUB.update({T.nf(q.stem): q for q in (T.ROOT / "data" / "features_sub").glob("*.npz")})
    sub = np.load(_SUB[T.nf(t["name"])])["sub"][:len(t["root"])]
    return np.concatenate([t["x"][:, :24], sub, t["x"][:, 24:26]], 1).astype(np.float32)


def ens(ms, merge=False):
    def logits(t):
        x = t["xin"]
        if getattr(ms[0], "dim", 26) == 98 and x.shape[1] == 26:   # sub-beat model on a 26-input label set
            x = sub_input(t)
        if merge:
            x = x.copy(); x[:, 0:24:2] += x[:, 1:24:2]; x[:, 1:24:2] = 0
        with torch.no_grad():
            acc = sum(torch.log_softmax(m(torch.from_numpy(x)[None])[0].reshape(-1, 24), -1) for m in ms) / len(ms)
        return acc.reshape(-1, 12, 2).numpy()

    def f(t):
        k = logits(t).reshape(len(t["root"]), 24).argmax(1)
        return k // 2, k % 2
    f.logits = logits
    return f


def pipeline(tag, sets):
    lab, variant = TAGS[tag]
    ms = models(tag)
    base = ens(ms, merge=variant == "merge12")
    tr = sets[lab]
    off = max([0.0, 0.25, 0.5, 0.75, 1.0], key=lambda d: I.macro_f1(tr["val"], I.with_offset(base, d)))
    logM = G.matrix(G.fit(tr["train"]))
    lam = max([0.0, 0.25, 0.5, 1.0], key=lambda l: T.score(tr["val"], G.make_predictor(base, off, logM, l))["chord"])
    return {"per_beat": I.with_offset(base, off), "progression": G.make_predictor(base, off, logM, lam),
            "offset": off, "lambda": lam, "seeds": len(ms)}


def main():
    sets = load_sets()
    mode = sys.argv[1]
    tags = sys.argv[2:] if len(sys.argv) > 2 else [t for t in TAGS if models(t)]
    part = "val" if mode == "val" else "test"
    res = {}
    for tag in tags:
        p = pipeline(tag, sets)
        row = {"offset": p["offset"], "lambda": p["lambda"], "seeds": p["seeds"]}
        for how in ("per_beat", "progression"):
            for s in SETS:
                row[f"{how}:{s}"] = float(T.score(sets[s][part], p[how])["chord"])
        row["std_metrics_consensus"] = M.metrics(sets["consensus"][part], p["progression"])
        res[tag] = row
        print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "std_metrics_consensus"}, flush=True)
    if mode == "test" and len(tags) == 2:
        from evaluate import collect, mcnemar
        a, b = (pipeline(t, sets)["progression"] for t in tags)
        for s in ("consensus", "old", "v3"):
            yt, ya, trk = collect(sets[s]["test"], a); _, yb, _ = collect(sets[s]["test"], b)
            oka, okb = yt == ya, yt == yb
            bb, cc, chi2, pv = mcnemar(okb, oka)
            wins = sum(okb[trk == i].mean() > oka[trk == i].mean() for i in np.unique(trk))
            losses = sum(okb[trk == i].mean() < oka[trk == i].mean() for i in np.unique(trk))
            res[f"mcnemar_{s}"] = {"b_right_a_wrong": int(bb), "a_right_b_wrong": int(cc), "p": float(pv), "tracks_won": int(wins), "tracks_lost": int(losses)}
            print(f"{tags[1]} vs {tags[0]} on {s}: {bb} vs {cc}, p {pv:.4g}, tracks won/lost {wins}/{losses}")
    out = T.ROOT / "outputs" / f"night_final_{mode}.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(res)
    out.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
