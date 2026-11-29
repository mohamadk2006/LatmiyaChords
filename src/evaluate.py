"""Course-style evaluation of the chord model on the frozen test reciters (EECE 490, chapter 6).

Writes outputs/evaluation.md with:
  - accuracy, top-3 accuracy, baselines on the same beats           (apples-to-apples comparison)
  - multi-class confusion, shown key-independently: how far the predicted root is from the
    labelled root, and major/minor confusion                         (confusion matrix)
  - per-class precision and recall, macro and micro averages         (multi-class metrics)
  - McNemar test: model vs each baseline on the same test beats      (is the difference real?)
  - the same comparison per track, because beats of one track are not independent samples

Usage: python src/evaluate.py [--model gru]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

INTERVAL = ["same root", "+1", "+2", "+3 (minor 3rd up)", "+4 (major 3rd up)", "+5 (4th up)", "+6", "+7 (5th up)",
            "+8 (major 3rd down)", "+9 (minor 3rd down)", "+10", "+11"]


def load_model(kind):
    ck = torch.load(T.MODELS / f"{kind}.pt", weights_only=False)
    m = T.SeqNet() if ck["kind"] == "seq" else T.Net(ck["kind"])
    m.load_state_dict(ck["state"])
    return T.predictor(m, "cpu")


def collect(tracks, predict):
    """Per trusted beat: true class, predicted class, track index."""
    yt, yp, tr = [], [], []
    for i, t in enumerate(tracks):
        r, q = predict(t)
        m = t["ok_chord"]
        yt.append(t["root"][m] * 2 + t["qual"][m]); yp.append(np.asarray(r)[m] * 2 + np.asarray(q)[m]); tr.append(np.full(m.sum(), i))
    return np.concatenate(yt), np.concatenate(yp), np.concatenate(tr)


def mcnemar(ok_a, ok_b):
    b = int((ok_a & ~ok_b).sum())          # A right, B wrong
    c = int((~ok_a & ok_b).sum())          # A wrong, B right
    chi2 = (abs(b - c) - 1) ** 2 / max(b + c, 1)
    from math import erfc, sqrt
    p = erfc(sqrt(chi2 / 2))               # chi-square with 1 degree of freedom
    return b, c, chi2, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru")
    a = ap.parse_args()
    data = T.load_split()
    test = data["test"]
    model = load_model(a.model)
    methods = {f"model ({a.model})": model, "local melody note, minor": T.base_local_melody,
               "vocal tonic, minor": T.base_vocal_tonic, "track majority (uses answers)": T.base_oracle_majority}
    if (T.MODELS / "v1_gru.pt").exists():
        methods["same model trained on old labels (v1)"] = load_model("v1_gru")
    cal = json.loads((T.MODELS / "calibration.json").read_text()) if (T.MODELS / "calibration.json").exists() else None
    if cal:
        def balanced(t, d=cal["major_offset"]):
            lg = model.logits(t).reshape(len(t["root"]), 24).copy(); lg[:, 0::2] += d
            k = lg.argmax(1); return k // 2, k % 2
        methods = {f"model ({a.model}) + major/minor balance": balanced, **methods}
    res = {k: collect(test, f) for k, f in methods.items()}
    main = next(iter(res))
    yt, yp, tr = res[main]
    out = [f"# Evaluation on the test reciters: {main}", "",
           f"{len(test)} tracks from {len({t['reciter'] for t in test})} reciters never seen in training; "
           f"{len(yt)} beats with a trusted major/minor label.",
           "Labels are automatic (from the separated pads), so every number is agreement with those labels.",
           "Sections 2-5 describe the first method in the table." + (f" Its major/minor offset ({cal['major_offset']}) was chosen on the validation reciters." if cal else ""), "",
           "## 1. Accuracy against baselines (same beats)", "", "| Method | Exact chord | Root |", "|---|---|---|"]
    for k, (t_, p_, _) in res.items():
        out.append(f"| {k} | {np.mean(t_ == p_):.1%} | {np.mean(t_ // 2 == p_ // 2):.1%} |")
    out += ["", f"Top-3 accuracy of the model: {T.top_k(test, model):.1%}", "",
            "## 2. Confusion, independent of key", "",
            "Where the predicted root sits relative to the labelled root (rows sum to 100%):", "",
            "| Predicted root | Share of beats |", "|---|---|"]
    d = (yp // 2 - yt // 2) % 12
    for i in np.argsort(-np.bincount(d, minlength=12)):
        out.append(f"| {INTERVAL[i]} | {np.mean(d == i):.1%} |")
    out += ["", "Major/minor confusion (all beats):", "", "| | Predicted major | Predicted minor |", "|---|---|---|"]
    for q, name in ((0, "Labelled major"), (1, "Labelled minor")):
        m = yt % 2 == q
        out.append(f"| {name} | {np.mean(yp[m] % 2 == 0):.1%} | {np.mean(yp[m] % 2 == 1):.1%} |")
    out += ["", "## 3. Per-class precision and recall (24 chord classes)", "",
            "| Chord | Labelled beats | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    P, R, F, N = [], [], [], []
    for c in range(24):
        tp = np.sum((yt == c) & (yp == c)); fp = np.sum((yt != c) & (yp == c)); fn = np.sum((yt == c) & (yp != c))
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        P.append(pr); R.append(rc); F.append(f1); N.append(tp + fn)
    for c in np.argsort(-np.array(N)):
        if N[c]:
            out.append(f"| {T.PCS[c // 2]}{'m' if c % 2 else ''} | {N[c]} | {P[c]:.0%} | {R[c]:.0%} | {F[c]:.2f} |")
    seen = np.array(N) > 0
    out += ["", f"Macro average (every class counts equally): precision {np.mean(np.array(P)[seen]):.1%}, "
                f"recall {np.mean(np.array(R)[seen]):.1%}, F1 {np.mean(np.array(F)[seen]):.2f}",
            f"Micro average (every beat counts equally): {np.mean(yt == yp):.1%} (equals accuracy for single-label classification)", "",
            "## 4. Is the model really better than the baselines? (McNemar test)", "",
            "H0: the two methods are equally accurate. b = model right, baseline wrong; c = model wrong, baseline right.", "",
            "| Baseline | b | c | chi-square | p-value | Tracks where model wins / loses |", "|---|---|---|---|---|---|"]
    ok_m = yt == yp
    for k, (t_, p_, _) in res.items():
        if k == main:
            continue
        ok_b = t_ == p_
        b, c, chi2, p = mcnemar(ok_m, ok_b)
        wins = sum(ok_m[tr == i].mean() > ok_b[tr == i].mean() for i in np.unique(tr))
        loses = sum(ok_m[tr == i].mean() < ok_b[tr == i].mean() for i in np.unique(tr))
        out.append(f"| {k} | {b} | {c} | {chi2:.1f} | {'< 0.001' if p < 0.001 else f'{p:.3f}'} | {wins} / {loses} |")
    out += ["", "Caution: McNemar assumes independent samples. Neighbouring beats of one track are not independent,",
            "so the p-values are optimistic. The last column (per-track wins and losses) is the safer evidence.", "",
            "## 5. By reciter", "", "| Reciter | Tracks | Exact chord |", "|---|---|---|"]
    for rec in sorted({t["reciter"] for t in test}):
        ids = [i for i, t in enumerate(test) if t["reciter"] == rec]
        m = np.isin(tr, ids)
        out.append(f"| {rec} | {len(ids)} | {ok_m[m].mean():.1%} |")
    (T.ROOT / "outputs" / "evaluation.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
