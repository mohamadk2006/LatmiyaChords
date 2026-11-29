"""Classical (non-sequence) models on the same beats, labels and split as the GRU, for the report's
model comparison (course material: logistic regression, MLP, gradient-boosted trees).

Per-beat features (98): the beat's 24-bin quarter-tone vocal histogram, the mean histogram of beats
+-2 and +-8 around it (local melody), the song's mean histogram (key), and the 2 extra inputs the GRU
sees. Transposition is handled the same way as in the GRU, by data, not by architecture:
  training : every beat appears in all 12 transpositions (features rolled 2 bins per semitone, label
             root moved with them), 40k random confident training beats x 12
  predict  : the model scores all 12 transpositions of a beat; log-probabilities are rotated back and
             averaged, so a transposed song gets a transposed answer
Models: logistic regression (multinomial), MLP (2 hidden layers), gradient-boosted trees
(scikit-learn HistGradientBoosting: the XGBoost / LightGBM algorithm). Major offset and progression
weight chosen on validation exactly as for the GRU (night_final.pipeline); test scored once.
Usage: python src/classical.py -> outputs/classical.json, models/exp/classical_<name>.pkl
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import progression as G
import train_chords as T

N_TRAIN = 40000


def feats(t):
    h = t["x"][:, :24].astype(np.float32); n = len(h)
    c = np.vstack([np.zeros((1, 24), np.float32), np.cumsum(h, 0)])
    def win(k):
        lo = np.clip(np.arange(n) - k, 0, n); hi = np.clip(np.arange(n) + k + 1, 0, n)
        return (c[hi] - c[lo]) / (hi - lo)[:, None]
    song = np.repeat(h.mean(0, keepdims=True), n, 0)
    return [h, win(2), win(8), song], t["x"][:, 24:26].astype(np.float32)


def rolled(blocks, rest, r):
    return np.concatenate([np.roll(b, -2 * r, 1) for b in blocks] + [rest], 1)


def train_set(tracks, rng):
    X, y = [], []
    for t in tracks:
        bl, rest = feats(t)
        idx = np.where(t["ok_chord"])[0]
        X.append((bl, rest, idx)); y.append(t["root"][idx] * 2 + np.minimum(t["qual"][idx], 1))
    allb = [(i, j) for i, (_, _, idx) in enumerate(X) for j in range(len(idx))]
    pick = rng.choice(len(allb), min(N_TRAIN, len(allb)), replace=False)
    Xs, ys = [], []
    for r in range(12):
        rows, labs = [], []
        for p in pick:
            i, j = allb[p]
            bl, rest, idx = X[i]; b = idx[j]
            rows.append(rolled([x[b:b + 1] for x in bl], rest[b:b + 1], r)[0])
            labs.append(((y[i][j] // 2 - r) % 12) * 2 + y[i][j] % 2)
        Xs.append(np.array(rows)); ys.append(np.array(labs))
    return np.vstack(Xs), np.concatenate(ys)


def train_set_eq(tracks, rng):
    """Equivariant form (as the GRU): every beat seen from all 12 candidate roots; the features are
    rotated so the candidate is at 0 and the target is maj / min if the label's root is the
    candidate, else 'other' (class 2). One 3-class model serves all keys."""
    rows, labs = [], []
    allb = []
    for t in tracks:
        bl, rest = feats(t)
        for b in np.where(t["ok_chord"])[0]:
            allb.append((bl, rest, b, int(t["root"][b]), int(min(t["qual"][b], 1))))
    for p in rng.choice(len(allb), min(N_TRAIN, len(allb)), replace=False):
        bl, rest, b, root, q = allb[p]
        for r in range(12):
            rows.append(rolled([x[b:b + 1] for x in bl], rest[b:b + 1], r)[0]); labs.append(q if root == r else 2)
    return np.array(rows), np.array(labs)


def make_predict_eq(clf):
    cache = {}
    def logits(t):
        if t["name"] in cache:
            return cache[t["name"]]
        bl, rest = feats(t); n = len(rest)
        out = np.zeros((n, 12, 2))
        for r in range(12):
            out[:, r] = np.log(clf.predict_proba(rolled(bl, rest, r))[:, :2] + 1e-9)
        out = out - np.logaddexp.reduce(out.reshape(n, 24), 1)[:, None, None]
        cache[t["name"]] = out
        return out
    def f(t):
        k = logits(t).reshape(-1, 24).argmax(1)
        return k // 2, k % 2
    f.logits = logits
    return f


def make_predict(clf):
    cache = {}
    def logits(t):
        if t["name"] in cache:
            return cache[t["name"]]
        bl, rest = feats(t); n = len(rest)
        acc = np.zeros((n, 24))
        for r in range(12):
            lp = np.log(clf.predict_proba(rolled(bl, rest, r)) + 1e-9)       # classes 0..23 (all present)
            lp = lp.reshape(n, 12, 2)
            acc += np.roll(lp, r, 1).reshape(n, 24)                          # root' + r = root
        out = (acc / 12).reshape(n, 12, 2)
        cache[t["name"]] = out
        return out
    def f(t):
        k = logits(t).reshape(-1, 24).argmax(1)
        return k // 2, k % 2
    f.logits = logits
    return f


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data = I.prepare(T.load_split(), "base")
    for ts in data.values():
        for t in ts:
            t["name"] = t.get("name", t.get("track"))
    X, y = train_set(data["train"], np.random.default_rng(0))
    print("training set", X.shape, flush=True)
    Xe, ye = train_set_eq(data["train"], np.random.default_rng(0))
    models = {
        "boosted_trees_eq": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=0),
        "logreg_eq": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((128, 64), early_stopping=True, max_iter=60, random_state=0)),
        "boosted_trees": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=0),
    }
    out = T.ROOT / "outputs" / "classical.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    logM = G.matrix(G.fit(data["train"]))
    for name in (sys.argv[1:] or models):
        t0 = time.time()
        eq = name.endswith("_eq")
        clf = models[name].fit(*((Xe, ye) if eq else (X, y)))
        secs = round(time.time() - t0)
        (I.EXP / f"classical_{name}.pkl").write_bytes(pickle.dumps(clf))
        base = (make_predict_eq if eq else make_predict)(clf)
        off = max([0.0, 0.25, 0.5, 0.75, 1.0], key=lambda d: I.macro_f1(data["val"], I.with_offset(base, d)))
        lam = max([0.0, 0.25, 0.5, 1.0], key=lambda l: T.score(data["val"], G.make_predictor(base, off, logM, l))["chord"])
        row = {"train_secs": secs, "offset": off, "lambda": lam}
        for part in ("val", "test"):
            row[f"{part}_per_beat"] = float(T.score(data[part], base)["chord"])
            row[f"{part}_pipeline"] = float(T.score(data[part], G.make_predictor(base, off, logM, lam))["chord"])
        res[name] = row
        out.write_text(json.dumps(res, indent=1))
        print(name, row, flush=True)


if __name__ == "__main__":
    main()
