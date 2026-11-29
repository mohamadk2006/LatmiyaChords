"""Chord model on MERT vocal-stem embeddings (data/mert, src/mert_features.py).

MERT vectors have no pitch axis, so the transposition trick of the GRU cannot be used: this model
predicts the 24 chords directly (it must learn every key from the data). Architecture as the GRU:
Linear(768 -> 128) + ReLU + dropout, 2-layer BiGRU(64), Linear(24); GCE loss (q 0.7), same windows,
optimiser and early stopping as src/night.py. Validation picks; test only in `final`.
  train <layer> <seed>   : one model -> models/exp/mert_l<layer>_s<seed>.pt, outputs/mert_results.json
  bleed <layer>          : leakage test (bleed_test.py protocol): synthetic excerpts with known pad
                           chords, vocal stem separated WITH pads vs WITHOUT; a gap means the model
                           reads pad sound leaking into the vocal stem
  final <layer>          : ensemble of seeds alone and averaged with the GCE GRU ensemble (weight on
                           val), progression pipeline, val + test, McNemar vs the GCE GRU
"""
import json, sys, time, unicodedata
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import night as N
import progression as G
import train_chords as T

nf = lambda s: unicodedata.normalize("NFC", s)
MERT = T.ROOT / "data" / "mert"


def attach(data, layer):
    files = {nf(p.stem): p for p in MERT.glob("*.npz")}
    for ts in data.values():
        for t in ts:
            e = np.load(files[nf(t["name"])])[f"l{layer}"].astype(np.float32)
            n = len(t["root"])
            e = e[:n] if len(e) >= n else np.vstack([e, np.zeros((n - len(e), 768), np.float32)])
            t["xin"] = e
    return data


class MNet(nn.Module):
    def __init__(self, dim=768, proj=128, hidden=64):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, proj), nn.ReLU())
        self.gru = nn.GRU(proj, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, 24)

    def forward(self, x):
        y = self.out(self.gru(self.inp(x))[0])
        return y.reshape(*y.shape[:2], 12, 2)


def train(layer, seed):
    torch.set_num_threads(3)
    data = attach(I.prepare(T.load_split(), "base"), layer)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = MNet(); opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    f = N.predictor(model, torch.device("cpu"))
    best, state, wait, curve, t0 = -1, None, 0, [], time.time()
    for ep in range(1, 41):
        model.train()
        for x, y in N.batches(data["train"], 128, 16, rng):
            opt.zero_grad()
            l = N.loss_fn(model(x), y, None, 0.7)
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        val = float(T.score(data["val"], f)["chord"]); curve.append([ep, round(val, 4)])
        if val > best:
            best, wait, state = val, 0, {k: w.clone() for k, w in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(state)
    tr = float(T.score(data["train"], f)["chord"])
    torch.save({"layer": layer, "state": state, "seed": seed}, I.EXP / f"mert_l{layer}_s{seed}.pt")
    N.OUT = T.ROOT / "outputs" / "mert_results.json"
    N.record(f"l{layer}_s{seed}", {"val": best, "train_at_best": tr, "epochs": len(curve), "secs": round(time.time() - t0), "curve": curve})
    print(f"mert layer {layer} seed {seed}: val {best:.3f} train {tr:.3f} ({len(curve)} epochs, {time.time() - t0:.0f}s)", flush=True)


def ensemble(layer):
    ms = []
    for p in sorted(I.EXP.glob(f"mert_l{layer}_s*.pt")):
        m = MNet(); m.load_state_dict(torch.load(p, weights_only=False)["state"]); m.eval(); ms.append(m)

    def logits(t):
        with torch.no_grad():
            x = torch.from_numpy(t["xin"])[None]
            return (sum(torch.log_softmax(m(x)[0].reshape(-1, 24), -1) for m in ms) / len(ms)).reshape(-1, 12, 2).numpy()

    def f(t):
        k = logits(t).reshape(-1, 24).argmax(1)
        return k // 2, k % 2
    f.logits = logits
    return f, len(ms)


def bleed(layer):
    import bleed_test as BT
    import plugin_helper as H
    gce, _, _ = H.chord_model()
    mert, n = ensemble(layer)
    items = json.loads((BT.DIR / "truth.json").read_text())
    acc = {k: {c: [0, 0] for c in ("bleed", "clean")} for k in ("mert", "gce_gru")}
    for it in items:
        bt = BT.beat_times(it)
        for cond, wav in (("bleed", BT.DIR / "stems" / "htdemucs" / it["name"] / "vocals.wav"), ("clean", BT.clean_stem(it))):
            t = BT.track_from(wav, bt, it)
            e = np.load(T.ROOT / "data" / "mert_synth" / cond / f"{it['name']}.npz")[f"l{layer}"].astype(np.float32)
            m = t["ok_chord"]
            for k in acc:
                if k == "mert":
                    t2 = dict(t, xin=e[:len(bt)]); r, q = mert(t2)
                else:
                    k24 = gce.logits(t).reshape(-1, 24).argmax(1); r, q = k24 // 2, k24 % 2
                hit = ((r == t["root"]) & (q == t["qual"]))[m]
                acc[k][cond][0] += int(hit.sum()); acc[k][cond][1] += int(m.sum())
        print(it["name"], {k: {c: round(v[0] / max(v[1], 1), 3) for c, v in d.items()} for k, d in acc.items()}, flush=True)
    res = {k: {c: v[0] / max(v[1], 1) for c, v in d.items()} for k, d in acc.items()}
    res["seeds"] = n
    out = T.ROOT / "outputs" / "mert_bleed.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old[f"l{layer}"] = res; out.write_text(json.dumps(old, indent=1))
    print("BLEED", res)


def final(layer):
    import plugin_helper as H
    from evaluate import collect, mcnemar
    data = attach(I.prepare(T.load_split(), "base"), layer)
    gce, _, _ = H.chord_model()
    mert, n = ensemble(layer)
    logM = G.matrix(np.array(json.loads((T.MODELS / "progression.json").read_text())["P"]))

    def mix(w):
        def logits(t):
            a = gce.logits(dict(t, xin=t["x"], x=t["x"])); b = mert.logits(t)
            return (1 - w) * a + w * b
        def f(t):
            k = logits(t).reshape(-1, 24).argmax(1); return k // 2, k % 2
        f.logits = logits
        return f
    ws = [0.0, 0.25, 0.5, 0.75, 1.0]
    val = {w: float(T.score(data["val"], mix(w))["chord"]) for w in ws}
    wbest = max(ws[1:], key=lambda w: val[w])
    res = {"seeds": n, "val_per_beat_by_weight": val, "chosen_weight": wbest}
    for name, w in (("gce_gru", 0.0), ("mert_alone", 1.0), ("mix", wbest)):
        base = mix(w)
        lam = max([0.0, 0.25, 0.5, 1.0], key=lambda l: T.score(data["val"], G.make_predictor(base, 0.0, logM, l))["chord"])
        p = G.make_predictor(base, 0.0, logM, lam)
        res[name] = {"weight": w, "lambda": lam, "val": float(T.score(data["val"], p)["chord"]),
                     "test": float(T.score(data["test"], p)["chord"]), "test_per_beat": float(T.score(data["test"], base)["chord"])}
        res[name]["_p"] = p
    for name in ("mert_alone", "mix"):
        yt, ya, trk = collect(data["test"], res["gce_gru"]["_p"]); _, yb, _ = collect(data["test"], res[name]["_p"])
        bb, cc, chi2, pv = mcnemar(yb == yt, ya == yt)
        res[name]["mcnemar_vs_gce"] = {"this_right_gce_wrong": int(bb), "gce_right_this_wrong": int(cc), "p": float(pv)}
    for k in ("gce_gru", "mert_alone", "mix"):
        res[k].pop("_p")
    (T.ROOT / "outputs" / f"mert_final_l{layer}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "bleed":
        bleed(int(sys.argv[2]))
    else:
        final(int(sys.argv[2]))
