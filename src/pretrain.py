"""Pretrain on POP909 (src/pop909.py), then fine-tune on the latmiyat (same split, loss and early
stopping as src/night.py gce).
Sizes: small = the current GRU (hidden 64, 2 layers); big = hidden 256, 3 layers (dropout 0.2 both).
  pre <size> [device]          : POP909 850 songs train / 59 held out, cross-entropy (POP909 labels are
                                 hand-made), pitch-blur augmentation (a sung line smears into the
                                 neighbouring quarter-tone bins), early stopping on the held-out songs.
                                 Also reports zero-shot accuracy on our validation reciters.
                                 -> models/exp/pre_<size>.pt
  ft <size> <seed> [device]    : start from pre_<size>.pt, GCE (q 0.7), lr 5e-4, early stopping on our
                                 validation -> models/exp/night_ft<size>_s<seed>.pt (scored by night_final.py)
"""
import pickle, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import night as N
import train_chords as T

SIZES = {"small": (64, 2), "big": (256, 3)}


def net(size):
    h, l = SIZES[size]
    return N.Net(26, hidden=h, layers=l, dropout=0.2)


def fit(model, train, val, score_on, epochs, patience, lr, gq, blur, dev, rng, log):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    f = N.predictor(model, dev)
    best, state, wait, curve, t0 = -1, None, 0, [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in N.batches(train, 128, 16, rng):
            if blur:
                x = N.blur(x, rng, 1)
            x = x.to(dev); y = {k: w.to(dev) for k, w in y.items()}
            opt.zero_grad()
            l = N.loss_fn(model(x), y, None, gq)
            l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = float(T.score(val, f)["chord"]); curve.append(round(v, 4))
        extra = {k: round(float(T.score(ts, f)["chord"]), 4) for k, ts in score_on.items()}
        print(f"{log} ep {ep}: held-out {v:.3f} {extra} ({time.time() - t0:.0f}s)", flush=True)
        if v > best:
            best, wait, state = v, 0, {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return best, curve, round(time.time() - t0)


def main():
    cmd, size = sys.argv[1], sys.argv[2]
    torch.set_num_threads(3)
    ours = I.prepare(T.load_split(), "base")
    if cmd == "pre":
        dev = torch.device(sys.argv[3] if len(sys.argv) > 3 else "cpu")
        pop = pickle.loads((T.ROOT / "data" / "pop909_tracks.pkl").read_bytes())
        rng = np.random.default_rng(0); torch.manual_seed(0)
        order = rng.permutation(len(pop)); tr = [pop[i] for i in order[:850]]; ho = [pop[i] for i in order[850:]]
        model = net(size).to(dev)
        best, curve, secs = fit(model, tr, ho, {"our_val": ours["val"]}, 30, 4, 2e-3, 0.0, True, dev, rng, f"pre {size}")
        f = N.predictor(model, dev)
        zs = float(T.score(ours["val"], f)["chord"])
        torch.save({"size": size, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "pop_heldout": best, "zero_shot_val": zs},
                   I.EXP / f"pre_{size}.pt")
        N.record(f"pre_{size}", {"pop_heldout": best, "zero_shot_our_val": zs, "curve": curve, "secs": secs})
        print(f"PRE_DONE {size}: POP909 held-out {best:.3f}, zero-shot on our validation {zs:.3f}")
    else:
        seed = int(sys.argv[3]); dev = torch.device(sys.argv[4] if len(sys.argv) > 4 else "cpu")
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        model = net(size)
        model.load_state_dict(torch.load(I.EXP / f"pre_{size}.pt", weights_only=False)["state"]); model.to(dev)
        best, curve, secs = fit(model, ours["train"], ours["val"], {}, 40, 6, 5e-4, 0.7, False, dev, rng, f"ft {size} s{seed}")
        tr = float(T.score(ours["train"], N.predictor(model, dev))["chord"])
        torch.save({"variant": f"ft+{size}", "state": {k: v.cpu() for k, v in model.state_dict().items()}, "seed": seed},
                   I.EXP / f"night_ft{size}_s{seed}.pt")
        N.record(f"ft{size}_s{seed}", {"val": best, "train_at_best": tr, "epochs": len(curve), "secs": secs, "curve": curve})
        print(f"FT_DONE {size} s{seed}: val {best:.3f} train {tr:.3f}")


if __name__ == "__main__":
    main()
