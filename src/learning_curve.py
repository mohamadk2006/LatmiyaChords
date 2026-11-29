"""Learning curve (chapter 6 diagnostic): would more training data raise accuracy?

The base model (models/exp/base_s*.pt: same GRU, same inputs, same training as the evaluated one)
is retrained on subsets of the training reciters' songs, and scored on
  - its own training subset (training accuracy), and
  - the validation reciters (accuracy on unseen singers), which also picks the epoch, as before.
The test reciters are not used.

Two ways to shrink the data:
  songs     : a random fraction of the training songs (25/50/75%), any reciter
              -> "what if we had fewer songs of the same kind"
  reciters  : all the songs of a random subset of reciters (3/5/7 of the 10)
              -> "what if we had fewer singers"; plotted against beats, so it can be compared
                 with the songs curve at the same amount of data
Each point: 4 seeds, and each seed draws its own subset, so the spread includes which songs were
picked. 100% = the three base models trained earlier (seeds 0-2), re-scored here.

Results: outputs/learning_curve.json (resumable), figure outputs/figures/learning_curve.png.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import train_chords as T

OUT = T.ROOT / "outputs" / "learning_curve.json"
FIG = T.ROOT / "outputs" / "figures" / "learning_curve.png"
SEEDS = 4


def beats(ts):
    return int(sum(t["ok_chord"].sum() for t in ts))


def subset(train, kind, size, seed):
    rng = np.random.default_rng(1000 + seed)
    if kind == "songs":
        idx = rng.permutation(len(train))[:max(1, round(size * len(train)))]
        return [train[i] for i in sorted(idx)]
    recs = sorted({t["reciter"] for t in train})
    keep = set(rng.permutation(recs)[:size])
    return [t for t in train if t["reciter"] in keep]


def main():
    data = I.prepare(I.add_conf(T.load_split()), "base")
    full = data["train"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}

    def save():
        OUT.write_text(json.dumps(res, indent=1))

    # 100%: the existing base models
    if "full" not in res:
        res["full"] = []
        for p in sorted(I.EXP.glob("base_s[0-9].pt")):
            f = I.predictor([I.load(p)])
            res["full"].append({"seed": p.stem, "tracks": len(full), "reciters": len({t['reciter'] for t in full}),
                                "beats": beats(full), "train": float(T.score(full, f)["chord"]),
                                "val": float(T.score(data["val"], f)["chord"])})
            print("full", res["full"][-1], flush=True)
        save()

    plan = [("songs", s) for s in (0.25, 0.5, 0.75)] + [("reciters", k) for k in (3, 5, 7)]
    for kind, size in plan:
        key = f"{kind}_{size}"
        res.setdefault(key, [])
        for seed in range(len(res[key]), SEEDS):
            sub = subset(full, kind, size, seed)
            t0 = time.time()
            model, v, curve = I.train(dict(data, train=sub), "base", seed, tag=f"lc_{key}")
            f = I.predictor([model])
            row = {"seed": seed, "tracks": len(sub), "reciters": len({t["reciter"] for t in sub}), "beats": beats(sub),
                   "train": float(T.score(sub, f)["chord"]), "val": float(v), "epochs": len(curve),
                   "secs": round(time.time() - t0)}
            res[key].append(row)
            save()
            print(key, row, flush=True)
    plot(res)
    print("LC_DONE")


def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    groups = {"songs": [k for k in res if k.startswith("songs_")] + ["full"],
              "reciters": [k for k in res if k.startswith("reciters_")] + ["full"]}
    style = {"songs": ("#2a6fb0", "fewer songs (random)"), "reciters": ("#c0632a", "fewer reciters (all their songs)")}
    for g, keys in groups.items():
        col, lab = style[g]
        pts = sorted(((np.mean([r["beats"] for r in res[k]]), [r["val"] for r in res[k]], [r["train"] for r in res[k]])
                      for k in keys if res.get(k)), key=lambda p: p[0])
        x = [p[0] / 1000 for p in pts]
        for p in pts:
            ax.scatter([p[0] / 1000] * len(p[1]), p[1], color=col, s=10, alpha=0.35)
        ax.errorbar(x, [np.mean(p[1]) for p in pts], yerr=[np.std(p[1]) for p in pts], color=col, marker="o",
                    capsize=3, label=f"validation, {lab}")
        ax.plot(x, [np.mean(p[2]) for p in pts], color=col, ls="--", marker="^", alpha=0.8, label=f"training, {lab}")
    ax.set_xlabel("training beats used (thousands, confident maj/min beats)")
    ax.set_ylabel("exact-chord accuracy")
    ax.set_title("Learning curve: base GRU, validation = 2 unseen reciters")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    if sys.argv[1:] == ["plot"]:
        plot(json.loads(OUT.read_text()))
    else:
        main()
