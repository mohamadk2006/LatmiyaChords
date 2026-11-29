"""Score the reciter cross-validation (29 Nov): every song of the pool tested once, by a model that never saw
its reciter. Same pipeline as night_final.py per fold (3-seed ensemble; major offset and progression lambda
chosen on the fold's val reciters; transitions fit on the fold's training labels), same rules as
acceptable.py, on consensus beats (and all trusted beats). 95% ranges by resampling songs and reciters.
Main yardstick: our own labels ("all_trusted"), which exist for every song (on the original test songs they
gave 53.0% vs 53.2% on consensus); consensus is reported on the songs that have it (the first 145).
Usage: python src/cv_eval.py [tag prefix=cv723] [K=5] [split suffix: "" for cv723, "_v5" for cv2034]
(the _v5 folds have the same val/test songs and a larger train set, so the two runs compare song by song)
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acceptable as A
import improve as I
import night_final as F
import progression as G
import train_chords as T

P = sys.argv[1] if len(sys.argv) > 1 else "cv723"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 5
SUF = sys.argv[3] if len(sys.argv) > 3 else ("_v5" if P.startswith("cv2034") else "")
RULES = ["exact", "root", "near", "near+mel", "top2", "top3"]
ORIG_TEST = {T.nf(t["track"]) for t in json.loads((T.ROOT / "data" / "split_v3.json").read_text())["test"]}


def get(labels, split):
    """Load a fold with one label set; songs without a file in that set are left out (consensus and v3
    labels exist only for the 145 songs of the first split, our own labels for all)."""
    T.LABELS = T.ROOT / "data" / labels
    have = {T.nf(p.stem) for p in T.LABELS.glob("*.csv")}
    f = json.loads((T.ROOT / "data" / split).read_text())
    f = {k: [t for t in v if T.nf(t["track"]) in have] for k, v in f.items()}
    tmp = T.ROOT / "data" / "cv" / f"_tmp_{labels}.json"
    tmp.write_text(json.dumps(f, ensure_ascii=False))
    os.environ["SPLIT"] = str(tmp.relative_to(T.ROOT / "data"))
    return I.prepare(T.load_split(), "base")


def song_rows(tracks, others, predict, logits=None):
    """Per song: reciter, name, counts of hits per rule, beats."""
    rows = []
    for t in tracks:
        m = t["ok_chord"]
        if not m.any():
            continue
        pr, pq = predict(t)
        r = A.beat_rules(t, others.get(T.nf(t["name"]), []), pr, pq)
        if logits is not None:
            rank = np.argsort(-logits(t).reshape(len(t["root"]), 24), 1)
            tgt = t["root"] * 2 + np.minimum(t["qual"], 1)
            r["top2"] = (rank[:, :2] == tgt[:, None]).any(1)
            r["top3"] = (rank[:, :3] == tgt[:, None]).any(1)
        rows.append({"reciter": t["reciter"], "name": T.nf(t["name"]), "beats": int(m.sum()),
                     **{k: int(r[k][m].sum()) for k in RULES if k in r}})
    return rows


def ranges(rows, rule, rng, n=5000):
    k = np.array([r[rule] for r in rows]); b = np.array([r["beats"] for r in rows])
    rec = np.array([r["reciter"] for r in rows]); ur = np.unique(rec)
    idx_by = {u: np.where(rec == u)[0] for u in ur}
    bs = [k[i].sum() / b[i].sum() for i in (rng.integers(0, len(k), len(k)) for _ in range(n))]
    br = []
    for _ in range(n):
        i = np.concatenate([idx_by[u] for u in rng.choice(ur, len(ur))]); br.append(k[i].sum() / b[i].sum())
    return k.sum() / b.sum(), np.percentile(bs, [2.5, 97.5]), np.percentile(br, [2.5, 97.5])


def main():
    res = {"prog": defaultdict(list), "beat": defaultdict(list), "tonic": defaultdict(list), "local_mel": defaultdict(list)}
    meta = []
    for k in range(K):
        split = f"cv/fold{k}{SUF}.json"
        old, cons, v3 = get("labels", split), get("labels_consensus", split), get("labels_v3", split)
        ms = F.models(f"{P}_f{k}")
        assert len(ms) == 3, f"fold {k}: {len(ms)} models"
        base = F.ens(ms)
        off = max([0.0, 0.25, 0.5, 0.75, 1.0], key=lambda d: I.macro_f1(old["val"], I.with_offset(base, d)))
        logM = G.matrix(G.fit(old["train"]))
        lam = max([0.0, 0.25, 0.5, 1.0], key=lambda l: T.score(old["val"], G.make_predictor(base, off, logM, l))["chord"])
        prog, beat = G.make_predictor(base, off, logM, lam), I.with_offset(base, off)
        meta.append({"fold": k, "offset": off, "lambda": lam})
        for ref, oth in (("consensus", [old, v3]), ("all_trusted", [v3])):
            tracks = (cons if ref == "consensus" else old)["test"]
            by = defaultdict(list)
            for o in oth:
                for t in o["test"]:
                    by[T.nf(t["name"])].append(t)
            res["prog"][ref] += song_rows(tracks, by, prog)
            res["beat"][ref] += song_rows(tracks, by, beat, beat.logits)
            res["tonic"][ref] += song_rows(tracks, by, T.base_vocal_tonic)
            res["local_mel"][ref] += song_rows(tracks, by, T.base_local_melody)
        print(f"fold {k}: offset {off}, lambda {lam}", flush=True)
    T.LABELS = T.ROOT / "data" / "labels"; os.environ["SPLIT"] = "split.json"

    rng = np.random.default_rng(0)
    summary = {"folds": meta}
    for ref in ("consensus", "all_trusted"):
        rows = res["prog"][ref]
        print(f"\n== {ref}: {len(rows)} songs, {len({r['reciter'] for r in rows})} reciters, {sum(r['beats'] for r in rows)} beats")
        print(f"{'rule':10s}{'model+prog':>12s}{'95% songs':>16s}{'95% reciters':>16s}{'per beat':>10s}{'tonic':>8s}{'local':>8s}")
        s = summary[ref] = {}
        for rule in RULES:
            line = f"{rule:10s}"
            if rule in rows[0]:
                a, cs, cr = ranges(rows, rule, rng)
                line += f"{a * 100:11.1f}%  [{cs[0] * 100:4.1f}, {cs[1] * 100:4.1f}]  [{cr[0] * 100:4.1f}, {cr[1] * 100:4.1f}]"
                s[rule] = {"model+progression": a, "ci_songs": cs.tolist(), "ci_reciters": cr.tolist()}
            else:
                line += " " * 44
            pb = res["beat"][ref]
            b = sum(r[rule] for r in pb) / sum(r["beats"] for r in pb)
            line += f"{b * 100:9.1f}%"
            s.setdefault(rule, {})["per_beat"] = b
            for base_ in ("tonic", "local_mel"):
                rr = res[base_][ref]
                if rule in rr[0]:
                    v = sum(r[rule] for r in rr) / sum(r["beats"] for r in rr)
                    line += f"{v * 100:7.1f}%"; s[rule][base_] = v
            print(line)
    rows = res["prog"]["all_trusted"]
    per = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        p = per[r["reciter"]]; p[0] += r["exact"]; p[1] += r["beats"]; p[2] += 1
    print("\nper reciter (our labels, exact, model+progression):")
    for rc, (h, b, n) in sorted(per.items(), key=lambda x: -x[1][0] / x[1][1]):
        print(f"  {rc[:28]:28s} {n:3d} songs  {h / b * 100:5.1f}%")
    summary["per_reciter"] = {rc: {"songs": n, "exact": h / b} for rc, (h, b, n) in per.items()}
    sub = [r for r in rows if r["name"] in ORIG_TEST]
    if sub:
        v = sum(r["exact"] for r in sub) / sum(r["beats"] for r in sub)
        print(f"\nthe 29 original test songs under cross-validation: {v * 100:.1f}% exact ({len(sub)} songs; gcev3 on them, our labels: 53.0%)")
        summary["orig_test_songs_cv"] = v
    cn = {r["name"] for r in res["prog"]["consensus"]}
    same = [r for r in rows if r["name"] in cn]
    if same:   # separates "harder songs / noisier labels" from "different yardstick"
        v = sum(r["exact"] for r in same) / sum(r["beats"] for r in same)
        print(f"our labels on the {len(same)} songs that also have consensus labels: {v * 100:.1f}% exact")
        summary["all_trusted_on_consensus_songs"] = v
    song_acc = np.array([r["exact"] / r["beats"] for r in rows])
    print(f"per song exact: min {song_acc.min():.2f}, median {np.median(song_acc):.2f}, max {song_acc.max():.2f}")
    summary["songs"] = res["prog"]["all_trusted"]
    (T.ROOT / "outputs" / f"{P}_eval.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
