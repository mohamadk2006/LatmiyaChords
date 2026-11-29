"""Cross-validation by reciter (29 Nov): every song of the 723-song set (+ its val and test songs) is tested once.

Pool: all songs of data/split_v3.json (train + val + test = 766 songs). Reciters are dealt into K folds of
about equal song count (largest reciter first, into the fold with fewest songs). For fold k:
  test  = the reciters of fold k (never seen in training)
  val   = whole reciters taken from the other folds, about VAL_SONGS songs (early stopping, offset, lambda)
  train = the rest
Writes data/cv/fold<k>.json in the usual split format (train/val/test lists of {track, reciter}).
Usage: python src/make_cv.py [K=5]
       python src/make_cv.py v5     # 2,034-song version: SAME val and test songs per fold as data/cv/fold<k>.json,
                                    # train = every song of split_v5 whose reciter is not in that fold's val/test
                                    # -> data/cv/fold<k>_v5.json (only the amount of training data differs)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if sys.argv[1:] == ["v5"]:
    pool5 = [t for v in json.loads((ROOT / "data" / "split_v5.json").read_text()).values() for t in v]
    for p in sorted((ROOT / "data" / "cv").glob("fold[0-9].json")):
        f = json.loads(p.read_text())
        held = {t["reciter"] for t in f["val"] + f["test"]}
        seen = {t["track"] for t in f["val"] + f["test"]}
        f["train"] = [t for t in pool5 if t["reciter"] not in held and t["track"] not in seen]
        (p.parent / (p.stem + "_v5.json")).write_text(json.dumps(f, ensure_ascii=False, indent=0))
        print(f"{p.stem}_v5: train {len(f['train'])}, val {len(f['val'])}, test {len(f['test'])}")
    sys.exit()
K = int(sys.argv[1]) if len(sys.argv) > 1 else 5
VAL_SONGS, MAX_VAL_RECITER = 35, 25

pool = [t for v in json.loads((ROOT / "data" / "split_v3.json").read_text()).values() for t in v]
by = defaultdict(list)
for t in pool:
    by[t["reciter"]].append(t)
folds, size = [[] for _ in range(K)], [0] * K
for r in sorted(by, key=lambda r: (-len(by[r]), r)):
    k = int(np.argmin(size))
    folds[k].append(r); size[k] += len(by[r])
out = ROOT / "data" / "cv"
out.mkdir(exist_ok=True)
rng = np.random.default_rng(0)
for k in range(K):
    rest = [r for j in range(K) if j != k for r in folds[j]]
    val, n = [], 0
    for r in rng.permutation(sorted(rest)):
        if n >= VAL_SONGS:
            break
        if len(by[r]) <= MAX_VAL_RECITER:
            val.append(r); n += len(by[r])
    split = {"train": [t for r in rest if r not in val for t in by[r]],
             "val": [t for r in val for t in by[r]],
             "test": [t for r in folds[k] for t in by[r]]}
    (out / f"fold{k}.json").write_text(json.dumps(split, ensure_ascii=False, indent=0))
    print(f"fold {k}: train {len(split['train'])}, val {len(split['val'])} ({len(val)} reciters), "
          f"test {len(split['test'])} songs ({len(folds[k])} reciters: {', '.join(folds[k])})")
