"""Why the 36-chord model never says sus (2 Dec): is it a threshold problem or no signal?
After training (src/train_sus.py), the 3-seed ensemble gives sus a total probability of about 0.001 per beat, so
sus never wins (11 of 297,109 test beats). Here, per fold: (1) how well P(sus) separates the beats labelled sus
from the others (AUC; 0.5 = no information), on the test songs; (2) a bonus s added to every sus output (like the
major offset), the major offset re-chosen on validation for each s, scored on the test songs.
Result (all 5 folds): AUC 0.56-0.69; with a bonus of +4 (x55) the model says sus on a few hundred beats with
1-17% precision and at most 1.3% recall, and the scores do not improve. The vocal alone carries little information
about whether the producer played a sus chord.
Usage: python src/sus_offset_check.py <fold>
"""
import sys, numpy as np, torch
sys.path.insert(0, "src")
import train_sus as S
k = int(sys.argv[1])
d = S.load_fold(k)
nets = []
for sd in (0, 1, 2):
    m = S.Net36(); m.load_state_dict(torch.load(S.out_path(k, sd), weights_only=False)["state"]); m.eval(); nets.append(m)
M = S.fit_moves(d["train"], 3, lambda t: np.where(t["ok_chord"], t["root"] * 3 + np.minimum(t["qual"], 2), -1))
L = {t["name"]: sum(S.logp36(m, t) for m in nets) / 3 for p in ("val", "test") for t in d[p]}
def sus_boost(lp, s):
    lp = lp.copy(); lp[:, 2::3] += s; return lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
# 1) is the sus probability informative? P(sus at any root) on sus beats vs other beats (test)
ps, lab = [], []
for t in d["test"]:
    m = t["ok_chord"]; p = np.exp(L[t["name"]]).reshape(-1, 12, 3)[:, :, 2].sum(1)
    ps.append(p[m]); lab.append((t["qual"] == 2)[m])
ps, lab = np.concatenate(ps), np.concatenate(lab)
o = np.argsort(ps); r = np.empty(len(ps)); r[o] = np.arange(len(ps))
auc = (r[lab].mean() - (lab.sum() - 1) / 2) / (~lab).sum()
print(f"fold {k}: sus beats {lab.mean()*100:.1f}%, mean P(sus) on sus beats {ps[lab].mean():.3f} vs others {ps[~lab].mean():.3f}, AUC {auc:.3f}")
# 2) sus offset chosen on val, scored on test (offset/lambda of the fold kept at 0 major offset search too)
def score(part, s, off):
    tot = {}
    for t in d[part]:
        lp = S.boost(sus_boost(L[t["name"]], s), off, 3)
        c = S.decode(lp, t, M, 0.0); r_ = S.rules(t, c // 3, c % 3)
        for a, (h, n) in r_.items(): x = tot.setdefault(a, [0, 0]); x[0] += h; x[1] += n
    return {a: (h / n if n else float("nan"), n) for a, (h, n) in tot.items()}
for s in (0, 1, 2, 3, 4):
    best = max((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda off: score("val", s, off)["all"][0])
    v, te = score("val", s, best), score("test", s, best)
    print(f"  sus +{s}: val all {v['all'][0]*100:.1f} | test all {te['all'][0]*100:.1f} majmin {te['majmin'][0]*100:.1f} "
          f"says-sus {te['sus_prec'][1]} prec {te['sus_prec'][0]*100:.0f}% recall {te['sus_rec'][0]*100:.1f}%", flush=True)
