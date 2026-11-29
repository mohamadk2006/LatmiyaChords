"""How we count a chord as correct (29 Nov): exact match plus more lenient, musically motivated rules.

A melody note usually fits several chords (E fits C, Am and Em), so exact match against one automatic
label undercounts. For every predicted chord on a labelled beat we report:
  exact       same root and major/minor as the label                     (the number used until now)
  root        same root, quality ignored                                  (MIREX "root")
  any_label   equals the label of ANY of our label sets on that beat      (old, v3; consensus is a subset)
  near        shares at least 2 of its 3 notes with the label             (C <-> Am, Em, Cm)
  near+mel    exact, OR near AND contains the beat's most-sung note (or nobody sings): the "acceptable chord"
              rule (first run without "exact OR" rejected right answers: the label chord itself often lacks
              the most-sung note, see label_has_mel)
  label_has_mel  the LABEL chord contains the beat's most-sung note (a property of the data, same for all rows)
  mel_only    contains the beat's most-sung note; uses no label at all  (how lenient the melody alone is)
  top2, top3  the label is among the model's 2 / 3 best chords (per beat, before the progression model)
Every rule is also applied to baselines, so a lenient number can be read against what it gives for free:
  random      uniform over the 24 chords (expected value, exact)
  tonic       minor chord on the note sung most in the song           (train_chords.base_vocal_tonic)
  local_mel   minor chord on the note sung most in +-4 beats          (train_chords.base_local_melody)
  majority*   the song's most common label on every beat: uses the answers, an upper reference only
Two beat sets: consensus beats (the cleanest labels, what the 53.2% used) and all beats our labeller
trusts (old). Model: the final gcev3 ensemble, per beat and with the progression model.
Rules were fixed before looking at the test numbers; nothing is tuned on them.
Usage: python src/acceptable.py [val|test|both]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import train_chords as T
import night_final as F

TRIAD = {0: (0, 4, 7), 1: (0, 3, 7)}
ROWS = ["exact", "root", "any_label", "near", "near+mel", "mel_only", "label_has_mel", "top2", "top3"]


def notes(r, q):
    return {(r + i) % 12 for i in TRIAD[q]}


def load():
    def get(labels, split):
        T.LABELS = T.ROOT / "data" / labels
        os.environ["SPLIT"] = split
        return I.prepare(T.load_split(), "base")
    sets = {"old_v3": get("labels", "split_v3.json"),      # training labels of gcev3 (progression fit)
            "v3": get("labels_v3", "split.json"), "consensus": get("labels_consensus", "split.json")}
    T.LABELS = T.ROOT / "data" / "labels"; os.environ["SPLIT"] = "split.json"
    return sets


def beat_rules(t, others, pr, pq):
    """Boolean arrays (beats,) per rule for predicted chords pr, pq on track t's labelled beats."""
    n = len(t["root"])
    h = T.hist12(t["x"])
    sung = h.sum(1) > 0.5
    mel = h.argmax(1)
    lab = [(int(a), int(b)) for a, b in zip(t["root"], np.minimum(t["qual"], 1))]
    pred = [(int(a), int(b)) for a, b in zip(pr, pq)]
    out = {k: np.zeros(n, bool) for k in ROWS[:7]}
    for i in range(n):
        p, l = pred[i], lab[i]
        pn = notes(*p)
        out["exact"][i] = p == l
        out["root"][i] = p[0] == l[0]
        out["any_label"][i] = p == l or any(o["ok_chord"][i] and p == (int(o["root"][i]), int(o["qual"][i]))
                                            for o in others if i < len(o["root"]))
        out["near"][i] = len(pn & notes(*l)) >= 2
        has = (not sung[i]) or mel[i] in pn
        out["near+mel"][i] = out["exact"][i] or (out["near"][i] and has)
        out["mel_only"][i] = has
        out["label_has_mel"][i] = (not sung[i]) or mel[i] in notes(*l)
    return out


def evaluate(tracks, others_by_name, predict, logits=None):
    tot = {k: [0, 0] for k in ROWS}
    for t in tracks:
        m = t["ok_chord"]
        if not m.any():
            continue
        pr, pq = predict(t)
        r = beat_rules(t, others_by_name.get(T.nf(t["name"]), []), pr, pq)
        if logits is not None:
            lg = logits(t).reshape(len(t["root"]), 24)
            rank = np.argsort(-lg, 1)
            tgt = t["root"] * 2 + np.minimum(t["qual"], 1)
            r["top2"] = (rank[:, :2] == tgt[:, None]).any(1)
            r["top3"] = (rank[:, :3] == tgt[:, None]).any(1)
        for k, v in r.items():
            tot[k][0] += int(v[m].sum()); tot[k][1] += int(m.sum())
    return {k: (a / b if b else None) for k, (a, b) in tot.items()}


def random_expected(tracks, others_by_name):
    acc = None
    for c in range(24):
        res = evaluate(tracks, others_by_name, lambda t, c=c: (np.full(len(t["root"]), c // 2), np.full(len(t["root"]), c % 2)))
        acc = res if acc is None else {k: (acc[k] + v if v is not None else None) for k, v in res.items()}
    out = {k: (v / 24 if v is not None else None) for k, v in acc.items()}
    out["top2"], out["top3"] = 2 / 24, 3 / 24
    return out


def main():
    parts = {"val": ["val"], "test": ["test"], "both": ["val", "test"]}[sys.argv[1] if len(sys.argv) > 1 else "val"]
    sets = load()
    p = F.pipeline("gcev3", sets)
    per_beat, prog = p["per_beat"], p["progression"]
    result = {}
    for part in parts:
        for ref, other_keys in (("consensus", ["old_v3", "v3"]), ("old_v3", ["v3"])):
            tracks = sets[ref][part]
            by = {}
            for k in other_keys:
                for o in sets[k][part]:
                    by.setdefault(T.nf(o["name"]), []).append(o)
            rows = {
                "model+progression": evaluate(tracks, by, prog),
                "model per beat": evaluate(tracks, by, per_beat, per_beat.logits),
                "random": random_expected(tracks, by),
                "tonic": evaluate(tracks, by, T.base_vocal_tonic),
                "local_mel": evaluate(tracks, by, T.base_local_melody),
                "majority*": evaluate(tracks, by, T.base_oracle_majority),
            }
            name = f"{part}:{'consensus' if ref == 'consensus' else 'all_trusted'}"
            result[name] = rows
            beats = sum(int(t["ok_chord"].sum()) for t in tracks)
            print(f"\n== {name}  ({len(tracks)} songs, {beats} beats)")
            print(f"{'rule':10s}" + "".join(f"{k:>18s}" for k in rows))
            for r in ROWS:
                print(f"{r:10s}" + "".join(f"{(v[r] * 100 if v[r] is not None else float('nan')):17.1f}%" for v in rows.values()))
    out = T.ROOT / "outputs" / "acceptable.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    old.update(result)
    out.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
