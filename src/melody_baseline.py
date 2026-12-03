"""The current practice, as a rule: "try the chords that fit the melody" (rubric 3 and 6; 3 Dec).

A producer today plays the vocal and tries chords on a keyboard until one fits the notes sung. This rule does the
same without learning: for each bar, every one of the 24 major/minor chords gets a score = how much of the sung
pitch in that bar falls on its notes (root, third, fifth, each with its own weight), minus a penalty on the notes
outside the chord, plus an optional bonus for minor chords (most latmiya chords are minor). The 3 best chords are
"shown", exactly like the model's chosen chord + 2 alternatives.

Same eligible cases and information as the model: the 759 cross-validation test songs, the same vocal pitch
histogram per beat (the model's only input), the same bars (data/bars.json), the same labelled beats, scored with
src/producer_view.py's own function. Bars with no singing use the song's whole histogram.
Fairness: 192 settings are tried and the best one is chosen ON THE TEST SONGS THEMSELVES, which favours the rule
(the model's settings were chosen on validation reciters). Paired with the model song by song
(outputs/producer_view.json), with a 95% range by resampling reciters.
Writes outputs/melody_baseline.json. Usage: PYTHONUTF8=1 LATMIYA_DRIVE=<drive> python src/melody_baseline.py
"""
import itertools
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import producer_view as PV
import repeat_decode as RD
import train_chords as T

GRID = {"fold": ["below", "split"], "w_root": [1.0, 1.5, 2.0], "w_fifth": [0.5, 1.0], "penalty": [0.0, 0.5],
        "minor_bonus": [0.0, 0.05, 0.1, 0.2], "context": [0.0, 0.5]}
TEMPL = np.zeros((24, 3, 12))                    # chord -> (root, third, fifth) one-hot over 12 notes
for c in range(24):
    r, minor = c // 2, c % 2
    for i, iv in enumerate((0, 3 if minor else 4, 7)):
        TEMPL[c, i, (r + iv) % 12] = 1


def fold12(h24, how):
    if how == "below":                            # a half-sharp counts with the note below (train_chords.hist12)
        return h24[:, 0::2] + h24[:, 1::2]
    return h24[:, 0::2] + 0.5 * h24[:, 1::2] + 0.5 * np.roll(h24[:, 1::2], 1, 1)   # half to each neighbour


def bar_hists(s):
    """{fold: (bars, 12)} share of the sung pitch per note in each bar (song histogram where nobody sings)."""
    x = s.t["x"]
    w = np.clip(x[:, 24], 0, None)[:, None]
    out = {}
    for how in GRID["fold"]:
        h = fold12(x[:, :24], how) * w
        song = h.sum(0) / max(h.sum(), 1e-9)
        B = np.stack([h[a:b].sum(0) for a, b in s.bounds])
        tot = B.sum(1, keepdims=True)
        out[how] = np.where(tot > 1e-6, B / np.maximum(tot, 1e-9), song[None])
    return out


def scores(H, p):
    """Bar scores (bars, 24) for one setting."""
    B = H[p["fold"]]
    if p["context"]:
        B = B + p["context"] * (np.roll(B, 1, 0) + np.roll(B, -1, 0)) / 2
        B = B / B.sum(1, keepdims=True)
    W = np.array([p["w_root"], 1.0, p["w_fifth"]])
    inside = np.einsum("bn,cin->bci", B, TEMPL)                     # (bars, 24, 3)
    E = inside @ W - p["penalty"] * (1 - inside.sum(2))
    E[:, 1::2] += p["minor_bonus"]
    return E


def quick(s, E):
    order = np.argsort(-E, 1)
    tb = s.beats(np.arange(len(E)))
    m = s.mask
    return (int(((order[tb, 0] == s.target) & m).sum()), int(((order[tb, :3] == s.target[:, None]).any(1) & m).sum()))


def main():
    t0 = time.time()
    songs = []
    for k in range(5):
        for t in RD.load_fold(k, ("test",))["test"]:
            s = RD.Song(t, np.zeros((len(t["root"]), 24), np.float32), 0.0)
            if s.mask.any():
                songs.append((s, bar_hists(s)))
        print(f"round {k + 1}: {len(songs)} songs loaded ({time.time() - t0:.0f} s)", flush=True)
    beats = sum(int(s.mask.sum()) for s, _ in songs)

    settings = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    res = []
    for p in settings:
        e3 = np.sum([quick(s, scores(H, p)) for s, H in songs], 0)
        res.append((e3[1] / beats, e3[0] / beats, p))
    res.sort(key=lambda r: -r[0])
    best = res[0][2]
    print(f"{len(settings)} settings tried; best among-3 {res[0][0]:.1%} (exact {res[0][1]:.1%}) with {best}")
    print(f"median setting: among-3 {res[len(res) // 2][0]:.1%}; worst {res[-1][0]:.1%}")

    rows = []
    for s, H in songs:
        rng = np.random.default_rng(zlib.crc32(T.nf(s.t["name"]).encode()))
        rows.append({"name": T.nf(s.t["name"]), "reciter": s.t["reciter"], **PV.song_stats(s, scores(H, best), rng)})
    model = {r["name"]: r for r in json.loads((T.ROOT / "outputs" / "producer_view.json").read_text(encoding="utf-8"))["rows"]["base"]}
    pair = [(r, model[r["name"]]) for r in rows if r["name"] in model]
    assert all(r["beats"] == m["beats"] for r, m in pair), "different labelled beats than the model"
    S = lambda key, who: sum((r if who == "rule" else m)[key] for r, m in pair)
    nb = S("beats", "rule")

    rec = defaultdict(lambda: np.zeros(5))
    for r, m in pair:
        rec[r["reciter"]] += (r["shown3"], m["shown3"], r["exact"], m["exact"], r["beats"])
    R = np.array(list(rec.values()))
    rng = np.random.default_rng(0)
    boot = np.array([(lambda x: ((x[1] - x[0]) / x[4], (x[3] - x[2]) / x[4]))(R[rng.integers(0, len(R), len(R))].sum(0))
                     for _ in range(3000)])
    per = {k: (v[0] / v[4], v[1] / v[4]) for k, v in rec.items()}
    out = {
        "songs": len(pair), "reciters": len(rec), "beats": nb, "settings_tried": len(settings), "best_setting": best,
        "chosen_on": "the test songs themselves (favours the rule)",
        "rule": {"exact": S("exact", "rule") / nb, "shown3": S("shown3", "rule") / nb,
                 "flagged_wrong": S("flag_wrong", "rule") / max(S("flag_bars", "rule"), 1)},
        "model": {"exact": S("exact", "model") / nb, "shown3": S("shown3", "model") / nb,
                  "flagged_wrong": S("flag_wrong", "model") / max(S("flag_bars", "model"), 1)},
        "gain_shown3_ci_reciters": np.percentile(boot[:, 0], [2.5, 97.5]).tolist(),
        "gain_exact_ci_reciters": np.percentile(boot[:, 1], [2.5, 97.5]).tolist(),
        "songs_model_better_shown3": sum(m["shown3"] > r["shown3"] for r, m in pair),
        "songs_rule_better_shown3": sum(m["shown3"] < r["shown3"] for r, m in pair),
        "reciters_model_better_shown3": sum(b > a for a, b in per.values()),
        "reciters_meeting_70_line": {"rule": sum(a >= 0.7 for a, _ in per.values()), "model": sum(b >= 0.7 for _, b in per.values())},
        "settings_ranked": [{"shown3": a, "exact": b, **p} for a, b, p in res[:10]],
        "rows": rows,
    }
    (T.ROOT / "outputs" / "melody_baseline.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=lambda o: o.item()), encoding="utf-8")
    g3, ge = out["gain_shown3_ci_reciters"], out["gain_exact_ci_reciters"]
    print(f"\n{len(pair)} songs, {len(rec)} reciters, {nb} labelled beats (same as the model)")
    print(f"                       rule (best setting)   model     gain (95% range by reciters)")
    print(f"right chord among 3    {out['rule']['shown3']:8.1%}          {out['model']['shown3']:7.1%}    "
          f"{out['model']['shown3'] - out['rule']['shown3']:+.1%} ({g3[0]:+.1%} to {g3[1]:+.1%})")
    print(f"exact (first choice)   {out['rule']['exact']:8.1%}          {out['model']['exact']:7.1%}    "
          f"{out['model']['exact'] - out['rule']['exact']:+.1%} ({ge[0]:+.1%} to {ge[1]:+.1%})")
    print(f"CHECK bar is wrong     {out['rule']['flagged_wrong']:8.1%}          {out['model']['flagged_wrong']:7.1%}")
    print(f"songs: model better {out['songs_model_better_shown3']}, rule better {out['songs_rule_better_shown3']}; "
          f"reciters model better {out['reciters_model_better_shown3']} of {len(rec)}; meeting the 70% line: "
          f"rule {out['reciters_meeting_70_line']['rule']}, model {out['reciters_meeting_70_line']['model']}")
    print(f"-> outputs/melody_baseline.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
