"""End-to-end check of src/demo.py on 5 real vocals, scored against our labels (2 Dec).

The 5 vocals (Demucs vocal stems, one per reciter, data drive: stems/htdemucs/<song>/vocals.mp3) are round-1 test
songs of the reciter cross-validation (data/cv/fold0_v5.json). The plugin model (gcev5) was trained on them, so
here the demo runs with round 1's own networks (models/exp/night_cv2034_f0_s*.pt), which never heard these
reciters: the score is then comparable with the official per-song result in outputs/cv2034_eval.json.
Differences that remain by design: the demo works like the plugin (progression weight 0.25, bars of 4 beats from
the song's first bar line) while the cross-validation used weight 0 and the song's own bar lines (data/bars.json).
Beat grid: the dataset's beat times from the song's first bar line (--beat-times in the demo).
Also: librosa's tempo estimate (what the demo uses without --bpm) against the dataset tempo.
Needs the data (features, labels, bars.json, vocals) and the round-1 networks. Writes demo/real_vocals_check.json
(chords and scores only, no audio). Usage: PYTHONUTF8=1 LATMIYA_DRIVE=<drive> python demo/check_real_vocals.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import demo as D
import plugin_helper as H
import repeat_decode as RD
import train_chords as T

DRIVE = Path(os.environ.get("LATMIYA_DRIVE", ""))
H.MODELS["fold0"] = ("exp/night_cv2034_f0", 1.0, "progression_v5.json", "round-1 test networks (never heard these reciters)")
H.WHICH = "fold0"


def main():
    import librosa
    fold = {T.nf(t["track"]): t["reciter"] for t in json.loads((ROOT / "data/cv/fold0_v5.json").read_text(encoding="utf-8"))["test"]}
    official = {r["name"]: r for r in json.loads((ROOT / "outputs/cv2034_eval.json").read_text(encoding="utf-8"))["songs"]}
    bars = T.load_bars()
    stems = DRIVE / "stems" / "htdemucs"
    out, tot = [], np.zeros(4)
    for d in sorted(os.listdir(stems)):
        name = T.nf(d)
        vocal = stems / d / "vocals.mp3"
        t = RD.load_track(name, fold[name])
        bt_all = np.load(RD.index("features")[name])["beat_times"]
        s0 = bars[name]["starts"][0]
        bt = bt_all[s0:]
        r = D.run(str(vocal), beat_times=bt, num=4)
        pred = np.full(len(t["root"]), -1)
        for b in r["bars"]:
            c = H.NAMES.index(b["chord"])
            pred[s0 + b["first_beat"]: s0 + b["first_beat"] + 4] = c
        tgt = t["root"] * 2 + np.minimum(t["qual"], 1)
        m = t["ok_chord"] & (pred >= 0)
        hit = int((pred[m] == tgt[m]).sum())
        y, sr = librosa.load(str(vocal), sr=22050, mono=True)
        est = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
        true_bpm = 60.0 / float(np.median(np.diff(bt_all)))
        o = official[name]
        row = {"song": name, "reciter": fold[name], "seconds": r["seconds"], "bars": len(r["bars"]),
               "demo_exact": hit / max(m.sum(), 1), "beats": int(m.sum()),
               "official_cv_exact": o["exact"] / o["beats"], "official_beats": o["beats"],
               "bpm_dataset": round(true_bpm, 1), "bpm_estimated": round(est, 1),
               "tempo_ratio": round(est / true_bpm, 2), "chords": [b["chord"] for b in r["bars"]]}
        out.append(row)
        tot += (hit, m.sum(), o["exact"], o["beats"])
        print(f"{fold[name]:22s} demo {row['demo_exact']:6.1%} of {row['beats']:4d} beats | official CV "
              f"{row['official_cv_exact']:6.1%} | tempo {true_bpm:5.1f} bpm, librosa says {est:5.1f} "
              f"(x{row['tempo_ratio']}) | {r['seconds']} s", flush=True)
    print(f"\nall 5: demo {tot[0] / tot[1]:.1%} vs official cross-validation {tot[2] / tot[3]:.1%}")
    res = {"demo_exact": tot[0] / tot[1], "official_cv_exact": tot[2] / tot[3], "songs": out}
    (ROOT / "demo" / "real_vocals_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("-> demo/real_vocals_check.json")


if __name__ == "__main__":
    main()
