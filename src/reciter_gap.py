"""Why do some reciters score much lower? Song-level accuracy in the reciter cross-validation
(outputs/cv2034_eval.json, 759 songs) against the per-song properties in data/dataset.csv: share of the voice on
quarter-tone bins, how well the pads fit a chord (label quality), how often the chord changes, the share of the
song on its most common chord, beat stability, voiced share, pads activity, tempo. Correlations, not causes.
Writes outputs/reciter_gap.json. Usage: python src/reciter_gap.py   (needs pandas and data/dataset.csv)
"""
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
nf = lambda s: unicodedata.normalize("NFC", s)
COLS = ["quarter_tone_share", "pads_chord_fit", "chord_change_pct", "top_chord_pct", "beat_stability", "voiced_pct",
        "pads_active_pct", "tempo"]


def main():
    d = json.loads((ROOT / "outputs" / "cv2034_eval.json").read_text(encoding="utf-8"))["songs"]
    s = pd.DataFrame([{"name": nf(x["name"]), "reciter": x["reciter"],
                       "acc": x["exact"] / x["beats"] if x["beats"] else np.nan} for x in d])
    c = pd.read_csv(ROOT / "data" / "dataset.csv")
    c["name"] = c.file.map(lambda f: nf(f.rsplit(".", 1)[0]))
    m = s.merge(c.drop(columns=["reciter"]), on="name", how="left")
    corr = {}
    for k in COLS:
        x = pd.to_numeric(m[k], errors="coerce")
        ok = x.notna() & m.acc.notna()
        corr[k] = round(float(np.corrcoef(x[ok], m.acc[ok])[0, 1]), 3)
        print(f"{k:20s} correlation with song accuracy {corr[k]:+.2f}")
    g = m.groupby("reciter").agg(exact=("acc", "mean"), songs=("acc", "size"), quarter_tone=("quarter_tone_share", "mean"),
                                 pads_fit=("pads_chord_fit", "mean"), chord_change=("chord_change_pct", "mean"),
                                 top_chord=("top_chord_pct", "mean")).sort_values("exact").round(3)
    print(g.to_string())
    out = {"songs": int(len(m)), "matched": int(m.quarter_tone_share.notna().sum()), "correlation_with_exact": corr,
           "per_reciter": g.reset_index().to_dict("records")}
    (ROOT / "outputs" / "reciter_gap.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("-> outputs/reciter_gap.json")


if __name__ == "__main__":
    main()
