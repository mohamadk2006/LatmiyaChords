"""Export the 2,034-song model (gcev5) for the plugin (29 Nov).
Why: the reciter cross-validation (759 songs, 41 reciters) showed +2.8 points exact for the 2,034-song training
set over the 723-song one (outputs/cv723_vs_cv2034.json), overturning the 28 Nov decision taken on 29 test songs.
Same choices as for gcev3, on the validation reciters only (the test set is not used):
- major offset chosen by macro F1 on val (old labels), as in night_final.py / cv_eval.py;
- progression transitions fit on the split_v5 training songs (old labels) -> models/progression_v5.json;
- the 3 seeds copied to models/gcev5_s*.pt.
Usage: python src/export_gcev5.py
"""
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve as I
import night_final as F
import progression as G
import train_chords as T


def main():
    os.environ["SPLIT"] = "split_v5.json"
    T.LABELS = T.ROOT / "data" / "labels"
    d = I.prepare(T.load_split(), "base")
    ms = F.models("gcev5")
    assert len(ms) == 3, len(ms)
    base = F.ens(ms)
    f1 = {o: I.macro_f1(d["val"], I.with_offset(base, o)) for o in [0.0, 0.25, 0.5, 0.75, 1.0]}
    off = max(f1, key=f1.get)
    P = G.fit(d["train"])
    logM = G.matrix(P)
    val = {l: T.score(d["val"], G.make_predictor(base, off, logM, l))["chord"] for l in [0.0, 0.25, 0.5, 1.0]}
    print("macro F1 by offset:", {k: round(v, 4) for k, v in f1.items()}, "-> offset", off)
    print("val exact by progression weight:", {k: round(v, 4) for k, v in val.items()})
    (T.MODELS / "progression_v5.json").write_text(json.dumps({
        "P": P.tolist(), "major_offset": off,
        "note": f"29 Nov: fit on data/split_v5.json train ({len(d['train'])} songs), old labels; for the gcev5 model"}))
    for s in (0, 1, 2):
        shutil.copy(I.EXP / f"night_gcev5_s{s}.pt", T.MODELS / f"gcev5_s{s}.pt")
    print("wrote models/progression_v5.json and models/gcev5_s0..2.pt")


if __name__ == "__main__":
    main()
