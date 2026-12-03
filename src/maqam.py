"""Maqam family and tonic of a whole song, from the vocal and the chord model (shown in the plugin).

Tonic: the root of the song's home chord, i.e. the chord the model picks most often on sung beats
(latmiya accompaniment sits on the tonic chord most of the time). Maqam family: the vocal's whole-song
24-bin histogram (quarter tones), read relative to that tonic. Each candidate degree is a bin
(2 bins = 1 semitone): 2nd at +2 / +3 / +4 bins, 3rd at +6 / +7 / +8, 4th at +8 / +10.
  Bayati  : 2nd +3, 3rd +6, 4th +10     Saba : 2nd +3, 3rd +6, 4th +8
  Rast    : 2nd +4, 3rd +7              Sikah-like: 2nd +3, 3rd +7
  Nahawand: 2nd +4, 3rd +6              Kurd : 2nd +2, 3rd +6
  Hijaz   : 2nd +2, 3rd +8              Ajam : 2nd +4, 3rd +8
Confidence = the weaker of the two winning degrees' shares among their rivals. A rule of thumb, not a
trained model: there are no maqam labels to learn from (src/maqam.py check reports agreement with the
few hand notes in data/dataset.csv).
"""
import numpy as np

NAMES12 = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
TABLE = {(3, 6): "Bayati", (4, 7): "Rast", (4, 6): "Nahawand", (2, 6): "Kurd", (2, 8): "Hijaz",
         (4, 8): "Ajam", (3, 7): "Sikah-like", (2, 7): None, (3, 8): None}


def estimate(hist, voiced, logp):
    """hist (beats, 24) per-beat vocal histograms; voiced (beats,); logp (beats, 24) chord log-probs
    (class 2r = major on root r, 2r+1 = minor). Returns dict(name, tonic, home_chord, confidence)."""
    sung = voiced > 0.3
    if sung.sum() < 16:
        return {"name": "unclear", "tonic": "", "home_chord": "", "confidence": 0.0}
    k = logp[sung].argmax(1)
    home = int(np.bincount(k, minlength=24).argmax())
    root, minor = home // 2, home % 2
    H = (hist * voiced[:, None]).sum(0)
    H = np.roll(H / (H.sum() + 1e-9), -2 * root)                    # bin 0 = tonic
    deg = lambda opts: (max(opts, key=lambda b: H[b]), H[max(opts, key=lambda b: H[b])] / (sum(H[b] for b in opts) + 1e-9))
    (s2, c2), (s3, c3) = deg((2, 3, 4)), deg((6, 7, 8))
    name = TABLE.get((s2, s3))
    if name == "Bayati" and H[8] > H[10]:
        name = "Saba"
    conf = float(min(c2, c3))
    if name is None or conf < 0.45:
        name = "unclear"
    return {"name": name, "tonic": NAMES12[root], "home_chord": NAMES12[root] + ("m" if minor else ""),
            "confidence": round(conf, 2)}


if __name__ == "__main__":      # check: tonic vs the dataset's confirmed tonics, maqam vs hand notes
    import csv, sys, unicodedata
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import progression as G
    import train_chords as T
    import plugin_helper as H
    nf = lambda t: unicodedata.normalize("NFC", t)
    model, off, *_ = H.chord_model()
    rows = {nf(r["file"].rsplit(".", 1)[0]): r for r in csv.DictReader((T.ROOT / "data" / "dataset.csv").open(encoding="utf-8"))}
    feats = {nf(p.stem): p for p in T.FEAT.glob("*.npz")}
    ok = n = mq_ok = mq_n = 0
    for name, r in rows.items():
        if name not in feats or r["tonic_confirmed_by"] not in ("hand", "pads and bass"):
            continue
        d = np.load(feats[name])
        h = d["hist24"].astype(np.float32); h = h / (h.sum(1, keepdims=True) + 1e-6)
        x = np.concatenate([h, d["voiced"][:, None], d["level"][:, None]], 1).astype(np.float32)
        lp = G.model_logp(model, {"name": name, "x": x, "root": np.zeros(len(x), int)}, off)
        e = estimate(h, d["voiced"], lp)
        n += 1; ok += e["tonic"] == r["tonic_estimate"].rstrip("+")
        hand = r["maqam_estimate"].split()[0].strip("?") if r["maqam_estimate"] else ""
        if hand in ("Bayati", "Nahawand", "Kurd", "Hijaz", "Rast", "Saba", "Ajam"):
            mq_n += 1; mq_ok += e["name"] == hand
            print(f"  hand {r['maqam_estimate']:24s} est {e['name']} on {e['tonic']} ({e['confidence']})")
    print(f"tonic agrees with the confirmed tonic on {ok}/{n} songs; maqam agrees with hand notes on {mq_ok}/{mq_n}")
