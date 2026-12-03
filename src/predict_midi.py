"""Write the model's chords for a track as a MIDI file (one triad per chord, at the beat times).

Usage: python src/predict_midi.py "<track name prefix>" [--model gru] [--per-beat | --no-prog]
Default (chosen 16 Nov by listening test): one chord per bar, major/minor balance, progression model.
Default model: the plugin's (plugin_helper.chord_model(): gcev5 with its major offset and chord-move table);
--model <name> loads an older single network models/<name>.pt instead (not shipped, e.g. gru from November).
Needs data/features/<track>.npz (src/extract_features.py); bar lines from data/bars.json, or a bar every 4 beats
when that file is missing. Output: outputs/midi/<track>_<model>.mid
For your own recording (no dataset features needed) use src/demo.py instead.
"""
import argparse
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pretty_midi
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_chords as T

nf = lambda t: unicodedata.normalize("NFC", t)


def smooth(k, min_beats):
    """Remove chords shorter than min_beats by extending the previous chord."""
    k = k.copy()
    i = 0
    while i < len(k):
        j = i
        while j < len(k) and k[j] == k[i]:
            j += 1
        if j - i < min_beats and i > 0:
            k[i:j] = k[i - 1]
        i = j
    return k


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--model", help="older single network models/<name>.pt (default: the plugin's model)")
    ap.add_argument("--ensemble", help="tag of an ensemble trained by src/improve.py, e.g. bar")
    ap.add_argument("--min-beats", type=int, default=2)
    ap.add_argument("--per-beat", action="store_true", help="old behaviour: chords may change on any beat (default: bars + progression)")
    ap.add_argument("--no-prog", action="store_true", help="bars without the progression model")
    ap.add_argument("--stay", type=float, default=1.0, help="with --bars: how much better a new chord must score to replace the current one")
    a = ap.parse_args()
    a.bars, a.prog = not a.per_beat, not a.per_beat and not a.no_prog
    f = next(p for p in sorted(T.FEAT.glob("*.npz")) if nf(p.stem).startswith(nf(a.name)))
    t = T.load_track(f.stem)
    times = np.load(f)["beat_times"][:len(t["root"])]
    import json as _j
    cal = T.MODELS / "calibration.json"
    calib = _j.loads(cal.read_text()) if cal.exists() else {}
    prog_file = "progression.json"
    if a.ensemble:                                    # models/exp/<tag>_s*.pt from src/improve.py
        import improve as I
        tag = a.ensemble
        members = [I.load(p) for p in sorted(I.EXP.glob(f"{tag}_s*.pt"))]
        I.prepare({"x": [t]}, "bar" if tag.startswith("soft") else tag.split("_")[0])   # soft uses the bar inputs
        lg = I.predictor(members).logits(t).reshape(len(times), 24).copy()
        fin = _j.loads(I.LOG.read_text())[f"final_{tag}"]
        calib = {"major_offset": fin["major_offset"], "progression_lambda": fin["progression_lambda"]}
        a.model = f"{tag}x{len(members)}"
    elif a.model is None:                             # the plugin's model (gcev5 ensemble)
        import plugin_helper as H
        model, off, lam, prog_file, _ = H.chord_model()
        lg = model.logits(t).reshape(len(times), 24).copy()
        calib = {"major_offset": off, "progression_lambda": lam}
        a.model = H.MODELS[H.WHICH][0]
    else:
        ck = torch.load(T.MODELS / f"{a.model}.pt", weights_only=False)
        model = T.SeqNet() if ck["kind"] == "seq" else T.Net(ck["kind"])
        model.load_state_dict(ck["state"])
        lg = T.predictor(model, "cpu").logits(t).reshape(len(times), 24).copy()
    if calib:                                         # major/minor balance chosen on the validation reciters
        lg[:, 0::2] += calib["major_offset"]
    if a.bars:
        import json
        bp = T.ROOT / "data" / "bars.json"
        bars = json.loads(bp.read_text(encoding="utf-8")).get(nf(f.stem)) if bp.exists() else None
        lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
        k = np.zeros(len(times), int)
        # bar starts follow drift in the bar position (src/make_bars.py); fall back to every 4 beats
        bs = [b for b in (bars["starts"] if bars else range(0, len(times), 4)) if 0 < b < len(times)]
        starts = [0] + bs
        cur = None
        if a.prog:
            import progression as G
            P = np.array(json.loads((T.MODELS / prog_file).read_text())["P"])
            lam = calib.get("progression_lambda", 0.25)
            bounds = list(zip(starts, list(starts[1:]) + [len(times)]))
            k = G.decode(lp, bounds, G.matrix(P), lam)
        for s0, s1 in ([] if a.prog else zip(starts, list(starts[1:]) + [len(times)])):
            pooled = lp[s0:s1].sum(0)
            best = int(pooled.argmax())
            if cur is None or pooled[best] - pooled[cur] > a.stay:      # keep the chord unless clearly beaten
                cur = best
            k[s0:s1] = cur
    else:
        k = smooth(lg.argmax(1), a.min_beats)
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=89, name="chords")       # warm pad
    end = float(times[-1] + (times[-1] - times[-2]))
    i, seq = 0, []
    while i < len(k):
        j = i
        while j < len(k) and k[j] == k[i]:
            j += 1
        root, minor = int(k[i] // 2), int(k[i] % 2)
        s, e = float(times[i]), float(times[j]) if j < len(k) else end
        for iv in (0, 3 if minor else 4, 7):
            inst.notes.append(pretty_midi.Note(velocity=70, pitch=48 + root + iv, start=s, end=e))
        seq.append(T.PCS[root] + ("m" if minor else ""))
        i = j
    pm.instruments.append(inst)
    out = T.ROOT / "outputs" / "midi" / f"{f.stem[:40].strip()}_{a.model}{'_bars' if a.bars else ''}{'_prog' if a.prog else ''}.mid"
    out.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(out))
    print(out.name, "|", len(seq), "chords | first 16:", " ".join(seq[:16]))
