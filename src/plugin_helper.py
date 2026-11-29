"""Analysis helper called by the LatmiyaChords plugin (plugin/Source).

The plugin captures the vocal from Cubase together with the host's tempo and bar grid, writes
a WAV and a session JSON, and runs this script. The script uses the same pipeline that was
evaluated (pYIN pitch histogram per beat -> balanced GRU) and returns, per beat, the
log-probability of all 24 chords plus the learned progression matrix. The plugin averages beats
into bars and decodes with Viterbi itself (instantly, with locked bars, a change-rate slider and
a bar shift), exactly as src/progression.py does.

The beat grid comes from the host, not from beat tracking: beat k is at bar_ppq + k * 4/den
quarter notes. Its time in seconds comes from the tempo map the plugin recorded during capture
(pairs of seconds-into-capture and ppq, so a tempo track from Cubase's Tempo Detection, or any
drifting tempo, is followed); without a map, from the constant bpm.
The result is per beat, so the plugin can regroup beats into bars (bar shift) without re-analysing.

Usage: python src/plugin_helper.py --audio capture.wav --session session.json --out result.json
session.json: {"start_ppq": float, "end_ppq": float, "bpm": float, "num": int, "den": int,
               "bar_ppq": float,   (position of any bar line, in quarter notes)
               "tempo_map": [[seconds, ppq], ...]}   (optional)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_features as F
import maqam
import progression as G
import train_chords as T
from evaluate import load_model

NAMES = [T.PCS[c // 2] + ("m" if c % 2 else "") for c in range(24)]

# Model (24 Nov): ensemble of 3 GRUs trained with the noise-robust GCE loss (src/night.py gce),
# chosen on the validation reciters; on the 6 test reciters 50.4% exact / 80.6% top-3 vs 45.4% /
# 77.4% for the previous model (McNemar p < 1e-36, 21 of 29 songs better). Major offset 0 (chosen on
# validation); progression weight kept at 0.25 so the plugin's change-rate slider has an effect
# (costs 0.1 point on validation vs 0). Delete models/gce_s*.pt to go back to models/gru.pt.
GCE_MODELS = sorted(T.MODELS.glob("gce_s*.pt"))
# 26 Nov, for a listening test only: same recipe retrained on 102 + 128 songs (22 new reciters,
# data/split_v2.json). Validation 48.3 vs 47.1, test 50.1 vs 50.4 (18 of 29 test songs better).
# Major offset 1.0 (chosen on validation), its own transition table.
NEW_MODELS = sorted(T.MODELS.glob("gcev3_s*.pt"))   # 27 Nov: 723 train songs (gcev2: 230, not adopted)
WHICH = "current"


def chord_model():
    """(predictor with .logits(t), major offset, progression weight)."""
    if WHICH == "new" and NEW_MODELS:
        return ensemble(NEW_MODELS), 1.0, 0.25
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    if not GCE_MODELS:
        return load_model("gru"), cal["major_offset"], cal.get("progression_lambda", 0.25)
    return ensemble(GCE_MODELS), 0.0, 0.25


def ensemble(paths):
    import torch
    import night as N
    ms = []
    for p in paths:
        m = N.Net(26)
        m.load_state_dict(torch.load(p, weights_only=False)["state"]); m.eval()
        ms.append(m)

    def logits(t):
        with torch.no_grad():
            x = torch.from_numpy(t["x"].astype(np.float32))[None]
            acc = sum(torch.log_softmax(m(x)[0].reshape(-1, 24), -1) for m in ms) / len(ms)
        return acc.reshape(-1, 12, 2).numpy()

    class P:
        pass
    f = P(); f.logits = logits
    return f


def grid(s):
    """Beat positions (quarter notes) from the first bar line at or before the capture start."""
    beat = 4.0 / s["den"]
    bar = beat * s["num"]
    first_bar = s["bar_ppq"] + math.floor((s["start_ppq"] - s["bar_ppq"]) / bar + 1e-9) * bar
    n_beats = max(s["num"], math.ceil((s["end_ppq"] - first_bar) / beat - 1e-9))
    return first_bar + beat * np.arange(n_beats), beat


def ppq_to_seconds(s):
    """Seconds into the capture for a ppq position: the recorded tempo map, linearly interpolated
    (and extended at both ends with the edge tempo), or the constant bpm."""
    tm = np.asarray(s.get("tempo_map") or [], float)
    if len(tm) < 2:
        return lambda p: (np.asarray(p, float) - s["start_ppq"]) * 60.0 / s["bpm"]
    sec, ppq = tm[:, 0], tm[:, 1]
    k0 = (sec[1] - sec[0]) / max(ppq[1] - ppq[0], 1e-9)
    k1 = (sec[-1] - sec[-2]) / max(ppq[-1] - ppq[-2], 1e-9)

    def f(p):
        p = np.asarray(p, float)
        out = np.interp(p, ppq, sec)
        out = np.where(p < ppq[0], sec[0] + (p - ppq[0]) * k0, out)
        return np.where(p > ppq[-1], sec[-1] + (p - ppq[-1]) * k1, out)
    return f


def analyse(audio, s):
    t0 = time.time()
    beats_ppq, beat_len = grid(s)
    beat_times = ppq_to_seconds(s)(beats_ppq)
    y = librosa.load(audio, sr=F.SR, mono=True)[0]
    f0, vflag, vprob = librosa.pyin(y, sr=F.SR, hop_length=F.HOP, frame_length=2048,
                                    fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"))
    f0 = np.where(vflag, f0, np.nan)
    rms = librosa.feature.rms(y=y, hop_length=F.HOP)[0][:len(f0)]
    h, voiced, level = F.beat_histograms(f0, vprob, rms, beat_times)
    h = h / (h.sum(1, keepdims=True) + 1e-6)
    x = np.concatenate([h, voiced[:, None], level[:, None]], 1).astype(np.float32)
    t = {"name": "capture", "x": x, "root": np.zeros(len(x), int)}
    model, offset, lam = chord_model()
    logp = G.model_logp(model, t, offset)                                # (beats, 24)
    prog = "progression_v3.json" if WHICH == "new" and NEW_MODELS else "progression.json"
    P = np.array(json.loads((T.MODELS / prog).read_text())["P"])
    bpm = 60.0 / np.diff(beat_times) * beat_len if len(beat_times) > 1 else np.array([s["bpm"]])
    return {"names": NAMES, "num": s["num"], "den": s["den"], "beat_len_ppq": beat_len,
            "beats": [{"ppq": float(p), "voiced": float(v)} for p, v in zip(beats_ppq, voiced)],
            "hist": h.round(3).tolist(),             # per-beat vocal pitch-class histogram: finds repeated sections
            "repeats": json.loads((T.MODELS / "repeats.json").read_text()),
            "logp": logp.round(4).tolist(), "transition": G.matrix(P).round(4).tolist(),
            "lambda": lam, "major_offset": offset, "model": ("new: gce x3, 723 songs (+30 reciters)" if WHICH == "new" and NEW_MODELS
                                                       else "current: gce x3" if GCE_MODELS else "gru"),
            "tempo_min": float(np.min(bpm)), "tempo_max": float(np.max(bpm)),
            "maqam": maqam.estimate(h, voiced, logp),   # rule of thumb (src/maqam.py): tonic 19/32, maqam 6/10 vs hand notes
            "seconds": round(time.time() - t0, 1), "voiced_share": float(voiced.mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=["current", "new"], default="current")
    a = ap.parse_args()
    WHICH = a.model
    try:
        res = analyse(a.audio, json.loads(Path(a.session).read_text()))
    except Exception as e:                                     # the plugin shows this message
        res = {"error": f"{type(e).__name__}: {e}"}
    Path(a.out).write_text(json.dumps(res))
    print("ERROR" if "error" in res else f"OK {len(res['beats'])} beats in {res['seconds']} s")
