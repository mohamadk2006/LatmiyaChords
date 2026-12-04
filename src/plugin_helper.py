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
import fast_pyin  # librosa.pyin with its per-frame loop compiled: same pitch track, about 2x faster
import maqam
import progression as G
import train_chords as T
from evaluate import load_model

NAMES = [T.PCS[c // 2] + ("m" if c % 2 else "") for c in range(24)]

# Model: gcev5, an ensemble of 3 GRUs trained with the noise-robust GCE loss (src/night.py gce) on the
# 2,034-song set (data/split_v5.json). Reciter cross-validation (759 songs, 41 reciters, src/cv_compare.py):
# +2.8 points exact over the 723-song recipe (41.2 -> 44.0%), 35 of 41 reciters better. Major offset 1.0 and
# transition table chosen / fit on validation and training songs only (src/export_gcev5.py). Progression weight
# kept at 0.25 so the plugin's change-rate slider has an effect (costs ~0.9 point on validation vs 0).
# "--model previous" = gcev3 (723 songs), for an A/B listening test. Without gcev5 files: gce, then gru.
MODELS = {"current": ("gcev5", 1.0, "progression_v5.json", "gce x3, 2,034 songs (gcev5)"),
          "previous": ("gcev3", 1.0, "progression_v3.json", "gce x3, 723 songs (gcev3)")}
WHICH = "current"


def chord_model():
    """(predictor with .logits(t), major offset, progression weight, transition file, model name)."""
    tag, off, prog, name = MODELS[WHICH]
    paths = sorted(T.MODELS.glob(f"{tag}_s*.pt"))
    if paths:
        return ensemble(paths), off, 0.25, prog, name
    gce = sorted(T.MODELS.glob("gce_s*.pt"))   # fallback: earlier model (102 songs)
    if gce:
        return ensemble(gce), 0.0, 0.25, "progression.json", "gce x3, 102 songs (fallback)"
    cal = json.loads((T.MODELS / "calibration.json").read_text())
    return load_model("gru"), cal["major_offset"], cal.get("progression_lambda", 0.25), "progression.json", "gru"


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
    f0, vflag, vprob = fast_pyin.pyin(y, sr=F.SR, hop_length=F.HOP, frame_length=2048,
                                      fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"))
    f0 = np.where(vflag, f0, np.nan)
    rms = librosa.feature.rms(y=y, hop_length=F.HOP)[0][:len(f0)]
    h, voiced, level = F.beat_histograms(f0, vprob, rms, beat_times)
    h = h / (h.sum(1, keepdims=True) + 1e-6)
    x = np.concatenate([h, voiced[:, None], level[:, None]], 1).astype(np.float32)
    t = {"name": "capture", "x": x, "root": np.zeros(len(x), int)}
    model, offset, lam, prog, name = chord_model()
    logp = G.model_logp(model, t, offset)                                # (beats, 24)
    P = np.array(json.loads((T.MODELS / prog).read_text())["P"])
    bpm = 60.0 / np.diff(beat_times) * beat_len if len(beat_times) > 1 else np.array([s["bpm"]])
    return {"names": NAMES, "num": s["num"], "den": s["den"], "beat_len_ppq": beat_len,
            "beats": [{"ppq": float(p), "voiced": float(v)} for p, v in zip(beats_ppq, voiced)],
            "hist": h.round(3).tolist(),             # per-beat vocal pitch-class histogram: finds repeated sections
            "repeats": json.loads((T.MODELS / "repeats.json").read_text()),
            "logp": logp.round(4).tolist(), "transition": G.matrix(P).round(4).tolist(),
            "lambda": lam, "major_offset": offset, "model": name,
            "tempo_min": float(np.min(bpm)), "tempo_max": float(np.max(bpm)),
            "maqam": maqam.estimate(h, voiced, logp),   # rule of thumb (src/maqam.py): tonic 19/32, maqam 6/10 vs hand notes
            "seconds": round(time.time() - t0, 1), "voiced_share": float(voiced.mean())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=["current", "previous", "new"], default="current")  # "new": old name of previous
    a = ap.parse_args()
    WHICH = "previous" if a.model == "new" else a.model
    try:
        res = analyse(a.audio, json.loads(Path(a.session).read_text()))
    except Exception as e:                                     # the plugin shows this message
        res = {"error": f"{type(e).__name__}: {e}"}
    Path(a.out).write_text(json.dumps(res))
    print("ERROR" if "error" in res else f"OK {len(res['beats'])} beats in {res['seconds']} s")
