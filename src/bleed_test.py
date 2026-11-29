"""Controlled leakage test: does a model read the chords from pad bleed in the Demucs vocal stem?

Uses the 12 synthetic-benchmark excerpts (data/synth_benchmark): real chord-free recitations
with synthetic pads of KNOWN chords mixed under them. For each excerpt the models see:
  A. "with bleed": the vocal stem Demucs separated from the mix that contains the pads
  B. "clean"     : the vocal stem Demucs separated from the same excerpt without pads
Same singer, same beats, same chord answers. The chords were drawn around the song's tonic
but never heard by the singer, so the voice itself carries only key information. Any gap A - B
can only come from pad sound leaking into the vocal stem.

Usage: python src/bleed_test.py <cnn tag, e.g. cnn+hist_s0>
"""
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beats as B
import extract_cqt as X
import extract_features as F
import train_chords as T

DIR = T.ROOT / "data" / "synth_benchmark"
CLEAN = DIR / "clean"
OFFSET, EXCERPT = 180.0, 150.0
nf = lambda t: unicodedata.normalize("NFC", t)


def clean_stem(item):
    """Demucs vocals of the original excerpt (no synthetic pads)."""
    out = CLEAN / "htdemucs" / item["name"] / "vocals.wav"
    if out.exists():
        return out
    raw = {nf(p.name): p for p in (T.ROOT / "data" / "raw").iterdir()}
    y, sr = librosa.load(raw[nf(item["source"])], sr=44100, offset=OFFSET, duration=EXCERPT)
    CLEAN.mkdir(parents=True, exist_ok=True)
    wav = CLEAN / f"{item['name']}.wav"
    sf.write(wav, y, sr)
    for dev in ("mps", "cpu"):
        if subprocess.run([str(T.ROOT / ".venv/bin/demucs"), "-n", "htdemucs", "-d", dev, "-o", str(CLEAN), str(wav)],
                          capture_output=True).returncode == 0:
            break
    wav.unlink()
    return out


def beat_times(item):
    bj = next(p for p in B.OUT.iterdir() if nf(p.stem) == nf(Path(item["source"]).stem))
    bt = np.array(json.loads(bj.read_text())["beats"]) - OFFSET
    return bt[(bt >= 0) & (bt < EXCERPT - 0.5)]


def track_from(vocal_wav, bt, item):
    y = librosa.load(vocal_wav, sr=F.SR)[0]
    f0, vflag, vprob = librosa.pyin(y, sr=F.SR, hop_length=F.HOP, frame_length=2048,
                                    fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"))
    f0 = np.where(vflag, f0, np.nan)
    rms = librosa.feature.rms(y=y, hop_length=F.HOP)[0][:len(f0)]
    h, v, lv = F.beat_histograms(f0, vprob, rms, bt)
    h = h / (h.sum(1, keepdims=True) + 1e-6)
    root, qual = np.full(len(bt), -1), np.full(len(bt), 2)
    ends = np.append(bt[1:], bt[-1] + 0.5)
    for i, (s, e) in enumerate(zip(bt, ends)):
        mid = (s + e) / 2
        for a, b, _, r, q, _ in item["segments"]:
            if a <= mid < b and q in ("", "m"):
                root[i], qual[i] = r, 1 if q == "m" else 0
    ok = root >= 0
    return {"name": item["name"], "x": np.concatenate([h, v[:, None], lv[:, None]], 1).astype(np.float32),
            "cqt": X.cqt_beats(librosa.resample(y, orig_sr=F.SR, target_sr=X.SR) if F.SR != X.SR else y, bt),
            "f0": f0, "vprob": vprob, "bt": bt,
            "root": root, "qual": qual, "ok_root": ok, "ok_chord": ok, "reciter": item["reciter"]}


if __name__ == "__main__":
    import improve as I
    import train_cnn as C
    from evaluate import load_model
    tag = sys.argv[1] if len(sys.argv) > 1 else "cnn+hist_s0"
    items = json.loads((DIR / "truth.json").read_text())
    models = {"GRU (histogram)": load_model("gru"), f"CNN {tag}": C.predictor([C.load(I.EXP / f"{tag}.pt")])}
    acc = {k: {"bleed": [0, 0], "clean": [0, 0]} for k in models}
    tonic = {"bleed": [0, 0], "clean": [0, 0]}
    for it in items:
        bt = beat_times(it)
        A = track_from(DIR / "stems" / "htdemucs" / it["name"] / "vocals.wav", bt, it)
        Bt = track_from(clean_stem(it), bt, it)
        if tag.startswith("roll"):                     # the pitch-track image instead of the spectrogram
            for t in (A, Bt):
                t["cqt"] = C.pitch_roll(t["f0"], t["vprob"], t["bt"])
        line = [f"{it['name']} {it['level_db']:>3d} dB {it['timbre']:4s}"]
        for cond, t in (("bleed", A), ("clean", Bt)):
            m = t["ok_chord"]
            for k, p in models.items():
                r, q = p(t)
                hit = ((r == t["root"]) & (q == t["qual"]))[m]
                acc[k][cond][0] += hit.sum(); acc[k][cond][1] += m.sum()
                line.append(f"{k.split()[0]} {cond} {hit.mean():.0%}")
            hit = (t["root"] == it["tonic"])[m] & (t["qual"] == 1)[m]
            tonic[cond][0] += hit.sum(); tonic[cond][1] += m.sum()
        print(" | ".join(line), flush=True)
    print()
    print(f"{'model':28s} {'with bleed':>11s} {'clean vocal':>12s}")
    for k in models:
        print(f"{k:28s} {acc[k]['bleed'][0] / acc[k]['bleed'][1]:11.1%} {acc[k]['clean'][0] / acc[k]['clean'][1]:12.1%}")
    print(f"{'always the tonic minor chord':28s} {tonic['bleed'][0] / tonic['bleed'][1]:11.1%} {tonic['clean'][0] / tonic['clean'][1]:12.1%}")
    print("BLEED_DONE")
