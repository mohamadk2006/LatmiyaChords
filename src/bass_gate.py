"""Does a track really have a bass part? (gate for the bass-line labels)

The `bass` column of data/labels/*.csv holds the strongest note of the Demucs bass stem on every
beat where that stem is above 15% of its own loud level. On a track with no bass, the stem still
holds leaked sound, so the column is filled anyway (synthetic benchmark: on 100% of beats).
The chord labeller only trusts the bass when the stem is loud relative to the pads:
    p90(bass level per beat) > 0.2 * p90(pads level per beat)
This script applies that same rule per track and writes data/bass_gate.json.

Usage: python src/bass_gate.py [--check-synth] [--jobs 6]
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import librosa
import numpy as np

import label_chords as L

OUT = L.ROOT / "data" / "bass_gate.json"


def levels(stem_dir, beat_times):
    pads, bass = L.load_stem(stem_dir, "other"), L.load_stem(stem_dir, "bass")
    ep, eb = librosa.feature.rms(y=pads, hop_length=L.HOP), librosa.feature.rms(y=bass, hop_length=L.HOP)
    n = min(ep.shape[1], eb.shape[1])
    fr = librosa.time_to_frames(np.asarray(beat_times), sr=L.SR, hop_length=L.HOP)
    fr = np.unique(fr[(fr > 0) & (fr < n - 1)])
    bounds = np.concatenate([[0], fr, [n]])
    return (L.beat_sync(ep[:, :n], bounds, np.mean)[0], L.beat_sync(eb[:, :n], bounds, np.mean)[0])


def gate(stem_dir, beat_times):
    ep, eb = levels(stem_dir, beat_times)
    ratio = float(np.percentile(eb, 90) / (np.percentile(ep, 90) + 1e-9))
    return {"ratio": round(ratio, 3), "has_bass": ratio > 0.2}


def run(d):
    bj = L.BEATS / (d.name + ".json")
    if not bj.exists():
        return d.name, None
    return d.name, gate(d, json.loads(bj.read_text())["beats"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-synth", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.check_synth:
        import beats as B
        D = L.ROOT / "data" / "synth_benchmark"
        for m in json.loads((D / "truth.json").read_text()):
            d = D / "stems" / "htdemucs" / m["name"]
            g = gate(d, B.track(B.load_stem(d, "drums"))["beats"])
            print(f"{m['name']}  true bass: {'yes' if m['bass'] else 'no '}  ratio {g['ratio']:.3f}  gate says {'yes' if g['has_bass'] else 'no'}")
    else:
        dirs = sorted(d for d in L.STEMS.iterdir() if (d / "bass.mp3").exists())
        res = {}
        with ProcessPoolExecutor(a.jobs) as ex:
            for name, g in ex.map(run, dirs):
                if g:
                    res[name] = g
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        r = np.array([g["ratio"] for g in res.values()])
        print(f"{len(res)} tracks, {sum(g['has_bass'] for g in res.values())} with a bass part; "
              f"ratio quartiles {np.percentile(r, [25, 50, 75]).round(3)}")
