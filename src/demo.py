"""Standalone demo: a vocal recording in, one chord per bar out (no Cubase, any OS).

Same analysis and model as the plugin: src/plugin_helper.py (pYIN pitch histogram per beat -> gcev5, the 3-GRU
ensemble -> major offset -> chord moves), then, as the plugin does (plugin/Source/ChordModel.cpp):
  - one chord per bar: mean log-probability of the bar's beats, Viterbi with the progression weight
  - 2 alternatives per bar: the 2 best-scoring chords other than the chosen one
  - "check" flags: the bars whose two best chords are closest (most uncertain first)
Measured on 759 cross-validation test songs (outputs/cv2034_eval.json, outputs/producer_view.json): the chosen chord
is exact on 44% of beats; the right chord is among the 3 shown on 76%; a flagged bar is wrong 71% of the time.

Usage:
  python src/demo.py <vocal.wav|mp3|flac|ogg> [--bpm 90] [--first-beat 0.0] [--beats-per-bar 4]
                     [--beat-times beats.txt] [--out result.json] [--midi chords.mid] [--csv chords.csv]
                     [--flags 10]
The beat grid: give --bpm (and --first-beat, the time in seconds of a bar's first beat), as the plugin takes it from
Cubase. A real song drifts in tempo: --beat-times takes the time of every beat instead (a text file, one time in
seconds per line, the first one a bar's first beat; e.g. exported from a DAW), and is followed like the plugin's
tempo map. Without either, the tempo and first beat are estimated from the audio (librosa), which can be off.
Errors (missing or unreadable file, too short, no singing, tempo out of range) end with a one-line message and
exit code 2, never a traceback. Example with a known answer: python src/demo.py demo/example_vocal.wav --bpm 90
On Windows run with PYTHONUTF8=1 when file names are not in English.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

FORMATS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}
MIN_BARS = 2
MIN_VOICED = 0.05          # below this share of beats with singing, refuse instead of guessing
# The pitch tracker also "hears" a voice in noise (white noise: voice on ~40% of beats), but with no clear note:
# pitch focus = mean over sung beats of the largest share of one pitch bin in the beat's histogram.
# White noise 0.30; the 2,077 real songs 0.449 (lowest) to 0.70 (median): below 0.4 refuses no real song (2 Dec).
MIN_FOCUS = 0.4


class InputError(Exception):
    """A problem with the user's input: reported as one clear line, exit code 2."""


def check_file(path):
    p = Path(path)
    if not p.exists():
        raise InputError(f"file not found: {p}")
    if p.is_dir():
        raise InputError(f"this is a folder, not an audio file: {p}")
    if p.suffix.lower() not in FORMATS:
        raise InputError(f"unsupported file type '{p.suffix}' (use one of {', '.join(sorted(FORMATS))})")
    if p.stat().st_size == 0:
        raise InputError(f"the file is empty: {p}")
    return p


def beat_grid(path, bpm, first_beat):
    """(bpm, first beat in seconds, duration in seconds, estimated?)"""
    import librosa
    try:
        y, sr = librosa.load(str(path), sr=22050, mono=True)
    except Exception as e:
        raise InputError(f"could not read the audio ({type(e).__name__}): {path}") from None
    dur = len(y) / sr
    estimated = bpm is None
    if estimated:
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
        bpm = float(np.atleast_1d(tempo)[0])
        if not np.isfinite(bpm) or bpm <= 0 or len(beats) == 0:
            raise InputError("could not estimate the tempo from the audio; give it with --bpm")
        first_beat = float(beats[0]) if first_beat is None else first_beat
    if not 40 <= bpm <= 240:
        raise InputError(f"tempo {bpm:.0f} bpm is outside 40-240; give the right one with --bpm")
    return bpm, first_beat or 0.0, dur, estimated


def bar_chords(res, flags):
    """Per bar: chosen chord (Viterbi over bar means, as ChordModel), 2 alternatives, check flag."""
    import progression as G
    logp = np.array(res["logp"])
    num = res["num"]
    bounds = [(s, min(s + num, len(logp))) for s in range(0, len(logp), num)]
    E = np.stack([logp[s:e].mean(0) for s, e in bounds])
    path = G.decode(logp, bounds, np.array(res["transition"]), res["lambda"])
    chosen = np.array([path[s] for s, _ in bounds])
    voiced = np.array([np.mean([b["voiced"] for b in res["beats"][s:e]]) for s, e in bounds])
    order = np.argsort(-E, 1)
    top2 = np.sort(E, 1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    sung = np.where(voiced > 0.2)[0]
    flagged = set(sung[np.argsort(margin[sung], kind="stable")][:flags].tolist())
    out = []
    for b, (s, e) in enumerate(bounds):
        alts = [int(c) for c in order[b] if c != chosen[b]][:2]
        out.append({"bar": b + 1, "chord": res["names"][chosen[b]], "alternatives": [res["names"][c] for c in alts],
                    "check": b in flagged, "sung": bool(voiced[b] > 0.2), "first_beat": s})
    return out


def write_midi(bars, res, bpm, secs, path):
    """One triad per bar; secs = time in seconds of every grid beat (and one more for the end)."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=48, name="LatmiyaChords")         # strings pad
    for b in bars:
        name = b["chord"]
        minor = name.endswith("m")
        root = res["names"].index(name) // 2
        start = secs[b["first_beat"]]
        end = secs[min(b["first_beat"] + res["num"], len(secs) - 1)]
        if end <= 0:
            continue
        for iv in (0, 3 if minor else 4, 7):
            inst.notes.append(pretty_midi.Note(velocity=70, pitch=48 + root + iv, start=max(start, 0.0), end=end))
    pm.instruments.append(inst)
    pm.write(str(path))


def write_csv(bars, secs, path):
    """A chord sheet to open in Excel or share: one row per bar, with its start time and the bars to check."""
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig: Excel reads it as UTF-8
        w = csv.writer(f)
        w.writerow(["bar", "start", "start_seconds", "chord", "alternative_1", "alternative_2", "status"])
        for b in bars:
            t = float(secs[b["first_beat"]])
            alts = (b["alternatives"] + ["", ""])[:2]
            status = "CHECK" if b["check"] else ("no singing" if not b["sung"] else "")
            w.writerow([b["bar"], f"{int(t // 60)}:{t % 60:05.2f}", round(t, 2), b["chord"], *alts, status])


def read_beat_times(path):
    try:
        bt = np.array([float(x) for x in Path(path).read_text(encoding="utf-8").replace(",", " ").split()])
    except (OSError, ValueError) as e:
        raise InputError(f"could not read the beat times ({type(e).__name__}): {path}") from None
    if len(bt) < 2 or np.any(np.diff(bt) <= 0):
        raise InputError("the beat times must be at least 2 increasing numbers (seconds)")
    return bt


def run(audio, bpm=None, first_beat=None, num=4, flags=10, out=None, midi=None, beat_times=None, csv=None):
    t0 = time.time()
    p = check_file(audio)
    import plugin_helper as H
    if beat_times is not None:
        bt = read_beat_times(beat_times) if isinstance(beat_times, (str, Path)) else np.asarray(beat_times, float)
        bpm, first_beat, estimated = 60.0 / float(np.median(np.diff(bt))), float(bt[0]), False
        _, _, dur, _ = beat_grid(p, bpm, first_beat)
        s = {"start_ppq": 0.0, "end_ppq": float(len(bt) - 1), "bpm": bpm, "num": num, "den": 4, "bar_ppq": 0.0,
             "tempo_map": [[float(t), float(i)] for i, t in enumerate(bt)]}
    else:
        bpm, first_beat, dur, estimated = beat_grid(p, bpm, first_beat)
        s = {"start_ppq": 0.0, "end_ppq": dur * bpm / 60.0, "bpm": bpm, "num": num, "den": 4,
             "bar_ppq": first_beat * bpm / 60.0}
    if s["end_ppq"] - s["start_ppq"] < MIN_BARS * num:
        raise InputError(f"the recording is {dur:.1f} s long, shorter than {MIN_BARS} bars at {bpm:.0f} bpm")
    res = H.analyse(str(p), s)
    if res["voiced_share"] < MIN_VOICED:
        raise InputError(f"no singing detected (voice on {res['voiced_share']:.0%} of beats); "
                         "is this a vocal track?")
    h = np.array(res["hist"])
    sung = np.array([b["voiced"] for b in res["beats"]]) > 0.2
    focus = float(h[sung].max(1).mean()) if sung.any() else 0.0
    if focus < MIN_FOCUS:
        raise InputError(f"no singing detected: the pitch jumps around like noise (pitch focus {focus:.2f}, "
                         f"real vocals are above {MIN_FOCUS}); is this a vocal track?")
    bars = bar_chords(res, flags)
    summary = {"file": p.name, "seconds_audio": round(dur, 1), "bpm": round(bpm, 2), "bpm_estimated": estimated,
               "first_beat_s": round(first_beat, 3), "beats_per_bar": num, "model": res["model"],
               "maqam": res["maqam"], "voiced_share": round(res["voiced_share"], 3),
               "seconds": round(time.time() - t0, 1), "bars": bars}
    if out:
        Path(out).write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    g, bl = H.grid(s)
    secs = H.ppq_to_seconds(s)(np.append(g, g[-1] + bl))      # time in seconds of every grid beat, and the end
    if midi:
        write_midi(bars, res, bpm, secs, midi)
    if csv:
        write_csv(bars, secs, csv)
    return summary


def show(r):
    est = (" (ESTIMATED from the audio: on 5 real vocals the estimate was 1.4-2.1x the true tempo "
           "(demo/real_vocals_check.json), so give --bpm or --beat-times)") if r["bpm_estimated"] else ""
    m = r["maqam"] or {}
    print(f"{r['file']}: {r['seconds_audio']} s, {r['bpm']} bpm{est}, {len(r['bars'])} bars, "
          f"singing on {r['voiced_share']:.0%} of beats, model {r['model']}")
    if m.get("tonic"):
        print(f"maqam guess: {m.get('name')} on {m.get('tonic')} (a rule of thumb: right on 6 of 10 hand-checked songs)")
    print(f"{'bar':>4s}  {'chord':6s} {'alternatives':14s}")
    for b in r["bars"]:
        tag = "  <- check" if b["check"] else ("  (no singing)" if not b["sung"] else "")
        print(f"{b['bar']:4d}  {b['chord']:6s} {' / '.join(b['alternatives']):14s}{tag}")
    print(f"done in {r['seconds']} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Chord suggestions for a latmiya vocal (one chord per bar).")
    ap.add_argument("audio")
    ap.add_argument("--bpm", type=float, help="tempo; estimated from the audio when left out")
    ap.add_argument("--first-beat", type=float, help="time in seconds of the first beat of a bar (default 0)")
    ap.add_argument("--beats-per-bar", type=int, default=4)
    ap.add_argument("--beat-times", help="text file with the time in seconds of every beat (follows tempo changes)")
    ap.add_argument("--flags", type=int, default=10, help="how many bars to mark 'check' (most uncertain first)")
    ap.add_argument("--out", help="write the result as JSON")
    ap.add_argument("--midi", help="write the chords as a MIDI file")
    ap.add_argument("--csv", help="write a chord sheet (bar, start time, chord, 2 alternatives, CHECK) as CSV")
    a = ap.parse_args(argv)
    try:
        if not 1 <= a.beats_per_bar <= 16:
            raise InputError("--beats-per-bar must be between 1 and 16")
        r = run(a.audio, a.bpm, a.first_beat, a.beats_per_bar, a.flags, a.out, a.midi, a.beat_times, a.csv)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    show(r)
    if a.out:
        print(f"-> {a.out}")
    if a.midi:
        print(f"-> {a.midi}")
    if a.csv:
        print(f"-> {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
