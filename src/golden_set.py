"""Golden set: Arabic songs that are NOT latmiyat, in the same maqam (Bayati), to test whether the model works
beyond the style it was trained on (4 Dec).

Why: every training and test song is a latmiya. A user's songs can be in any style, so we test songs that keep what
the model knows (the maqam, major/minor chords, a solo singer) and change only the style. The singers are not among
the 42 reciters of data/dataset.csv.

Same chain as the training data, step by step, for each <song>.mp3 in the folder:
  1. separation with Demucs htdemucs (vocals / bass / drums / other)          src/separate*.sh
  2. beats from the drums stem                                                 src/beats.py
  3. answer key: chord per beat from the pads ("other") + bass stems           src/label_chords.py
     scored beats exactly as in training: confidence > CONF_CUT and major/minor  src/train_chords.py
  4. the plugin model (gcev5) on the VOICE ONLY, through the demo/web code     src/demo.py
     bars of 4 beats from the first beat (offset 0 is the official number; the 4 possible bar starts are
     reported, choosing the best would use the answers)
Scores, on the scored beats: exact, right chord among the 3 shown, and the two checks that showed the result:
  - "always the home chord" = the song's most common answer (uses the answers, so an upper bound for a rule that
    plays the home chord all the time),
  - how often the model leaves its own most common chord, and how it does on the beats whose answer is not the
    home chord.
Latmiya reference for the last check (optional): the cached cross-validation network outputs (src/repeat_decode.py
net_logits, one .npz per round) give the same "leaves its home chord" share on the latmiya test songs.

Audio, stems and labels stay in the folder (not in the repository: copyrighted recordings). Writes
outputs/golden_set.json (numbers and chord names only).
Usage: PYTHONUTF8=1 python src/golden_set.py <folder with the mp3s> [--latmiya-cache <dir with cv2034_f*.npz>]
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beats as B
import demo as D
import label_chords as L
import plugin_helper as H
import train_chords as T

ROOT = Path(__file__).resolve().parents[1]
# what we know about each song (maqam and rhythm from published sources, 4 Dec; singers not in data/dataset.csv)
SONGS = {
    "taghayyar": {"title": "Taghayyar El Waqt", "singer": "Ahlam", "style": "Gulf pop", "maqam": "Bayati",
                  "rhythm": "Gulf (Adani / Khabeeti), 4/4"},
    "dalouna": {"title": "Ala Dalouna (traditional)", "singer": "Alaa Zalzali (album Ahla Ma Ghanna)",
                "style": "Levantine folk / dabke", "maqam": "Bayati", "rhythm": "dabke, 2 beats"},
    "saaloni": {"title": "Saaloni El Nas", "singer": "Fairuz (music Ziad Rahbani)", "style": "classic Lebanese",
                "maqam": "Bayati on D", "rhythm": "Maqsoum, 4/4"},
}
MIN_SCORED = 0.25          # below this share of scored beats the automatic answer key is too thin to score


def to_wav(mp3, wav):
    """MP3 -> 16-bit WAV for Demucs; stops at a damaged frame (dalouna.mp3: its last 7 s) and keeps what was read."""
    import soundfile as sf
    f, blocks = sf.SoundFile(str(mp3)), []
    try:
        while True:
            b = f.read(f.samplerate, dtype="float32")
            if not len(b):
                break
            blocks.append(b)
    except Exception:
        pass
    x = np.concatenate(blocks)
    sf.write(str(wav), x, f.samplerate, subtype="PCM_16")
    return len(x) / f.samplerate, f.frames / f.samplerate


def tuning_cents(stem):
    import librosa
    y, sr = librosa.load(str(stem), sr=22050)
    return round(float(librosa.estimate_tuning(y=y, sr=sr)) * 100)


def song(mp3, work):
    name = mp3.stem
    wav, stems = work / f"{name}.wav", work / "stems" / "htdemucs" / name
    read_s, file_s = to_wav(mp3, wav)
    if not (stems / "vocals.wav").exists():
        subprocess.run([sys.executable, "-m", "demucs", "-n", "htdemucs", "-o", str(work / "stems"), str(wav)],
                       check=True, capture_output=True)
    out = {**SONGS.get(name, {}), "file": mp3.name, "seconds": round(read_s, 1),
           "seconds_unreadable": round(file_s - read_s, 1),
           "tuning_cents": {s: tuning_cents(stems / f"{s}.wav") for s in ("vocals", "other", "bass")}}

    drums = B.load_stem(stems, "drums")
    music = drums + B.load_stem(stems, "bass") + B.load_stem(stems, "other")
    bt_drums, bt_music = B.track(drums), B.track(music)
    out["tempo"] = {"drums_stem": bt_drums["tempo"], "music_without_voice": bt_music["tempo"],
                    "reliable": B.reliable(bt_drums), "used": "drums_stem (as in training)"}
    bt = np.array(bt_drums["beats"])

    rows = L.label(stems, bt)
    with (work / f"{name}_labels.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lab = {}                                   # label row i covers [beat i-1, beat i): row 0 is before the first beat
    for r in rows[1:]:
        if r["root"] >= 0 and r["confidence"] > T.CONF_CUT and r["quality"] in T.QUAL:
            lab[r["beat"] - 1] = r["root"] * 2 + T.QUAL[r["quality"]]
    out["answer_key"] = {"beats": len(rows) - 1, "scored_beats": len(lab), "scored_share": round(len(lab) / (len(rows) - 1), 3),
                         "qualities_all_beats": dict(Counter(r["quality"] for r in rows)),
                         "chords": {H.NAMES[c]: n for c, n in Counter(lab.values()).most_common()}}
    if len(lab) / (len(rows) - 1) < MIN_SCORED:
        out["scored"] = False
        out["why_not_scored"] = (f"only {len(lab) / (len(rows) - 1):.0%} of beats have a confident major/minor chord "
                                 f"(latmiyat: about half); needs a human answer key")
        return out
    out["scored"] = True

    home = Counter(lab.values()).most_common(1)[0][0]
    out["home_chord"] = H.NAMES[home]
    out["always_home_chord_exact"] = round(sum(v == home for v in lab.values()) / len(lab), 6)
    out["offsets"] = []
    for off in range(4):
        r = D.run(str(stems / "vocals.wav"), beat_times=bt[off:], num=4)
        n = ex = in3 = nh = nh_ex = nh_in3 = fb = fw = 0
        for b in r["bars"]:
            shown = [H.NAMES.index(b["chord"])] + [H.NAMES.index(a) for a in b["alternatives"]]
            idx = [off + b["first_beat"] + k for k in range(4) if off + b["first_beat"] + k in lab]
            for i in idx:
                n += 1; ex += shown[0] == lab[i]; in3 += lab[i] in shown
                if lab[i] != home:
                    nh += 1; nh_ex += shown[0] == lab[i]; nh_in3 += lab[i] in shown
            if b["check"] and idx:
                fb += 1; fw += Counter(lab[i] for i in idx).most_common(1)[0][0] != shown[0]
        chords = [b["chord"] for b in r["bars"]]
        top = Counter(chords).most_common(1)[0]
        out["offsets"].append({
            "bar_offset": off, "scored_beats": n, "exact": round(ex / n, 6), "shown3": round(in3 / n, 6),
            "non_home_beats": nh, "non_home_exact": round(nh_ex / max(nh, 1), 6), "non_home_shown3": round(nh_in3 / max(nh, 1), 6),
            "check_bars": fb, "check_bars_wrong": fw,
            "model_leaves_its_main_chord": round(1 - top[1] / len(chords), 4), "model_main_chord": top[0],
            "chords": chords})
    out["model"] = r["model"]
    return out


def latmiya_reference(cache):
    """Share of beats where the cross-validation networks (per beat, no decoding) pick something other than their
    own most common chord of the song, on the latmiya test songs of the 5 rounds."""
    sh = []
    for f in sorted(Path(cache).glob("cv2034_f*.npz")):
        d = np.load(f)
        for k in d.files:
            a = d[k].argmax(1)
            sh.append(1 - np.bincount(a, minlength=24).max() / len(a))
    if not sh:
        return None
    sh = np.array(sh)
    return {"songs": len(sh), "mean": round(float(sh.mean()), 4), "median": round(float(np.median(sh)), 4),
            "songs_frozen_under_2pct": round(float(np.mean(sh < 0.02)), 4),
            "note": "per beat, before decoding; the golden-set songs measured the same way: model_leaves_main_chord_per_beat"}


def per_beat_check(work, name):
    """Same measure as latmiya_reference on a golden-set song: raw network choice per beat, no decoding."""
    stems = work / "stems" / "htdemucs" / name
    bt = np.array(B.track(B.load_stem(stems, "drums"))["beats"])
    s = {"start_ppq": 0.0, "end_ppq": float(len(bt) - 1), "bpm": 60.0 / float(np.median(np.diff(bt))), "num": 4, "den": 4,
         "bar_ppq": 0.0, "tempo_map": [[float(t), float(i)] for i, t in enumerate(bt)]}
    a = np.array(H.analyse(str(stems / "vocals.wav"), s)["logp"]).argmax(1)
    return round(1 - np.bincount(a, minlength=24).max() / len(a), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--latmiya-cache")
    a = ap.parse_args()
    work = Path(a.folder)
    res = {"what": "golden set: non-latmiya Arabic songs in maqam Bayati (see the docstring of src/golden_set.py)",
           "model": None, "songs": []}
    for mp3 in sorted(work.glob("*.mp3")):
        print(f"== {mp3.name}", flush=True)
        r = song(mp3, work)
        if r["scored"]:
            r["model_leaves_main_chord_per_beat"] = per_beat_check(work, mp3.stem)
            res["model"] = r["model"]
            o = r["offsets"][0]
            print(f"   answer key {r['answer_key']['scored_share']:.0%} of beats; tempo {r['tempo']}")
            print(f"   exact {o['exact']:.1%} | among 3 shown {o['shown3']:.1%} | always the home chord ({r['home_chord']}) "
                  f"{r['always_home_chord_exact']:.1%} | beats off the home chord: exact {o['non_home_exact']:.1%}, "
                  f"among 3 {o['non_home_shown3']:.1%} ({o['non_home_beats']}) | model leaves its main chord on "
                  f"{r['model_leaves_main_chord_per_beat']:.1%} of beats", flush=True)
        else:
            print(f"   not scored: {r['why_not_scored']}", flush=True)
        res["songs"].append(r)
    if a.latmiya_cache:
        res["latmiya_reference"] = latmiya_reference(a.latmiya_cache)
        print("latmiya reference:", res["latmiya_reference"])
    (ROOT / "outputs" / "golden_set.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("-> outputs/golden_set.json")


if __name__ == "__main__":
    main()
