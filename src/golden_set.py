"""Golden set: Arabic songs that are NOT latmiyat, in the same maqam (Bayati), to test whether the model works
beyond the style it was trained on.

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
Usage: PYTHONUTF8=1 python src/golden_set.py <folder with the mp3s> [--latmiya-cache <dir with cv2034_f*.npz>] [--out <name>.json]
Sections: each song is also cut into ~1-minute sections (maqam guess, main chords, scores), to see a maqam switch.
Maqam-switch test: PYTHONUTF8=1 python src/golden_set.py <folder> --only marrat_sana_wnoss_bassem --out golden_switch.json
  adds a scan every 8 beats (~5 s) of the note that tells Kurd from Hijaz (third_scan).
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
# what we know about each song (maqam and rhythm from published sources; singers not in data/dataset.csv)
SONGS = {
    "taghayyar": {"title": "Taghayyar El Waqt", "singer": "Ahlam", "style": "Gulf pop", "maqam": "Bayati",
                  "rhythm": "Gulf (Adani / Khabeeti), 4/4"},
    "dalouna": {"title": "Ala Dalouna (traditional)", "singer": "Alaa Zalzali (album Ahla Ma Ghanna)",
                "style": "Levantine folk / dabke", "maqam": "Bayati", "rhythm": "dabke, 2 beats"},
    "saaloni": {"title": "Saaloni El Nas", "singer": "Fairuz (music Ziad Rahbani)", "style": "classic Lebanese",
                "maqam": "Bayati on D", "rhythm": "Maqsoum, 4/4"},
    # maqam-switch test (folder golden_switch, --out golden_switch.json): a latmiya said to switch maqam.
    # Basim Al-Karbalaei IS one of our 42 reciters (training data), so this song checks the switch, not accuracy.
    "marrat_sana_wnoss_bassem": {"title": "Marrat Sana w Nuss", "singer": "Basim Al-Karbalaei", "style": "latmiya",
                                 "maqam": "Kurd; said to move to Hijaz in the verses and back to Kurd in the chorus "
                                          "(a web answer, not verified)",
                                 "scan_third": {"tonic": "A", "kurd": "C", "hijaz": "C#"}},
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
        out["sections"] = sections(stems, bt, lab, None)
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
        if off == 0:                                   # what is shown on each beat (official bar start)
            shown_at = {b["first_beat"] + k: [H.NAMES.index(b["chord"])] + [H.NAMES.index(a) for a in b["alternatives"]]
                        for b in r["bars"] for k in range(4)}
        out["offsets"].append({
            "bar_offset": off, "scored_beats": n, "exact": round(ex / n, 6), "shown3": round(in3 / n, 6),
            "non_home_beats": nh, "non_home_exact": round(nh_ex / max(nh, 1), 6), "non_home_shown3": round(nh_in3 / max(nh, 1), 6),
            "check_bars": fb, "check_bars_wrong": fw,
            "model_leaves_its_main_chord": round(1 - top[1] / len(chords), 4), "model_main_chord": top[0],
            "chords": chords})
    out["model"] = r["model"]
    out["sections"] = sections(stems, bt, lab, shown_at)
    if "scan_third" in out:
        out["third_scan"] = third_scan(stems, bt, lab, out["scan_third"])
    return out


SECTION_BEATS = 96         # about 1 minute at 90 bpm


def sections(stems, bt, lab, shown_at):
    """Song in sections of SECTION_BEATS beats: the maqam guess of the voice (src/maqam.py, rule of thumb), the answer
    key's main chord, the model's main chord (raw network output per beat), and the scores where the answer key has
    beats. Shows a maqam switch and whether the model's home chord follows it."""
    import maqam as M
    s = {"start_ppq": 0.0, "end_ppq": float(len(bt) - 1), "bpm": 60.0 / float(np.median(np.diff(bt))), "num": 4,
         "den": 4, "bar_ppq": 0.0, "tempo_map": [[float(t), float(i)] for i, t in enumerate(bt)]}
    res = H.analyse(str(stems / "vocals.wav"), s)
    h, lp = np.array(res["hist"]), np.array(res["logp"])
    v = np.array([b["voiced"] for b in res["beats"]])
    out = []
    for a in range(0, len(lp), SECTION_BEATS):
        b = min(a + SECTION_BEATS, len(lp))
        if b - a < SECTION_BEATS // 2:
            break
        m = M.estimate(h[a:b], v[a:b], lp[a:b])
        keys = [i for i in range(a, b) if i in lab]
        row = {"from_s": round(float(bt[min(a, len(bt) - 1)]), 1), "to_s": round(float(bt[min(b, len(bt) - 1)]), 1),
               "maqam_guess": f"{m['name']} on {m['tonic']}" if m["tonic"] else m["name"],
               "maqam_confidence": m["confidence"], "singing_share": round(float(np.mean(v[a:b] > 0.3)), 2),
               "model_main_chord": H.NAMES[int(np.bincount(lp[a:b].argmax(1), minlength=24).argmax())],
               "answer_key_beats": len(keys)}
        if keys:
            row["answer_key_main_chord"] = H.NAMES[Counter(lab[i] for i in keys).most_common(1)[0][0]]
        if keys and shown_at is not None:
            got = [(shown_at[i][0] == lab[i], lab[i] in shown_at[i]) for i in keys if i in shown_at]
            if got:
                row["exact"] = round(float(np.mean([g[0] for g in got])), 4)
                row["shown3"] = round(float(np.mean([g[1] for g in got])), 4)
        out.append(row)
    return out


SCAN_BEATS = 8            # about 5 s at 96 bpm: short enough to catch a verse


def third_scan(stems, bt, lab, scan):
    """Kurd and Hijaz on the same tonic differ by one note: the third above the tonic (on A: C in Kurd, C# in
    Hijaz). Every SCAN_BEATS beats: the share of the voice's pitch on each of the two notes (quarter-tone bins of
    plugin_helper.analyse, bin 2*semitone from C), the answer key's main chord and the model's main chord (raw,
    per beat). A Hijaz passage shows as a window where the voice sings the Hijaz note, and the band plays the major
    chord on the tonic (A major on A)."""
    s = {"start_ppq": 0.0, "end_ppq": float(len(bt) - 1), "bpm": 60.0 / float(np.median(np.diff(bt))), "num": 4,
         "den": 4, "bar_ppq": 0.0, "tempo_map": [[float(t), float(i)] for i, t in enumerate(bt)]}
    res = H.analyse(str(stems / "vocals.wav"), s)
    h, pred = np.array(res["hist"]), np.array(res["logp"]).argmax(1)
    note = {n: i for i, n in enumerate(["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"])}
    k, j = 2 * note[scan["kurd"]], 2 * note[scan["hijaz"]]
    major_on_tonic = H.NAMES.index(scan["tonic"]) if scan["tonic"] in H.NAMES else None
    rows = []
    for a in range(0, len(pred) - SCAN_BEATS + 1, SCAN_BEATS):
        hh = h[a:a + SCAN_BEATS].sum(0)
        tot = float(hh.sum())
        keys = [lab[i] for i in range(a, a + SCAN_BEATS) if i in lab]
        rows.append({"from_s": round(float(bt[a]), 1), "voice": round(tot, 3),
                     f"share_{scan['kurd']}": round(float(hh[k]) / tot, 3) if tot else None,
                     f"share_{scan['hijaz']}": round(float(hh[j]) / tot, 3) if tot else None,
                     "answer_key_main_chord": H.NAMES[Counter(keys).most_common(1)[0][0]] if keys else None,
                     "answer_key_beats": len(keys),
                     "model_main_chord": H.NAMES[Counter(pred[a:a + SCAN_BEATS].tolist()).most_common(1)[0][0]]})
    sung = [r for r in rows if r["voice"]]
    hij = [r for r in sung if r[f"share_{scan['hijaz']}"] > r[f"share_{scan['kurd']}"]]
    summary = {"windows": len(rows), "windows_with_voice": len(sung),
               f"mean_share_{scan['kurd']}": round(float(np.mean([r[f"share_{scan['kurd']}"] for r in sung])), 3),
               f"mean_share_{scan['hijaz']}": round(float(np.mean([r[f"share_{scan['hijaz']}"] for r in sung])), 3),
               "windows_hijaz_note_over_kurd_note": len(hij),
               "answer_key_beats_major_on_tonic": int(sum(v == major_on_tonic for v in lab.values())),
               "answer_key_window_chords": dict(Counter(r["answer_key_main_chord"] for r in rows if r["answer_key_main_chord"])),
               "model_window_chords": dict(Counter(r["model_main_chord"] for r in rows))}
    return {"summary": summary, "windows": rows}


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
    ap.add_argument("--out", default="golden_set.json", help="file name in outputs/")
    ap.add_argument("--only", help="run only this song (file name without .mp3)")
    a = ap.parse_args()
    work = Path(a.folder)
    what = ("maqam-switch test: a latmiya said to switch maqam (see SONGS in src/golden_set.py)" if "switch" in a.out
            else "golden set: non-latmiya Arabic songs in maqam Bayati (see the docstring of src/golden_set.py)")
    res = {"what": what,
           "model": None, "songs": []}
    for mp3 in sorted(work.glob("*.mp3")):
        if a.only and mp3.stem != a.only:
            continue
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
        for x in r.get("sections", []):
            sc = f"exact {x['exact']:.0%}, among 3 {x['shown3']:.0%}" if "exact" in x else ""
            print(f"   {x['from_s'] / 60:5.1f}-{x['to_s'] / 60:4.1f} min  maqam {x['maqam_guess']:22s} model {x['model_main_chord']:4s} "
                  f"answer {x.get('answer_key_main_chord', '-'):4s} ({x['answer_key_beats']:3d} beats) {sc}", flush=True)
        if "third_scan" in r:
            print("   third scan (every", SCAN_BEATS, "beats):", r["third_scan"]["summary"], flush=True)
        res["songs"].append(r)
    if a.latmiya_cache:
        res["latmiya_reference"] = latmiya_reference(a.latmiya_cache)
        print("latmiya reference:", res["latmiya_reference"])
    (ROOT / "outputs" / a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print("-> outputs/" + a.out)


if __name__ == "__main__":
    main()
