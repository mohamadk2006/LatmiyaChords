"""Synthetic benchmark for the chord labelling pipeline (Demucs -> beats -> label_chords).

Real chord-free latmiyat (voice + percussion only) get synthetic pads with KNOWN chords
mixed in at realistic levels. The mix then goes through the same pipeline as a download,
and the labels are scored against the known chords.

Honest limits: the pads are synthesised (two simple timbres), not Nexus presets, and the
chords are placed exactly on the detected beats of the original track.

Usage: python src/synth_benchmark.py make      # build mixes + truth, run Demucs
       python src/synth_benchmark.py score     # score old and new labellers (dev / test)
       python src/synth_benchmark.py tune      # grid-search PARAMS on the dev half only
"""
import csv
import itertools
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
import label_chords as L

ROOT = L.ROOT
REPEAT = "--rep" in sys.argv        # variant with looping progressions (verse/refrain form), as in real latmiyat
DIR = ROOT / "data" / ("synth_rep" if REPEAT else "synth_benchmark")
SR = 44100
EXCERPT, OFFSET = 150.0, 180.0
LEVELS_DB = (-14, -18, -22)            # pads RMS relative to the original mix RMS
N_ITEMS = 12
nf = lambda t: unicodedata.normalize("NFC", t)

# progressions as (semitones above tonic, quality); typical minor / Kurd / Hijaz-ish moves
PROGS = [
    [(0, "m"), (8, ""), (10, ""), (0, "m")], [(0, "m"), (5, "m"), (7, "m"), (0, "m")],
    [(0, "m"), (10, ""), (8, ""), (7, "")], [(0, "m"), (3, ""), (10, ""), (5, "m")],
    [(0, "m"), (1, ""), (10, "m"), (0, "m")], [(0, ""), (1, ""), (5, "m"), (0, "")],
    [(0, "m"), (8, ""), (3, ""), (10, "")], [(5, "m"), (0, "m"), (7, ""), (0, "m")],
]
VARIANTS = {"m": ["m", "m", "m", "m", "sus4", "sus2", "5"], "": ["", "", "", "", "sus4", "sus2", "5"]}


def note(freq, dur, timbre, rng):
    t = np.arange(int(dur * SR)) / SR
    y = np.zeros_like(t)
    if timbre == "pad":          # soft detuned saws, slow attack
        for det in (-0.004, 0.0, 0.004):
            for h in range(1, 9):
                if freq * h < 6000:
                    y += np.sin(2 * np.pi * freq * (1 + det) * h * t + rng.uniform(0, 6.28)) / h ** 1.6
        env = np.minimum(1, t / 0.12) * np.minimum(1, (dur - t) / 0.25).clip(0)
    else:                        # "keys": brighter, struck, decaying
        for h in range(1, 12):
            if freq * h < 8000:
                y += np.sin(2 * np.pi * freq * h * t) / h ** 1.2 * np.exp(-t * (0.6 + 0.25 * h))
        env = np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.08).clip(0)
    return y * env


def render(segments, total, timbre, with_bass, rng):
    """segments: list of (start, end, root_pc, quality, bass_pc)."""
    pads, bass = np.zeros(int(total * SR)), np.zeros(int(total * SR))
    for s, e, root, q, bpc in segments:
        ivs = list(L.QUALS[q])
        base = 48 + root                                 # C3..B3
        midi = [base + k for k in ivs]
        inv = rng.integers(0, len(midi))                 # random inversion
        midi = sorted(m + 12 if i < inv else m for i, m in enumerate(midi))
        if rng.random() < 0.5:
            midi.append(base + 12)                       # doubled root
        a = int(s * SR)
        for m in midi:
            y = note(440 * 2 ** ((m - 69) / 12), e - s, timbre, rng)
            pads[a:a + len(y)] += y[:len(pads) - a]
        if with_bass:
            y = note(440 * 2 ** ((36 + bpc - 69) / 12), e - s, "keys" if timbre == "keys" else "pad", rng)
            bass[a:a + len(y)] += y[:len(bass) - a]
    return pads, bass


def make():
    rows = list(csv.DictReader((ROOT / "data" / "dataset.csv").open(encoding="utf-8")))
    free = [r for r in rows if float(r["pads_share"]) <= 0.02 and float(r["pads_chord_fit"]) < 0.6
            and float(r["duration_min"]) > 7 and r["tempo_reliable"] == "yes"]
    by = {}
    for r in free:
        by.setdefault(r["reciter"], []).append(r)
    order = [r for group in itertools.zip_longest(*by.values()) for r in group if r][:N_ITEMS]
    DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    raw = {nf(p.name): p for p in (ROOT / "data" / "raw").iterdir()}
    meta = []
    for i, r in enumerate(order):
        src = raw[nf(r["file"])]
        y, _ = librosa.load(src, sr=SR, offset=OFFSET, duration=EXCERPT)
        bj = next(p for p in B.OUT.iterdir() if nf(p.stem) == nf(src.stem))
        bt = np.array(json.loads(bj.read_text())["beats"]) - OFFSET
        bt = bt[(bt >= 0) & (bt < len(y) / SR - 0.5)]
        tonic = L.PCS.index(r["tonic_estimate"].rstrip("+")) if r["tonic_estimate"].rstrip("+") in L.PCS else int(rng.integers(12))
        timbre = "pad" if i % 2 == 0 else "keys"
        with_bass = i % 4 in (1, 2)
        segs, b = [], 0
        if REPEAT:
            # two sections, each a fixed loop; form A A A A B B repeated. Chords identical on every repeat.
            def section():
                prog = PROGS[rng.integers(len(PROGS))]
                lens = [(4, 4, 4, 4), (8, 4, 4), (4, 4, 8), (2, 2, 4, 8), (8, 8)][rng.integers(5)]
                out = []
                for (deg, q), ln in zip(prog, lens):
                    q2 = str(rng.choice(VARIANTS[q])); root = (tonic + deg) % 12
                    third = (root + (3 if q == "m" else 4)) % 12
                    out.append((ln, int(root), q2, int(third if (q2 in ("", "m") and rng.random() < 0.1) else root)))
                return out
            A, Bsec = section(), section()
            form = [A] * 4 + [Bsec] * 2
            k = 0
            while b < len(bt) - 1:
                for ln, root, q2, bpc in form[k % len(form)]:
                    e = min(b + ln, len(bt) - 1)
                    if e <= b:
                        break
                    segs.append((float(bt[b]), float(bt[e]), root, q2, bpc)); b = e
                k += 1
        while b < len(bt) - 1:
            for deg, q in PROGS[rng.integers(len(PROGS))]:
                length = int(rng.choice([2, 4, 4, 4, 8]))
                e = min(b + length, len(bt) - 1)
                if e <= b:
                    break
                q2 = str(rng.choice(VARIANTS[q]))
                root = (tonic + deg) % 12
                third = (root + (3 if q == "m" else 4)) % 12
                bpc = third if (q2 in ("", "m") and rng.random() < 0.1) else root   # 10% slash chords
                segs.append((float(bt[b]), float(bt[e]), int(root), q2, int(bpc)))
                b = e
        pads, bass = render(segs, len(y) / SR, timbre, with_bass, rng)
        level = LEVELS_DB[i % len(LEVELS_DB)]
        rms = lambda v: np.sqrt(np.mean(v ** 2)) + 1e-12
        g = rms(y) * 10 ** (level / 20) / rms(pads)
        mix = y + g * pads + (g * 1.2 * rms(pads) / rms(bass) * bass if with_bass else 0)
        mix = mix / max(1.0, np.abs(mix).max() / 0.98)
        name = f"synth_{i:02d}"
        sf.write(DIR / f"{name}.wav", mix, SR)
        (DIR / "oracle" / name).mkdir(parents=True, exist_ok=True)       # the clean pads and bass, before mixing
        sf.write(DIR / "oracle" / name / "other.wav", (g * pads).astype(np.float32), SR)
        sf.write(DIR / "oracle" / name / "bass.wav", ((g * 1.2 * rms(pads) / rms(bass) * bass) if with_bass else np.zeros_like(pads)).astype(np.float32), SR)
        meta.append({"name": name, "split": "dev" if i < N_ITEMS // 2 else "test", "source": r["file"], "reciter": r["reciter"],
                     "tonic": tonic, "timbre": timbre, "bass": with_bass, "level_db": level,
                     "segments": [(round(s, 3), round(e, 3), L.PCS[root] + q, root, q, L.PCS[bp]) for s, e, root, q, bp in segs]})
        print(name, r["reciter"], timbre, "bass" if with_bass else "no-bass", level, "dB", len(segs), "chords", flush=True)
    (DIR / "truth.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    for m in meta:
        if (DIR / "stems" / "htdemucs" / m["name"] / "other.wav").exists():
            continue
        for dev in ("mps", "cpu"):
            if subprocess.run([str(ROOT / ".venv/bin/demucs"), "-n", "htdemucs", "-d", dev, "-o", str(DIR / "stems"),
                               str(DIR / f"{m['name']}.wav")], capture_output=True).returncode == 0:
                break
        print("separated", m["name"], flush=True)
    print("MAKE_DONE")


def truth_at(segs, t):
    for s, e, name, root, q, _ in segs:
        if s <= t < e:
            return name, root, q
    return "N", -1, "N"


def score_rows(rows, segs, t_end):
    """Time-weighted on a 50 ms grid, skipping 150 ms either side of a true chord change."""
    times = np.array([r["time"] for r in rows])
    edges = np.array([s for s, *_ in segs] + [segs[-1][1]])
    out = {"exact": 0, "root": 0, "majmin": 0, "n": 0}
    conf = {}
    for t in np.arange(segs[0][0], min(t_end, segs[-1][1]), 0.05):
        if np.abs(edges - t).min() < 0.15:
            continue
        name, root, q = truth_at(segs, t)
        r = rows[max(0, int(np.searchsorted(times, t, side="right")) - 1)]
        out["n"] += 1
        out["exact"] += r["chord"] == name
        out["root"] += r["root"] == root
        # third-quality check only where the truth has a third
        if q in ("", "m"):
            out["majmin_n"] = out.get("majmin_n", 0) + 1
            out["majmin"] += r["chord"] == name
        key = (q or "maj", r["quality"] if r["root"] == root else "wrong root")
        conf[key] = conf.get(key, 0) + 1
    return out, conf


def old_labeller(stem_dir, beat_times):
    """What analyze_stems.py did: best major/minor triad per 2 beats, no smoothing, no bass."""
    pads = L.load_stem(stem_dir, "other")
    ch = librosa.feature.chroma_cqt(y=pads, sr=L.SR, hop_length=L.HOP)
    fr = librosa.time_to_frames(np.asarray(beat_times)[::2], sr=L.SR, hop_length=L.HOP)
    fr = np.unique(fr[(fr > 0) & (fr < ch.shape[1] - 1)])
    bounds = np.concatenate([[0], fr, [ch.shape[1]]])
    cb = L.beat_sync(ch, bounds, np.mean)
    tri = [(r, q) for r in range(12) for q in ("", "m")]
    T = np.array([[1.0 if (p - r) % 12 in L.QUALS[q] else 0 for p in range(12)] for r, q in tri])
    k = (T @ (cb / (np.linalg.norm(cb, axis=0) + 1e-9))).argmax(0)
    starts = librosa.frames_to_time(bounds[:-1], sr=L.SR, hop_length=L.HOP)
    return [{"time": float(starts[i]), "chord": L.PCS[tri[k[i]][0]] + tri[k[i]][1], "root": tri[k[i]][0],
             "quality": tri[k[i]][1] or "maj"} for i in range(len(k))]


_cache = {}


ORACLE = False   # True: label the clean synthetic pads/bass instead of the Demucs stems


def prepared(m):
    """Stems features + beats for one item (cached so tuning is fast)."""
    key = (m["name"], ORACLE)
    if key not in _cache:
        d = DIR / "stems" / "htdemucs" / m["name"]
        bt = B.track(B.load_stem(d, "drums"))["beats"]
        src = DIR / "oracle" / m["name"] if ORACLE else d
        pads, bass = L.load_stem(src, "other"), L.load_stem(src, "bass")
        _cache[key] = (src, bt, L.features(pads, bass, bt))
    return _cache[key]


def new_rows(m, params):
    d, bt, (P, Bc, ep, eb, starts) = prepared(m)
    path, _ = L.decode(P, Bc, ep, eb, params)
    n = len(path)
    return [{"time": float(starts[i]), "chord": L.NAMES[path[i]],
             "root": L.CHORDS[path[i]][0] if path[i] < len(L.CHORDS) else -1,
             "quality": (L.CHORDS[path[i]][1] or "maj") if path[i] < len(L.CHORDS) else "N"} for i in range(n)]


def evaluate(meta, params, verbose=False):
    tot = {}
    confs = {}
    for m in meta:
        d, bt, _ = prepared(m)
        for which, rows in (("new", new_rows(m, params)), ("old", old_labeller(d, bt))):
            s, c = score_rows(rows, m["segments"], EXCERPT)
            for k, v in s.items():
                tot[(which, k)] = tot.get((which, k), 0) + v
            if which == "new":
                for k, v in c.items():
                    confs[k] = confs.get(k, 0) + v
            if verbose:
                print(f"  {m['name']} {which} exact {s['exact']/s['n']:.0%} root {s['root']/s['n']:.0%}"
                      f" | {m['timbre']:4s} {'bass' if m['bass'] else '    '} {m['level_db']} dB {m['reciter']}")
    res = {w: {"exact": tot[(w, "exact")] / tot[(w, "n")], "root": tot[(w, "root")] / tot[(w, "n")],
               "majmin": tot[(w, "majmin")] / max(1, tot.get((w, "majmin_n"), 1))} for w in ("new", "old")}
    return res, confs


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "score"
    ORACLE = "--oracle" in sys.argv
    if cmd == "make":
        make()
        sys.exit()
    meta = json.loads((DIR / "truth.json").read_text())
    dev, test = [m for m in meta if m["split"] == "dev"], [m for m in meta if m["split"] == "test"]
    if cmd == "tune":
        best = None
        for bw, pen, bs, b5 in itertools.product((0.0, 0.15, 0.25, 0.4), (0.05, 0.1, 0.15, 0.25, 0.4), (0.0, -0.03, -0.06), (0.0, -0.05, -0.1)):
            p = {"bass_weight": bw, "change_penalty": pen, "n_threshold": 0.08,
                 "bias": {"": 0.0, "m": 0.0, "sus2": bs, "sus4": bs, "5": b5}}
            r, _ = evaluate(dev, p)
            if best is None or r["new"]["exact"] > best[0]:
                best = (r["new"]["exact"], p)
                print(f"dev exact {best[0]:.3f} root {r['new']['root']:.3f}", p, flush=True)
        print("BEST", json.dumps(best[1]))
    else:
        for nm, part in (("DEV", dev), ("TEST", test)):
            r, confs = evaluate(part, L.PARAMS, verbose=True)
            print(f"{nm}: new exact {r['new']['exact']:.1%} root {r['new']['root']:.1%} maj/min-only {r['new']['majmin']:.1%}"
                  f" || old exact {r['old']['exact']:.1%} root {r['old']['root']:.1%} maj/min-only {r['old']['majmin']:.1%}")
            if nm == "TEST":
                print("  truth quality -> predicted (test, new):")
                for q in ("maj", "m", "sus2", "sus4", "5"):
                    row = {k[1]: v for k, v in confs.items() if k[0] == q}
                    n = sum(row.values()) or 1
                    print(f"    {q:5s}", "  ".join(f"{k}:{v/n:.0%}" for k, v in sorted(row.items(), key=lambda kv: -kv[1])))
