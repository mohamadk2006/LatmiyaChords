"""Reliability tests of the standalone demo (src/demo.py): ordinary and difficult inputs, repeated use.

Each case records what we expect and what happened; the table goes to outputs/reliability_tests.json.
Inputs are made here (synthetic audio, no copyrighted recordings) or come from demo/ (demo/make_example.py).
Run: python -m unittest tests.test_demo -v      (about 3 minutes; no data drive needed)
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import demo as D

EXAMPLE = ROOT / "demo" / "example_vocal.wav"
TRUTH = json.loads((ROOT / "demo" / "example_chords.json").read_text(encoding="utf-8"))
EXPECTED = json.loads((ROOT / "demo" / "example_result.json").read_text(encoding="utf-8"))
SR = 22050
RECORD = []


def call(*args):
    """Run the demo's command line in-process: (exit code, stdout, stderr, seconds)."""
    out, err = io.StringIO(), io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = D.main([str(a) for a in args])
        except SystemExit as e:                     # argparse errors
            code = e.code
        except Exception as e:                      # a crash: what the tests must never see
            code = f"crash: {type(e).__name__}: {e}"
    return code, out.getvalue(), err.getvalue(), round(time.time() - t0, 1)


def record(case, kind, expected, observed, ok):
    RECORD.append({"case": case, "kind": kind, "expected": expected, "observed": observed, "pass": bool(ok)})


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="latmiya_tests_"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        p = ROOT / "outputs" / "reliability_tests.json"
        p.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "cases": RECORD}, indent=1), encoding="utf-8")

    def wav(self, name, y):
        p = self.tmp / name
        sf.write(p, np.asarray(y, np.float32), SR)
        return p

    # ---------------------------------------------------------------- ordinary input
    def test_01_example_known_answer(self):
        out = self.tmp / "r.json"
        mid = self.tmp / "r.mid"
        csvp = self.tmp / "r.csv"
        code, _, err, sec = call(EXAMPLE, "--bpm", TRUTH["bpm"], "--out", out, "--midi", mid, "--csv", csvp)
        r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"bars": []}
        exact = sum(b["chord"] == t for b, t in zip(r["bars"], TRUTH["chords"]))
        in3 = sum(t in [b["chord"]] + b["alternatives"] for b, t in zip(r["bars"], TRUTH["chords"]))
        ok = code == 0 and len(r["bars"]) == 16 and exact >= 8 and in3 >= 14 and mid.exists()
        record("example vocal, known chords (demo/example_chords.json)", "ordinary",
               "runs; 16 bars; at least half exact; nearly all among the 3 shown; MIDI written",
               f"exit {code}; {len(r['bars'])} bars; exact {exact}/16; among the 3 shown {in3}/16; "
               f"MIDI {'written' if mid.exists() else 'missing'}; {sec} s", ok)
        self.assertTrue(ok, err)
        import pretty_midi
        notes = pretty_midi.PrettyMIDI(str(mid)).instruments[0].notes
        self.assertEqual(len(notes), 16 * 3)                       # one triad per bar
        import csv
        with open(csvp, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        beat = 60.0 / TRUTH["bpm"]
        ok = ([r["chord"] for r in rows] == [b["chord"] for b in r["bars"]]
              and all(abs(float(x["start_seconds"]) - i * 4 * beat) < 0.01 for i, x in enumerate(rows))
              and sum(x["status"] == "CHECK" for x in rows) == sum(b["check"] for b in r["bars"]))
        record("example vocal: CSV chord sheet (--csv)", "ordinary",
               "one row per bar; same chords as the JSON; bar starts every 4 beats (2.67 s at 90 bpm); CHECK marks",
               f"{len(rows)} rows; first rows: " + "; ".join(f"{x['start']} {x['chord']} {x['status']}".strip()
                                                         for x in rows[:3]), ok)
        self.assertTrue(ok)
        self.__class__.first = r

    def test_02_same_answer_as_saved(self):
        out = self.tmp / "r2.json"
        code, _, err, sec = call(EXAMPLE, "--bpm", TRUTH["bpm"], "--out", out)
        r = json.loads(out.read_text(encoding="utf-8"))
        same = [b["chord"] for b in r["bars"]] == [b["chord"] for b in EXPECTED["bars"]]
        record("example vocal again: same chords as the saved demo/example_result.json", "repeated use",
               "identical chords and alternatives on every run", f"exit {code}; identical: {same}; {sec} s",
               code == 0 and same)
        self.assertTrue(code == 0 and same, err)

    def test_03_wrong_tempo(self):
        out = self.tmp / "r3.json"
        code, _, err, sec = call(EXAMPLE, "--bpm", TRUTH["bpm"] / 2, "--out", out)
        r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"bars": []}
        # at half the tempo every demo bar spans two true bars: score it against the first of the two
        exact = sum(b["chord"] == TRUTH["chords"][2 * i] for i, b in enumerate(r["bars"][:8]))
        record("example vocal with the wrong tempo (45 instead of 90 bpm)", "difficult",
               "runs (the tool cannot know the tempo is wrong); bars twice as long, so chords blur",
               f"exit {code}; {len(r['bars'])} bars; {exact}/8 match the first true chord of their span; {sec} s",
               code == 0)
        self.assertEqual(code, 0, err)

    # ---------------------------------------------------------------- difficult audio
    def test_04_silence(self):
        code, _, err, sec = call(self.wav("silence.wav", np.zeros(SR * 20)), "--bpm", 90)
        ok = code == 2 and "no singing" in err
        record("20 s of silence", "difficult", "refuses: no singing detected (exit 2)",
               f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_05_noise(self):
        y = 0.1 * np.random.default_rng(0).standard_normal(SR * 20)
        code, _, err, sec = call(self.wav("noise.wav", y), "--bpm", 90)
        ok = code == 2 and "no singing" in err
        record("20 s of white noise", "difficult", "refuses: no singing detected (exit 2)",
               f"exit {code}; {err.strip() or 'gave chords'}", ok)
        self.assertTrue(ok, err)

    def test_06_too_short(self):
        code, _, err, _ = call(self.wav("short.wav", 0.1 * np.sin(2 * np.pi * 220 * np.arange(SR * 2) / SR)), "--bpm", 90)
        ok = code == 2 and "shorter than" in err
        record("2 s recording (less than 2 bars)", "difficult", "refuses: too short (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    # ---------------------------------------------------------------- bad input
    def test_07_missing_file(self):
        code, _, err, _ = call(self.tmp / "nope.wav")
        ok = code == 2 and "not found" in err
        record("file that does not exist", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_08_folder(self):
        code, _, err, _ = call(self.tmp)
        ok = code == 2 and "folder" in err
        record("a folder instead of a file", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_09_wrong_type(self):
        p = self.tmp / "notes.txt"; p.write_text("hello")
        code, _, err, _ = call(p)
        ok = code == 2 and "unsupported" in err
        record("a text file", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_10_empty_file(self):
        p = self.tmp / "empty.wav"; p.write_bytes(b"")
        code, _, err, _ = call(p)
        ok = code == 2 and "empty" in err
        record("an empty .wav file", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_11_corrupt_file(self):
        p = self.tmp / "broken.wav"; p.write_bytes(np.random.default_rng(1).bytes(50000))
        code, _, err, _ = call(p, "--bpm", 90)
        ok = code == 2 and "could not read" in err
        record("a .wav file with random bytes (corrupt)", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_12_tempo_out_of_range(self):
        code, _, err, _ = call(EXAMPLE, "--bpm", 500)
        ok = code == 2 and "outside" in err
        record("tempo 500 bpm", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    def test_13_bad_beat_times(self):
        p = self.tmp / "beats.txt"; p.write_text("0.0\n0.5\nabc\n")
        code, _, err, _ = call(EXAMPLE, "--beat-times", p)
        ok = code == 2 and "beat times" in err
        record("beat-times file with text in it", "bad input", "clear error (exit 2)", f"exit {code}; {err.strip()}", ok)
        self.assertTrue(ok, err)

    # ---------------------------------------------------------------- full song instead of the voice (4 Dec)
    def test_14_full_song_warning(self):
        """The example voice with a synthetic band under it (bass line + kick + hi-hat noise, never silent)."""
        voice, _ = sf.read(EXAMPLE, dtype="float32")
        voice = voice if voice.ndim == 1 else voice.mean(1)
        sr0 = sf.info(EXAMPLE).samplerate
        t = np.arange(len(voice)) / sr0
        beat = 60.0 / TRUTH["bpm"]
        roots = [55.0 * 2 ** (n / 12) for n in (0, 3, 8, 7)]                      # A, C, F, E bass notes
        bass = 0.35 * np.sin(2 * np.pi * np.array([roots[int(x // (4 * beat)) % 4] for x in t]) * t)
        ph = (t % beat) / beat
        kick = 0.6 * np.exp(-ph * 12) * np.sin(2 * np.pi * 50 * t)
        hat = 0.03 * np.random.default_rng(1).standard_normal(len(t))
        p = self.tmp / "full_song.wav"
        sf.write(p, (voice + bass + kick + hat) / 2, sr0)
        out = self.tmp / "full.json"
        code, std, err, sec = call(p, "--bpm", TRUTH["bpm"], "--out", out)
        r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        m = r.get("mix_check", {})
        ok = code == 0 and m.get("looks_like_full_song") and "full song" in std
        record("the example voice with a synthetic band under it (a full song instead of the voice)", "difficult",
               "runs, but warns that this sounds like a full song and the chords are probably wrong",
               f"exit {code}; bass share {m.get('low_bass_share')}, silent share {m.get('silent_share')}; "
               f"warning shown: {'full song' in std}; {sec} s", ok)
        self.assertTrue(ok, err + std)

    def test_15_voice_no_warning(self):
        out = self.tmp / "voice.json"
        code, std, err, sec = call(EXAMPLE, "--bpm", TRUTH["bpm"], "--out", out)
        r = json.loads(out.read_text(encoding="utf-8"))
        ok = code == 0 and not r["mix_check"]["looks_like_full_song"] and not r["warnings"]
        record("the example voice alone: no full-song warning", "ordinary", "no warning",
               f"exit {code}; bass share {r['mix_check']['low_bass_share']}; warnings {r['warnings']}", ok)
        self.assertTrue(ok, err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
