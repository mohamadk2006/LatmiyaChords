"""Tests of the API (api/app.py), in-process with FastAPI's test client: the same checks run against the Docker
container in the README (curl). Run: python -m unittest tests.test_api -v   (about 1 minute; no data drive)."""
import base64
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.app import app  # noqa: E402

C = TestClient(app)
EXAMPLE = (ROOT / "demo" / "example_vocal.wav").read_bytes()
TRUTH = json.loads((ROOT / "demo" / "example_chords.json").read_text(encoding="utf-8"))
SAVED = json.loads((ROOT / "demo" / "example_result.json").read_text(encoding="utf-8"))
SR = 22050


def wav(y):
    b = io.BytesIO(); sf.write(b, np.asarray(y, np.float32), SR, format="WAV"); return b.getvalue()


def post(data, name="vocal.wav", **form):
    return C.post("/analyse", files={"file": (name, data)}, data={k: str(v) for k, v in form.items()})


class ApiTests(unittest.TestCase):
    def test_health_and_page(self):
        self.assertEqual(C.get("/health").json()["status"], "ok")
        self.assertIn("LatmiyaChords", C.get("/").text)

    def test_example_known_answer(self):
        r = post(EXAMPLE, "example_vocal.wav", bpm=90)
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        chords = [b["chord"] for b in j["result"]["bars"]]
        self.assertEqual(chords, [b["chord"] for b in SAVED["bars"]])           # same as the command-line demo
        exact = sum(c == t for c, t in zip(chords, TRUTH["chords"]))
        in3 = sum(t in [b["chord"]] + b["alternatives"] for b, t in zip(j["result"]["bars"], TRUTH["chords"]))
        self.assertEqual((exact, in3), (10, 16))
        self.assertTrue(base64.b64decode(j["midi_base64"]).startswith(b"MThd"))  # a MIDI file
        self.assertEqual(len(j["csv"].strip().splitlines()), 17)                 # header + 16 bars

    def test_refusals(self):
        noise = 0.1 * np.random.default_rng(0).standard_normal(SR * 20)
        cases = {"silence": (wav(np.zeros(SR * 20)), "s.wav", "no singing"),
                 "noise": (wav(noise), "n.wav", "no singing"),
                 "text file": (b"hello", "notes.txt", "unsupported"),
                 "corrupt": (np.random.default_rng(1).bytes(50000), "broken.wav", "could not read")}
        for case, (data, name, words) in cases.items():
            with self.subTest(case):
                r = post(data, name, bpm=90)
                self.assertEqual(r.status_code, 400, r.text)
                self.assertIn(words, r.json()["error"])
                self.assertNotIn("Temp", r.json()["error"])                      # no server paths in messages

    def test_bad_tempo_and_missing_file(self):
        r = post(EXAMPLE, bpm=500)
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("--bpm", r.json()["error"])
        self.assertEqual(C.post("/analyse", data={"bpm": "90"}).status_code, 422)   # no file sent


if __name__ == "__main__":
    unittest.main(verbosity=2)
