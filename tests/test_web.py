"""Tests of the web page (api/static/index.html + app.js) and of what it relies on in the API.

Two kinds:
  - page <-> server: the page and its script are served, every element the script uses exists, every address it
    calls answers, the example's answer key matches its audio, and every refusal is one readable sentence;
  - page logic: the script's functions (escaping, error text, scoring, result HTML) run in Node on real and
    awkward answers. Skipped if Node is not installed (e.g. in the Docker image).
Run: python -m unittest tests.test_web -v   (about 30 s; no data drive)."""
import io
import json
import re
import shutil
import subprocess
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.app import app  # noqa: E402

C = TestClient(app)
STATIC = ROOT / "api" / "static"
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
JS = (STATIC / "app.js").read_text(encoding="utf-8")
EXAMPLE = (ROOT / "demo" / "example_vocal.wav").read_bytes()
TRUTH = json.loads((ROOT / "demo" / "example_chords.json").read_text(encoding="utf-8"))
SAVED = json.loads((ROOT / "demo" / "example_result.json").read_text(encoding="utf-8"))
NODE = shutil.which("node")


class _Ids(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids, self.scripts = set(), []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a: self.ids.add(a["id"])
        if tag == "script" and a.get("src"): self.scripts.append(a["src"])


def page_ids():
    p = _Ids(); p.feed(HTML); return p


def post(data, name, **form):
    return C.post("/analyse", files={"file": (name, data)}, data={k: str(v) for k, v in form.items()})


class PageServerTests(unittest.TestCase):
    def test_page_served(self):
        r = C.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        self.assertEqual(r.headers.get("cache-control"), "no-cache")       # a new version shows without a hard refresh
        self.assertIn("<title>Maqam2Chords</title>", r.text)

    def test_script_served(self):
        self.assertEqual(page_ids().scripts, ["app.js"])
        r = C.get("/app.js")
        self.assertEqual(r.status_code, 200)
        self.assertIn("javascript", r.headers["content-type"])
        self.assertEqual(r.content, (STATIC / "app.js").read_bytes())          # exactly the file on disk

    def test_every_element_the_script_uses_exists(self):
        used = set(re.findall(r'\$\("([\w-]+)"\)', JS))
        self.assertGreater(len(used), 10)
        self.assertEqual(used - page_ids().ids, set(), "the script looks for elements that are not in the page")

    def test_every_address_the_script_calls_answers(self):
        calls = set(re.findall(r'fetch\("([^"]+)"', JS))
        self.assertEqual(calls, {"analyse", "example.json", "example.wav"})
        self.assertEqual(C.get("/example.json").json(), TRUTH)
        r = C.get("/example.wav")
        self.assertEqual((r.status_code, r.content), (200, EXAMPLE))

    def test_example_answer_key_matches_its_audio(self):
        info = sf.info(io.BytesIO(EXAMPLE))
        bars = len(TRUTH["chords"])
        self.assertEqual(bars, 16)
        self.assertAlmostEqual(info.duration, bars * TRUTH["beats_per_bar"] * 60 / TRUTH["bpm"], places=2)

    def test_refusals_are_one_readable_sentence(self):
        cases = {"no file": (C.post("/analyse", data={"bpm": "90"}), 422, "no file was sent"),
                 "tempo not a number": (post(EXAMPLE, "v.wav", bpm="abc"), 422, "bpm"),
                 "text file": (post(b"hello", "notes.txt", bpm=90), 400, "unsupported"),
                 "name with < > / in it": (post(b"hello", "<b>notes</b>.txt", bpm=90), 400, "unsupported")}
        for case, (r, code, words) in cases.items():
            with self.subTest(case):
                self.assertEqual(r.status_code, code, r.text)
                err = r.json().get("error")
                self.assertIsInstance(err, str)                             # never a list: no [object Object]
                self.assertIn(words, err)
                self.assertNotIn("Temp", err)                               # no server paths

    def test_any_upload_name_works(self):
        r = post(EXAMPLE, 'my "vocal" <take 2>?.wav', bpm=90)                # used to crash on Windows (error 500)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual([b["chord"] for b in r.json()["result"]["bars"]], [b["chord"] for b in SAVED["bars"]])


@unittest.skipUnless(NODE, "Node is not installed")
class PageLogicTests(unittest.TestCase):
    """The page's own functions, run in Node on the same answers the browser gets."""

    @staticmethod
    def js(expr, **data):
        code = (f"const M = require({json.dumps(str(STATIC / 'app.js'))});\n"
                f"const D = {json.dumps(data)};\n"
                f"process.stdout.write(JSON.stringify({expr}));")
        out = subprocess.run([NODE, "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=30)
        if out.returncode: raise AssertionError(out.stderr)
        return json.loads(out.stdout)

    def test_scores_the_example_like_the_api_test(self):
        self.assertEqual(self.js("M.score(D.r.bars, D.t)", r=SAVED, t=TRUTH), {"exact": 10, "in3": 16, "total": 16})

    def test_short_answer_key_shows_no_undefined(self):
        t = dict(TRUTH, chords=TRUTH["chords"][:5])
        html = self.js("M.renderBars(D.r, {}, D.t)", r=SAVED, t=t)
        self.assertNotIn("undefined", html)
        self.assertEqual(html.count('class="answer'), 5)
        self.assertEqual(self.js("M.score(D.r.bars, D.t)", r=SAVED, t=t)["total"], 5)

    def test_result_cards(self):
        html = self.js("M.renderBars(D.r, M.startTimes(D.csv), null)", r=SAVED, csv="﻿bar,start\n1,0:00.00\n2,0:02.67\n")
        self.assertEqual(len(re.findall(r'class="bar( check| quiet)?"', html)), len(SAVED["bars"]))
        self.assertEqual(html.count('class="bar check"'), sum(b["check"] for b in SAVED["bars"]))
        self.assertIn("0:02.67", html)
        self.assertNotIn("undefined", html)

    def test_server_text_is_escaped(self):
        evil = "<img src=x onerror=alert(1)>"
        r = dict(SAVED, warnings=[evil], bars=[dict(SAVED["bars"][0], chord=evil, alternatives=[evil, "C"])])
        for expr in ["M.renderBars(D.r, {}, null)", "M.renderWarnings(D.r)", "M.renderSummary(D.r, null)"]:
            with self.subTest(expr):
                self.assertNotIn("<img", self.js(expr, r=r))
        self.assertEqual(self.js("M.esc(D.s)", s="<a href=\"x\">'&"), "&lt;a href=&quot;x&quot;&gt;&#39;&amp;")

    def test_error_text_is_always_a_sentence(self):
        cases = [({"error": "no singing found"}, "no singing found"),
                 ({"detail": "Not Found"}, "Not Found"),
                 ({"detail": [{"msg": "Field required"}, {"msg": "bad"}]}, "Field required; bad"),
                 (None, "the server returned no result (502)")]
        for body, want in cases:
            with self.subTest(body=body):
                self.assertEqual(self.js("M.errorText(502, D.b)", b=body), want)



class FastPyinTests(unittest.TestCase):
    """src/fast_pyin.py must give librosa.pyin's own result, only faster (it is what the page's analysis uses)."""

    def test_same_pitch_track_as_librosa(self):
        import librosa
        sys.path.insert(0, str(ROOT / "src"))
        import extract_features as F
        import fast_pyin
        if not fast_pyin.SUPPORTED:
            self.skipTest("other librosa version: fast_pyin runs librosa itself")
        y = librosa.load(str(ROOT / "demo" / "example_vocal.wav"), sr=F.SR, mono=True)[0]
        kw = dict(sr=F.SR, hop_length=F.HOP, frame_length=2048, fmin=librosa.note_to_hz("C2"),
                  fmax=librosa.note_to_hz("C6"))
        a, b = librosa.pyin(y, **kw), fast_pyin.pyin(y, **kw)
        self.assertTrue((a[1] == b[1]).all())                                    # same voiced / unvoiced frames
        self.assertTrue((a[0][a[1]] == b[0][b[1]]).all())                        # same pitch on every voiced frame
        self.assertLess(abs(a[2] - b[2]).max(), 1e-9)                            # same voicing probability
        self.assertEqual(getattr(librosa.core.pitch, "__pyin_helper").__module__, "librosa.core.pitch")  # restored


if __name__ == "__main__":
    unittest.main(verbosity=2)
