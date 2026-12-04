"""LatmiyaChords API: the serving layer. A vocal recording in, one chord per bar out.

Layers of the project:
  data processing  src/extract_features.py, src/plugin_helper.py   (pitch histogram per beat, beat grid)
  model logic      src/train_chords.py, src/night.py, src/progression.py   (GRU ensemble, chord moves)
  evaluation       src/cv_eval.py, src/producer_view.py, tests/   (reciter cross-validation, reliability)
  serving          api/ (this file + api/static/index.html), src/demo.py (command line), plugin/ (Cubase)
The API calls src/demo.py, which runs the plugin's own analysis (src/plugin_helper.py) and decodes bars as the
plugin does, so all three front ends give the same chords.

Endpoints:
  GET  /           the web page (api/static/index.html): upload a vocal, see the chords, download MIDI / CSV
  GET  /health     {"status": "ok", "model": ...}
  POST /analyse    multipart form: file (wav/mp3/flac/ogg/m4a/aiff), bpm (optional), first_beat (s),
                   beats_per_bar (default 4), flags (default 10)
                   -> 200 {"result": {...bars...}, "midi_base64": ..., "csv": ...}
                   -> 400 {"error": "..."} for bad input (no singing, too short, unreadable, tempo out of range)
Run: uvicorn api.app:app --port 8000   (from the repository root), or with Docker (see README).
"""
import base64
import shutil
import sys
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import demo as D  # noqa: E402

MAX_MB = 60                     # a 10-minute mp3 is ~10-20 MB; a wav up to ~60 MB
app = FastAPI(title="LatmiyaChords", description="Chord suggestions for Arabic latmiya vocals")
_lock = threading.Lock()        # one analysis at a time: the model uses all CPU threads


@app.get("/")
def page():
    return FileResponse(Path(__file__).with_name("static") / "index.html", headers={"Cache-Control": "no-cache"})  # always the latest page


@app.get("/example.wav")
def example_audio():
    """The synthetic example vocal (demo/make_example.py, no copyrighted audio): 90 bpm, 16 bars, known chords."""
    return FileResponse(ROOT / "demo" / "example_vocal.wav", media_type="audio/wav", filename="example_vocal.wav")


@app.get("/example.json")
def example_answer():
    return FileResponse(ROOT / "demo" / "example_chords.json", media_type="application/json")


@app.get("/health")
def health():
    import plugin_helper as H
    return {"status": "ok", "model": H.MODELS[H.WHICH][3]}


@app.post("/analyse")
def analyse(file: UploadFile = File(...), bpm: float | None = Form(None), first_beat: float | None = Form(None),
            beats_per_bar: int = Form(4), flags: int = Form(10)):
    tmp = Path(tempfile.mkdtemp(prefix="latmiya_api_"))
    try:
        name = Path(file.filename or "upload").name
        audio = tmp / name
        with audio.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        if audio.stat().st_size > MAX_MB * 2 ** 20:
            raise D.InputError(f"the file is larger than {MAX_MB} MB; upload the vocal as mp3 or a shorter wav")
        if not 1 <= beats_per_bar <= 16:
            raise D.InputError("beats per bar must be between 1 and 16")
        if not 0 <= flags <= 100:
            raise D.InputError("flags must be between 0 and 100")
        midi, csv = tmp / "chords.mid", tmp / "chords.csv"
        with _lock:
            r = D.run(audio, bpm, first_beat, beats_per_bar, flags, None, midi, None, csv)
        return {"result": r, "midi_base64": base64.b64encode(midi.read_bytes()).decode(),
                "csv": csv.read_text(encoding="utf-8-sig")}
    except D.InputError as e:        # the command-line wording, adapted: no server paths, no command-line flags
        msg = str(e).replace(str(audio), name).replace("with --bpm", "in the tempo field").replace("--bpm", "the tempo")
        return JSONResponse(status_code=400, content={"error": msg})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
