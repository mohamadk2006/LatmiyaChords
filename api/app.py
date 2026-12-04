"""Maqam2Chords (LatmiyaChords) API: the serving layer. A vocal recording in, one chord per bar out.

Layers of the project:
  data processing  src/extract_features.py, src/plugin_helper.py   (pitch histogram per beat, beat grid)
  model logic      src/train_chords.py, src/night.py, src/progression.py   (GRU ensemble, chord moves)
  evaluation       src/cv_eval.py, src/producer_view.py, tests/   (reciter cross-validation, reliability)
  serving          api/ (this file + api/static/index.html), src/demo.py (command line), plugin/ (Cubase)
The API calls src/demo.py, which runs the plugin's own analysis (src/plugin_helper.py) and decodes bars as the
plugin does, so all three front ends give the same chords.

Endpoints:
  GET  /           the web page (api/static/index.html + app.js): upload a vocal, see the chords, download MIDI / CSV
  GET  /health     {"status": "ok", "model": ...}
  POST /analyse    multipart form: file (wav/mp3/flac/ogg/m4a/aiff), bpm (optional), first_beat (s),
                   beats_per_bar (default 4), flags (default 10)
                   -> 200 {"result": {...bars...}, "midi_base64": ..., "csv": ...}
                   -> 400 {"error": "..."} for bad input (no singing, too short, unreadable, tempo out of range)
                   -> 422 {"error": "..."} for a missing file or a field that is not a number
Run: uvicorn api.app:app --port 8000   (from the repository root), or with Docker (see README).
"""
import base64
import re
import shutil
import sys
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import demo as D  # noqa: E402

MAX_MB = 60                     # a 10-minute mp3 is ~10-20 MB; a wav up to ~60 MB
_lock = threading.Lock()        # one analysis at a time: the model uses all CPU threads


def _warm_up():
    """Analyse the example once in the background at start-up: loading the model and compiling the pitch tracker
    takes ~30 s, so the first real upload no longer pays for it. A request that arrives meanwhile waits."""
    out = Path(tempfile.mkdtemp(prefix="latmiya_warm_"))
    try:
        with _lock:
            D.run(ROOT / "demo" / "example_vocal.wav", 90, 0, 4, 10, None, out / "c.mid", None, out / "c.csv")
    except Exception as e:      # never stop the server over the warm-up
        print("warm-up skipped:", e)
    finally:
        shutil.rmtree(out, ignore_errors=True)


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="Maqam2Chords", description="Chord suggestions for Arabic latmiya vocals", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def readable_form_error(request: Request, exc: RequestValidationError):
    """A missing file or a field that is not a number: one readable sentence in "error", like every other refusal
    (the default answer is a list of objects that the page would show as [object Object])."""
    parts = []
    for e in exc.errors():
        field = str(e.get("loc", ["", "?"])[-1]).replace("_", " ")
        parts.append("no file was sent" if field == "file" and e.get("type") == "missing"
                     else f"{field}: {e.get('msg', 'invalid value').lower()}")
    return JSONResponse(status_code=422, content={"error": "; ".join(parts) or "invalid request"})


@app.get("/app.js")
def page_script():
    return FileResponse(Path(__file__).with_name("static") / "app.js", media_type="text/javascript",
                        headers={"Cache-Control": "no-cache"})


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
    name, audio = "upload", tmp / "upload"
    try:
        name = (file.filename or "upload").replace("\\", "/").split("/")[-1] or "upload"   # shown in messages only
        suffix = re.sub(r"[^A-Za-z0-9.]", "", Path(name).suffix)[:8]
        audio = tmp / ("upload" + suffix)   # saved under a safe name: any characters in an upload's name are allowed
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
        msg = str(e).replace(str(audio), name).replace(audio.name, name).replace("with --bpm", "in the tempo field").replace("--bpm", "the tempo")
        return JSONResponse(status_code=400, content={"error": msg})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
