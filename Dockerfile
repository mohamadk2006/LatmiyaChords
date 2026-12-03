# LatmiyaChords API + web page (api/app.py). Build and run from the repository root:
#   docker build -t latmiya-chords .
#   docker run --rm -p 8000:8000 latmiya-chords        -> http://localhost:8000
# CPU only, no data drive: the plugin model (models/gcev5_s*.pt) and the example vocal are in the image.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app

COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r api/requirements.txt

COPY src/ src/
COPY models/gcev5_s0.pt models/gcev5_s1.pt models/gcev5_s2.pt models/
COPY models/*.json models/
COPY demo/example_vocal.wav demo/example_chords.json demo/example_result.json demo/
COPY api/ api/

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
