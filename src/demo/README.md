# Ramz demo (front end and API)

A web page where a person adds a short silent clip and sees the Urdu phrase Ramz reads from the mouth.
It follows the proposal (F26-121, section 3): silent front-facing video in, the most probable Urdu phrase out,
with Roman Urdu and a confidence score, from a fixed phrase list, by file upload and (where the browser allows it)
webcam.

```
src/demo/
  backend/    FastAPI: /api/health, /api/phrases, /api/predict          (Python)
  frontend/   React + Vite + TypeScript + Tailwind: Home, Demo, Phrases, About
```

## Demo mode, read this first

The model does not exist yet, so the API runs a **mock predictor**. It does not read lips: it picks a phrase from the
file's contents, so the same file always gives the same sample. The page says so ("Demo mode" notice and a
"Sample result" tag) and every API response carries `"mode": "mock"`. Do not put a mock result in the report or
present it as a recognition result. When the model is connected the mode becomes `"model"` and the notices disappear.

## Run it (from the repo root)

Once:
```
pip install -r src/demo/backend/requirements.txt
cd src/demo/frontend
npm install
npm run build
cd ../../..
```
Then:
```
python -m uvicorn --app-dir src/demo/backend server:app --port 8000
```
Open http://localhost:8000. One process serves both the page and the API, which is the setup to use on demo day.
The webcam only works on `localhost` or HTTPS, so open the page on the computer that runs the server.

While editing the page, run two terminals instead: the same `uvicorn` command with `--reload`, and
`npm run dev` inside `src/demo/frontend` (http://localhost:5173, `/api` is proxied to port 8000).

Needs ffmpeg and ffprobe on PATH (already required by `src/preprocessing/ingest.py`).
Tests: `python -m pytest -q tests/test_demo_api.py`.

## API

| Call | Returns |
|---|---|
| `GET /api/health` | `{status, mode, duration_check, limits:{min_duration_s, max_duration_s, max_upload_mb, extensions}}` |
| `GET /api/phrases` | `{phrases:[{id, urdu, roman, english, word_count}], counts:{recorded_phrases, grammar_phrases, words_recorded, words_grammar}}` |
| `POST /api/predict` (form field `video`) | `{status:"ok", mode, phrase_id, phrase_urdu, phrase_roman, phrase_english, confidence, mouth_preview_url, processing_ms, duration_s}` |

Errors are always `{status:"error", code, message}` with a matching HTTP status:
`NO_FILE` 400, `UNSUPPORTED_TYPE` 415, `TOO_LARGE` 413, `UNREADABLE` / `TOO_SHORT` / `TOO_LONG` 422,
`NO_FACE` / `MULTIPLE_FACES` / `MOUTH_OUT_OF_FRAME` / `LOW_QUALITY` 422 (from the preprocessing quality checks),
`MODEL_NOT_CONNECTED` 501, `INTERNAL` 500. `mouth_preview_url` is a `data:` URL of a short mp4, or `null`.
Interactive docs: http://localhost:8000/docs.

## Connecting the real model

Everything goes through `backend/predictors.py`. Fill in `ModelPredictor.predict` (the steps are in its docstring):
run `ingest.process` on the clip, load the `crops.npy` it writes, run the model, decode with
`src/decoding/grammar.py`, and return a `Prediction`. Map `row["reasons"]` to an error with
`rejection_from_reasons` so the page shows "No face found" and similar. Then start the server with
`RAMZ_PREDICTOR=model` (PowerShell: `$env:RAMZ_PREDICTOR="model"`). The server and the page need no changes.
Return a `mouth_preview_path` and the page shows "The mouth crop the model saw" (that part of the page has not been
exercised yet, because the mock returns no preview).

## Keeping the page and the report in step

FAST requires the documentation to match the implementation. These numbers come from files and cannot drift:
the phrase counts and list (`data/metadata/phrases.csv`), and the clip length and file types
(`server.py`, checked against `ingest.py` by a test). These sentences are written by hand, so check them if the
pipeline changes:

- Home, "How it works": 96 by 96 grayscale at 25 fps (`ingest.CONFIG`), 50 to 70 cm (proposal, section 3.2).
- About: the in-scope and out-of-scope lists (proposal, section 3).

## Privacy

An uploaded clip is written to a temporary folder for one request and deleted afterwards (a test checks this).
The webcam is requested with `audio: false`, and the sound in an uploaded file is never used.
