# Ramz demo (front end and API)

A web page where a person adds a short silent clip and sees the Urdu phrase Ramz reads from the mouth.
It follows the proposal (F26-121, section 3): silent front-facing video in, the most probable Urdu phrase out,
with Roman Urdu and a score, from a fixed phrase list, by file upload and (where the browser allows it) webcam.
With the real model the clip is processed first and the person then chooses which architecture reads it:
A (frozen Auto-AVSR encoder + pooled SVM), B (same encoder + BiGRU head) or C (lip landmarks + temporal conv net).

```
src/demo/
  backend/    FastAPI: /api/health, /api/phrases, /api/predict          (Python)
  frontend/   React + Vite + TypeScript + Tailwind: Home, Demo, Phrases, About
```

## Two modes, read this first

| Mode | When | What it does |
|---|---|---|
| `mock` (default) | `RAMZ_PREDICTOR` not set | A **mock predictor**. It does not read lips: it picks a phrase from the file's contents, so the same file always gives the same sample. The page says so ("Demo mode" notice and a "Sample result" tag) and every API response carries `"mode": "mock"`. Never put a mock result in the report. |
| `model` | `RAMZ_PREDICTOR=model` | The real pipeline: the team's preprocessing, then the architecture the person chooses (A, B or C). `"mode": "model"`. The phrase page lists only the 30 phrases the model was trained on (P01 to P30). |

## Run it (from the repo root)

Once:
```
pip install -r src/demo/backend/requirements.txt
cd src/demo/frontend
npm install
npm run build
cd ../../..
```
Then, in demo (mock) mode:
```
python -m uvicorn --app-dir src/demo/backend server:app --port 8000
```
Open http://localhost:8000. One process serves both the page and the API, which is the setup to use on demo day.
The webcam only works on `localhost` or HTTPS, so open the page on the computer that runs the server.

While editing the page, run two terminals instead: the same `uvicorn` command with `--reload`, and
`npm run dev` inside `src/demo/frontend` (http://localhost:5173, `/api` is proxied to port 8000).

### With the real model (Windows)

Use `experiments/end_to_end/run_demo.bat`. It activates the Python environment from `requirements.lock.txt`
(plus a CUDA build of torch) and sets these variables before starting the same `uvicorn` command:

| Variable | Meaning |
|---|---|
| `RAMZ_PREDICTOR=model` | use the real pipeline |
| `RAMZ_CODE_DIR` | folder with `ramz_infer.py`, `preprocess_adapter.py` and the other files of `experiments/end_to_end` |
| `RAMZ_MODELS` | folder written by `train_final.py` (`A.joblib`, `B.pt`, `C_tcn.pt`, `labels.json`, `meta.json`) |
| `RAMZ_AUTOAVSR`, `RAMZ_CKPT` | the `auto_avsr` code folder and the `vsr_trlrs2lrs3vox2avsp_base.pth` checkpoint |
| `RAMZ_REPO_ROOT` | this repository (default) |
| `RAMZ_DEFAULT_ARCH` | architecture used by the one-call `/api/predict` (default `B`) |

None of the model files, the checkpoint, the dataset or any recording is in the repository. The models are
trained with `experiments/end_to_end/train_final.py` on the team's own export. The first clip also downloads a
MediaPipe face model (internet needed once). `experiments/end_to_end/check_setup.py` reports what a machine is missing.

Needs ffmpeg and ffprobe on PATH (already required by `src/preprocessing/ingest.py`).
Tests: `python -m pytest -q tests/test_demo_api.py`.

## Home page videos

The Home page has two silent videos in `frontend/public/`, each with a poster image and a text version under the player.
Both use a cartoon clip, so no real person is on screen.

| File | What it shows |
|---|---|
| `ramz-how-to-use.mp4` | A 1 minute screen recording of this demo page: add a clip, play it, read it, see the phrase, search the phrase list, and the error for a bad file. The page and clicks are real. The result is a labelled preview of what the model is expected to show (the server's answer was replaced for the recording), with an example confidence, because the model was not connected when it was recorded. |
| `ramz-pipeline-demo.mp4` | A 42 second walk through the steps inside: face, mouth crop, quality checks, phrase. Steps 1 to 4 are the real output of `src/preprocessing/ingest.py` on that clip. Step 5 is an illustration and says so on screen. |

The model is connected now; record `ramz-how-to-use.mp4` again so it shows a real result, and drop the preview label. To swap a video, replace
the file and its poster (keep the names, or edit `VIDEOS` in `src/pages/Home.tsx`). `.gitignore` blocks `*.mp4` to keep
face videos out of the repo, with exceptions for these two exact file names. Do not put real recordings of people there.

## API

| Call | Returns |
|---|---|
| `GET /api/health` | `{status, mode, duration_check, limits:{...}, arch_choice, architectures:[{id, name}]}` (`arch_choice` is true only in model mode) |
| `GET /api/phrases` | `{phrases:[{id, urdu, roman, english, word_count}], counts:{recorded_phrases, grammar_phrases, words_recorded, words_grammar}}` (30 phrases in model mode) |
| `POST /api/predict` (form field `video`) | one call, default architecture: `{status:"ok", mode, phrase_id, phrase_urdu, phrase_roman, phrase_english, confidence, mouth_preview_url, processing_ms, duration_s}` |
| `POST /api/prepare` (form field `video`) | model mode, step 1: preprocess the clip. `{status:"ok", mode, token, quality:"pass"\|"warning", warnings, n_frames, mouth_preview_url, processing_ms, duration_s, architectures}` |
| `POST /api/read` (JSON `{token, arch:"A"\|"B"\|"C"}`) | model mode, step 2: `{status:"ok", mode, arch, arch_name, phrase_*, confidence, top3:[{rank, phrase_*, score, score_kind}], processing_ms}` |
| `DELETE /api/session/{token}` | forget a prepared clip |

`score_kind` is `"confidence"` for B and C (0 to 1, the average of three seeds) and `"margin"` for A, an SVM distance
that is **not** a probability (`confidence` is `null` for A). Ramz always returns one of its 30 trained phrases, even if the
person said something else.

Errors are always `{status:"error", code, message}` with a matching HTTP status:
`NO_FILE` 400, `BAD_REQUEST` 400 (`/api/read` body), `UNSUPPORTED_TYPE` 415, `TOO_LARGE` 413, `SESSION_EXPIRED` 410,
`UNREADABLE` / `TOO_SHORT` / `TOO_LONG` 422,
`NO_FACE` / `MULTIPLE_FACES` / `MOUTH_OUT_OF_FRAME` / `LOW_QUALITY` 422 (from the preprocessing quality checks),
`MODEL_NOT_CONNECTED` 501, `INTERNAL` 500. `mouth_preview_url` is a `data:` URL of a short mp4, or `null`.
Interactive docs: http://localhost:8000/docs.

## How the real model is connected

Everything goes through `backend/predictors.py` and `backend/ramz_runtime.py` (`RamzPipeline`):

1. `prepare` runs the team's own preprocessing (`src/preprocessing`, through `preprocess_adapter.py`; the trim comes
   from the lips only, no audio), keeps the 96 by 96 grayscale mouth crop and the 170 lip features in memory under a
   token, and returns a short preview of the crop.
2. `read` runs the chosen architecture on that clip. The pretrained encoder runs once per clip and is reused for A and B.

Measured results of the three architectures (speaker-disjoint 5-fold test of the testing phase, 30 phrases, chance 3.3%):
A 83.0%, B 85.2%, C 15.2% (landmarks with the TCN). The saved models were trained on all 188 clips, so they have no held-out
score of their own. Three or four demo clips are a rehearsal, not an accuracy test.

## Keeping the page and the report in step

FAST requires the documentation to match the implementation. These numbers come from files and cannot drift:
the phrase counts and list (`data/metadata/phrases.csv`), and the clip length and file types
(`server.py`, checked against `ingest.py` by a test). These sentences are written by hand, so check them if the
pipeline changes:

- Home, "How it works": 96 by 96 grayscale at 25 fps (`ingest.CONFIG`), 50 to 70 cm (proposal, section 3.2).
- About: the in-scope and out-of-scope lists (proposal, section 3).

## Privacy

An uploaded clip is written to a temporary folder for one request and deleted afterwards (a test checks this).
In model mode the mouth crop and the lip features (not the video) stay in the server's memory for up to 5 minutes, for at
most 6 clips, so the person can try the other architectures; `DELETE /api/session/{token}` removes them at once.
The webcam is requested with `audio: false`, and the sound in an uploaded file is never used.
