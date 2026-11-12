# ramz-urdu-vsr
Ramz (رمز) - Urdu Visual Speech Recognition FYP, FAST-NUCES Lahore (F26-121)

Lip reading for a closed set of Urdu commands and short phrases: a silent, front-facing video goes in, the most likely Urdu phrase comes out. Audio is never a model input.

## Setup (Windows, Python 3.12)
1. ffmpeg: `winget install Gyan.FFmpeg`, then restart the terminal / VS Code.
2. Environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   python -m pip install -r requirements.lock.txt
   python -m pip install -e . --no-deps
   ```
3. Check: `ramz env` (versions, GPU, number of raw videos) and `python -m pytest -q`.

Raw videos go in `data/raw/Ramz-videos/` (read-only; git ignores all media).

## Pipeline
`ramz <stage> [--limit N] [--clip-id ID] [--force] [--workers N] [--dry-run]`, all parameters in `configs/pipeline.yaml`.
Stages: `env` (0), `ingest` (1), `audio` (2), `label speakers|draft|finalize|encode` (3), `landmarks` (4), `views` (5), `qc` (6), `splits` (7), `stats` (8), `prepare <video>` (9), `all`.
Implemented so far: `env` and `ingest` (Stage 1: inventory in `data/interim/`, report and contact sheets in `reports/inspection/`, both git-ignored). See `CLAUDE.md` (spec and status log) and `docs/DECISIONS.md`.

## Legacy workflow (pilot of 2026-11-08; replaced stage by stage)
1. Guess labels from the audio: `python src/preprocessing/label_clips.py --raw data/raw/Ramz-videos --phrases data/metadata/phrases.csv --script-only`
2. Open `data/processed/review/index.html`, correct the flagged rows, download, save as `data/metadata/labels.csv`.
3. Process: `python src/preprocessing/ingest.py --raw data/raw/Ramz-videos --phrases data/metadata/phrases.csv --script-only --labels data/metadata/labels.csv`
4. Inspect: `python src/preprocessing/play_crops.py data/processed --open`.

Demo (front end and API): see `src/demo/README.md`.
