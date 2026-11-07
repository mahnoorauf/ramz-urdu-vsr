# ramz-urdu-vsr
Ramz (رمز) - Urdu Visual Speech Recognition FYP, FAST-NUCES Lahore (F26-121)

## Preprocessing workflow (clips recorded in random order)
Setup once: `pip install opencv-python-headless numpy mediapipe faster-whisper scipy pytest` and install ffmpeg (`winget install Gyan.FFmpeg`).

1. Put raw clips in `data/raw/` (git ignores them). One clip = one phrase, 30 phrases per speaker, each said once.
2. Guess labels from the audio: `python src/preprocessing/label_clips.py --raw data/raw --phrases data/metadata/phrases.csv --script-only`
3. Open `data/processed/review/index.html`, play and correct the flagged (red) rows, press Download, save as `data/metadata/labels.csv`.
4. Process: `python src/preprocessing/ingest.py --raw data/raw --phrases data/metadata/phrases.csv --script-only --labels data/metadata/labels.csv`
5. Inspect: `python src/preprocessing/play_crops.py data/processed --open`, and read `data/metadata/manifest.csv`.

Audio is used only to label and trim-check clips; the model input has no audio. Tests: `python -m pytest -q tests`.
