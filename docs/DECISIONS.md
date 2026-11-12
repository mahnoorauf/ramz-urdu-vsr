# Decision log

Every non-obvious choice in the Ramz pipeline. Format: Decision / Why / Alternatives / Effect on results / Say it (a plain answer for an evaluator) / Report impact (only when the choice differs from the report or proposal).

---

## D001. The specification follows the existing repository
- **Decision:** keep the repo layout that already existed (`src/preprocessing/`, `src/decoding/`, `src/demo/`, `data/metadata/`, `data/raw/Ramz-videos/`) and rewrite the spec's paths to match it, instead of moving code into a new `src/ramz/` tree.
- **Why:** working code, tests and a demo already depend on these paths; moving them would cost time and risk breaking them for no gain in results.
- **Alternatives:** restructure into the generic layout from the first handoff.
- **Effect on results:** none.
- **Say it:** "We kept the structure the team had already built and documented where every stage writes its outputs, so nothing working had to be rewritten."

## D002. Permanent hash-based clip IDs, readable names on top
- **Decision:** `clip_id` = first 12 hex characters of the raw file's SHA-256. All cached outputs (audio, landmarks, crops) are keyed by it. The readable `label_name` (`S01_P28_T1`, T = take) is used only for dataset copies and reports.
- **Why:** labels can be corrected later; if files were named by label, a correction would orphan or overwrite cached outputs. A content hash also detects duplicate uploads and proves which exact file was used.
- **Alternatives:** label-based names only (what `ingest.py` did); sequential numbers (not stable when files are added).
- **Effect on results:** prevents silent data mix-ups; no effect on accuracy otherwise.
- **Say it:** "Each video's ID is a fingerprint of its content, so it never changes even if we fix a label, and two copies of the same video are caught automatically."

## D003. Python 3.12 with NumPy 1.26, so pyarrow is pinned to 21
- **Decision:** Python 3.12.10, `numpy==1.26.4`, `mediapipe==0.10.21`, `pyarrow>=21,<22`. Exact versions are frozen in `requirements.lock.txt`.
- **Why:** mediapipe 0.10.21 requires NumPy below 2. pyarrow 26 (the newest) refused to import with NumPy 1.26 ("requires NumPy 2.0 or newer"); 21.0.0 is the newest that works, verified by a parquet write/read. Python 3.14 is also on the machine but was not used, because mediapipe is installed and tested on 3.12.
- **Alternatives:** NumPy 2 with a newer mediapipe (not verified on this machine); CSV instead of parquet (loses types, slower).
- **Effect on results:** none; reproducibility improves because every version is pinned.
- **Say it:** "Face tracking needs an older NumPy, so we pinned the other libraries to versions we tested together and froze the exact list."

## D004. ffmpeg 9.0.2 (Gyan full build via winget) for all decoding
- **Decision:** ffmpeg/ffprobe 9.0.2 installed with `winget install Gyan.FFmpeg`. All stages decode through ffmpeg (or PyAV) and pipe raw frames; no intermediate re-encoded videos.
- **Why:** ffmpeg reads every container and codec, applies rotation metadata and resamples variable frame rate correctly. Re-encoding to an intermediate file (what `ingest.py` does, CRF 16) compresses twice and loses fine lip detail.
- **Alternatives:** OpenCV `VideoCapture` alone (ignores some rotation tags and VFR timestamps).
- **Effect on results:** cleaner input frames; correct timing for variable-frame-rate phone videos.
- **Say it:** "We read every video directly with ffmpeg and never save a re-compressed copy, so the model sees the original quality."

## D005. No librosa
- **Decision:** audio is extracted by ffmpeg and analysed with NumPy/SciPy only.
- **Why:** audio is used only for speech start/end and QC (never as a model input); simple energy detection is enough, and librosa pulls in a large dependency chain.
- **Alternatives:** librosa, webrtcvad, a neural VAD.
- **Effect on results:** none on the model; fewer installation problems.
- **Say it:** "Audio only tells us when speech starts and stops, so a simple loudness measure is enough."

## D006. Random recording order: local Whisper large-v3 is the main labelling signal
- **Decision:** speakers read the phrases in random order, so the phrase of each clip is drafted from a local Whisper large-v3 transcript (faster-whisper, CPU int8, language Urdu), matched against `phrases.csv`, and confirmed by Mahnoor against the recording sheet. Whisper's text-matching tolerance (`norm_ur`, which drops ھ) is never used for the training text.
- **Why:** recording order says nothing about the phrase; listening to 141+ clips by hand is slow and error-prone. Everything runs locally, so no audio leaves the machine.
- **Alternatives:** label by hand only; Whisper small (what the pilot used; weaker on Urdu).
- **Effect on results:** fewer label errors, which matters more than any model change on a small dataset.
- **Say it:** "A speech recogniser running on our own computer suggests which phrase each clip contains, and a person confirms every label against the recording sheet."
- **Report impact:** if the report says labels come from recording order, change it to "transcribed locally with Whisper and manually verified".

## D007. Novel-phrase split comes from `phrases.csv`
- **Decision:** the novel-combination test uses the rows marked `split=withheld` in `data/metadata/phrases.csv` (currently P04, P18, P30); there is no separate `novel_phrases.yaml`.
- **Why:** one source of truth for phrases; adding a phrase later needs no code change.
- **Effect on results:** none.
- **Say it:** "The phrase list itself marks which phrases are held out to test new word combinations."

## D008. Legacy files are archived, never deleted
- **Decision:** when Stage 1 and Stage 3 replace `data/metadata/manifest.csv`, `labels.csv` and `labels_auto.csv`, they move to `data/metadata/legacy/` with a README.
- **Why:** they document the 2026-11-08 pilot run.
- **Effect on results:** none.
- **Say it:** "We keep the records of the first pilot run so the history of the dataset is traceable."

## D009. Stage 1 inventory lives in `data/interim/`, one row per raw file
- **Decision:** `data/interim/inventory.parquet` plus a CSV copy (Mahnoor's paths), one row per raw file, including failed and duplicate files. Per-clip inspection records and thumbnails are cached in `data/interim/inspection/` and reused while the config hash of the `ingest` and `face_model` sections is unchanged. Duplicate files share their content-based clip_id and are inspected once.
- **Why:** the row count must always equal the file count so nothing silently disappears; caching makes re-runs take seconds.
- **Effect on results:** none on accuracy; full traceability.
- **Say it:** "Every video gets one row in a table, even broken ones, so we can always account for every file."

## D010. Capture sessions are not speakers
- **Decision:** sessions (groups by capture-time gap) are only a helper; speaker IDs are confirmed visually by Mahnoor in Stage 3.
- **Why:** Stage 1 found two different people only 34 s apart and one person with a 250 s pause; no time threshold separates speakers. Two sessions contain 2 and 3 people.
- **Effect on results:** prevents the worst possible error for a speaker-independent evaluation: the same person in train and test, or two people sharing one ID.
- **Say it:** "We did not trust recording times to tell people apart; a person checked every speaker."

## D011. Raw Laplacian sharpness is not a blur threshold
- **Decision:** Stage 1 only flags the bottom 10% for a look; Stage 6 will use a lip-contour gradient measure or a per-speaker relative score.
- **Why:** full-resolution checks showed that variance of the Laplacian mostly measures skin texture: in-focus, beardless young faces scored 15-30 while stubbled faces scored ~700. A fixed threshold would throw out children and clean-shaven speakers, not blurry clips.
- **Effect on results:** avoids a biased QC filter that would skew the speaker mix (and the beard analysis).
- **Say it:** "Our blur score turned out to react to beards, so we do not use it to reject videos without checking them by eye."

## D012. VFR is detected from packet timestamps and handled by resampling
- **Decision:** `is_vfr` = more than 1% of frame intervals differ from the median by more than 25%, or average vs nominal fps differ by more than 1%. It is informational; Stage 4 resamples every clip to 25 fps by timestamp.
- **Why:** phones drop frames occasionally (Pixel: 1-4% irregular intervals) and WhatsApp/other phones vary more (one WhatsApp clip: 60 fps nominal, 33 fps average). Assuming a constant rate would put lip movements at the wrong time.
- **Effect on results:** correct timing for every clip.
- **Say it:** "Phone videos do not record at a perfectly steady rate, so we use the real time stamp of every frame."

## D013. Long recordings are segmented by time ranges, never cut
- **Decision:** the 2 long other_phone recordings (79.6 s, 48.7 s) get a segment table (start/end times with padding) after Stage 2 (Stage 2b); no cut video files are written.
- **Why:** cutting re-encodes (quality loss) and freezes a segmentation that may need adjusting; a table can be corrected and re-run.
- **Effect on results:** these recordings become usable without quality loss.
- **Say it:** "For the long videos we store where each phrase starts and ends instead of cutting the file, so the original stays untouched."
