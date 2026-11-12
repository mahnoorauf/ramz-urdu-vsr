# Ramz (F26-121): Urdu Lip Reading. CLAUDE.md

> You have NO memory between sessions. This file is your memory.
> At the start of EVERY session: read this file fully, then the last 3 entries of the Status log (bottom), then continue.
> Background on the whole FYP (motivation, research question, team, papers): `docs/PROJECT_CONTEXT.md`. Read it in your first session.
> Step-by-step prompts Mahnoor will give you: `docs/PLAYBOOK.md`.
> Last updated: 2026-11-12.

---

## 1. The goal

**Build a preprocessing pipeline that turns ANY reasonable video into clean, model-ready lip input, so Ramz can lip-read it.** "Any reasonable video" means any format, resolution, fps, orientation, lighting, distance or length, as long as a roughly frontal, visible face is saying phrases from the closed vocabulary. Side views, covered mouths and open conversation are out of scope; the pipeline must DETECT these and say so, never guess.

The same pipeline serves three uses:
1. building the training dataset from our recorded videos,
2. feeding several different models (classifier, CTC, pretrained encoders, landmark models),
3. the demo, where a user uploads an arbitrary video.

**Results over report.** The report is not the priority; the best possible lip-reading results are. If something in the report or proposal is weaker than a better option, implement the better option (or make it switchable) and tell Mahnoor clearly what changed and why, so she can update the report. Never silently downgrade to match the report. Stay inside the proposal's scope exclusions (Section 3).

---

## 2. Project in brief
- Ramz: silent, front-facing video of a speaker -> predicted Urdu phrase from a closed vocabulary (`data/metadata/phrases.csv`: 40 recorded phrases P01-P40, of which P01-P30 are the 30-phrase recording script).
- Audio is recorded but is NEVER a model input. It may be used for QC, trimming and label verification.
- Evaluation must be speaker-independent (speakers in the test set never appear in training).
- Research question: Urdu has sound contrasts that are hard to see on the lips (aspiration, retroflex vs dental, uvular vs velar, nasalization). Does this make lip reading harder, and can language context recover them? So phrase metadata carries minimal-pair groups and target contrasts; never drop them.
- Planned models (later): (A) closed-set phrase classifier, (B) phoneme-level CTC model with grammar-constrained and LM-assisted decoding, (C) pretrained lip-reading encoder fine-tuned on our data. The data layer must serve all of them.
- Data: videos from ~20 speakers (collection ongoing), currently all in `data/raw/Ramz-videos/`. Never hard-code counts.
- Owner: Mahnoor Rauf. Repo: github.com/mahnoorauf/ramz-urdu-vsr (private).

---

## 3. Hard rules (never break)
1. `data/raw/` (incl. `data/raw/Ramz-videos/`) is READ-ONLY. Never modify, rename, move or delete raw videos. Never delete any data without asking.
2. **Never guess labels.** Speaker, phrase and take come from Mahnoor's recording sheet and her approval. Clips were recorded in RANDOM phrase order, so you may DRAFT phrase labels from local Whisper transcripts, but nothing is final until she approves.
3. **Splits are by speaker, always.** Never split clips randomly. A speaker is in exactly one partition per split/fold.
4. **Privacy.** Videos, frames, crops, contact sheets and audio show or identify real people. They live only in gitignored places (`data/raw/`, `data/processed/`, `data/interim/`, `data/dataset/`, `data/manifests/`, `reports/`, `.cache/`; images, video, audio and array files are also ignored by extension). Only small human-approved text files in `data/metadata/` are committed. Never commit media. Never send video, frames or audio to any online service or API. Everything (including Whisper) runs locally. Anonymous IDs only (`S01`...), never names.
5. **Config-driven.** Every threshold, size and path is in `configs/pipeline.yaml`. No magic numbers in code.
6. **Idempotent and resumable.** Re-running a stage skips finished clips (output exists and config hash matches). Every stage CLI supports `--limit N`, `--clip-id`, `--force`, `--workers N`, `--dry-run`.
7. **Failures are data.** One bad clip never crashes a batch. Log it to `data/manifests/failures.csv` and continue.
8. **Look at your output.** After every stage that produces images, render a contact sheet and open it with the Read tool before moving on. Numbers alone are not enough.
9. **Pilot first:** `--limit 5`, show the result, then the full run.
10. **Reproducible:** seed everything; log package versions, git commit and config hash with every output.
11. Ask before installing system packages, downloading >1 GB, changing the repo layout, or touching anything outside the repo. pip installs into the project environment are fine.
12. No destructive git commands without approval. Commit after each finished stage.
13. Language: write code, comments, docs, reports and replies in plain English. Mahnoor may write in Roman Urdu / English; answer in English. Never use Hindi (Devanagari) script.

---

## 4. Robustness requirements (apply to every stage)
Principle: preprocessing converts every video into ONE canonical form; training-time degradation teaches the model to handle what preprocessing cannot recover (lost detail).

**Decoding**
- Decode any container/codec through ffmpeg or PyAV only.
- Apply rotation metadata and sample aspect ratio before anything else.
- Resample to constant `target_fps` (default 25) using frame TIMESTAMPS (handles VFR and 24/30/60 fps).
- Deinterlace if needed; convert 10-bit/HDR to 8-bit sRGB.
- Never write intermediate re-encoded videos (no double compression). Pipe raw frames.
- For large frames, downscale a COPY for face detection only; crop from the full-resolution frame.

**Face finding**
- Two passes: (1) face detector on a downscaled frame -> face box; (2) crop the face with margin and run MediaPipe Face Landmarker (478 points) on the crop. This fixes small or distant faces.
- Fallback detector (e.g. RetinaFace or face-alignment/FAN) for frames where MediaPipe fails; record which detector produced each frame.
- Several faces: pick the largest face whose mouth moves, then track that person.
- Detect on keyframes and track in between; interpolate short gaps; reject sudden landmark jumps.

**Geometry**
- Align each frame to a canonical template with a similarity transform (scale from inter-ocular distance), so mouth size and position are the same at any resolution or distance.
- Smooth transform parameters over time (One-Euro or Savitzky-Golay; choose by measured jitter).
- Store head pose; flag yaw beyond a config threshold (~30 deg), do not drop.

**Resolution**
- `effective_mouth_px` = mouth width in ORIGINAL pixels. This is the real quality measure. Flag `low_res` below a config threshold (start ~40 px, set from data).
- INTER_AREA when shrinking, bicubic/Lanczos when enlarging.
- No AI super-resolution (it invents lip shapes). Note this in DECISIONS.md.

**Lighting**
- Store untouched RGB crops. At load time, optional gray-world white balance, CLAHE and grayscale, switchable for ablations.

**Never crash, always report quality**
- Every clip gets `quality_score` and `quality_reasons` (`small_face`, `low_res`, `dark`, `blurry`, `side_view`, `no_face`, `occluded`, `vfr_resampled`, `whatsapp`).
- ONE public function `preprocessing.preprocess.preprocess_video(path, config) -> (views, metadata, quality)` (file `src/preprocessing/preprocess.py`) is used by the dataset build AND the demo. Nothing else reimplements preprocessing. Today the demo backend points at `ingest.process()`; it is refactored onto `preprocess_video()` in Stage 9.

---

## 5. Known data facts (local listing on 2026-11-12; Stage 1 re-verifies)
- All videos are in `data/raw/Ramz-videos/` (flat folder, no labels in filenames). **141 files**, no duplicate sha256. Collection is ongoing, so always count them; never hard-code.
- Three filename patterns -> `source_type`:
  - `PXL_YYYYMMDD_HHMMSSmmm.TS.mp4` -> `pixel` (131 files): Pixel phone originals, ~4-10 MB. The 6 pilot clips probed so far: 1920x1080 stored, rotation -90 (portrait), ~29.83 fps nominal (so VFR is likely), audio present.
  - `VID-YYYYMMDD-WAnnnn.mp4` -> `whatsapp` (4 files): WhatsApp-forwarded, ~0.6-0.9 MB, probably recompressed and lower resolution. Date only, no time of day. Keep out of val/test by default.
  - `YYYYMMDD_HHMMSS.mp4` -> `other_phone` (6 files): another phone (likely Samsung-style naming); date and time to the second.
  - Anything else -> `other`.
- Capture dates in filenames: 2026-11-04 (1), 11-05 (19), 11-06 (27), 11-09 (51), 11-10 (43).
- **Stage 1 results (2026-11-12, `reports/inspection/REPORT.md`):** 139 files are single phrases (1.7-4.1 s, median 2.75 s); **2 other_phone files are long multi-phrase recordings** (`20261104_184637.mp4` 79.6 s, `20261105_095957.mp4` 48.7 s; landscape) -> Stage 2b. Pixel: HEVC 1920x1080, rotation 270 -> 1080x1920 portrait, ~29.87 fps (10 clips marginally VFR = an occasional dropped frame). other_phone: H.264 60 fps nominal (57-60 avg, VFR). WhatsApp: H.264 720x1280, ~1.9 Mbit/s (vs ~20 Mbit/s Pixel). Face found in 705/705 sample frames, always 1 face, |yaw| <= 6.7 deg, mouth 108-224 px wide, no exposure problems, audio everywhere, no duplicates.
- **About 12-13 distinct people by appearance (unconfirmed; letters A-M in REPORT.md 7.2)**, 1-19 single clips each: **no one has the full 30-phrase set.** Sessions do NOT equal speakers: `pixel_20261109_1439` holds 2 people (19 + 12 clips), `pixel_20261110_0619` holds 3 (6 + 14 + 8, only 34 s apart), and one person spans `0613` + `0619`. Women appear only on the other phone (gender confounded with device). The 4 WhatsApp clips show the same person as the end of `0619` + `0629` (possible re-recordings of the same phrases: check before splits). Two speakers appear to be minors (guardian consent).
- The mouth "sharpness" (variance of Laplacian) is confounded with facial hair / skin texture: smooth beardless skin scores 15-30 while in focus, stubble ~700. Do not use it raw as a blur threshold.
- **Recording order is random**: each speaker read the phrases in random order; the phrase per clip is noted on the recording sheet. Session order says nothing about the phrase.
- 4 of the 6 clips labelled on 2026-11-08 (`data/metadata/labels.csv`) are NOT in the current raw folder (their sha256 is absent); see Status log.
- Human-subject videos: consent/ethics applies.

---

## 6. Repo layout
The spec follows the existing repo, not the other way round. (+) = created in a later stage.
```
ramz-urdu-vsr/
  CLAUDE.md  README.md  .gitignore  .env (gitignored)  pyproject.toml  requirements.lock.txt
  configs/pipeline.yaml        # all parameters (replaces ingest.CONFIG); stages hash only their own sections
  src/
    preprocessing/             # the pipeline; importable as package `preprocessing`
      cli.py                   # `ramz <stage>` / `python -m preprocessing.cli <stage>`
      config.py runinfo.py failures.py runner.py tools.py   # Stage 0 shared pieces (use them in every stage)
      ingest.py label_clips.py check_phrases.py play_crops.py   # existing (see audit, Status log)
      preprocess.py infer.py dataset.py ... (+)                 # stage modules added per stage
    decoding/grammar.py        # phrase grammar (report Table 5.2)
    demo/backend/ demo/frontend/   # FastAPI + React demo
    models/                    # later (training)
  scripts/ (+)                 # review_app.py, export_mouth_only.py, run_all.py, smoke tests
  tests/                       # incl. golden set tests
  docs/  PLAYBOOK.md PROJECT_CONTEXT.md DECISIONS.md DATASHEET.md DATA_CHANGELOG.md
  experiments/ notebooks/ results/   # empty placeholders for now
  data/
    raw/Ramz-videos/           # read-only originals                      (ignored)
    metadata/                  # COMMITTED: small human-approved text only
      phrases.csv              # single source of truth for phrases; split=withheld = novel-phrase test
      labels.csv               # final approved labels (file, sha256, clip_id, speaker, phrase_id, take)
      speakers.csv (+) lexicon.csv (+) label_corrections.csv (+)
      splits/ (+)              # frozen split files, versioned
      labels_auto.csv              # legacy output of label_clips.py (moves to legacy/ in Stage 3)
      legacy/                  # NEVER delete legacy files: when Stage 1 replaces manifest.csv and Stage 3 replaces
                               # labels.csv / labels_auto.csv, git mv them here + a short README.md saying what they were
    dataset/S01/P01/S01_P01_T1.mp4   # labelled COPIES (Stage 3)       (ignored)
    interim/inventory.parquet|.csv  interim/inspection/   # Stage 1 table + cached records/thumbnails (ignored)
    interim/audio/ interim/landmarks/ interim/transcripts/          (ignored)
    processed/<dataset_version>/views/<view>/<clip_id>.npy          (ignored)
    manifests/                 # generated: *.parquet, labels_draft.csv, failures.csv  (ignored)
  reports/                     # inspection, contact sheets, QC              (ignored)
```
**IDs.** `clip_id` = first 12 hex of the raw file's sha256: permanent, never changes, keys every cached output (landmarks, views, audio). `label_name` = `S{nn}_P{nn}_T{n}` (T = take = repetition): readable, used for dataset copies and reports, and it changes if a label is corrected. Never key a cache by `label_name`.

---

## 7. Stages
Each stage: spec, outputs, done-when. Every stage ends with: tests pass, report written, images viewed, failures logged, DECISIONS.md updated, Status log updated, commit.

### Stage 0. Setup
Audit the machine (OS, CPU/RAM, Python, ffmpeg/ffprobe, GPU, disk, installed packages; the project venv is `.venv/`). Add the missing pieces of the Section 6 layout (`configs/pipeline.yaml`, `pyproject.toml` making `src/preprocessing` and `src/decoding` importable, `scripts/`, CLI skeleton `python -m preprocessing.cli <stage>`), pinned dependencies, pytest. Re-check `.gitignore` against Section 3 rule 4. Existing scripts keep working until replaced. Fill Section 10 (Environment).

### Stage 1. Inspect and ingest (no labels needed)
- Input: every video in `data/raw/Ramz-videos/` (read-only).
- For every file: sha256, `clip_id` (first 12 hex of sha256), filename, `source_type` (pixel/whatsapp/other_phone/other, Section 5), capture time from filename (WhatsApp: date only), size, and probe fields: duration, frame count, average and nominal fps, `is_vfr`, stored and displayed width/height, rotation, sample aspect ratio, codec, pix_fmt, bitrate, interlacing, audio present, audio sample rate/channels. Mark duplicates (`duplicate_of`), never drop.
- **Look at the videos:** extract 3 frames (10/50/90%) per clip with rotation applied; contact sheets grouped by capture session; open EVERY sheet with Read. Per session describe: one person throughout?, face visible and frontal?, distance, lighting, blur, mouth visible (beard, hand, hair, mask), orientation, background, anything odd.
- Quick per-clip measures: sharpness (variance of Laplacian), brightness, face found, face size in px, rough head turn.
- Implemented: `ramz ingest` (`src/preprocessing/inventory.py`, `inspection_report.py`). Duplicates share their clip_id and are inspected once; every file keeps a row. Visual notes live in `reports/inspection/notes.md` and are merged into REPORT.md on every run.
- Outputs (paths set by Mahnoor): `data/interim/inventory.parquet` + `data/interim/inventory.csv` (one row per raw file, 70 columns; per-clip records + thumbnails cached in `data/interim/inspection/`), `reports/inspection/sheets/*.png`, `reports/inspection/REPORT.md` with: totals, formats by source, per-session table, problem clips with reasons, and concrete recommendations (what to keep, re-record, ask the uploader for, and what to add to the team's recording guide).
- Done when: row count == file count, every sheet viewed, report written, tests pass (filename parsing, VFR detection on tiny synthetic ffmpeg clips).

### Stage 2. Audio and sessions (no labels needed)
- Extract 16 kHz mono wav per clip to `data/interim/audio/`.
- Energy-based speech/no-speech: `speech_start_s`, `speech_end_s`, `speech_present`.
- Group clips into sessions by capture-time gaps (look at the gap distribution, then set `session_gap_s`). pixel and other_phone clips have times; WhatsApp clips grouped per date. Sessions are a helper for identifying speakers, not speaker IDs.
- Compare session sizes with 30 x N (30-phrase sheet). List sessions that do not fit.
- Outputs: `data/manifests/manifest_audio.parquet`, session size table, one contact sheet per session in `reports/sessions/` (viewed).
- Stage 1 showed that no capture-time gap separates speakers (34 s between two people, 250 s inside one person). Report the gap distribution honestly; speakers are confirmed visually in Stage 3 step 1. Also compare the 4 WhatsApp clips with person J's Pixel clips by audio (cross-correlation of speech envelopes) to detect re-recordings of the same utterance.

### Stage 2b. Segment long recordings (after Stage 2, before Stage 3; NON-destructive)
- Input: clips with `duration_s` > `quality.duration_s` max (today: the 2 long other_phone files, ~16-24 and ~10-15 plausible phrases).
- Audio-based segmentation (energy VAD from Stage 2, plus lip activity once landmarks exist): split at pauses longer than a config minimum, drop bursts shorter than a config minimum, pad each segment by `trim.pad_s`.
- Output: `data/manifests/segments.parquet` (parent clip_id, segment_id = `<clip_id>_s<nn>`, start_s, end_s, padded_start_s, padded_end_s, speech evidence, confidence, notes) and a contact sheet per long file (first/middle/last frame of every segment), viewed. **No cut files**: the original stays the only video; later stages read segments by time range.
- Mahnoor reviews the segment table (count vs her sheet) before Stage 3 labels the segments. Each segment is then treated like a clip.

### Stage 3. Labelling (needs Mahnoor's inputs)
Inputs: `data/metadata/phrases.csv` (single source of truth; columns `id, urdu, roman, english, template, split, recorded, word_count, in_30_phrase_script, minimal_pair_group, target_contrast, phonetics_status`; the phonetics columns are drafts until Mahnoor sets `phonetics_status=verified`) and Mahnoor's recording sheet (phrase per clip). Clips were recorded in RANDOM order, so **local Whisper is the main labelling signal and Mahnoor's review is the final word.** Build on the existing `src/preprocessing/label_clips.py` (Whisper + fuzzy match + one-phrase-per-speaker Hungarian assignment + HTML review page). Its `norm_ur()` strips ھ and other marks: use it ONLY as matching tolerance, NEVER as the text normalisation for encodings (step 6), or aspiration would be erased. The assignment must allow takes > 1 and retakes (flag, do not force a distinct phrase).
Naming convention: `data/dataset/S{nn}/P{nn}/S{nn}_P{nn}_T{n}.mp4` (= `label_name`, Section 6).
1. **Speakers:** assign S01, S02, ... to sessions in time order; show one frame per session; Mahnoor confirms which sessions are the same person. Wait.
2. **Whisper labels, locally:** transcribe each clip with faster-whisper **large-v3** (approved by Mahnoor for local download), language="ur"; nothing online. Save transcripts to `data/interim/transcripts/`. Fuzzy-match against every recorded phrase (Urdu and Roman); within a speaker, prefer distinct phrases (the assignment constraint) but flag where it overrides the best match. Detect retakes, extras, silent or unclear clips. Write `data/manifests/labels_draft.csv`: original_filename, sha256, clip_id, session, speaker_id, phrase_id, take, label_name, source_type, whisper_text, score, margin, confidence, notes. Copy nothing yet.
3. **Report + review:** per speaker a phrases x takes count table; every low-confidence clip; clips where the assignment overrode Whisper; missing and duplicated phrases per speaker. Mahnoor checks it against the recording sheet (review page / Stage 10 review app). Wait for approval and corrections.
4. **After approval:** COPY (not move) into `data/dataset/`, write final `data/metadata/labels.csv` (committed; columns file, sha256, clip_id, speaker, phrase_id, take, label_source), verify sha256 of every copy, no duplicate label_name, counts match.
5. Create `data/metadata/speakers.csv` (speaker_id, gender, facial_hair, glasses, notes) with attributes empty for Mahnoor.
6. **Text and encodings:** Urdu normalisation (NFC; strip bidi/zero-width marks; Arabic Yeh U+064A -> Farsi Yeh U+06CC, Arabic Kaf U+0643 -> Keheh U+06A9, Arabic Heh U+0647 -> Heh Goal U+06C1 where appropriate; verify Unicode names; diacritics handled per config); print what changed. Build `class_id`, `word_ids`, `char_ids`, `phoneme_ids` (from hand-written `data/metadata/lexicon.csv`) and vocab files with blank/pad, saved with a content hash.
7. **CTC feasibility check:** for every phrase, minimum CTC input length (label length + blanks between repeated symbols) vs frames after the model's downsample factor (config). Fail loudly if infeasible. (A prior Urdu LipNet paper's CTC loss would not compute; this prevents that.)

### Stage 4. Landmarks (cached, expensive)
- Follow Section 4 (decoding + two-pass face finding).
- Cache per clip `data/interim/landmarks/<clip_id>.npz`: `landmarks [T,478,3]`, `detected [T]`, `detector [T]`, `head_pose [T,4,4]`, `blendshapes [T,52]` (if available), metadata (fps, size, versions, model-file sha256, config hash, git commit).
- Landmark index hints (VERIFY against the installed mesh map): mouth corners outer 61/291, inner 78/308; inner lip centre 13/14; outer lip centre 0/17; eye outer corners 33/263; nose tip 1.
- Output: contact sheet with landmarks drawn (12 clips x 4 frames, include beards, glasses, WhatsApp and other_phone clips) in `reports/landmarks/`, viewed; detection-rate distribution; runtime per clip.

### Stage 5. Align, crop, views, trim (recomputed from cached landmarks)
- Follow Section 4 (geometry, resolution). Fill gaps <= `max_gap_frames`; longer gaps flagged.
- Crop window size chosen from data (percentile of mouth extent + margin), justified, confirmed visually (lips, jaw, cheeks always inside).
- Views (each a config entry; adding a view = config change + re-run of this stage only):
  - `mouth`: 112x112 RGB uint8 (training random-crops 96/88).
  - `face`: 224x224 RGB uint8.
  - `mouth_pretrained`: crop that EXACTLY matches the preprocessing of the public pretrained lip-reading model we choose (likely auto-AVSR / LRS3-style: 25 fps, mean-face landmark alignment, 96x96 mouth crop, grayscale at load). Read that repo's preprocessing code and replicate it; document the source in DECISIONS.md. Without an exact match, pretrained weights perform badly. **Before starting Stage 5, check the licences of the auto-AVSR code AND of its pretrained weights (and of the LRS3-trained checkpoints, whose data licence may restrict use), record them in DECISIONS.md, and tell Mahnoor if anything restricts an FYP / demo use.**
  - `landmarks`: normalised lip-contour coordinates, inner/outer aperture, mouth width, mouth blendshapes, `[T,F] float32`.
- Occlusion flag per frame (low landmark confidence near the mouth or abrupt lip-shape change).
- Non-destructive trim: `start_frame`, `end_frame`, `trim_source` (both/visual/audio/full_fallback) from lip aperture + audio speech segment, padded by `trim_pad_s`. Views always store the full clip.
- Report median frame-to-frame crop-centre jitter before/after smoothing for both smoothers; pick by measurement.
- Output: `data/processed/<dataset_version>/views/<view>/<clip_id>.npy`, `data/manifests/manifest_views.parquet`, contact sheet (12 clips x 8 mouth frames) in `reports/views/`, viewed; wait for Mahnoor's OK before the full run.

### Stage 6. Quality control (flag, never delete)
- Metrics: detection rate, longest gap, head pose, `effective_mouth_px`, sharpness, brightness, exposure clipping, occluded fraction, aperture range (mouth never moves?), duration, speech duration, audio clipping, audio-visual lag.
- FIRST show distributions and percentile-based threshold proposals; apply only after Mahnoor approves.
- Outputs: `data/manifests/qc.parquet` (status pass/warn/fail + reasons + quality_score), `reports/qc/qc_report.html`, galleries of 24 worst clips per metric in `reports/qc/` (viewed).

### Stage 7. Splits (speaker-disjoint)
- (a) main train/val/test by speaker, stratified by gender and facial hair, seeded, frozen after approval; (b) speaker-grouped K-fold + leave-one-speaker-out option; (c) novel-phrase split from the `split=withheld` rows of `data/metadata/phrases.csv` (currently P04, P18, P30; there is no `novel_phrases.yaml`): withheld phrases never appear in training, all their words must appear in training phrases; only meaningful for word/char/phoneme models; (d) `debug` split (2 speakers x 5 phrases); (e) source policy: WhatsApp out of val/test, QC-fail out of training (both configurable; other_phone treated like pixel unless Stage 1 shows otherwise).
- Generated split files go to `data/manifests/splits/`; once Mahnoor approves, the frozen version is copied to `data/metadata/splits/<name>_v<n>.csv` (committed, never regenerated silently).
- pytest leakage tests: no speaker in two partitions, no sha256 duplicate across partitions, `min_train_reps` per phrase. Print balance tables. Do not freeze without approval.

### Stage 8. Dataset and DataLoader (ML-ready)
- `preprocessing.dataset.RamzDataset(split, fold, view, label_mode, transform, trim=True)`, `label_mode in {class, ctc_char, ctc_word, ctc_phoneme}`; returns `video [T,C,H,W]`, `length`, `label`, `label_text`, `clip_id`, `speaker_id`, `phrase_id`, `source_type`. `collate_pad`; optional fixed-length temporal resampling.
- Memory-mapped `.npy`, `num_workers>0`, deterministic. Normalisation stats from TRAIN partition only, saved with a hash.
- Train-only augmentation (each configurable): random crop, horizontal flip, time masking, speed +/-10%, brightness/contrast; **degradation augmentation**: downscale-then-upscale (low resolution), H.264/JPEG artifacts (WhatsApp-like), blur, noise, gamma, frame drop/duplicate, small rotation/scale/shift. Eval: centre crop only.
- `scripts/viz_batch.py` (images viewed). `scripts/overfit_smoke_test.py`: tiny 3D-CNN overfits 16 clips (proves data+labels+loader are correct; not a results model).
- Robustness test sets: build degraded copies of the TEST partition at fixed levels (480p, 360p, 240p, heavy compression, dark), cached with a hash. WhatsApp clips are a natural real-world degraded test set.

### Stage 9. Any-video preprocessing path (for the demo)
- **Demo refactor:** `src/demo/backend/predictors.py` (`ModelPredictor`, `rejection_from_reasons`) and the duration/extension limits in `server.py` are switched from `ingest.process()` / `ingest.CONFIG` to `prepare()` / `preprocess_video()` and `configs/pipeline.yaml`. Keep the API contract and `tests/test_demo_api.py` green; map the new `quality_reasons` to the existing API error codes.
- `preprocessing.infer.prepare(path, config) -> list[Segment]`: runs `preprocess_video()`, then **utterance segmentation** from lip activity (plus audio VAD if present) with min/max length and padding in config, so a long or messy video yields one segment per spoken phrase.
- Each segment carries its views, quality flags and an actionable message if unusable (`face too small, move closer`, `face turned away`, `mouth covered`, `too dark`).
- Build a "messy video" test set from test speakers (concatenated phrases with pauses, rotated, low-res, VFR, compressed, dark, silence before/after); test that segmentation finds the right number of utterances and bad inputs give messages, not crashes.
- The model-dependent part (prediction, calibrated confidence, "not recognised" rejection) is built after training; see Section 9.

### Stage 10. Hardening and tools
- **Golden set:** ~20 hand-verified clips with stored reference outputs; pytest fails on unintended changes.
- **Review tool:** local Streamlit app `scripts/review_app.py` (mouth crop, label, QC flags, transcript; buttons to correct label or mark bad). Edits go to `data/metadata/label_corrections.csv` (committed), applied on rebuild.
- **Dataset versioning:** `dataset_version` + hash of (raw sha256 list, `data/metadata/labels.csv`, `data/metadata/phrases.csv`, config); `docs/DATA_CHANGELOG.md`.
- **Privacy-safe export:** `scripts/export_mouth_only.py` (mouth views + landmarks view + labels; no full faces, no audio).
- `README.md`, `scripts/run_all.py` (idempotent), pinned dependencies, `pytest -q` green, `docs/DECISIONS.md`, `docs/DATASHEET.md` (collection, consent, composition, preprocessing, QC outcomes, limitations). Tag `v0.1.0-data-pipeline`.

**Recommended order:** Stage 0 -> 1 -> 2 -> 3 -> quick end-to-end slice (Stages 4-8 on 2-3 labelled speakers, roughly, to catch problems early) -> Stages 4-8 properly on all data -> 9 -> 10.

---

## 8. Config defaults (starting points; tune on real data, record changes in DECISIONS.md)
| key | default | note |
|---|---|---|
| seed | 1337 | |
| target_fps | 25 | matches public pretrained lip-reading models |
| landmarks.max_gap_frames | 5 | longer gaps flagged |
| smoothing | savgol(7,2) vs one_euro | choose by jitter metric |
| views.mouth | 112x112 RGB | train crop 96/88 |
| views.face | 224x224 RGB | |
| views.mouth_pretrained | match chosen pretrained model | |
| quality.min_mouth_px | 40 | set from data |
| quality.max_yaw_deg | 30 | set from data |
| trim_pad_s | 0.25 | |
| session_gap_s | 120 | same as existing ingest.py; set from gap distribution |
| whisper.model | large-v3 | faster-whisper, local only, language="ur" |
| splits.min_train_reps | 3 | |
| ctc.downsample_factor | 1 | set to real model stride later |

---

## 9. Later (after training; do not build now)
**LLM lip-reading baseline (supervisor's request): ON HOLD** until Mahnoor confirms that every speaker consented to their video being sent to an external service. Until then, no video, frame or audio goes to GPT, Llama APIs or any other online service. A locally run open model would not need that consent check, but still ask first.

Prediction on segments, top-k with calibrated confidence (temperature scaling on validation speakers), "not recognised" rejection threshold chosen for a target false-accept rate, demo UI. Models: phrase classifier, phoneme CTC with visual-only / grammar-constrained / LM-assisted decoding, pretrained encoder fine-tuning. Evaluation: speaker-disjoint K-fold mean +/- std; phrase accuracy, WER/CER/PER; per-contrast, per-speaker, beard vs no beard, phone vs WhatsApp; phoneme confusion matrix; robustness curves; McNemar tests between systems.

---

## 10. Environment (Stage 0, 2026-11-12; `ramz env` prints the live values)
- OS / CPU / RAM: Windows 11 Pro 10.0.22621; Intel i7-13700 (16 cores / 24 threads); 31.7 GB RAM.
- Python: 3.12.10 in `.venv/` (Python 3.14 also installed system-wide; NOT used). Package installed editable: `pip install -e ".[dev,demo]"`, console script `ramz`.
- ffmpeg / ffprobe: 9.0.2-full_build (www.gyan.dev), installed with `winget install Gyan.FFmpeg` into `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\ffmpeg-9.0.2-full_build\bin`. On PATH after the VS Code restart (verified 2026-11-12). `preprocessing.tools.find_tool` also finds it in that folder if PATH is ever stale.
- GPU: NVIDIA RTX A4000, 16 GB, driver 596.71 (CUDA 13.2 driver). Also Intel UHD 770 (not used).
- Free disk: ~148 GB on C:. Raw videos: 1.4 GB.
- Key packages (exact list in `requirements.lock.txt`): numpy 1.26.4, scipy 1.17.1, opencv-contrib-python 4.11.0.86, mediapipe 0.10.21, pandas 3.0.6, pyarrow 21.0.0 (22+ needs numpy 2; D003), PyYAML 6.0.3, tqdm 4.70.1, pytest 9.2.0, fastapi 0.162.5, httpx 0.28.1.
- Deferred: faster-whisper (Stage 3, CPU int8, large-v3 approved), torch with CUDA (Stage 8, needs approval for the >1 GB download), Node.js LTS (Stage 9, demo frontend build), streamlit (Stage 10).
- Tests: `python -m pytest -q` -> 49 passed (29 existing + 20 Stage 0). Without ffprobe on PATH, 8 demo tests skip.

---

## 11. Decision log and communication
- `docs/DECISIONS.md`: for every non-obvious choice: Decision / Why / Alternatives / Effect on results / a short plain-words answer Mahnoor can say to an evaluator.
- If a choice differs from the report or proposal, add a line "Report impact: <what to change in the report>".
- Mahnoor wants in-depth, plain-language explanations with the technical detail, and honesty about problems. Proactively suggest better techniques, marked as suggestions.
- End of every stage: short summary of what was built, what you saw in the data, what surprised you, what you need from her.

## 12. Open questions (ask Mahnoor; never guess)
1. Verify the DRAFT `minimal_pair_group` / `target_contrast` columns in `data/metadata/phrases.csv` (keep `phonetics_status=draft` until Mahnoor verifies). Confirmed so far: "light" has retroflex T; mujhe's jh is tagged aspiration (breathy-voiced aspirate). The recorded set has no uvular/velar contrast at all (no ق word) and no true minimal pair for aspiration, retroflex/dental or nasalization. **Decision (2026-11-12):** continue with the current phrases and videos; new minimal-pair phrases (aspiration, retroflex vs dental, uvular vs velar, nasalization, plus `light chalao` / `pankha jalao`) will be added for the NEXT recordings. **The pipeline must accept new rows in `phrases.csv` without code changes** (never hard-code phrase IDs, counts or vocab; derive everything from the CSV).
2. The recording sheet (phrase per clip) and takes per phrase.
3. Speaker attributes (gender, facial hair, glasses).
4. Whether WhatsApp clips may be used for evaluation (and whether originals can be obtained).
5. Consent forms for every speaker (also gates the LLM baseline, Section 9). **Two speakers appear to be minors (REPORT.md 7.5): confirm parent/guardian consent or set their clips aside.**
6. Final dataset size / repetitions target.
7. Where the 4 missing pilot clips went (labelled 2026-11-08, not in `data/raw/Ramz-videos/`). Mahnoor is looking; NOT blocking.
8. From Stage 1 (REPORT.md 7.6): identity confirmations (1556 = 1318? other_phone 11-04 = 11-09?), whether the WhatsApp clips are re-recordings and whether originals exist, whether more files exist (nobody has 30 phrases), and whether the long recordings can be re-recorded one phrase per clip.

## 13. Status log (newest at bottom; short entries)
- 2026-11-08 (before this spec): first pipeline built and merged (PRs #2, #3): `src/preprocessing/ingest.py` (standardise to 25 fps re-encoded mp4, MediaPipe Tasks landmarks, eye-aligned 96x96 gray mouth crop, quality gate, `data/metadata/manifest.csv`), `label_clips.py` (faster-whisper small + Hungarian assignment + HTML review page), `check_phrases.py`, `play_crops.py`, `tests/test_ingest.py`. `phrases.csv` (40 recorded + 27 grammar-only) and `src/decoding/grammar.py` (report Table 5.2) committed. 6 pilot clips (S01/S02 x P28-P30) labelled by Whisper (all score 1.0), confirmed and processed: all status OK, warning SHORT_LEAD_IN.
- 2026-11-12 (earlier): demo merged (PR #4): `src/demo/` FastAPI backend (mock predictor, real one not connected) + React/Vite frontend, `tests/test_demo_api.py`.
- 2026-11-12: Spec adapted to the existing repo (layout, paths, IDs, random recording order, Whisper large-v3 as main labelling signal, novel split = `split=withheld`). Docs moved into `docs/`. `.gitignore` hardened (reports/, data/interim|dataset|manifests/, images, parquet). Draft phonetics columns added to `phrases.csv`. Found: 141 raw files (131 pixel, 4 whatsapp, 6 other_phone); 4 of the 6 pilot clips are not in the raw folder; `data/processed/` is empty locally; venv has mediapipe/opencv/numpy/scipy only (no pytest, pandas, faster-whisper, torch, fastapi). Audit approved: replace ingest.py (Stages 1/2/4-6, keep it working until Stage 9), keep+improve label_clips.py (Stage 3), keep check_phrases.py, grammar.py, demo, tests; improve play_crops.py (Stage 5). Legacy CSVs go to `data/metadata/legacy/` (never deleted). 4 missing pilot clips: Mahnoor is looking, not blocking. Next: Stage 0.
- 2026-11-12: **Stage 0 done.** ffmpeg 9.0.2 installed (winget). Installed pytest, pandas 3.0.6, pyarrow 21.0.0 (pinned: 22+ needs numpy 2), PyYAML, tqdm, fastapi/uvicorn/python-multipart/httpx. Added `pyproject.toml` (package `preprocessing` + `decoding`, script `ramz`, extras dev/demo/labels/ml/review), `requirements.lock.txt`, `configs/pipeline.yaml`, `src/preprocessing/{cli,config,runinfo,failures,runner,tools}.py`, `tests/test_stage0.py` (20 tests), `docs/DECISIONS.md` (D001-D008), README setup. `ramz env` works (141 raw videos found); every other stage is a stub that exits 2. 49/49 tests pass. Pending: re-check ffmpeg on PATH after the VS Code restart. Next: Stage 1 (wait for Mahnoor's go).
- 2026-11-12: Added `AGENTS.md` (pointer for other coding agents: read CLAUDE.md first, same hard rules). **Where we are:** Stage 0 complete and pushed (`d34e69c`); no Stage 1 code exists yet. **Next step:** (1) after the VS Code restart, run `ffmpeg -version` and `ffprobe -version` in a fresh terminal and `python -m pytest -q` (expect 49 passed, 0 skipped); (2) wait for Mahnoor's go, then Stage 1 (inspect + ingest) per Section 7, pilot with `ramz ingest --limit 5` first. Open: phonetics verification, recording sheet, speaker attributes, 4 missing pilot clips (not blocking).
- 2026-11-12: After the VS Code restart: ffmpeg/ffprobe 9.0.2 found on PATH; `pytest -q` 49 passed, 0 skipped. Stage 0 fully verified. **Next step:** Stage 1 (inspect + ingest) on Mahnoor's go, pilot `ramz ingest --limit 5` first.
- 2026-11-12: **Stage 1 done.** `ramz ingest` (`inventory.py`, `inspection_report.py`; inventory at `data/interim/inventory.parquet|.csv` as Mahnoor asked). Pilot (5) approved, full run 141/141 ok in 44 s with 8 workers, 0 failures. All 21 sheets viewed; notes + recommendations in `reports/inspection/notes.md` -> REPORT.md section 7. Key findings: only 2 long recordings (not 6); ~12-13 people, nobody has 30 phrases; sessions != speakers; women only on the other phone; WhatsApp = same person as end of 0619/0629; 2 apparent minors; sharpness metric confounded with facial hair. Fix: duplicates are inspected once. Tests 87/87 (49 old + 38 new). Stage 2b (non-destructive segmentation of long recordings) planned in Section 7. **Next:** wait for Mahnoor (answers in Open questions 5 and 8), then Stage 2.
