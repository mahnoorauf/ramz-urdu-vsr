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
- Ramz: silent, front-facing video of a speaker -> predicted Urdu phrase from a closed vocabulary (a 30-phrase recording sheet exists).
- Audio is recorded but is NEVER a model input. It may be used for QC, trimming and label verification.
- Evaluation must be speaker-independent (speakers in the test set never appear in training).
- Research question: Urdu has sound contrasts that are hard to see on the lips (aspiration, retroflex vs dental, uvular vs velar, nasalization). Does this make lip reading harder, and can language context recover them? So phrase metadata carries minimal-pair groups and target contrasts; never drop them.
- Planned models (later): (A) closed-set phrase classifier, (B) phoneme-level CTC model with grammar-constrained and LM-assisted decoding, (C) pretrained lip-reading encoder fine-tuned on our data. The data layer must serve all of them.
- Data: videos from ~20 speakers (collection ongoing), currently all in `data/raw/`. Never hard-code counts.
- Owner: Mahnoor Rauf. Repo: github.com/mahnoorauf/ramz-urdu-vsr (private).

---

## 3. Hard rules (never break)
1. `data/raw/` is READ-ONLY. Never modify, rename, move or delete raw videos. Never delete any data without asking.
2. **Never guess labels.** Speaker, phrase and repetition come from Mahnoor's recording sheet and her approval. You may DRAFT labels from session order and verify them with audio, but nothing is final until she approves.
3. **Splits are by speaker, always.** Never split clips randomly. A speaker is in exactly one partition per split/fold.
4. **Privacy.** Videos, frames, crops, contact sheets and audio show or identify real people. They live only in gitignored folders (`data/`, `reports/`, `.cache/`). Never commit them. Never send video, frames or audio to any online service or API. Everything (including Whisper) runs locally. Anonymous IDs only (`S01`...), never names.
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
- ONE public function `ramz.preprocess.preprocess_video(path, config) -> (views, metadata, quality)` is used by the dataset build AND the demo. Nothing else reimplements preprocessing.

---

## 5. Known data facts (from Drive metadata on 2026-11-12; verify in Stage 1)
- All videos are in `data/raw/` (flat folder, no labels in filenames). Count them yourself.
- Two filename patterns:
  - `PXL_YYYYMMDD_HHMMSSmmm.TS.mp4`: Pixel phone originals, ~4-10 MB, the majority.
  - `VID-YYYYMMDD-WAnnnn.mp4`: WhatsApp-forwarded, ~0.6-0.9 MB, probably recompressed and lower resolution. Mark `source_type=whatsapp`; keep out of val/test by default.
- Capture dates in filenames: 2026-11-05, 2026-11-09, 2026-11-10.
- Consecutive PXL timestamps are ~4-5 s apart, so probably one utterance per file (verify).
- fps, resolution, rotation, VFR, audio: unknown until probed. Do not assume.
- Human-subject videos: consent/ethics applies.

---

## 6. Repo layout
```
ramz-urdu-vsr/
  CLAUDE.md  README.md  .gitignore  .env (gitignored)  pyproject.toml
  configs/
    pipeline.yaml       # all parameters
    phrases.csv         # from Mahnoor's recording sheet
    lexicon.csv         # word -> phonemes, hand-written by the team
    speakers.csv        # anonymous IDs + attributes
    novel_phrases.yaml  # phrases held out for the novel-combination test
  src/ramz/
    ingest/ audio/ labels/ vision/ qc/ splits/ data/ preprocess/ utils/ cli.py
  scripts/              # review_app.py, export_mouth_only.py, run_all.py, smoke tests
  tests/                # incl. golden set tests
  docs/  PLAYBOOK.md PROJECT_CONTEXT.md DECISIONS.md DATASHEET.md DATA_CHANGELOG.md
  data/      (gitignored)
    raw/                     # read-only originals
    dataset/S01/P01/S01_P01_R01.mp4   # labelled COPIES (Stage 3)
    interim/audio/ interim/landmarks/ interim/transcripts/
    processed/<dataset_version>/views/<view>/<clip_id>.npy
    manifests/               # *.parquet, labels.csv, failures.csv, splits/
  reports/   (gitignored)    # inspection, contact sheets, QC
```

---

## 7. Stages
Each stage: spec, outputs, done-when. Every stage ends with: tests pass, report written, images viewed, failures logged, DECISIONS.md updated, Status log updated, commit.

### Stage 0. Setup
Audit the machine (OS, CPU/RAM, Python, ffmpeg/ffprobe, GPU, disk, installed packages). Create the layout, `.gitignore` (data/, reports/, .cache/, .env, *.npy, *.npz, *.mp4, *.wav), pinned dependencies, `configs/pipeline.yaml`, CLI skeleton, pytest. Fill Section 10 (Environment).

### Stage 1. Inspect and ingest (no labels needed)
- For every file: sha256, `clip_id` (first 12 hex of sha256), filename, `source_type` (pixel/whatsapp/other), capture time from filename, size, and probe fields: duration, frame count, average and nominal fps, `is_vfr`, stored and displayed width/height, rotation, sample aspect ratio, codec, pix_fmt, bitrate, interlacing, audio present, audio sample rate/channels. Mark duplicates (`duplicate_of`), never drop.
- **Look at the videos:** extract 3 frames (10/50/90%) per clip with rotation applied; contact sheets grouped by capture session; open EVERY sheet with Read. Per session describe: one person throughout?, face visible and frontal?, distance, lighting, blur, mouth visible (beard, hand, hair, mask), orientation, background, anything odd.
- Quick per-clip measures: sharpness (variance of Laplacian), brightness, face found, face size in px, rough head turn.
- Outputs: `data/manifests/manifest_raw.parquet`, `reports/inspection/inventory.csv`, `reports/inspection/sheets/*.png`, `reports/inspection/REPORT.md` with: totals, formats by source, per-session table, problem clips with reasons, and concrete recommendations (what to keep, re-record, ask the uploader for, and what to add to the team's recording guide).
- Done when: row count == file count, every sheet viewed, report written, tests pass (filename parsing, VFR detection on tiny synthetic ffmpeg clips).

### Stage 2. Audio and sessions (no labels needed)
- Extract 16 kHz mono wav per clip to `data/interim/audio/`.
- Energy-based speech/no-speech: `speech_start_s`, `speech_end_s`, `speech_present`.
- Group clips into sessions by capture-time gaps (look at the gap distribution, then set `session_gap_s`). WhatsApp clips grouped per date.
- Compare session sizes with 30 x N (30-phrase sheet). List sessions that do not fit.
- Outputs: `manifest_audio.parquet`, session size table, one contact sheet per session (viewed).

### Stage 3. Labelling (needs Mahnoor's inputs)
Inputs from Mahnoor: `configs/phrases.csv` (phrase_id P01-P30 in sheet order, urdu_text, roman_text, words, minimal_pair_group, target_contrast, notes) and the recording order (e.g. whole sheet once in order; whole sheet twice; each phrase N times in a row).
Naming convention: `data/dataset/S{nn}/P{nn}/S{nn}_P{nn}_R{nn}.mp4` (zero-padded, full ID in filename too).
1. **Speakers:** assign S01, S02, ... to sessions in time order; show one frame per session; Mahnoor confirms which sessions are the same person. Wait.
2. **Draft labels** from recording order -> `data/manifests/labels_draft.csv`: original_filename, sha256, clip_id, session, speaker_id, phrase_id, repetition, new_name, source_type, confidence, notes. Copy nothing yet.
3. **Verify with audio, locally:** transcribe each clip with local Whisper (faster-whisper or openai-whisper, language="ur"; nothing online). Fuzzy-match against expected phrase (Urdu and Roman). Detect skips, retakes, extras, order shifts. Mark mismatches `confidence=low` with transcript in notes; propose corrections where evidence is clear. Save transcripts to `data/interim/transcripts/`.
4. **Report:** per speaker a phrases x repetitions count table; every low-confidence/mismatched clip; retakes; missing phrases. Wait for approval and corrections.
5. **After approval:** COPY (not move) into `data/dataset/`, write final `data/manifests/labels.csv`, verify sha256 of every copy, no duplicate new_name, counts match.
6. Create `configs/speakers.csv` (speaker_id, gender, facial_hair, glasses, notes) with attributes empty for Mahnoor.
7. **Text and encodings:** Urdu normalisation (NFC; strip bidi/zero-width marks; Arabic Yeh U+064A -> Farsi Yeh U+06CC, Arabic Kaf U+0643 -> Keheh U+06A9, Arabic Heh U+0647 -> Heh Goal U+06C1 where appropriate; verify Unicode names; diacritics handled per config); print what changed. Build `class_id`, `word_ids`, `char_ids`, `phoneme_ids` (from hand-written `configs/lexicon.csv`) and vocab files with blank/pad, saved with a content hash.
8. **CTC feasibility check:** for every phrase, minimum CTC input length (label length + blanks between repeated symbols) vs frames after the model's downsample factor (config). Fail loudly if infeasible. (A prior Urdu LipNet paper's CTC loss would not compute; this prevents that.)

### Stage 4. Landmarks (cached, expensive)
- Follow Section 4 (decoding + two-pass face finding).
- Cache per clip `data/interim/landmarks/<clip_id>.npz`: `landmarks [T,478,3]`, `detected [T]`, `detector [T]`, `head_pose [T,4,4]`, `blendshapes [T,52]` (if available), metadata (fps, size, versions, model-file sha256, config hash, git commit).
- Landmark index hints (VERIFY against the installed mesh map): mouth corners outer 61/291, inner 78/308; inner lip centre 13/14; outer lip centre 0/17; eye outer corners 33/263; nose tip 1.
- Output: contact sheet with landmarks drawn (12 clips x 4 frames, include beards, glasses, WhatsApp clips), viewed; detection-rate distribution; runtime per clip.

### Stage 5. Align, crop, views, trim (recomputed from cached landmarks)
- Follow Section 4 (geometry, resolution). Fill gaps <= `max_gap_frames`; longer gaps flagged.
- Crop window size chosen from data (percentile of mouth extent + margin), justified, confirmed visually (lips, jaw, cheeks always inside).
- Views (each a config entry; adding a view = config change + re-run of this stage only):
  - `mouth`: 112x112 RGB uint8 (training random-crops 96/88).
  - `face`: 224x224 RGB uint8.
  - `mouth_pretrained`: crop that EXACTLY matches the preprocessing of the public pretrained lip-reading model we choose (likely auto-AVSR / LRS3-style: 25 fps, mean-face landmark alignment, 96x96 mouth crop, grayscale at load). Read that repo's preprocessing code and replicate it; document the source in DECISIONS.md. Without an exact match, pretrained weights perform badly.
  - `landmarks`: normalised lip-contour coordinates, inner/outer aperture, mouth width, mouth blendshapes, `[T,F] float32`.
- Occlusion flag per frame (low landmark confidence near the mouth or abrupt lip-shape change).
- Non-destructive trim: `start_frame`, `end_frame`, `trim_source` (both/visual/audio/full_fallback) from lip aperture + audio speech segment, padded by `trim_pad_s`. Views always store the full clip.
- Report median frame-to-frame crop-centre jitter before/after smoothing for both smoothers; pick by measurement.
- Output: `data/processed/<dataset_version>/views/...`, `manifest_views.parquet`, contact sheet (12 clips x 8 mouth frames) viewed; wait for Mahnoor's OK before the full run.

### Stage 6. Quality control (flag, never delete)
- Metrics: detection rate, longest gap, head pose, `effective_mouth_px`, sharpness, brightness, exposure clipping, occluded fraction, aperture range (mouth never moves?), duration, speech duration, audio clipping, audio-visual lag.
- FIRST show distributions and percentile-based threshold proposals; apply only after Mahnoor approves.
- Outputs: `qc.parquet` (status pass/warn/fail + reasons + quality_score), `reports/qc_report.html`, galleries of 24 worst clips per metric (viewed).

### Stage 7. Splits (speaker-disjoint)
- (a) main train/val/test by speaker, stratified by gender and facial hair, seeded, frozen after approval; (b) speaker-grouped K-fold + leave-one-speaker-out option; (c) novel-phrase split from `configs/novel_phrases.yaml` (all words must appear in training phrases; only meaningful for word/char/phoneme models); (d) `debug` split (2 speakers x 5 phrases); (e) source policy: WhatsApp out of val/test, QC-fail out of training (both configurable).
- pytest leakage tests: no speaker in two partitions, no sha256 duplicate across partitions, `min_train_reps` per phrase. Print balance tables. Do not freeze without approval.

### Stage 8. Dataset and DataLoader (ML-ready)
- `ramz.data.RamzDataset(split, fold, view, label_mode, transform, trim=True)`, `label_mode in {class, ctc_char, ctc_word, ctc_phoneme}`; returns `video [T,C,H,W]`, `length`, `label`, `label_text`, `clip_id`, `speaker_id`, `phrase_id`, `source_type`. `collate_pad`; optional fixed-length temporal resampling.
- Memory-mapped `.npy`, `num_workers>0`, deterministic. Normalisation stats from TRAIN partition only, saved with a hash.
- Train-only augmentation (each configurable): random crop, horizontal flip, time masking, speed +/-10%, brightness/contrast; **degradation augmentation**: downscale-then-upscale (low resolution), H.264/JPEG artifacts (WhatsApp-like), blur, noise, gamma, frame drop/duplicate, small rotation/scale/shift. Eval: centre crop only.
- `scripts/viz_batch.py` (images viewed). `scripts/overfit_smoke_test.py`: tiny 3D-CNN overfits 16 clips (proves data+labels+loader are correct; not a results model).
- Robustness test sets: build degraded copies of the TEST partition at fixed levels (480p, 360p, 240p, heavy compression, dark), cached with a hash. WhatsApp clips are a natural real-world degraded test set.

### Stage 9. Any-video preprocessing path (for the demo)
- `ramz.infer.prepare(path, config) -> list[Segment]`: runs `preprocess_video()`, then **utterance segmentation** from lip activity (plus audio VAD if present) with min/max length and padding in config, so a long or messy video yields one segment per spoken phrase.
- Each segment carries its views, quality flags and an actionable message if unusable (`face too small, move closer`, `face turned away`, `mouth covered`, `too dark`).
- Build a "messy video" test set from test speakers (concatenated phrases with pauses, rotated, low-res, VFR, compressed, dark, silence before/after); test that segmentation finds the right number of utterances and bad inputs give messages, not crashes.
- The model-dependent part (prediction, calibrated confidence, "not recognised" rejection) is built after training; see Section 9.

### Stage 10. Hardening and tools
- **Golden set:** ~20 hand-verified clips with stored reference outputs; pytest fails on unintended changes.
- **Review tool:** local Streamlit app `scripts/review_app.py` (mouth crop, label, QC flags, transcript; buttons to correct label or mark bad). Edits go to `data/manifests/label_corrections.csv`, applied on rebuild.
- **Dataset versioning:** `dataset_version` + hash of (raw sha256 list, labels.csv, phrases.csv, config); `docs/DATA_CHANGELOG.md`.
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
| session_gap_s | 120 | set from gap distribution |
| splits.min_train_reps | 3 | |
| ctc.downsample_factor | 1 | set to real model stride later |

---

## 9. Later (after training; do not build now)
Prediction on segments, top-k with calibrated confidence (temperature scaling on validation speakers), "not recognised" rejection threshold chosen for a target false-accept rate, demo UI. Models: phrase classifier, phoneme CTC with visual-only / grammar-constrained / LM-assisted decoding, pretrained encoder fine-tuning. Evaluation: speaker-disjoint K-fold mean +/- std; phrase accuracy, WER/CER/PER; per-contrast, per-speaker, beard vs no beard, phone vs WhatsApp; phoneme confusion matrix; robustness curves; McNemar tests between systems.

---

## 10. Environment (fill in Stage 0)
- OS / CPU / RAM: TBD
- Python: TBD
- ffmpeg / ffprobe: TBD
- GPU: TBD
- Free disk: TBD
- Key package versions: TBD

---

## 11. Decision log and communication
- `docs/DECISIONS.md`: for every non-obvious choice: Decision / Why / Alternatives / Effect on results / a short plain-words answer Mahnoor can say to an evaluator.
- If a choice differs from the report or proposal, add a line "Report impact: <what to change in the report>".
- Mahnoor wants in-depth, plain-language explanations with the technical detail, and honesty about problems. Proactively suggest better techniques, marked as suggestions.
- End of every stage: short summary of what was built, what you saw in the data, what surprised you, what you need from her.

## 12. Open questions (ask Mahnoor; never guess)
1. The 30 phrases (Urdu, Roman, minimal-pair groups, target contrasts).
2. Recording order and repetitions per phrase.
3. Speaker attributes (gender, facial hair, glasses).
4. Whether WhatsApp clips may be used for evaluation (and whether originals can be obtained).
5. Consent forms for every speaker.
6. Final dataset size / repetitions target.

## 13. Status log (newest at bottom; short entries)
- 2026-11-12: Handoff written. All videos in data/raw/. Nothing implemented. Next: Stage 0.
