# Ramz (F26-121): Urdu Lip Reading. CLAUDE.md

> You have NO memory between sessions. This file is your memory.
> At the start of EVERY session: read this file fully, then the last 3 entries of the Status log (bottom), then continue.
> Background on the whole FYP (motivation, research question, team, papers): `docs/PROJECT_CONTEXT.md`. Read it in your first session.
> Step-by-step prompts Mahnoor will give you: `docs/PLAYBOOK.md`.
> Last updated: 2026-11-15 (Stage 2 and 2b).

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
1. `data/raw/` (incl. `data/raw/Ramz-videos/` and `data/raw/pilot/`) is READ-ONLY. Never modify, rename, move or delete raw videos. Never delete any data without asking. See also rule 14.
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
12. No destructive git commands without approval. Commit after each finished stage **straight to `main` and push** (Mahnoor, 2026-11-15: no feature branches or PRs unless she asks). Check that the push succeeded.
13. Language: write code, comments, docs, reports and replies in plain English. Mahnoor may write in Roman Urdu / English; answer in English. Never use Hindi (Devanagari) script.
14. **The raw dataset is add-only, and the tracked manifest is the source of truth.** Raw files may be ADDED, never deleted, renamed, replaced or edited (here, on Google Drive or on any other machine). `data/metadata/raw_manifest.csv` (committed; path, sha256, size, source, session, capture time; no media) is the official record of which raw files exist. `ramz ingest` rewrites it from disk, so **any change to the raw files must be visible as a manifest diff in git**: commit it with an explanation, never hide it. Compare another machine's or folder's file set with `ramz compare-manifest <inventory.csv|raw_manifest.csv>` (D015).
15. **Urdu text is never typed or generated freshly.** It always comes from the approved `data/metadata/phrases.csv`, looked up by phrase_id (`preprocessing.urdu.official_urdu`), in labels, review pages, reports, the demo and model targets. Code contains no Urdu literals (letters only as `\uXXXX` escapes; the demo's app name is the one exception, enforced by `tests/test_urdu.py`). Whisper output is a DRAFT: stored in `data/interim/transcripts/` and in columns named `whisper_*`, shown only labelled as a draft, never used as label text. The official text is in the standard form (Urdu letters, not Arabic look-alikes; do-chashmi he kept in aspirates; single spaces; NFC) and its hash is locked in `data/metadata/phrases_urdu.lock.json`: any change to the Urdu text fails the tests until Mahnoor approves it and `ramz phrases --approve --by Mahnoor` updates the lock (D021).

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

## 5. Known data facts (Stage 1 on Machine 2, 2026-11-15; `reports/inspection/REPORT.md`)
- **The exact raw file set is `data/metadata/raw_manifest.csv` (committed, rule 14).** Today: **147 files** = 141 in `data/raw/Ramz-videos/` (the Google Drive folder, downloaded 2026-11-15) + 6 in `data/raw/pilot/` (the original 2026-11-08 pilot clips, source `pilot`, D014; 2 of them are byte copies of Drive files). Flat folders, no labels in filenames. Collection is ongoing, so always count them; never hard-code.
- **The Drive set is NOT the set the lab PC inspected on 2026-11-12.** Both have 141 files, but by source pixel 130 / whatsapp 6 / other_phone 5 here vs 131 / 4 / 6 on the lab (**pixel -1, whatsapp +2, other_phone -1**), and by capture date 1 / 16 / 29 / 50 / 45 here vs 1 / 19 / 27 / 51 / 43 (11-04 / 05 / 06 / 09 / 10: **-3 on 11-05, +2 on 11-06, -1 on 11-09, +2 on 11-10**). Session hints: the lab's `pixel_20261109_1439` (31 clips) splits here into `1439` (16) + `1444` (14) at a 120.04 s gap, so a lab clip between 14:42:25 and 14:44:25 is missing on Drive; the lab's `0613` session suggests `PXL_20261110_061233277` is new on Drive; the 3 people of `0619` are 6 + 16 + 7 here vs 6 + 14 + 8. **The lab PC's `data/interim/inventory.csv` is needed to identify the exact files** (`ramz compare-manifest` on it). Until then, the lab's REPORT.md numbers and person letters do not apply to this data.
- Three filename patterns -> `source_type` (plus `pilot` for `data/raw/pilot/`, whose `name_type` stays `pixel`):
  - `PXL_YYYYMMDD_HHMMSSmmm.TS.mp4` -> `pixel` (130): Pixel originals, HEVC 1920x1080 stored, rotation 270 -> 1080x1920 portrait, ~29.87 fps (12 marginally VFR = an occasional dropped frame), ~20 Mbit/s, 1.7-4.1 s (median 2.7 s).
  - `VID-YYYYMMDD-WAnnnn.mp4` -> `whatsapp` (6): WhatsApp-forwarded, H.264 720x1280, ~1.9 Mbit/s, 32-60 fps (4 VFR). Date only, no time of day. Keep out of val/test by default.
  - `YYYYMMDD_HHMMSS.mp4` -> `other_phone` (5): another phone, H.264 ~28 Mbit/s, 57-59 fps (all VFR). The 2 long files are landscape, the 3 clips of 11-09 portrait.
  - Anything else -> `other`.
- **Long multi-phrase recordings: 2**, segmented in Stage 2b (`reports/segments/REPORT.md`): `20261104_184637.mp4` (A, 79.6 s) = **30 segments, the whole sheet P01-P30 read in order**; `20261105_095957.mp4` (B, 48.7 s, quiet audio) = **17 segments for P16-P30 in order (retakes included); P01-P15 are not in this file**. Labels are proposals until Mahnoor approves them (`data/metadata/segment_labels.csv`). The other 145 files are single phrases.
- **Audio (Stage 2, `reports/sessions/REPORT.md`):** every file has an audio track and speech; no clipping anywhere. Pixel median -21 LUFS / 25 dB SNR; other phone -34 LUFS; WhatsApp 7-11 dB SNR. The 11-10 room (K, L, M) has other people talking in the background: low SNR and Silero marks it as speech, so trims there must rely on the lips. 138/145 clips have < 0.5 s of closed mouth before speaking (median 0.13 s); 33 may be cut at the start, 4 at the end (both detectors agree).
- Face found in 725/725 sample frames (145 distinct files x 5), always 1 face, |yaw| <= 6.7 deg, mouth 102-224 px wide, no exposure problems, audio on every file. No failures.
- **13 visually distinct people (11 if the three women are one person), unconfirmed; letters A-M in REPORT.md 7.2 (NOT the lab's letters)**, 1-19 single clips each: **nobody has the full 30-phrase set as single clips** (person A's long take may hold all 30). Sessions do NOT equal speakers: `pixel_20261110_0619` holds 3 people (6 + 16 + 7, ~90 s apart) and one person spans `0612` + `0619`; `pixel_20261109_1439` / `1444` are two young speakers at the same place. Women appear only on the other phone (gender confounded with device). The 6 WhatsApp clips show the same person (M) as the end of `0619` + `0629`, but they are **separate takes, not copies** (envelope correlation <= 0.68; a WhatsApp-style copy of a Pixel clip scores 0.94). **Consent is confirmed for all speakers and none are minors (Mahnoor, 2026-11-15).**
- The pilot clips belong to the sessions `pixel_20261106_1318` (pilot S01 = person E) and `pixel_20261106_1324` (pilot S02 = person F); 4 of them are not on Drive, so those Drive sessions are incomplete.
- The mouth "sharpness" (variance of Laplacian) is confounded with facial hair / skin texture: smooth beardless skin scores 18-30 while in focus, stubble ~700. 11 of the 15 "blurriest" flags are one smooth-skinned speaker (H). Do not use it raw as a blur threshold (D011).
- **Recording order is random**: each speaker read the phrases in random order; the phrase per clip is noted on the recording sheet. Session order says nothing about the phrase.
- **Landmarks (Stage 4, `docs/STAGE4_LANDMARKS_REPORT.md`):** MediaPipe found the face in 11,574 / 11,574 frames of all 188 clips (all from the full-resolution crop; no gaps, no jumps, no second face); abs(yaw) <= 8.7 deg; mouth width 103-219 px (clip medians). Camera height differs by session (pitch medians -13 to +9 deg). 8 clips flagged: S01/S02 (and S05 once) glance down at the phrase sheet at the start or end of a segment; S07 P12 barely opens his lips. Lips are fully visible and tracked in all of them.
- **Views and trims (Stage 5, `docs/STAGE5_VIEWS_REPORT.md`):** 188/188 clips, trims keep 62% of the frames (median 1.5 s); 140 trims on lips + speech, 48 on lips alone (speech covers > 80% of the clip: the prompt and the repeat merge, or the 11-10 room). Stage 2's 33 "beginning may be cut off" files were the PROMPTER speaking at second 0: no speaker's lips move at any of those clip starts. S01 keeps her mouth open between phrases; in 3 of her segments (P15, P17, P23) up to 1-2 frames of lip onset may lie before the approved segment start. Crop shake: 1.4 px raw -> 0.24 px high-frequency noise after smoothing.
- **QC (Stage 6, approved 2026-11-16, `docs/STAGE6_QC_PROPOSAL.md`):** 178 pass, 10 warn (8 low lip motion: S07 x3, S05 x2, S06, S02, S09 P29; 2 blur: S08 P28, S13 P21 WhatsApp), 0 fail; warns stay in training. Lip motion depends on the phrase (rounded vowels narrow the lips instead of opening them); S07 is the lowest-movement speaker. **S02's long recording refocuses at 34.9 s** (sharper afterwards, same brightness).
- **An off-camera voice reads each phrase aloud before the speaker repeats it** (found in Stage 3: in 99 of 143 whole files the words spoken while the speaker's lips are still match the speaker's phrase). So clips contain frames where the speaker is only LISTENING, and the audio holds the prompter's voice as well as the speaker's. Labels use the whole-clip transcript (the phrase is heard twice, D024); timing must never come from the whole clip or the prompter's speech (Stage 5).
- Human-subject videos: **consent confirmed for every speaker (2026-11-15).** The privacy rules still apply unchanged (hard rule 4): faces, frames and audio never leave this machine.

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
    raw/Ramz-videos/           # read-only originals (Google Drive set)  (ignored)
    raw/pilot/                 # read-only: the 6 original 2026-11-08 pilot clips, source `pilot` (ignored)
    metadata/                  # COMMITTED: small human-approved text only
      raw_manifest.csv         # THE list of raw files (path, sha256, size, source, session, time); rewritten by `ramz ingest` (rule 14)
      phrases.csv              # single source of truth for phrases; split=withheld = novel-phrase test
      labels.csv               # final approved labels (file, sha256, clip_id, speaker, phrase_id, take)
      phrases_urdu.lock.json   # hash of the approved official Urdu text (hard rule 15, `ramz phrases`)
      segment_labels.csv       # Mahnoor's Stage 2b review download, kept exactly as saved
      segment_label_decisions.csv  # that review interpreted per segment: approved / excluded / ask, start trims (D022)
      speakers.csv (+) lexicon.csv (+) label_corrections.csv (+)
      splits/ (+)              # frozen split files, versioned
      legacy/                  # NEVER delete legacy files: when Stage 1 replaces manifest.csv and Stage 3 replaces
                               # labels.csv / labels_auto.csv, git mv them here + a short README.md saying what they were
    dataset/S01/P01/S01_P01_T1.mp4   # labelled COPIES (Stage 3)       (ignored)
    interim/inventory.parquet|.csv  interim/inspection/   # Stage 1 table + cached records/thumbnails (ignored)
    interim/audio/ interim/landmarks/ interim/transcripts/          (ignored)
    interim/segments/          # Stage 2b review clips, lip tracks, review.html (ignored; faces and voices)
    processed/<dataset_version>/views/<view>/<clip_id>.npy          (ignored)
    manifests/                 # generated: manifest_audio, segments, segments_review.csv, clips, labels_draft.csv, failures.csv (ignored)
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
- Implemented: `ramz ingest` (`src/preprocessing/inventory.py`, `inspection_report.py`, `raw_manifest.py`). Reads `paths.raw_dir` plus `paths.raw_extra_dirs` (today `pilot: data/raw/pilot`; every file there gets that source_type). Rewrites the committed `data/metadata/raw_manifest.csv` first and warns when it changed. Duplicates share their clip_id and are inspected once; every file keeps a row (`rel_path` tells copies apart; flags are per file). Visual notes live in `reports/inspection/notes.md` and are merged into REPORT.md on every run. `ramz compare-manifest OTHER.csv` compares file sets by sha256 (missing / extra / renamed).
- Outputs (paths set by Mahnoor): `data/interim/inventory.parquet` + `data/interim/inventory.csv` (one row per raw file, 70 columns; per-clip records + thumbnails cached in `data/interim/inspection/`), `reports/inspection/sheets/*.png`, `reports/inspection/REPORT.md` with: totals, formats by source, per-session table, problem clips with reasons, and concrete recommendations (what to keep, re-record, ask the uploader for, and what to add to the team's recording guide).
- Done when: row count == file count, manifest committed, every sheet viewed, report written, tests pass (filename parsing, VFR detection on tiny synthetic ffmpeg clips, manifest + compare).

### Stage 2. Audio and sessions (no labels needed)
- Implemented: `ramz audio` (`src/preprocessing/audio.py`, `audio_report.py`). Per distinct clip: 16 kHz mono WAV in `data/interim/audio/<clip_id>.wav`, loudness (BS.1770 LUFS), peak/RMS, clipping, noise floor, speech level, SNR, speech regions from Silero (local, D017) with the energy detector kept as `energy_regions`, log-energy envelope `<clip_id>_env.npy`. Quiet/silent/no-track audio is FLAGGED (`audio_flags`), never a failure.
- Energy-based speech/no-speech: `speech_start_s`, `speech_end_s`, `speech_present` (now Silero + energy, D017).
- Group clips into sessions by capture-time gaps (look at the gap distribution, then set `session_gap_s`). pixel and other_phone clips have times; WhatsApp clips grouped per date. Sessions are a helper for identifying speakers, not speaker IDs.
- Compare session sizes with 30 x N (30-phrase sheet). List sessions that do not fit.
- Outputs: `data/manifests/manifest_audio.parquet`, session size table, one contact sheet per session in `reports/sessions/` (viewed).
- Stage 1 showed that no capture-time gap separates speakers (34 s between two people, 250 s inside one person). Report the gap distribution honestly; speakers are confirmed visually in Stage 3 step 1. Also compare the 6 WhatsApp clips with person M's Pixel clips (end of `0619` + `0629`, REPORT.md 7.2) by audio (cross-correlation of speech envelopes) to detect re-recordings of the same utterance.

### Stage 2b. Segment long recordings (after Stage 2, before Stage 3; NON-destructive)
- Input: clips with `duration_s` > `quality.duration_s` max (today: the 2 long other_phone files, about 30 and about 15 phrases from audio bursts + lip movement, REPORT.md 7.3).
- Implemented: `ramz segments` (`src/preprocessing/segments.py`, `segments_report.py`, `whisper_local.py`, `text_match.py`; D019). Utterances from Silero regions (lip movement from MediaPipe leads when SNR < `segments.quiet_snr_db`; Whisper word times only fill gaps), merged across short pauses, split when too long, padded by `trim.pad_s` without overlapping a neighbour. Each utterance is transcribed on its own by local Whisper (D018: `small` draft on Machine 2, `needs_recheck`) and aligned to the sheet order (P01..P30) with a confidence; missing phrases are reported, never invented.
- Output: `data/manifests/segments.parquet` (parent clip_id, segment_id = `<clip_id>_s<nn>`, start_s, end_s, padded_start_s, padded_end_s, speech evidence, confidence, notes) and a contact sheet per long file (first/middle/last frame of every segment), viewed. **No cut files**: the original stays the only video; later stages read segments by time range.
- Also: review clips `data/interim/segments/clips/<segment_id>.mp4` (listening only), review page `data/interim/segments/review.html` (play, fix phrase, approve, download), draft `data/manifests/segments_review.csv`. Mahnoor saves the download as `data/metadata/segment_labels.csv` (committed); re-runs keep approvals by segment clip_id.
- Each segment is a normal clip: its own clip_id (sha256 of parent sha256 + padded range, D019), `parent_clip_id`, start/end time and frames (`start_frame`/`end_frame` at 25 fps, `src_*_frame` in the original's numbering). `data/manifests/clips.parquet` (`preprocessing.segments.load_clips(cfg)`) = every clip later stages process: whole files + segments; segmented parents and duplicates have `use = False`.
- Mahnoor reviews the segment table (count vs her sheet) before Stage 3 labels the segments.

### Stage 3. Labelling (needs Mahnoor's inputs)
Inputs: `data/metadata/phrases.csv` (single source of truth; columns `id, urdu, roman, english, template, split, recorded, word_count, in_30_phrase_script, minimal_pair_group, target_contrast, phonetics_status`; the phonetics columns are drafts until Mahnoor sets `phonetics_status=verified`) and Mahnoor's recording sheet (phrase per clip). Clips were recorded in RANDOM order, so **local Whisper is the main labelling signal and Mahnoor's review is the final word.** Build on the existing `src/preprocessing/label_clips.py` (Whisper + fuzzy match + one-phrase-per-speaker Hungarian assignment + HTML review page). Its `norm_ur()` strips ھ and other marks: use it ONLY as matching tolerance, NEVER as the text normalisation for encodings (step 6), or aspiration would be erased. The assignment must allow takes > 1 and retakes (flag, do not force a distinct phrase).
Naming convention: `data/dataset/S{nn}/P{nn}/S{nn}_P{nn}_T{n}.mp4` (= `label_name`, Section 6).
Implemented (2026-11-15; `src/preprocessing/labels.py`, `labels_pages.py`; D023-D025): `ramz label speakers` (speaker page `data/interim/labels/speakers.html`, suggestions from device + session only; Mahnoor saves `data/metadata/speakers.csv`; re-run prints clips per speaker), `ramz label draft` (whole files only; segments are already reviewed: filename label if any, else the whole-clip Whisper transcript with the speaker's lip-window transcript as a cross-check (revised after the golden set, D024), flags, `data/manifests/labels_draft.parquet`; pages `review.html` and blind `golden.html`), `ramz label finalize` (`data/metadata/labels.csv` + `reports/labels/REPORT.md`: clips per speaker / phrase, phrase x speaker table, phrases with < 3 speakers, golden-set agreement; scores of the rules as used then come from `data/metadata/label_proposals_frozen.csv`, D026), `ramz label encode` (steps 6-7: `data/metadata/encodings/`, `data/metadata/lexicon.csv`, CTC check `data/manifests/ctc_check.csv`, report `docs/STAGE3_ENCODINGS_REPORT.md`; D027). Whole files are matched only against their session's phrase set (`labels.session_phrase_sets`, today all `sheet30` = P01-P30; D026).
1. **Speakers:** assign S01, S02, ... to sessions in time order; show one frame per session; Mahnoor confirms which sessions are the same person. Wait.
2. **Whisper labels, locally:** transcribe each clip with faster-whisper **large-v3** (approved by Mahnoor for local download), language="ur"; nothing online. Save transcripts to `data/interim/transcripts/`. Fuzzy-match against every recorded phrase (Urdu and Roman); within a speaker, prefer distinct phrases (the assignment constraint) but flag where it overrides the best match. Detect retakes, extras, silent or unclear clips. Write `data/manifests/labels_draft.csv`: original_filename, sha256, clip_id, session, speaker_id, phrase_id, take, label_name, source_type, whisper_text, score, margin, confidence, notes. Copy nothing yet.
3. **Report + review:** per speaker a phrases x takes count table; every low-confidence clip; clips where the assignment overrode Whisper; missing and duplicated phrases per speaker. Mahnoor checks it against the recording sheet (review page / Stage 10 review app). Wait for approval and corrections.
4. **After approval:** COPY (not move) into `data/dataset/`, write final `data/metadata/labels.csv` (committed; columns file, sha256, clip_id, speaker, phrase_id, take, label_source), verify sha256 of every copy, no duplicate label_name, counts match.
5. Create `data/metadata/speakers.csv` (speaker_id, gender, facial_hair, glasses, notes) with attributes empty for Mahnoor.
6. **Text and encodings:** Urdu normalisation (`preprocessing.urdu.normalise`, hard rule 15; NFC; strip bidi/zero-width marks; Arabic Yeh U+064A -> Farsi Yeh U+06CC, Arabic Kaf U+0643 -> Keheh U+06A9, Arabic Heh U+0647 -> Heh Goal U+06C1 where appropriate; verify Unicode names; diacritics handled per config); print what changed. Build `class_id`, `word_ids`, `char_ids`, `phoneme_ids` (from hand-written `data/metadata/lexicon.csv`) and vocab files with blank/pad, saved with a content hash.
7. **CTC feasibility check:** for every phrase, minimum CTC input length (label length + blanks between repeated symbols) vs frames after the model's downsample factor (config). Fail loudly if infeasible. (A prior Urdu LipNet paper's CTC loss would not compute; this prevents that.)

### Stage 4. Landmarks (cached, expensive)
- Follow Section 4 (decoding + two-pass face finding).
- Cache per clip `data/interim/landmarks/<clip_id>.npz`: `landmarks [T,478,3]`, `detected [T]`, `detector [T]`, `head_pose [T,4,4]`, `blendshapes [T,52]` (if available), metadata (fps, size, versions, model-file sha256, config hash, git commit).
- Landmark index hints (VERIFY against the installed mesh map): mouth corners outer 61/291, inner 78/308; inner lip centre 13/14; outer lip centre 0/17; eye outer corners 33/263; nose tip 1.
- Output: contact sheet with landmarks drawn (12 clips x 4 frames, include beards, glasses, WhatsApp and other_phone clips) in `reports/landmarks/`, viewed; detection-rate distribution; runtime per clip.
- Implemented (2026-11-15; `src/preprocessing/landmarks.py`, `landmarks_report.py`; D028): `ramz landmarks` (two-pass MediaPipe, no fallback detector: none needed, PyTorch not installed). Outputs: `data/interim/landmarks/<clip_id>.npz` + `.json`, `data/manifests/manifest_landmarks.parquet|.csv` (stats + flags per clip), `reports/landmarks/overlays/<clip_id>.png`, `contact_sheet_p*.png` (16 clips), `REPORT.md` (committed copy `docs/STAGE4_LANDMARKS_REPORT.md`). Flags never fail a clip; thresholds in `landmarks_report.flags` (outside the cache hash). Pitch: positive = head down; pitch and eye gaze are flagged relative to the speaker's own median (camera height shifts whole sessions).

### Stage 5. Align, crop, views, trim (recomputed from cached landmarks)
- Follow Section 4 (geometry, resolution). Fill gaps <= `max_gap_frames`; longer gaps flagged.
- Crop window size chosen from data (percentile of mouth extent + margin), justified, confirmed visually (lips, jaw, cheeks always inside).
- Views (each a config entry; adding a view = config change + re-run of this stage only):
  - `mouth`: 112x112 RGB uint8 (training random-crops 96/88).
  - `face`: 224x224 RGB uint8.
  - `mouth_pretrained`: crop that EXACTLY matches the preprocessing of the public pretrained lip-reading model we choose (likely auto-AVSR / LRS3-style: 25 fps, mean-face landmark alignment, 96x96 mouth crop, grayscale at load). Read that repo's preprocessing code and replicate it; document the source in DECISIONS.md. Without an exact match, pretrained weights perform badly. **Before starting Stage 5, check the licences of the auto-AVSR code AND of its pretrained weights (and of the LRS3-trained checkpoints, whose data licence may restrict use), record them in DECISIONS.md, and tell Mahnoor if anything restricts an FYP / demo use.**
  - `landmarks`: normalised lip-contour coordinates, inner/outer aperture, mouth width, mouth blendshapes, `[T,F] float32`.
- Occlusion flag per frame (low landmark confidence near the mouth or abrupt lip-shape change).
- Non-destructive trim: `start_frame`, `end_frame`, `trim_source` (both/visual/audio/full_fallback) from lip aperture + audio speech segment, padded by `trim_pad_s`. Views always store the full clip. **The training trim must use the SPEAKER'S OWN lip-movement window** (lip aperture of the person on screen), never the whole clip and never the audio of the off-camera prompter, who reads the phrase before the speaker repeats it (Section 5). Audio speech regions count only where they overlap the speaker's lip movement; frames where the speaker is only listening are outside the trim.
- Report median frame-to-frame crop-centre jitter before/after smoothing for both smoothers; pick by measurement.
- Output: `data/processed/<dataset_version>/views/<view>/<clip_id>.npy`, `data/manifests/manifest_views.parquet`, contact sheet (12 clips x 8 mouth frames) in `reports/views/`, viewed; wait for Mahnoor's OK before the full run.
- Implemented (2026-11-16; `align.py`, `preprocess.py`, `views.py`, `views_report.py`; D029-D032; plan `docs/STAGE5_PLAN.md`): `ramz views` -> `preprocess_video()` from the cached landmarks. Template frozen in `alignment.template` (IOD units); mouth crop 1.2 IOD, face 2.2 IOD; Savitzky-Golay (11, 2) by measurement; `mouth_pretrained` = auto-AVSR replica with switches `align: fan68|blazeface4` and `antialias: true|false` (false = their exact steps) for the lab-PC comparison; mean face in `.cache/models/auto_avsr/` (sha256 in config). Trim = the speaker's own lip window (`trim_source` both/visual/full_fallback); boundary check per clip in `manifest_views` and REPORT.md section 3 (committed copy `docs/STAGE5_VIEWS_REPORT.md`). Views: `data/processed/v1/views/{mouth,face,mouth_pretrained,landmarks,_meta}/`.

### Stage 6. Quality control (flag, never delete)
- The Stage 1 blur score never excludes a clip; Stage 6 replaces it with a per-speaker measure on the aligned mouth crop (D016).
- Stage 4 flags (Mahnoor, 2026-11-15): all 8 flagged clips stay in training; flags are notes for Stage 6. Keep S07 P12 and report a per-clip lip-motion score for every clip, so we can track whether low-movement speakers do worse. Use the median mouth width (not the per-frame minimum, which shrinks when lips round) as `effective_mouth_px`.
- Metrics: detection rate, longest gap, head pose, `effective_mouth_px`, sharpness, brightness, exposure clipping, occluded fraction, aperture range (mouth never moves?), duration, speech duration, audio clipping, audio-visual lag.
- FIRST show distributions and percentile-based threshold proposals; apply only after Mahnoor approves.
- Implemented (2026-11-16; `qc.py`, `qc_report.py`; D034): `ramz qc` -> `data/manifests/qc_metrics.parquet|csv` (metrics inside the trim; blur and pose per speaker, lip motion per phrase), `reports/qc/` (plots, galleries, PROPOSAL.md; committed copy `docs/STAGE6_QC_PROPOSAL.md`). Thresholds in `qc.thresholds`; statuses are written to `data/manifests/qc.parquet` ONLY when `qc.approved: true` (+ approved_by / approved_on).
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
- **QC for a single unknown video uses ABSOLUTE checks (Mahnoor, 2026-11-16).** Stage 6 compares blur and head pose with the SAME speaker's other clips, and lip motion with other speakers on the same phrase. None of that exists for one uploaded video from an unknown person. So the demo checks: `effective_mouth_px` (warn < 53, fail < 25), absolute yaw (warn > 20, fail > 30) and pitch, occluded frames, brightness / exposure, and blur against a FIXED reference: an absolute sharpness floor taken from the training data (for example the 1st percentile of all clips), with a looser margin, because raw sharpness depends on facial hair and skin texture (D011). It returns actionable messages, never a silent guess.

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
| smoothing | savgol(11,2) | chosen by measurement over savgol(7,2) and one_euro (D031) |
| views.mouth | 112x112 RGB | train crop 96/88 |
| views.face | 224x224 RGB | |
| views.mouth_pretrained | match chosen pretrained model | |
| quality.min_mouth_px | 40 | set from data |
| quality.max_yaw_deg | 30 | set from data |
| trim_pad_s | 0.25 | |
| session_gap_s | 120 | same as existing ingest.py; set from gap distribution |
| whisper.model | large-v3 | faster-whisper, local only, language="ur"; `use: auto` -> `draft_model: small` below 12 GB RAM (D018) |
| audio.vad | silero | local ONNX inside faster-whisper; energy kept as second opinion (D017) |
| splits.min_train_reps | 3 | |
| ctc.downsample_factor | 1 | set to real model stride later; Stage 3 check: stride <= 2 fits every clip, stride 4 does not (D027) |

---

## 9. Later (after training; do not build now)
**Pretrained weights (D029):** main model `vsr_trlrs3vox2_base.pth` (LRS3 + VoxCeleb2); the BBC LRS2 / AVSpeech one only for comparison, never in the demo; commercial use would need other weights.

**LLM lip-reading baseline (supervisor's request): ON HOLD.** Consent to the recordings is confirmed (2026-11-15), but Mahnoor's rule stands: faces, frames and audio never leave this machine. So no video, frame or audio goes to GPT, Llama APIs or any other online service. A locally run open model would not need that consent check, but still ask first.

**CTC models (Stage 3 finding, D027): any CTC model must keep at least half the 25 fps frame rate in time (temporal stride <= 2).** At stride 4, 94 of 188 clips are too short for character CTC and 112 for phoneme CTC; at stride 1 or 2 every clip fits (tightest 2.4x / 2.1x). If a pretrained encoder downsamples more, resample the clips to a higher frame rate or use word-level CTC (always fits). Set `ctc.downsample_factor` to the real stride and re-run `ramz label encode` before training.

Prediction on segments, top-k with calibrated confidence (temperature scaling on validation speakers), "not recognised" rejection threshold chosen for a target false-accept rate, demo UI. Models: phrase classifier, phoneme CTC with visual-only / grammar-constrained / LM-assisted decoding, pretrained encoder fine-tuning. Evaluation: speaker-disjoint K-fold mean +/- std; phrase accuracy, WER/CER/PER; per-contrast, per-speaker, beard vs no beard, phone vs WhatsApp; phoneme confusion matrix; robustness curves; McNemar tests between systems.

---

## 10. Environment (`ramz env` prints the live values)
Two machines. Git-ignored outputs (`data/interim/`, `data/manifests/`, `reports/`, `.venv/`, raw videos) exist only on the machine that made them; copy them or re-run the stage when switching.

### Machine 2: Mahnoor's own PC (laptop), set up 2026-11-15. Current working machine.
- Repo: `D:\Ramz\ramz-urdu-vsr` (the only checkout on this PC). Raw videos from the Google Drive zip in `data/raw/Ramz-videos/` (141 files, 1.3 GB).
- OS / CPU / RAM: Windows 11 Pro 10.0.26200; Intel Core i5-8365U @ 1.60 GHz (4 cores / 8 threads); 7.8 GB RAM.
- GPU: none usable (Intel UHD Graphics 620 only; no NVIDIA/CUDA). Torch training (Stage 8) and fast Whisper large-v3 need Machine 1 or another GPU machine.
- Free disk: ~326 GB on D:, ~41 GB on C:.
- Python: 3.12.13 in `.venv/` (installed with `uv python install 3.12`, venv by `uv venv --python 3.12 --seed .venv`). Python 3.11 and 3.13 are also installed system-wide; NOT used. Packages from `requirements.lock.txt` + `pip install -e . --no-deps`; `pip check` clean.
- ffmpeg / ffprobe: 9.0.2-full_build (gyan.dev, winget), on PATH.
- Tests: see the latest Status log entry; the face model and Whisper `small` are downloaded, so nothing skips. Stage 4 full run: ~10 min with `--workers 4`.
- With 8 threads and 7.8 GB RAM use `--workers 4` or fewer.

### Machine 1: lab PC (Stage 0 and Stage 1, 2026-11-12)
- **Next visit: follow `docs/LAB_PC.md`** (re-check every Whisper `small` label with large-v3; Mahnoor only reviews the disagreements). Two things must be built on Machine 2 first: frozen segment ranges (`data/metadata/segments_frozen.csv`, so the lab PC never re-cuts approved segments) and `ramz label recheck`.
- OS / CPU / RAM: Windows 11 Pro 10.0.22621; Intel i7-13700 (16 cores / 24 threads); 31.7 GB RAM.
- Python: 3.12.10 in `.venv/` (Python 3.14 also installed system-wide; NOT used). Package installed editable: `pip install -e ".[dev,demo]"`, console script `ramz`.
- ffmpeg / ffprobe: 9.0.2-full_build (www.gyan.dev), installed with `winget install Gyan.FFmpeg` into `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg_*\ffmpeg-9.0.2-full_build\bin`. On PATH after the VS Code restart (verified 2026-11-12). `preprocessing.tools.find_tool` also finds it in that folder if PATH is ever stale.
- GPU: NVIDIA RTX A4000, 16 GB, driver 596.71 (CUDA 13.2 driver). Also Intel UHD 770 (not used).
- Free disk: ~148 GB on C:. Raw videos: 1.4 GB.
- Key packages (exact list in `requirements.lock.txt`): numpy 1.26.4, scipy 1.17.1, opencv-contrib-python 4.11.0.86, mediapipe 0.10.21, pandas 3.0.6, pyarrow 21.0.0 (22+ needs numpy 2; D003), PyYAML 6.0.3, tqdm 4.70.1, pytest 9.2.0, fastapi 0.162.5, httpx 0.28.1.
- faster-whisper 1.2.1 (+ ctranslate2 4.9.0, onnxruntime 1.32.0, av 19.0.2) installed 2026-11-15 on Machine 2 with numpy held at 1.26.4; Whisper `small` cached in `.cache/whisper/` (~0.5 GB). large-v3 is NOT downloaded here (does not fit, D018).
- Deferred: torch with CUDA (Stage 8, needs approval for the >1 GB download), Node.js LTS (Stage 9, demo frontend build), streamlit (Stage 10).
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
5. ~~Consent forms for every speaker; possible minors~~ CLOSED 2026-11-15: consent is confirmed for all speakers and none are minors. Faces, frames and audio still never leave this machine (hard rule 4).
6. Final dataset size / repetitions target.
7. ~~Where the 4 missing pilot clips went~~ FOUND 2026-11-15: all 6 pilot clips are in `data/raw/pilot/` (restored from the Recycle Bin, sha256 verified). 4 of them are not on Drive: should they be uploaded to Drive too?
8. From Stage 1 (REPORT.md 7.6, Machine 2): the lab PC's `data/interim/inventory.csv` (which files differ between the lab and Drive sets, and who changed Drive and why); identity confirmations (are the three women A, B, J one person?); whether the 6 WhatsApp clips are copies of M's Pixel takes and whether originals exist; whether more files exist (nobody has 30 phrases); whether the long recordings can be re-recorded one phrase per clip. (Consent and age: closed, see 5.)
9. ~~Stage 2b review~~ CLOSED 2026-11-15: 45 of 47 segments approved (A 30/30, B 15/17), B s07 and s08 excluded (her notes). s06 = P21, s14 = P28, s15 = P29 (the P28 note had slipped one row), s16 = P29 take 2. Still open: did B record P01-P15 in another file?
10. ~~Spelling table~~ CLOSED 2026-11-15: approved as is (incl. the unvocalised spelling of barah karam); lock status `approved`.
11. TO BUILD before the lab PC visit (`docs/LAB_PC.md`): freeze the approved segment ranges in a committed file and make `ramz segments` reuse them; `ramz label recheck` (large-v3 vs approved labels, lists only disagreements).
12. ~~Approve the draft phonemes~~ CLOSED 2026-11-15 for P01-P30: approved as drafted (R in khirki/muro, T in light, N in pankha, f in phone, aa~ in yahan/wahan, e~ without y in dayen/bayen, E Th in baitho, jh in mujhe, aa o for aao, h kept in yahan/wahan/bahar/aahista) and locked (`data/metadata/lexicon.lock.json`, 36 words). P31-P40 are not recorded: their 17 extra words stay PROVISIONAL (barah karam may be pronounced with the izafat vowel, barah-e karam); approve them after recording and listening.

13. ~~S01 segments P15, P17, P23 lip onset~~ CLOSED 2026-11-16: Mahnoor approved a pre-roll that keeps IDs and labels (D033, `data/metadata/view_preroll.csv`): 1, 2, 1 frames.

## 13. Status log (newest at bottom; short entries)
- 2026-11-08 (before this spec): first pipeline built and merged (PRs #2, #3): `src/preprocessing/ingest.py` (standardise to 25 fps re-encoded mp4, MediaPipe Tasks landmarks, eye-aligned 96x96 gray mouth crop, quality gate, `data/metadata/manifest.csv`), `label_clips.py` (faster-whisper small + Hungarian assignment + HTML review page), `check_phrases.py`, `play_crops.py`, `tests/test_ingest.py`. `phrases.csv` (40 recorded + 27 grammar-only) and `src/decoding/grammar.py` (report Table 5.2) committed. 6 pilot clips (S01/S02 x P28-P30) labelled by Whisper (all score 1.0), confirmed and processed: all status OK, warning SHORT_LEAD_IN.
- 2026-11-12 (earlier): demo merged (PR #4): `src/demo/` FastAPI backend (mock predictor, real one not connected) + React/Vite frontend, `tests/test_demo_api.py`.
- 2026-11-12: Spec adapted to the existing repo (layout, paths, IDs, random recording order, Whisper large-v3 as main labelling signal, novel split = `split=withheld`). Docs moved into `docs/`. `.gitignore` hardened (reports/, data/interim|dataset|manifests/, images, parquet). Draft phonetics columns added to `phrases.csv`. Found: 141 raw files (131 pixel, 4 whatsapp, 6 other_phone); 4 of the 6 pilot clips are not in the raw folder; `data/processed/` is empty locally; venv has mediapipe/opencv/numpy/scipy only (no pytest, pandas, faster-whisper, torch, fastapi). Audit approved: replace ingest.py (Stages 1/2/4-6, keep it working until Stage 9), keep+improve label_clips.py (Stage 3), keep check_phrases.py, grammar.py, demo, tests; improve play_crops.py (Stage 5). Legacy CSVs go to `data/metadata/legacy/` (never deleted). 4 missing pilot clips: Mahnoor is looking, not blocking. Next: Stage 0.
- 2026-11-12: **Stage 0 done.** ffmpeg 9.0.2 installed (winget). Installed pytest, pandas 3.0.6, pyarrow 21.0.0 (pinned: 22+ needs numpy 2), PyYAML, tqdm, fastapi/uvicorn/python-multipart/httpx. Added `pyproject.toml` (package `preprocessing` + `decoding`, script `ramz`, extras dev/demo/labels/ml/review), `requirements.lock.txt`, `configs/pipeline.yaml`, `src/preprocessing/{cli,config,runinfo,failures,runner,tools}.py`, `tests/test_stage0.py` (20 tests), `docs/DECISIONS.md` (D001-D008), README setup. `ramz env` works (141 raw videos found); every other stage is a stub that exits 2. 49/49 tests pass. Pending: re-check ffmpeg on PATH after the VS Code restart. Next: Stage 1 (wait for Mahnoor's go).
- 2026-11-12: Added `AGENTS.md` (pointer for other coding agents: read CLAUDE.md first, same hard rules). **Where we are:** Stage 0 complete and pushed (`d34e69c`); no Stage 1 code exists yet. **Next step:** (1) after the VS Code restart, run `ffmpeg -version` and `ffprobe -version` in a fresh terminal and `python -m pytest -q` (expect 49 passed, 0 skipped); (2) wait for Mahnoor's go, then Stage 1 (inspect + ingest) per Section 7, pilot with `ramz ingest --limit 5` first. Open: phonetics verification, recording sheet, speaker attributes, 4 missing pilot clips (not blocking).
- 2026-11-12: After the VS Code restart: ffmpeg/ffprobe 9.0.2 found on PATH; `pytest -q` 49 passed, 0 skipped. Stage 0 fully verified. **Next step:** Stage 1 (inspect + ingest) on Mahnoor's go, pilot `ramz ingest --limit 5` first.
- 2026-11-12: **Stage 1 done.** `ramz ingest` (`inventory.py`, `inspection_report.py`; inventory at `data/interim/inventory.parquet|.csv` as Mahnoor asked). Pilot (5) approved, full run 141/141 ok in 44 s with 8 workers, 0 failures. All 21 sheets viewed; notes + recommendations in `reports/inspection/notes.md` -> REPORT.md section 7. Key findings: only 2 long recordings (not 6); ~12-13 people, nobody has 30 phrases; sessions != speakers; women only on the other phone; WhatsApp = same person as end of 0619/0629; 2 apparent minors; sharpness metric confounded with facial hair. Fix: duplicates are inspected once. Tests 87/87 (49 old + 38 new). Stage 2b (non-destructive segmentation of long recordings) planned in Section 7. **Next:** wait for Mahnoor (answers in Open questions 5 and 8), then Stage 2.
- 2026-11-15: **Moved to Machine 2 (Mahnoor's PC, Section 10).** Stage 1 code is in git, but its git-ignored outputs (inventory, sheets, REPORT.md, notes.md, failures.csv) stayed on the lab PC. Raw videos re-downloaded from Google Drive into `data/raw/Ramz-videos/`: 141 files, but the mix differs from Section 5 (130 pixel / 6 whatsapp / 5 other_phone vs 131/4/6; dates 1/16/29/50/45 vs 1/19/27/51/43), so the Drive folder is NOT the same file set as the lab folder; diff against the lab `inventory.csv` if it can be copied. The 6 original 2026-11-08 pilot clips were restored from the Recycle Bin to `data/raw/` (outside raw_dir; sha256 match `data/metadata/legacy/manifest.csv`), so the 4 "missing" pilot clips (Open question 7) are found. Set up `.venv` (Python 3.12.13), `pytest -q` 85 passed / 2 skipped, `ramz env` finds 141 videos. **Next:** Mahnoor's OK, then re-run Stage 1 here (pilot `--limit 5` first).
- 2026-11-15: **Stage 1 re-run on Machine 2 (Drive set) done.** Pilot `--limit 5 --workers 4` (5/5 ok, sheets looked right), then all 141 (0 failures). Pilot clips moved to `data/raw/pilot/` (sha256 unchanged) and inventoried as source `pilot` via `paths.raw_extra_dirs` (D014): 147 rows, 2 duplicates (pilot copies of 2 Drive files). New: committed `data/metadata/raw_manifest.csv` (rewritten by every `ramz ingest`, warns on change) and `ramz compare-manifest` (D015, hard rule 14: raw data is add-only). Fixed: flags were keyed by clip_id, so a Drive original was flagged "duplicate" when its copy existed; now per file (`rel_path`). All 23 sheets viewed; notes in `reports/inspection/notes.md` -> REPORT.md section 7. Findings (Section 5): the Drive set differs from the lab set (pixel -1, whatsapp +2, other_phone -1); 13 people by appearance (letters differ from the lab's); long recordings about 30 and about 15 phrases (audio bursts + lip movement); "blurriest" flags are mostly one smooth-skinned boy. Recording guide in `docs/PLAYBOOK.md` extended (phrase list at camera height, Drive add-only, originals not via WhatsApp). `pytest -q` 95 passed (87 + 8 manifest tests), 0 skipped. **Next:** Mahnoor: lab `inventory.csv` -> `ramz compare-manifest`; answers to Open questions 5 and 8; then Stage 2.
- 2026-11-15: Mahnoor: **consent confirmed for all speakers, none are minors** (Section 5, Open question 5 closed; privacy rules unchanged). **Commit straight to `main`** from now on (hard rule 12). Stage 1 branch: it had already been merged on GitHub as PR #5 (`92a4c72`); local `main` fast-forwarded to it, branch deleted. Blur score never excludes a clip; Stage 6 replaces it (D016).
- 2026-11-15: **Stage 2 (audio + sessions) done.** `ramz audio` (`audio.py`, `audio_report.py`): pilot `--limit 5 --workers 4` shown, then all 145 distinct clips, 0 failures. 16 kHz WAVs in `data/interim/audio/`, BS.1770 loudness (48 kHz K-weighting, tested on the -3.01 LUFS reference), clipping (none), noise floor, SNR, speech regions from Silero (local, D017; the energy detector missed quiet and noisy speech) with energy kept as a second opinion. Flags not failures: 40 low SNR (mostly the 11-10 room with background voices, and WhatsApp), 33 possible cut-off starts, 4 ends. Sessions now per device (D020: pilot clips join `pixel_20261106_1318`/`1324`; manifest diff = 6 session values); 120 s kept, gaps reported, no threshold separates people (D010). WhatsApp clips are separate takes (max envelope correlation 0.68; a WhatsApp-style copy scores 0.94). All 15 session sheets viewed; notes in `reports/sessions/notes.md`.
- 2026-11-15: **Stage 2b (segments) done.** `ramz segments` (`segments.py`, `segments_report.py`, `whisper_local.py`, `text_match.py`; D018, D019). faster-whisper 1.2.1 installed (numpy kept 1.26.4); large-v3 does not fit in 7.8 GB, so Whisper `small` drafts (0.7 GB peak) marked `needs_recheck`. A `20261104_184637`: 30 segments = P01-P30 in sheet order, 28 high confidence, none missing. B `20261105_095957`: 17 segments for P16-P30 (retakes), P01-P15 missing (reported, not invented). Outputs: `data/manifests/segments.parquet` (time + frame ranges into the originals, nothing cut), `clips.parquet` (143 files + 47 segments to use), review clips + `review.html` in `data/interim/segments/`, `reports/segments/`. All 5 segment sheets viewed. Fixes on the way: whole-file Whisper word times drifted (now per-segment transcription), Whisper repetition loops (no_repeat_ngram_size), PyAV 19 vs faster-whisper decoding (arrays passed), stale Stage 1 sheets removed on rebuild. `pytest -q`: 125 passed, 0 skipped (87 + 8 manifest + 1 session + 16 audio + 13 segments). **Next:** Mahnoor reviews the 47 segments (Open question 9) and answers 2/3/8; re-check transcripts with large-v3 on the lab PC; then Stage 3.
- 2026-11-15: **Stage 2b review applied (NOT committed yet: waiting for Mahnoor's spelling approval).** Her download copied byte-identical to `data/metadata/segment_labels.csv`; interpretation per her rules in `segment_label_decisions.csv`: A 30/30 approved; B 12 approved (s01 +0.5 s, s10 +0.2 s, s16 +0.5 s start trims, measured from the start of the clip she watched), s07/s08 excluded (her notes), s06/s14/s15 ask. Trimmed segments get a new content clip_id (`reviewed_clip_id` keeps the link); takes numbered per recording and phrase. `clips.parquet`: 143 files + 42 segments to use. **Urdu spelling:** her "it's ..." notes corrected the WHISPER draft text that the review page showed in large Urdu; phrases.csv already had every one of those spellings (checked code point by code point), so nothing in phrases.csv, grammar.py (Roman only) or the demo (reads phrases.csv) needed changing. Fixed at the source instead: review page, report and tables take Urdu only from phrases.csv by phrase_id; Whisper text renamed `whisper_text` and shown as a labelled draft; `labels_auto.csv` (Whisper drafts) moved to `data/metadata/legacy/`; new `preprocessing/urdu.py` (standard form, checks, spelling suspicions, lock), `ramz phrases`, hard rule 15, D021/D022. Lock recorded as `pending_approval`. `pytest -q`: 145 passed. **Next:** Mahnoor approves the spelling table and answers s06/s14/s15; then lock as approved, commit, push.
- 2026-11-15: Mahnoor approved the spelling table (no changes) -> `ramz phrases --approve --by Mahnoor` (lock `approved`, same hash). Answered the open segments: B s06 = P21, s14 = P28, s15 = P29 (note slipped a row), s16 = P29 retake. Final Stage 2b review: A 30 approved / 0 excluded, B 15 / 2, total 45 / 2. `clips.parquet`: 143 whole files + 45 segments to use. `pytest -q`: 145 passed. Committed and pushed. **Next:** Stage 3, starting with the speaker ID page.
- 2026-11-15: **Stage 3 in progress (WIP commit).** `speakers.csv` saved by Mahnoor and committed separately (13 speakers: 3 female / 48 clips, 10 male / 140; checks passed). `ramz label draft` on all 143 whole files (0 failures): no filename carries a label; Whisper `small` on the speaker's lip window (D024), whole-clip transcript kept as a draft, flags. Pilot finding: an off-camera voice reads the phrase aloud before the speaker repeats it. Golden set (20 whole files, 11 speakers S03-S13, picked by speaker, labelled blind by Mahnoor, `data/metadata/golden_labels.csv`): the lip-window proposals matched **14/20**; the whole-clip transcripts would have matched **19/20**. All 6 misses are clips where the two disagree (whole right 6 of 7 times): Whisper `small` invents words on the short lip-window snippets, while the whole clip holds the same phrase twice (prompt + repeat). High-confidence proposals: 9/9 correct; medium 4/6; low 1/5. Lab PC runbook `docs/LAB_PC.md` (frozen segment ranges and `ramz label recheck` still to build). **Next:** label review page; Mahnoor decides whether proposals switch to whole-clip-first.
- 2026-11-15: **Label rule switched to whole-clip-first (Mahnoor's decision)**, lip window as cross-check; "another voice" only when the prompt is not the proposed phrase. Golden set, truthfully: original rule 14/20 (blind), whole-clip rule 19/20 (chosen after seeing the golden set, not blind); both rules will be scored again on the other 123 whole files after her review. Review page rebuilt: 123 clips, 73 flagged (33 lip-window disagreements, 17 other voice saying a different/unclear phrase, 30 possible cut-off starts), 50 high-confidence without flags. Off-camera prompt recorded in Section 5 and the Stage 5 trim plan (speaker's own lip window only); recording guide updated. Committed and pushed. **Next:** Mahnoor reviews `data/interim/labels/review.html`, saves `data/metadata/label_review.csv`; then `ramz label finalize`.
- 2026-11-15: **Stage 3 labels final (except steps 6-7: encodings and the CTC check).** Mahnoor's review of the 123 non-golden whole files (`data/metadata/label_review.csv`): 112 approved, 11 corrected, 0 excluded. `ramz label finalize` -> `data/metadata/labels.csv`: 188 clips, all approved (112 whisper, 31 manual = 11 corrections + 20 golden, 45 segment_review); 112 marked `needs_large_v3_check`; excluded overall: only the 2 Stage 2b segments (B s07, s08), which are not clips in use. Independent check on the 123 reviewed files: original rule 88/123, whole-clip rule 112/123 (not fully blind: the page showed the whole-clip proposal). Most confused pairs (whole-clip rule): P19/P20 dayen/bayen muro and P17/P18 yahan/wahan baitho (2 each); the original rule mostly P13/P15. 4 wrong proposals went to the non-sheet phrases P31-P35 although no final label is outside P01-P30. Coverage: 13 speakers, every sheet phrase has >= 3 speakers except P10 kitab lao (2). Report: `reports/labels/REPORT.md`, committed copy `docs/STAGE3_LABELS_REPORT.md`. **Next:** Mahnoor's go for Stage 3 steps 6-7 or Stage 4; before the lab PC: frozen segment ranges + `ramz label recheck` (docs/LAB_PC.md).
- 2026-11-15: **Stage 3 finished (phonemes await approval).** (1) Phrase sets per session (D026): all current sessions are matched only against P01-P30; ties are flagged and broken by the lip window, else by sheet order (the restriction exposed 12 ties, 2 of which had changed their winner); approved labels are never changed by a re-draft (guard kept 2, then 0 after the tie fix; labels.csv unchanged). Scores of the rules as used at the golden set and the review frozen in `label_proposals_frozen.csv` (reproduces 14/20, 19/20, 88/123, 112/123 exactly); current rules 134/143 and 104/143 are in-sample only. (2) `ramz label encode` (D027): 30 classes, 31 char / 55 word / 38 phoneme tokens (incl. specials), hash `aacb23d492e8b039`; lexicon drafted (53 words, Urdu copied from phrases.csv). CTC check on 188 clips in the speaker's lip window: none too short at stride 1 or 2 (tightest 2.4x chars, 2.1x phonemes); at stride 4, 94 (chars) / 112 (phonemes) too short. `pytest -q`: 175 passed. **Next:** Mahnoor approves the phonemes (Open question 12); then Stage 4.
- 2026-11-15: Phonemes of P01-P30 approved by Mahnoor and locked (`ramz label encode --approve-phonemes --by Mahnoor`: 36 words approved, 17 words only in P31-P40 provisional; the lock covers approved words only, so provisional ones can still change). Encodings hash `d6135d5be14a2106` (ids unchanged). CTC rule for the model stage recorded in Section 9 (stride <= 2). `pytest -q`: 176 passed. **Next:** Stage 4 (landmarks), pilot first.
- 2026-11-15: **Stage 4 (landmarks) done.** `ramz landmarks` on all 188 clips with 4 workers: 0 failures, ~10 min wall (median 10.9 s CPU per clip). MediaPipe found the face in 100% of 11,574 frames, all from the full-resolution crop pass; no interpolation, jumps or second faces, so no fallback detector (no PyTorch, nothing downloaded; D028). Report module `landmarks_report.py`: per-clip and per-speaker stats, flags for Stage 6 (never failures), 4-page contact sheet (WhatsApp, 11-10 room, pilot, beards, S01/S02 readers, other-phone portrait, most flagged) + 188 overlays, all pages and the flagged clips viewed (notes in `reports/landmarks/notes.md`). Found: camera height shifts pitch and eye gaze per session, so head-down / eyes-down are flagged against each speaker's own median; 8 clips flagged (S01/S02/S05 looking at the sheet, S07 P12 little lip motion). Overlay fixes: last-frame decode, contact sheet paged with equal row heights. `pytest -q`: 188 passed (176 + 12 Stage 4). **Next:** Mahnoor reviews the Stage 4 report; then Stage 5 (check the auto-AVSR code and weight licences first).
- 2026-11-15: Mahnoor approved the Stage 4 flags (all 8 clips kept; S07 P12 kept, per-clip lip-motion score to be reported in Stage 6). Stage 5 research: licences of auto-AVSR code (Apache 2.0), weights and training data recorded (D029: research, report and a non-commercial demo are fine; prefer the LRS3+VoxCeleb2 checkpoint for the demo); the exact auto-AVSR mouth preprocessing and the Stage 5 plan are in `docs/STAGE5_PLAN.md`. Nothing downloaded. **Next:** Mahnoor's OK on the plan (and on downloading the small mean-face file), then build Stage 5, pilot first.
- 2026-11-16: **Stage 5 built, pilot done (full run waits for Mahnoor's OK).** Mahnoor approved the plan (`docs/STAGE5_PLAN.md`), the mean-face download (`.cache/models/auto_avsr/`, 1,168 bytes, sha256 in the config) and the checkpoint choice (LRS3+VoxCeleb2 for the demo, the BBC-trained one for research comparison only). New: `align.py` (similarity, smoothing, anti-aliased warp, 478->68 mapping, auto-AVSR replica), `preprocess.py` (`preprocess_video`, the one function; trim; landmark features; quality), `views.py` (`ramz views`), `views_report.py`; Stage 4 loop refactored into `landmarks.compute_landmarks` (identical output). Pilot `ramz views --limit 5`: 5/5 ok, ~11 s per clip; sheets viewed (mouth, mouth_pretrained as the model sees it, face, trims); the prompter is excluded (S04 P08 shows it); Savitzky-Golay 11 chosen by measurement (D031); occlusion guard fixed after a false alarm on fast speech (D032). D030-D032. `pytest -q`: 204 passed (188 + 16 Stage 5). **Next:** Mahnoor's OK, then `ramz views --workers 4` on all 188, sheets, report, commit.
- 2026-11-16: **Stage 5 (views + trims) done.** Mahnoor's OK -> `ramz views --workers 4` on all 188 clips: 0 failures, ~5 s per clip. Added on her request: config switches `views.mouth_pretrained.antialias` (false = auto-AVSR's exact warp-to-256-then-slice, byte-identical in a test) and `align` (fan68 / blazeface4), licence table incl. the mean-face file in D029, per-clip trim table + mid-phrase boundary check in REPORT.md. All sheets viewed (mouth, mouth_pretrained as the model sees it, face, 2 trim pages, 6 pages of the 32 noted clips; notes in `reports/views/notes.md`). Findings in Section 5 and Open question 13. `pytest -q`: 207 passed (188 + 19 Stage 5). **Next:** Mahnoor reviews; then Stage 6 (QC), with the per-clip lip-motion score already in `manifest_views`.
- 2026-11-16: Mahnoor: main model = LRS3 + VoxCeleb2 weights, BBC ones comparison only (D029). Pre-roll for S01 P15/P17/P23 approved and applied (D033: 1/2/1 frames, IDs and labels unchanged). Adding `trim.preroll_max_frames` to the hashed `trim` section re-ran all 188 views (not only the 3); the other 185 trims match the committed report row by row. `pytest -q`: 209 passed. **Next:** Stage 6 proposal (distributions + thresholds, nothing applied).
- 2026-11-16: **Stage 6 proposal ready (nothing applied).** `ramz qc`: metrics for 188 clips; proposed thresholds -> 178 pass / 10 warn / 0 fail (8 low lip motion: S07 x3, S05 x2, S06, S02, S09 P29; 2 blur: S08 P28, S13 P21 WhatsApp). Findings: lip motion depends on the phrase (rounded vowels: width change, not opening), so the score is per phrase in both directions; S07 is the lowest-movement speaker; S07 P12's Stage 4 0.048 was a whole-clip artefact; S02's long recording refocuses at 34.9 s. All plots and the blur / lip-motion galleries viewed (`reports/qc/notes.md`). `pytest -q`: 215 passed (209 + 6 QC). **Next:** Mahnoor approves or changes the thresholds; then set `qc.approved`, re-run `ramz qc`, commit; then Stage 7 (splits).
- 2026-11-16: **Stage 6 applied** (Mahnoor approved the thresholds as proposed: 178 pass / 10 warn / 0 fail; `data/manifests/qc.parquet`; D034). Cache-key fix (D035): per-clip settings (pre-roll) are checked per clip, not in the global hash; one last full views re-run, manifest identical; changing the pre-roll limit now re-runs only the 3 approved clips. Stage 9 note: the demo needs ABSOLUTE QC checks. **Next:** Stage 7 plan + fold table, wait for Mahnoor.
- 2026-11-16: scikit-learn 1.9.1 installed (numpy kept 1.26.4; lock updated). **Stage 7 plan** in `docs/STAGE7_PLAN.md`: 5 speaker folds (balanced seeded search recommended over StratifiedGroupKFold, which leaves a 57-clip fold) + LOSO, one training speaker per fold for validation, novel-phrase split checked (all withheld words occur in training), P10 (2 clips) and P27 (3 clips) can never have 3 training clips, S04/S10 tiny LOSO folds -> mean +/- std + clip-weighted accuracy. Waiting for Mahnoor's choices (section 8 of the plan).
