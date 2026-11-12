# Ramz (F26-121) — Urdu Visual Speech Recognition — CLAUDE.md

> You have NO memory between sessions. This file is your memory. Read it fully at the start of EVERY session.
> Then read the last 3 entries of "12. Status log" and continue from there.
> Last updated: 2026-11-12 (initial handoff written by Claude chat for Mahnoor).

## 1. Project in 10 lines
- Final Year Project at FAST-NUCES Lahore. **Ramz** = silent, front-facing video of a speaker -> predicted Urdu command / short phrase.
- Scope (from the approved proposal): closed vocabulary (~25-40 words, ~30-60 valid 2-5-word commands/expressions); **visual-only** recognition model; audio is recorded ONLY for pronunciation checking / timing analysis and is NEVER a model input; **speaker-independent** evaluation; front-facing camera at ~50-70 cm, semi-controlled lighting.
- Explicitly out of scope: open-vocabulary Urdu speech-to-text, natural conversation, distant/side-view/covert/uncontrolled video, surveillance use, training large LMs or visual-speech foundation models from scratch.
- Planned ML (LATER, not in this phase): vision model trained from scratch (spatiotemporal CNN/Transformer encoder + CTC or classification head) -> phoneme/char candidates -> grammar-constrained / light Urdu-LM decoding. Several model variants will be trained and compared, so the data layer must serve all of them.
- Compared systems in the proposal: visual-only vs grammar-constrained vs LM-assisted, on speaker-disjoint train/val/test; also generalisation to unseen speakers and to novel combinations of known words.
- Central research question: do Urdu contrasts that are hard to see on the lips (aspiration, retroflex vs dental, etc.) make VSR harder than English? The phrase table therefore carries minimal-pair / contrast metadata so results can be sliced by contrast.
- Dataset is STILL BEING COLLECTED. Do not hard-code counts. Current plan: ~20 speakers x ~30 phrases, >=1 repetition each (~1,200+ clips); proposal allows up to 4,000-10,000 clips. Speakers are stratified by gender / facial hair.
- This task = the **preprocessing + data pipeline** (proposal wording: "face and mouth-region extraction, alignment, normalization, and quality control"). Owner: Mahnoor Rauf. Repo: github.com/mahnoorauf/ramz-urdu-vsr.
- Mahnoor must defend every design choice in front of strict evaluators. Anything non-obvious goes into `docs/DECISIONS.md` (see section 10).
- Stay inside the proposal scope. If a request or idea goes beyond it, say so and ask.

## 2. Hard rules (never break these)
1. `data/raw/` is READ-ONLY. Never modify, rename, move or delete raw videos. Never delete any data without asking.
2. **No label guessing.** Speaker IDs, phrase IDs and repetition numbers come only from human-provided files (section 5.6). If missing, produce a template and stop at that point. Stages 1-5 must work with no labels at all.
3. **Splits are speaker-disjoint, always.** Never split clips randomly. A speaker appears in exactly one partition (per fold). Repetitions of the same phrase by the same speaker are near-duplicates; random splits would inflate accuracy.
4. **Privacy.** Videos, frames, crops, contact sheets and thumbnails show identifiable faces. They live only under gitignored folders (`data/`, `reports/`, `.cache/`). Never commit them, never upload them to any external service or API, never paste frames anywhere external. Use anonymous speaker IDs (`spk001`...), never real names. The Drive folder ID/URL is NOT stored in this repo; it lives in a gitignored `.env` (`RAMZ_DRIVE_FOLDER_ID`).
5. **Config-driven.** Every threshold/size/path lives in `configs/pipeline.yaml`. No magic numbers in code.
6. **Idempotent + resumable stages.** Re-running a stage skips finished clips (output exists AND config-hash matches). Support `--limit N`, `--clip-id`, `--force`, `--workers N`, `--dry-run`.
7. **Failures are data.** One bad clip must never crash a batch. Record it in `data/manifests/failures.csv` (stage, clip_id, error, traceback summary) and continue.
8. **Look at your output.** After every vision stage, render a contact sheet PNG and open it with the Read tool BEFORE moving on. Numbers alone are not enough.
9. **Pilot first.** Run each stage on `--limit 5`, show the result, then run on everything.
10. Deterministic: seed everything (config `seed`), log package versions + git commit + config hash into every manifest row / output metadata.
11. Ask before: installing system packages, downloading >1 GB, changing the repo layout, or touching anything outside the repo.
12. Never run destructive git commands (reset --hard, push --force, clean -fd) without explicit approval. Commit after each finished stage with a clear message.

## 3. Known data facts (inspected on 2026-11-12 via Drive metadata — re-verify with ffprobe)
- Source: Google Drive folder "Ramz-videos" (flat folder, no subfolders and no label/CSV files seen; at least ~190 files seen in the first two listing pages, and the listing had more pages — count the real number yourself in Stage 5.1). Team members upload; Mahnoor owns the folder.
- Two filename patterns:
  - `PXL_YYYYMMDD_HHMMSSmmm.TS.mp4` — Pixel phone camera originals, ~4-10 MB each, the large majority.
  - `VID-YYYYMMDD-WAnnnn.mp4` — WhatsApp naming, ~0.6-0.9 MB each, a small minority. Likely WhatsApp-recompressed (lower resolution/bitrate) => domain shift. Flag them (`source_type=whatsapp`); keep out of the test partition by default until Mahnoor decides.
- Capture dates seen in filenames: 2026-11-05, 2026-11-09, 2026-11-10.
- Consecutive PXL timestamps are ~4-5 s apart => probably ONE utterance per file (UNVERIFIED; check `duration`).
- **No speaker or phrase labels exist anywhere in filenames or folder.** Speaker identity and phrase must come from the team (recording sheet / protocol). Do not infer them.
- fps, resolution, rotation metadata, variable-frame-rate, audio presence: UNKNOWN until Stage 1 probes them. Do not assume 30 fps, landscape, or 1080p.
- These are face videos of human subjects: consent / ethics (IRB) applies; treat as sensitive.

## 4. Repo layout
```
ramz-urdu-vsr/
  CLAUDE.md                  # this file
  README.md
  .env                       # gitignored: RAMZ_DRIVE_FOLDER_ID etc.
  .gitignore                 # data/ reports/ .cache/ .env *.npy *.npz *.mp4 *.wav
  pyproject.toml             # or requirements.txt (pinned)
  configs/
    pipeline.yaml            # ALL parameters
    phrases.csv              # human-authored
    lexicon.csv              # human-authored word -> phonemes
    speakers.csv             # human-authored (anonymous ids)
    novel_phrases.yaml       # held-out phrases for novel-combination test
  src/ramz/
    ingest/ audio/ vision/ qc/ labels/ splits/ data/ utils/ cli.py
  tests/
  docs/
    PLAYBOOK.md              # Mahnoor's step-by-step guide (do not edit unless asked)
    DECISIONS.md             # decision log (you maintain)
    DATASHEET.md             # dataset datasheet (you maintain)
  data/                      # GITIGNORED
    raw/                     # untouched videos (read-only)
    interim/audio/  interim/landmarks/
    processed/<config_hash>/views/<view_name>/<clip_id>.npy
    manifests/               # manifest_*.parquet, labels.csv, failures.csv, splits/
  reports/                   # GITIGNORED: summaries, contact sheets, QC html
```

## 5. Pipeline stages (spec + acceptance criteria)
Architecture principle: **cache the expensive thing (landmarks), keep cheap things re-computable (crops, views, trims).** Changing crop size or smoothing must NOT require re-running face detection. Never bake irreversible choices into stored data: trims are stored as frame indices, not as cut videos.

### 5.1 INGEST + PROBE  (no labels needed)
- Input: `data/raw/*.mp4` (downloaded from Drive by Mahnoor with rclone; you do not handle Google auth).
- For every file: sha256, stable `clip_id` (first 12 hex of sha256), original filename, `source_type` (pixel / whatsapp / other via regex), capture datetime parsed from filename (WhatsApp files: date only), file size, and ffprobe fields: duration, nb_frames, `avg_frame_rate`, `r_frame_rate`, `is_vfr` (they differ / frame timestamps irregular), width, height, **rotation / display-matrix**, codec, pix_fmt, bitrate, has_audio, audio sample rate, channels.
- Detect duplicate hashes. Do not drop them; mark `duplicate_of`.
- Output: `data/manifests/manifest_raw.parquet` + `reports/ingest_summary.md` (counts and tables by `source_type`: resolution, fps, duration min/median/max, bitrate; list of VFR / rotated / no-audio / duplicate files).
- Done when: row count == file count, summary printed, tests pass (filename parsing, VFR detection on tiny synthetic ffmpeg clips).

### 5.2 AUDIO + SESSIONS  (no labels needed)
- Extract audio to `data/interim/audio/<clip_id>.wav` (16 kHz, mono). Audio is for QC / timing only.
- Simple energy-based speech/no-speech segmentation (numpy/scipy/librosa, NO heavy models). Store `speech_start_s`, `speech_end_s`, `speech_present`.
- Group clips into capture **sessions** by gaps in capture timestamp (threshold in config). WhatsApp files without time go to `session_id = unknown_wa`. Sessions are only a PROVISIONAL helper for humans to identify speakers; they are not speaker IDs.
- Output: `data/manifests/manifest_audio.parquet` (adds columns), `data/manifests/labels_template.csv` (clip_id, filename, session_id, speaker_id, phrase_id, repetition, notes — last three EMPTY), `reports/sessions_contact_sheet.png` (3 frames per session) so humans can recognise who is who.
- Done when: every clip has a session, contact sheet viewed, template written, no labels invented.

### 5.3 LANDMARKS  (cached, expensive)
- Decode frames with ffmpeg piped to rawvideo rgb24 at `target_fps` using the fps filter, with autorotate ON, directly into the detector. **Do not create intermediate re-encoded videos** (avoids generation loss from double compression). Check decoded frame size against probe width/height/rotation.
- Detector: MediaPipe Face Landmarker (Tasks API) in VIDEO mode (monotonic timestamps = frame_idx * 1000 / fps), `num_faces=1`, 478 landmarks, with facial transformation matrices (head pose) and, if available, face blendshapes (e.g. jawOpen) behind a config flag. If the installed MediaPipe only has the legacy `solutions.face_mesh`, use that with `static_image_mode=False` and say so in `docs/DECISIONS.md`. Optional fallback detector for frames where MediaPipe fails: add only if the failure rate justifies it.
- Store per clip `data/interim/landmarks/<clip_id>.npz`: `landmarks [T,478,3] float32` (normalised x,y,z), `detected [T] bool`, `head_pose [T,4,4]` (if available), `blendshapes [T,52]` (optional), plus metadata (fps, W, H, T, mediapipe version, model-file sha256, config hash, git commit).
- Landmark index hints (VERIFY against the installed mesh map / `FACEMESH_LIPS`; do not trust blindly): outer mouth corners 61 / 291; inner mouth corners 78 / 308; inner lip centre top/bottom 13 / 14; outer lip centre top/bottom 0 / 17; eye outer corners 33 / 263; nose tip 1.
- Output: contact sheet of 12 random clips with landmarks drawn on 4 frames each (view it), plus `reports/landmarks_summary.md` (detection rate distribution, longest gap, runtime per clip).
- Done when: pilot looks right, full run finished, failures logged, tests pass (shape checks, determinism on 1 clip).

### 5.4 TRACK + ALIGN + CROP + TRIM  (re-computable from landmarks)
- Fill short detection gaps by linear interpolation (<= `max_gap_frames`); longer gaps => clip flagged, not silently fixed.
- Estimate a per-frame **similarity transform** (scale, rotation, translation) from stable landmarks (eye corners + nose tip) to a canonical template; **smooth the transform parameters and the mouth centre over time** (Savitzky-Golay or One-Euro; choose by measurement). Do not smooth the raw landmarks that QC uses.
- Warp to canonical space and crop a FIXED window centred on the smoothed mouth centre. Window size chosen from data (e.g. 99th percentile of mouth extent + margin) and confirmed visually; it must contain lips, jaw and cheeks for all speakers.
- Views (each is a config entry; stored as uint8 `[T,H,W,3]` `.npy`, RGB):
  - `mouth` — default 112x112 (training crops 96x96 / 88x88 at load time).
  - `face` — default 224x224 (for pretrained-style encoders and demos).
  - Adding a new view later must be a config change + re-run of this stage only.
- **Non-destructive temporal trim:** compute `start_frame`, `end_frame` from lip aperture (inner 13-14 distance / mouth width 78-308, smoothed) combined with audio speech segment when audio exists; pad by `trim_pad_s`; store indices + `trim_source` (`both|visual|audio|full_fallback`) in the manifest. The `.npy` always holds the full clip.
- Quantitative check: report median frame-to-frame crop-centre jitter (px) before vs after smoothing; the "after" number must be clearly lower.
- Output: `data/processed/<config_hash>/views/...`, `data/manifests/manifest_views.parquet`, contact sheet (12 clips x 8 evenly spaced mouth frames) — view it.
- Done when: pilot approved by Mahnoor visually, full run done, tests pass (output shapes/dtypes, trim indices within bounds, jitter metric).

### 5.5 QC  (flag, never delete)
Per clip metrics: detection rate, longest gap, head pose (yaw/pitch/roll), face size in original pixels (inter-ocular distance; proxy for the 50-70 cm distance), mouth-view sharpness (variance of Laplacian), brightness mean/std, under/over-exposure fraction, aperture range (p95-p5; catches clips where the mouth never moves), duration and speech duration, audio peak/RMS/clipping fraction/speech_present, optional audio-visual lag by cross-correlating audio energy with lip aperture.
- Status `pass | warn | fail` + `reasons` list. **First produce metric distributions and propose thresholds from percentiles; show them to Mahnoor; only then apply.** Thresholds must also respect the proposal constraints (front-facing, near-frontal yaw, reasonable face size).
- Optional later (only with Mahnoor's explicit approval; LOCAL models only, never external APIs): ASR-based check that the spoken phrase matches the intended label, used as a flag only, never as ground truth.
- Output: `data/manifests/qc.parquet`, `reports/qc_report.html`, galleries of the 24 worst clips per metric (contact sheets; view them).
- Done when: report generated, thresholds approved, status columns merged into the manifest, counts per status printed.

### 5.6 LABELS  (needs human-provided files)
Human-provided inputs (templates you generate; humans fill them):
- `configs/phrases.csv`: `phrase_id, urdu_text, roman_text, words (space-separated), n_words, minimal_pair_group, target_contrast, notes`.
- `configs/lexicon.csv`: `word, urdu_word, phonemes (space-separated)` — **hand-authored** by the team (vocabulary is tiny; this is more reliable than automatic G2P). You only validate it.
- `configs/speakers.csv`: `speaker_id, gender, facial_hair, glasses, notes` — anonymous IDs only.
- `data/manifests/labels.csv`: `clip_id, speaker_id, phrase_id, repetition`.
Validation: schema, referential integrity (every clip/phrase/speaker/word resolves), repetition counts per speaker x phrase, duplicate rows, every clip labelled.
Urdu text normalisation (apply to `urdu_text`, report what changed): Unicode NFC; strip bidi/zero-width marks (U+200E/U+200F/U+200C/U+200D etc.); map Arabic code points to Urdu forms (Arabic Yeh U+064A -> Farsi Yeh U+06CC, Arabic Kaf U+0643 -> Keheh U+06A9, Arabic Heh U+0647 -> Heh Goal U+06C1 where appropriate — check the Unicode names, do not trust this list blindly); handle diacritics (zabar/zer/pesh) consistently via config.
Encodings built and saved with a content hash: `class_id`, `word_ids`, `char_ids`, `phoneme_ids`; vocab files with a blank/pad token for CTC.
**CTC feasibility check (important):** for every phrase compute the minimum CTC input length (label length + required blanks for repeated symbols) and compare with available frames after the planned temporal downsampling factor (config). Fail loudly if any clip/phrase is infeasible. (One of the project's reference papers reports a LipNet-on-Urdu run where the CTC loss would not compute; this check removes that whole class of failure up front.)
Output: `data/manifests/manifest_labeled.parquet`, `reports/labels_report.md`.
Done when: all validations pass or produce a precise to-do list for the humans.

### 5.7 SPLITS  (speaker-disjoint)
- (a) Main split: train/val/test BY SPEAKER, stratified on speaker attributes (gender, facial hair), seeded, saved to `data/manifests/splits/<name>.csv`, versioned and **frozen** after Mahnoor approves (never regenerate silently).
- (b) Speaker-grouped K-fold CV (and leave-one-speaker-out as an option) — with ~20 speakers a single 3-4 speaker test set is high-variance; report mean +/- std later.
- (c) Novel-phrase split: phrases listed in `configs/novel_phrases.yaml` are held out of training entirely; validate that every word of each novel phrase appears in some training phrase. (Only meaningful for word/char/phoneme-level models, not closed-set phrase classifiers — note this in DECISIONS.md.)
- (d) `debug` split: 2 speakers x 5 phrases for smoke tests.
- (e) Source policy: whatsapp-source clips excluded from val/test by default (configurable); QC `fail` clips excluded from training by default (configurable).
- Leakage tests (must pass in pytest): no speaker in two partitions of one split; no sha256 duplicate across partitions; every phrase seen in training has >= `min_train_reps` clips; report class balance per partition.
- Done when: tests pass, balance tables printed, Mahnoor approves and the split is frozen.

### 5.8 DATASET + DATALOADER  (ML-ready)
- `ramz.data.RamzDataset(split, fold, view, label_mode, transform, trim=True)` with `label_mode in {class, ctc_char, ctc_word, ctc_phoneme}`. Returns a dict: `video [T,C,H,W] float32`, `length`, `label`, `label_text`, `clip_id`, `speaker_id`, `phrase_id`, `source_type`. Plus `collate_pad` (padding + lengths) and an option for fixed-length temporal resampling (for classifiers).
- Uses memory-mapped `.npy`, works with `num_workers>0`, deterministic with seeds.
- Normalisation statistics computed on the TRAIN partition only, saved with a hash.
- Train-only augmentation (all configurable): random crop 112 -> 96, horizontal flip, temporal speed perturbation (+/-10%) via frame drop/duplicate, time masking, brightness/contrast jitter, light gaussian noise, small random erasing. Eval: deterministic centre crop, no augmentation.
- `scripts/viz_batch.py` dumps augmented samples to `reports/` (view them).
- `scripts/overfit_smoke_test.py`: a tiny 3D-CNN overfits 16 clips (loss -> ~0). Purpose: prove data + labels + loader are correct end-to-end. It is NOT a results model.
- Done when: tests pass (shapes, dtypes, determinism, label round-trip, no NaN, length >= CTC minimum) and the smoke test overfits.

### 5.9 HARDENING + DOCS
- `README.md` (setup, one-command run order, data flow diagram), `scripts/run_all.py` (idempotent), `docs/DECISIONS.md`, `docs/DATASHEET.md` (collection, consent, composition, preprocessing, QC outcomes, known limitations), `pytest -q` green, pinned dependencies, git tag `v0.1.0-data-pipeline`.

## 6. Config defaults (STARTING POINTS — tune after looking at real data; record changes in DECISIONS.md)
| key | default | note |
|---|---|---|
| seed | 1337 | |
| target_fps | 25 | compatible with most public lip-reading checkpoints; 30 (native) is fine if pretrained models will never be used |
| landmarks.max_gap_frames | 5 | longer gaps => flagged |
| landmarks.min_detect_rate | 0.9 | placeholder, set from distribution |
| smoothing | savgol(window=7, poly=2) | compare with One-Euro by jitter metric |
| views.mouth | 112x112 RGB | train crop 96 / 88 |
| views.face | 224x224 RGB | |
| trim_pad_s | 0.25 | |
| session_gap_s | 60 | placeholder, check against the real gap distribution |
| qc.* | from percentiles | show Mahnoor first |
| splits.min_train_reps | 3 | placeholder |
| ctc.downsample_factor | 1 | set to the real model stride later |

## 7. Testing & definition of done (every stage)
`pytest -q` passes; stage report exists in `reports/`; contact sheet viewed with Read; failures logged; manifest columns documented; DECISIONS.md updated; git commit made; Status log updated.
Always test on tiny synthetic data (generate with ffmpeg) so tests run without the real videos.

## 8. Commands (planned — keep this list truthful, update when implemented)
```
python -m ramz.cli probe       [--limit N] [--force]
python -m ramz.cli audio       [--limit N]
python -m ramz.cli landmarks   [--limit N] [--workers N]
python -m ramz.cli crops       [--limit N] [--view mouth|face]
python -m ramz.cli qc
python -m ramz.cli labels      # validate + encode
python -m ramz.cli splits
python -m ramz.cli stats       # train-only normalisation stats
pytest -q
```

## 9. Environment (fill in during session 0 after auditing the machine)
- OS / CPU / RAM: TBD
- Python: TBD
- ffmpeg / ffprobe: TBD
- GPU (nvidia-smi): TBD (a lab GPU is available to the group)
- Free disk: TBD
- Key packages + versions (mediapipe, opencv, numpy, pandas, pyarrow, scipy, torch, av, librosa): TBD

## 10. Decision log + communication
- Keep `docs/DECISIONS.md`: for every non-obvious choice write **Decision / Why / Alternatives considered / Effect on training / One-paragraph answer Mahnoor can say to an evaluator** (short, easy words, plain paragraph).
- Mahnoor writes in Roman Urdu / English mix. Reply in English or Roman Urdu. NEVER use Hindi (Devanagari) script.
- She wants in-depth explanations in plain language alongside the technical detail, and wants you to be honest about problems and uncertainty. If something looks wrong in the data, say so clearly instead of papering over it.
- She optimises for the best possible results, not just a report-ready pipeline: proactively suggest better techniques/data choices, clearly marked as suggestions.
- At the end of every stage give a short summary: what was built, what you saw in the data, what surprised you, what you need from her.

## 11. Open questions (humans must answer; do not guess)
1. How was each clip's phrase and speaker recorded (sheet, order, protocol)? Needed for `labels.csv`.
2. Speaker list with anonymous IDs + gender / facial hair / glasses.
3. Final phrase list (Urdu text, Roman, minimal-pair groups, target contrasts).
4. Camera settings used (resolution, fps, orientation) and whether the WhatsApp-source clips should ever be used for evaluation.
5. Consent / IRB status for the collected videos and who may access them.
6. Final dataset size target (1,200+ vs the proposal's 4,000-10,000).

## 12. Status log (append newest at the bottom; keep entries short)
- 2026-11-12 — Initial handoff. Nothing implemented yet. Next: session 0 (environment audit + plan).
