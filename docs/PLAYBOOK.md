# Ramz Preprocessing Pipeline: Claude Code Playbook



This guide works with one other file:
- `CLAUDE.md` (repo root) is Claude Code's **memory**. It reads this file by itself at the start of every session, so it always knows what the project is, which rules apply, and where the work stopped.
- This `PLAYBOOK.md` (in `docs/`) is **your script**. It has the prompt for each stage, why the stage exists, and how to check the result.

---

## 1. The pipeline at a glance

```
Drive videos
   |
[1 Ingest+Probe] -> [2 Audio+Sessions] -> [3 Landmarks (cached)] -> [4 Align+Crop+Trim]
   |                                                                       |
   v                                                                       v
manifest_raw                                                    mouth view / face view
                                                                           |
[5 QC] -> [6 Labels] -> [7 Splits (speaker-disjoint)] -> [8 Dataset+DataLoader] -> [9 Hardening]
                                                                           |
                                                                (later) ML training
```

**What makes this "advanced" compared with a normal preprocessing script:**
1. **Landmarks are cached, crops are recomputed.** Face detection is the most expensive step, so it runs once. Changing the crop size, the smoothing, or adding a new "view" only re-runs Stage 4, which takes minutes.
2. **Nothing is destroyed.** Raw videos are read-only, trims are stored as frame numbers (videos are never cut), and QC only flags clips, it never deletes them.
3. **Multiple views.** Today it produces `mouth` (112x112) and `face` (224x224). If you later want a model that expects a 224 face crop, the data is already there.
4. **Speaker-disjoint splits plus cross-validation.** With only about 20 speakers, a single test split is very noisy, so K-fold is built in.
5. **Every choice lives in a config file, and every non-obvious decision is written to `docs/DECISIONS.md`.** In your viva you can answer "why did you do it this way?" for every step. Your evaluators are very technical, and this is your shield.

---

## 2. One-time setup (30 to 45 minutes)

**Step 1. Decide where to run it.** Run Claude Code on the machine that will hold the data and do the training (the lab GPU machine). In its terminal, check:
```
ffmpeg -version | head -1
python3 --version
nvidia-smi
df -h .
```
If `ffmpeg` is missing, Claude Code will tell you in Prompt 0, and it will ask before installing any system package.

**Step 2. Prepare the repo and put these two files in it.**
```
git clone https://github.com/mahnoorauf/ramz-urdu-vsr.git
cd ramz-urdu-vsr
mkdir -p docs
printf "data/\nreports/\n.cache/\n.env\n*.npy\n*.npz\n*.mp4\n*.wav\n" >> .gitignore
```
- `CLAUDE.md` goes in the repo **root**. The name must be exactly `CLAUDE.md`, because Claude Code only auto-loads it from there.
- `PLAYBOOK.md` goes in `docs/`.

Easiest way from the browser: on GitHub, use **Add file > Upload files** for `CLAUDE.md`. For the playbook use **Add file > Create new file**, type `docs/PLAYBOOK.md` as the name (typing `/` creates the folder), paste the contents, and commit. Then run `git pull` on the lab machine. If you prefer the terminal, copy both files over with `scp` and run `git add`, `git commit`, `git push`.

Keep the repo **private**. The videos show people's faces. Neither file contains passwords or the Drive folder ID, so committing them is safe.

**Step 3. Download the videos (rclone is the most reliable way).**
1. Install rclone: `curl https://rclone.org/install.sh | sudo bash` (or use your package manager).
2. Run `rclone config`: choose `n` (new remote), name it `ramzdrive`, storage type `drive`, leave client_id and client_secret empty, choose the **read-only** scope, and for `root_folder_id` paste the part of your Drive folder link that comes after `/folders/`. Accept the defaults for the rest. A browser opens: **log in with the account that owns the folder** (your FAST account).
3. If the machine is headless (terminal only), answer `n` to auto-config, run `rclone authorize "drive"` on your laptop, and paste the token back.
4. Test it: `rclone lsf ramzdrive: | head`
5. Download: `rclone copy ramzdrive: data/raw --progress --transfers 4`
6. Verify: `ls data/raw | wc -l` should match the file count in Drive. Then run `chmod -R a-w data/raw` so no file can be changed by accident.
7. Never commit the folder ID. If you need it in a file, put `RAMZ_DRIVE_FOLDER_ID=...` in the gitignored `.env`.

*If FAST's Google Workspace blocks rclone with an "app blocked" message:* open the folder in the browser, select everything and use Download (Drive builds zip files in several parts), then unzip into `data/raw/`. Do not use `gdown --folder`, because it is usually limited to 50 files.

**Step 4. Check the Drive folder's sharing (important).** Drive's metadata shows this folder's visibility as `UNLISTED`, which usually means anyone with the link can view it. These are videos of people's faces, and consent/IRB applies. Go to Share > General access and set it to **Restricted**, then give access only to the group members and the supervisor.

**Step 5. Start Claude Code** from the repo root. Use **Plan mode** for Prompt 0 (Shift+Tab cycles the mode) so it only plans and does not write anything yet.

---

## 3. What I saw in your Drive folder (honest findings)

I looked at the folder's file listing (metadata only). I did not watch the videos, so everything below is based on filenames and sizes, and Claude Code must confirm it with ffprobe.

- **At least ~190 videos.** I only saw the first two pages of the listing and more pages remained, so Stage 1 will give the real count. It is a flat folder with no subfolders and no label or CSV files.
- **Two kinds of filenames.** Most are `PXL_YYYYMMDD_HHMMSSmmm.TS.mp4` (Pixel phone originals, about 4 to 10 MB). A few are `VID-2026xxxx-WAxxxx.mp4` (WhatsApp naming, about 0.6 to 0.9 MB, so probably compressed and lower resolution).
- **Recording dates in the filenames:** 5, 9 and 10 November.
- Consecutive PXL timestamps are about 4 to 5 seconds apart, so each file probably holds **one utterance** (still to be confirmed).

**What this means: five risks the pipeline has to protect you from.**
1. **No labels in the folder.** Filenames carry no speaker or phrase. If we guess, the model trains on wrong labels. That is why Claude Code is instructed never to guess labels. It only produces a template that you and the team fill in (or confirm), using your recording sheet (see Section 5).
2. **Without speaker IDs there are no valid splits.** The proposal requires speaker-independent evaluation. If clips from one speaker land in both train and test, accuracy will look falsely high ("leakage"). Stage 7 exists for this reason.
3. **The WhatsApp videos are a domain shift.** Compression removes lip detail. We flag them and keep them out of the test set by default. The final call is yours.
4. **Hidden phone-video traps:** variable frame rate and rotation metadata (a phone records in portrait and stores a "rotate" tag). Ignoring these gives sideways crops or wrong timing. Stage 1 probes both and assumes nothing.
5. **Privacy.** Face videos, crops and contact sheets stay in gitignored folders and are never uploaded to any external API. Your supervisor asked for a GPT/Llama lip-reading test. If that would mean sending videos to an external service, confirm the consent situation first.

---

## 4. The prompts (each stage: why it exists, what to paste, how to check)

Every prompt refers to a section of `CLAUDE.md` (5.x), so the prompts themselves stay short. In every new session, start with this line:

> `Read CLAUDE.md fully and the last 3 Status log entries, then continue.`

### Prompt 0: Kickoff (Plan mode, no code)

**Why:** Claude Code has to know what is actually on the machine (Python, ffmpeg, GPU, disk). Otherwise it will build things that cannot run there.

```
Read CLAUDE.md completely, then docs/PLAYBOOK.md. Do NOT write pipeline code yet.

1. Audit this machine: OS, CPU/RAM, Python version, ffmpeg/ffprobe, GPU (nvidia-smi), free disk, and which of these are installed with versions: mediapipe, opencv-python, numpy, pandas, pyarrow, scipy, librosa, torch, av.
2. Show the repo tree and git status. Confirm .gitignore covers data/, reports/, .cache/, .env and that data/raw exists and is read-only.
3. Propose, as a plan only: the exact repo layout, a pinned dependency list that matches THIS machine, and the CLI names for each stage.
4. List anything in CLAUDE.md that looks wrong, risky or missing for this machine.
Wait for my approval before creating anything.
```
**Check:** the plan should state the ffmpeg, mediapipe and torch versions clearly. After you approve, tell it: *"Approved. Fill the Environment section of CLAUDE.md, create the layout, install dependencies, commit."*

### Prompt 1: Ingest + Probe (CLAUDE.md 5.1)

**What happens:** every video gets an "ID card": a hash (to catch duplicates), duration, fps, resolution, rotation, whether the frame rate is variable, whether it has audio, and its source (Pixel or WhatsApp). Everything goes into one `manifest_raw.parquet`, which is the single source of truth for every later stage.

```
Implement Stage 5.1 (INGEST + PROBE) exactly as specified in CLAUDE.md.
Videos are in data/raw/ (read-only, never modify). Build manifest_raw.parquet with sha256, clip_id, source_type, capture time parsed from filename, and all ffprobe fields including rotation and VFR detection. Mark duplicates, do not drop them.
Write reports/ingest_summary.md with tables by source_type (count, resolution, fps, duration min/median/max, bitrate) and lists of VFR, rotated, no-audio and duplicate files.
Add pytest tests using tiny synthetic ffmpeg videos (filename parsing, VFR detection).
Run with --limit 5 first and show me the output, then run on everything.
At the end tell me plainly: duplicates, VFR files, rotated files, files without audio, durations that look odd, anything surprising.
```
**Check:** the number of manifest rows should equal `ls data/raw | wc -l`. In the summary, is the fps and resolution the same across all PXL files? How much smaller are the WhatsApp resolutions? Are durations around 3 to 6 seconds (one utterance each)? If some file is 30+ seconds long, it may contain several utterances, so tell me.

### Prompt 2: Audio + Sessions (CLAUDE.md 5.2)

**What happens:** audio is extracted as 16 kHz wav. The audio is **never fed to the model** (a proposal rule); it is only for timing and QC. Then clips are grouped into "sessions" using gaps in capture time, so you can easily see where each speaker's recording starts. **A session is not a speaker**; it is only a helper.

```
Implement Stage 5.2 (AUDIO + SESSIONS) per CLAUDE.md.
Extract 16 kHz mono wav per clip. Do simple energy-based speech/no-speech detection (no heavy models). Group clips into sessions using capture-time gaps from config; WhatsApp clips without time go to session unknown_wa.
Generate labels_template.csv with speaker_id, phrase_id and repetition left EMPTY, and reports/sessions_contact_sheet.png (3 frames per session). Do not invent any speaker or phrase labels.
Show me the session size histogram and open the contact sheet with the Read tool and describe what you see.
```
**Check:** each session on the contact sheet should show one person. If a session contains two people, lower `session_gap_s`. **Also compare session sizes with your recording sheet:** if every speaker recorded 30 phrases with k repetitions, each session should have exactly `30 x k` clips. A session that does not match means a clip is missing or extra, and order-based labelling would be risky there.

### Prompt 3: Landmarks (CLAUDE.md 5.3)

**What happens:** MediaPipe finds 478 points on the face in every frame (lips, eyes, nose, jaw). Frames are decoded straight from ffmpeg, **with no intermediate re-encoded video** (otherwise quality drops twice). All points are cached in `.npz` files, along with head pose and, if available, blendshapes such as `jawOpen`, which is a good "mouth open or closed" signal later.

```
Implement Stage 5.3 (LANDMARKS) per CLAUDE.md.
Decode with ffmpeg rawvideo piped at target_fps with autorotate, no intermediate re-encoded videos. Use MediaPipe Face Landmarker in VIDEO mode (or legacy face_mesh if that is all that is installed, and record that in docs/DECISIONS.md). Verify the landmark indices listed in CLAUDE.md against the installed mesh map before using them.
Cache per clip to data/interim/landmarks/<clip_id>.npz with metadata. Log failures to failures.csv, never crash the batch.
Run --limit 5, render a contact sheet with landmarks drawn on 4 frames per clip for 12 clips, open it with Read and tell me honestly if the lips are tracked correctly (including for WhatsApp clips, glasses, beards). Then run everything with --workers and report detection-rate distribution and runtime.
```
**Check:** the lip points should sit on the lips. Pay special attention to speakers with beards or glasses; that is your research angle (the dataset is stratified by facial hair).

### Prompt 4: Align + Crop + Trim (CLAUDE.md 5.4)

**What happens (the most important stage):**
- **Smoothing:** landmarks tremble slightly from frame to frame. If the crop box followed them directly, the video would jitter, which is noise for the model. So the transform and the mouth centre are smoothed over time.
- **Alignment:** if the head is tilted, closer or farther, the lip size and angle change. Using the eyes and nose, a similarity transform moves the face to a "canonical" position, and then a **fixed-size window** is cropped around the mouth. This puts every speaker's lips at a similar scale.
- **Views:** `mouth` at 112x112 (random-cropped to 96 or 88 during training) and `face` at 224x224.
- **Trim:** lip opening (inner lip distance divided by mouth width) and audio together say when speech starts and ends. Only the **frame numbers** are saved, the video is not cut, so you can change the padding later.

```
Implement Stage 5.4 (TRACK + ALIGN + CROP + TRIM) per CLAUDE.md.
Work only from the cached landmarks; do not re-run detection. Fill gaps <= max_gap_frames, smooth the similarity-transform parameters and mouth centre, warp to canonical space and crop a fixed window. Choose the window size from the data (percentile of mouth extent + margin) and justify it. Produce views `mouth` (112x112 RGB) and `face` (224x224 RGB) as uint8 .npy under data/processed/<config_hash>/views/.
Compute non-destructive trim indices (start_frame, end_frame, trim_source) from lip aperture + audio speech segment, with trim_pad_s padding.
Report median frame-to-frame crop-centre jitter before vs after smoothing for savgol and One-Euro and pick the better one with a measured justification.
Run --limit 5 and render a contact sheet (12 clips x 8 evenly spaced mouth frames). Open it with Read and tell me if the whole mouth + jaw is always inside the crop, and whether the trimmed range looks like the actual speech. Wait for my OK before the full run.
```
**Check:** on the contact sheet the lips should be centred in every frame, the jaw should not be cut off, and the crop should not jump between frames. Send me the contact sheet and I will look too. Then say: *"OK, run the full set."*

### Prompt 5: QC (CLAUDE.md 5.5)

**What happens:** each clip gets numbers: in how many frames the face was found, how far the head is turned (the proposal requires front-facing), how big the face is (a proxy for distance), blur, lighting, whether the mouth never moved (an empty recording), and audio clipping. Then a pass/warn/fail label **with the reasons**. Nothing is deleted.

```
Implement Stage 5.5 (QC) per CLAUDE.md.
Compute all QC metrics, but FIRST only produce the metric distributions (histograms + percentiles) and propose thresholds from percentiles, tied to the proposal constraints (front-facing, ~50-70 cm). Show them to me and wait for approval before applying any thresholds.
After approval: write qc.parquet with status and reasons, reports/qc_report.html, and galleries of the 24 worst clips per metric as contact sheets. Open the galleries with Read and tell me whether the flagged clips really are bad.
```
**Check:** in the "worst clips" galleries, are the flagged clips really bad? If good clips are failing, the threshold is too strict. That decision is yours, not Claude's.

### Prompt 6: Labels (CLAUDE.md 5.6)

**What happens:** this is where **human information** enters: which clip belongs to which speaker and which phrase. The pipeline only gives templates and validates them. Your **30-phrase recording sheet** becomes `configs/phrases.csv`. Urdu text is also normalised (Arabic and Urdu characters that look alike, such as ي and ی, must be unified, or the model treats them as different letters). A phoneme lexicon (the phonemes of each word) is needed too. The vocabulary is small, so **writing it by hand** is more reliable than automatic grapheme-to-phoneme tools.

**One special check, CTC feasibility:** CTC loss only works when the number of input frames is not smaller than the label length. One of your reference papers (#5, the Urdu LipNet work) reports that their CTC loss would not compute. We catch this class of problem up front.

```
Implement Stage 5.6 (LABELS) per CLAUDE.md.
Generate templates (do not fill them with guesses): configs/phrases.csv, configs/lexicon.csv, configs/speakers.csv. Then implement validation of those plus data/manifests/labels.csv: schema, referential integrity, repetition counts per speaker x phrase, duplicates, every clip labelled.
Implement the Urdu text normalisation described in CLAUDE.md and print a report of exactly which characters were changed.
Build class_id / word_ids / char_ids / phoneme_ids encodings and vocab files (with blank/pad token) and save them with a content hash.
Implement the CTC feasibility check (min required input length vs frames after downsample factor from config) and fail loudly on any infeasible phrase.
If any human-provided file is missing or incomplete, stop and give me a precise to-do list.
```
**Check:** fill the template files with the team first (see Section 5), then run this stage. If validation fails, fix the items on Claude Code's list.

### Prompt 7: Splits (CLAUDE.md 5.7)

**What happens:** train/val/test are split **by speaker**, for example 14/3/3 speakers. K-fold cross-validation is included too: a 3-speaker test set is noisy, so reporting the mean and standard deviation over different test combinations is more honest. There is also a **novel-phrase split** that tests the proposal's "novel combinations of known words" goal (it only makes sense for word, character or phoneme-level models; a closed-set phrase classifier cannot predict a phrase it has never seen). And a small `debug` split for fast experiments.

```
Implement Stage 5.7 (SPLITS) per CLAUDE.md.
Create: (a) main speaker-disjoint train/val/test split stratified by gender and facial hair; (b) speaker-grouped K-fold CV and a leave-one-speaker-out option; (c) novel-phrase split driven by configs/novel_phrases.yaml with validation that all words of each novel phrase occur in training phrases; (d) a debug split (2 speakers x 5 phrases); (e) the source policy (whatsapp clips excluded from val/test, QC-fail clips excluded from training, both configurable).
Write the leakage tests in pytest (no speaker in two partitions, no sha256 duplicates across partitions, min_train_reps per phrase) and print class-balance tables per partition.
Do NOT freeze the split; show me the tables and wait for my approval.
```
**Check:** look at the balance tables: every partition should contain every phrase with a few examples. When you are happy, say: *"Freeze main split v1."*

### Prompt 8: Dataset + DataLoader (CLAUDE.md 5.8)

**What happens:** this is where the data pipeline meets the ML pipeline. A `RamzDataset` reads the manifest, the split and the view, and hands ready tensors to the model. Changing the label mode makes the same data work for classification or CTC (character, word or phoneme). Normalisation statistics are computed **from the train partition only** (otherwise information leaks from the test set). Augmentation is used only in training; evaluation uses a centre crop only.

**Smoke test:** a tiny 3D-CNN is made to overfit 16 clips (loss close to 0). This is not for results. It proves that data, labels and loader are correct end to end. If it cannot overfit, the problem is in the data or labels, not in the model.

```
Implement Stage 5.8 (DATASET + DATALOADER) per CLAUDE.md.
Build RamzDataset with label_mode in {class, ctc_char, ctc_word, ctc_phoneme}, collate_pad, optional fixed-length temporal resampling, train-only normalisation stats saved with a hash, memory-mapped loading, num_workers>0 support and deterministic seeding.
Implement the train-only augmentations and deterministic eval transforms from CLAUDE.md, plus scripts/viz_batch.py; open the augmented sample images with Read and tell me if anything looks unrealistic (e.g. the mouth cut off).
Add pytest tests: shapes, dtypes, determinism, label round-trip, no NaN, length >= CTC minimum.
Then write scripts/overfit_smoke_test.py (tiny 3D-CNN, 16 clips) and run it on the debug split. Report the loss curve.
```

### Prompt 9: Hardening + docs (CLAUDE.md 5.9)

**What happens:** the pipeline is made so that Rabail or anyone else can rebuild exactly the same data with one command, and so that you can show evaluators that everything is documented. `DATASHEET.md` can go almost directly into your report's dataset chapter.

```
Implement Stage 5.9 (HARDENING + DOCS) per CLAUDE.md.
Write README.md (setup, run order, data-flow diagram), scripts/run_all.py (idempotent), pin dependencies, make sure `pytest -q` is green, complete docs/DECISIONS.md (every decision with: Decision / Why / Alternatives / Effect on training / a short plain-words answer I can say to an evaluator) and docs/DATASHEET.md (collection, consent, composition, preprocessing, QC outcomes, known limitations). Update the Status log, commit, and tag v0.1.0-data-pipeline.
```

---

## 5. What only you and the team can answer (blockers)

You already have a **recording sheet with 30 phrases**, which solves the biggest blocker. Still needed **before Stage 6** (Stages 1 to 5 run fine without these, so do not wait):

1. **The 30 phrases from the sheet**, as text or a photo, to build `configs/phrases.csv`.
2. **The recording protocol:** did every speaker record in the sheet's order? How many repetitions per phrase? Was there a gap or a new session between speakers?
3. **Speaker list:** an anonymous ID (`spk001`...) plus gender, facial hair and glasses.
4. **Minimal-pair groups and target contrasts** for the phrases (for example aspirated vs unaspirated, retroflex vs dental). This matters for your central research question, so that later you can report accuracy per contrast.
5. **Camera settings** (resolution, fps, orientation), and whether the WhatsApp clips will ever be used for evaluation.
6. **Consent/IRB status** and who is allowed to view these videos.
7. **Dataset size target:** 1,200+ clips or the proposal's 4,000 to 10,000? (The proposal and the group chat disagree. This was already on your open verification list.)

---

## 6. Habits for working with Claude Code (because it does not remember)

1. **End of every session:** *"Update the Status log in CLAUDE.md (what is done, what is next, anything blocked), then commit."*
2. **Start of every new session:** *"Read CLAUDE.md fully and the last 3 Status log entries, then continue."*
3. **Commit after every stage**, so you can go back if something breaks.
4. **Always run the pilot (`--limit 5`) first**, then the full run.
5. **Look at the images yourself.** Send me the contact sheets too. Numbers alone can mislead.
6. **If it drifts out of scope** (open-vocabulary ASR, using audio as a model input, and so on), stop it. The proposal's exclusions say exactly this.
7. **Review loop:** paste each stage's summary and contact sheet here, and I will check that nothing was missed.

---

## 7. What comes next (the ML pipeline hooks are already in place)

Once Stage 8 is done, the training pipeline is just a layer on top:
- **Several models from the same data:** a spatiotemporal CNN (3D conv + ResNet) with a BiGRU or Transformer and CTC (character or phoneme level), a closed-set phrase classifier, and a pretrained-style encoder on the `face` view. All of this by switching `label_mode` and `view`.
- **The proposal's comparison:** visual-only vs grammar-constrained vs LM-assisted decoding, on speaker-disjoint cross-validation.
- **Metrics:** phrase accuracy, WER/CER, per-speaker and per-source breakdowns, and **per-contrast accuracy**, which directly tests your "invisible phoneme contrast" hypothesis.
- **Seed and config logged with every run**, so every number can be reproduced.

The training stage will get its own `CLAUDE.md` section and playbook later, once the data pipeline gives the green signal.
