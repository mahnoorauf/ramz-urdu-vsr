# Ramz Preprocessing Pipeline: Playbook

*For Mahnoor. Last updated: 12 Nov 2026.*

How to use this:
- `CLAUDE.md` (repo root) is Claude Code's memory: the goal, rules and full spec of every stage. Claude Code reads it automatically.
- `docs/PROJECT_CONTEXT.md` is background on the whole FYP.
- This file is your script: one prompt per stage, why the stage matters, and what to check before moving on.

## Every session

Start of a new session:
```
Read CLAUDE.md fully and the last 3 Status log entries, then continue.
```
End of every session:
```
Update the Status log in CLAUDE.md (done, next, blocked), then commit.
```

## Order

```
Stage 0 Setup
Stage 1 Inspect + ingest        -> send me REPORT.md + a few contact sheets
Stage 2 Audio + sessions
Stage 3 Labelling               -> needs phrases.csv + recording order from you
Quick slice: Stages 4-8 on 2-3 speakers (rough, to catch problems early)
Stages 4-8 properly on everything
Stage 9 Any-video path (demo preprocessing)
Stage 10 Hardening + tools
```

---

## First message ever (Plan mode: Shift+Tab until it says plan mode)

```
Before doing anything, read CLAUDE.md, docs/PROJECT_CONTEXT.md and docs/PLAYBOOK.md completely.
Then answer briefly in your own words:
1. The goal of this pipeline and what "any reasonable video" means.
2. The hard rules you must never break.
3. The stages in order and what each produces.
4. What you need from me, and which stage each item blocks.
5. Anything in these files that looks inconsistent, risky or unclear.
Do not write code or create files yet.
```
**Check:** if any answer is wrong, correct it before continuing.

---

## Stage 0. Setup
**Why:** Claude Code must build for the machine you actually have (Python version, ffmpeg, GPU, disk).
```
Do Stage 0 from CLAUDE.md. First audit the machine and show me a plan (layout, pinned dependencies matched to this machine, CLI names). Wait for my approval, then create everything, fill Section 10 (Environment) of CLAUDE.md, run pytest, and commit.
```
**Check:** `.gitignore` covers `data/`, `reports/`, `.cache/`, `.env`; ffmpeg works; the GPU is detected.

## Stage 1. Inspect + ingest
**Why:** you can't design preprocessing or labels for videos nobody has looked at. This stage gives every video an ID card and has Claude Code actually look at frames of every clip.
```
Do Stage 1 from CLAUDE.md. Pilot on --limit 5 and show me, then run on all videos. Open every contact sheet with Read. Write reports/inspection/REPORT.md with totals, formats by source, a per-session table, problem clips with reasons, and concrete recommendations: what to keep, what to re-record, what to ask the uploader for, and what our recording guide for the team should say. Be honest and specific. Do not guess labels.
```
**Check:** manifest rows = number of files. Paste REPORT.md and 2-3 contact sheets to Claude chat for review.

## Stage 2. Audio + sessions
**Why:** sessions (clips grouped by recording time) are how you map clips to speakers. Session sizes are checked against 30 x repetitions to catch missing or extra clips before labelling.
```
Do Stage 2 from CLAUDE.md. Show me the capture-gap distribution before choosing session_gap_s. Then show the session size table, which sessions do not fit 30 x N, and open one contact sheet per session.
```
**Check:** one person per session; odd-sized sessions noted.

## Stage 3. Labelling
**Before running it,** verify the draft `minimal_pair_group` and `target_contrast` columns in `data/metadata/phrases.csv` (the single source of truth for phrases) and have the recording sheet at hand.
**Why:** wrong labels silently ruin every model. Clips were recorded in random order, so local Whisper transcription is the main labelling signal, and your review of the recording sheet is the final word.
```
Do Stage 3 from CLAUDE.md. Clips were recorded in random phrase order; the phrase per clip is on the recording sheet.
Follow the steps exactly: speakers first (wait for my confirmation), then Whisper large-v3 labels, then the report (wait for my approval). Only after I approve, copy the files into data/dataset/ with the S01_P01_T1 naming and write data/metadata/labels.csv. Then do the text normalisation, encodings and the CTC feasibility check.
```
**Check:** per-speaker phrases x repetitions table looks complete; review every low-confidence clip yourself before approving.

## Quick slice (after Stage 3, on 2-3 speakers)
**Why:** running every stage roughly on a small subset finds problems (bad crops, label mismatch, loader bugs) in days instead of at the end.
```
Run Stages 4 to 8 quickly on speakers S01-S03 only, using defaults and minimal polish. The goal is to find problems early: show me the landmark and mouth-crop contact sheets, and run the overfit smoke test. List every problem you hit and what the full implementation must handle.
```

## Stage 4. Landmarks
**Why:** face points are the most expensive step, so they are computed once and cached. Two-pass detection makes small or distant faces work.
```
Do Stage 4 from CLAUDE.md, following Section 4 (robustness). Verify the landmark indices against the installed mesh map first. Pilot on --limit 5, show the landmark contact sheet (include beards, glasses and WhatsApp clips) and tell me honestly if the lips are tracked correctly. Then run everything and report detection rates and runtime.
```
**Check:** lip points sit on the lips in every tile.

## Stage 5. Align, crop, views, trim
**Why:** this decides what the model sees. Alignment puts every mouth at the same size and place; smoothing removes jitter; the `mouth_pretrained` view must match the pretrained model's preprocessing exactly, or pretrained weights will perform badly.
```
Do Stage 5 from CLAUDE.md. Choose the crop size from the data and justify it. For mouth_pretrained, find the preprocessing code of the public pretrained lip-reading model (auto-AVSR / LRS3-style) and replicate it exactly; tell me the source. Report jitter before/after for both smoothers and pick by measurement. Pilot on --limit 5, show the 12 x 8 mouth contact sheet, and wait for my OK before the full run.
```
**Check:** mouth centred in every frame, jaw not cut off, no jumping between frames, trim range matches the speech.

## Stage 6. Quality control
**Why:** flags bad clips with reasons instead of deleting them, so you decide what to exclude.
```
Do Stage 6 from CLAUDE.md. First show me the metric distributions and your proposed thresholds. Wait for my approval, then apply them, build the QC report and open the worst-clip galleries; tell me whether flagged clips really are bad.
```
**Check:** if good clips are failing, loosen the threshold. The decision is yours.

## Stage 7. Splits
**Why:** speaker-disjoint splits are the only honest evaluation; K-fold gives mean +/- std instead of one lucky number.
```
Do Stage 7 from CLAUDE.md. Show me the balance tables and leakage test results. Do not freeze anything until I approve.
```
**Check:** every phrase present in every partition. When happy: `Freeze main split v1.`

## Stage 8. Dataset + DataLoader
**Why:** this is where preprocessing hands data to every model. Degradation augmentation is what makes the model handle low-quality videos.
```
Do Stage 8 from CLAUDE.md, including the degradation augmentations and the degraded robustness test sets. Open the augmented sample images and tell me if anything looks unrealistic. Run the overfit smoke test on the debug split and show the loss curve.
```
**Check:** smoke test loss goes close to 0. If not, the problem is in data or labels.

## Stage 9. Any-video path
**Why:** this is your goal: give it a messy video and it still produces clean lip input, one segment per spoken phrase, or a clear message about why it can't.
```
Do Stage 9 from CLAUDE.md. Build the messy-video test set and show me the results: utterances found vs expected, and the messages produced for bad inputs.
```

## Stage 10. Hardening + tools
```
Do Stage 10 from CLAUDE.md: golden set tests, the Streamlit review app, dataset versioning, the mouth-only export, README, run_all.py, DECISIONS.md (with "Report impact" lines), DATASHEET.md. Make pytest green, update the Status log, commit, and tag v0.1.0-data-pipeline.
```

---

## Recording guide for the team (send after Stage 1)
Claude Code's Stage 1 report will add specifics. Baseline:
- Phone in portrait for everyone (139 of 141 clips already are), at mouth height, 40-60 cm away, on a stand.
- Hold or tape the phrase list at camera height, right next to the lens (in the long recordings the speaker looks down to read between phrases, which tilts the head).
- Never delete, rename or overwrite files on Drive: the dataset is add-only. If a take is bad, note it on the sheet and upload the retake next to it.
- Face fully in frame, looking at the camera; no hand, mic, hair or mask near the mouth.
- Even light on the face (face a window or lamp; no strong light behind).
- One second of closed mouth before and after each phrase.
- One phrase per clip, in sheet order; if you make a mistake, re-record and note it.
- Upload the original file to Drive from the phone's gallery or by USB, never via WhatsApp (720p, 10x lower bitrate, irregular frame rate).
- Each person in their own session; write the anonymous person ID, phrase ID and take for every clip on the sheet while recording.
- Do not read the phrase aloud before the speaker says it. Show it on a card at camera height (next to the lens) instead; if someone must read it aloud, start the recording only AFTER the prompt. (Stage 3 found an off-camera voice reading almost every phrase first: the clips then contain the prompter's voice and frames where the speaker is only listening.)
- More repetitions per phrase help results more than anything else (aim for 3-5 per speaker).
- Mix phones and people. Record some women on the Pixel and some men on the other phone. Today all 3 women were recorded on the other phone and all men on the Pixel, so a female / male difference cannot be told apart from a phone difference (Stage 7).
- Record more of the thin phrases: P10 *kitab lao* has only 2 clips in the whole dataset, P27 has 3, and P07 and P22 have 4. Below 3 clips per phrase, some test folds have too few training examples.

## Things only you can provide
1. Verified minimal-pair groups and target contrasts in `data/metadata/phrases.csv` (currently drafts).
2. The recording sheet (phrase per clip) and repetitions.
3. Speaker attributes (gender, facial hair, glasses) in `data/metadata/speakers.csv`.
4. Whether WhatsApp clips may be used for evaluation, and whether originals can be obtained.
5. Confirmation that every speaker signed a consent form.
