# Adding the 258 unprocessed Drive videos (2026-12-10)

Run on Machine 2 (your laptop) in `D:\Ramz\ramz-urdu-vsr`, ideally with Claude Code in VS Code, which follows
CLAUDE.md. Faces and audio stay on the laptop (hard rule 4).

## What is missing (Drive check, 2026-12-10)

The Drive folder `Ramz-videos` has 403 videos. 141 are in `raw_manifest.csv` as Drive files (all still on Drive, same sizes) and 4 more are the pilot clips already processed from `data/raw/pilot/` (same names and sizes; they were uploaded to Drive on 2026-11-09, which answers Open question 7). So 145 are done and **258 are new**. Exact list: `docs/new_videos_2026-12-10.csv` (pilot clips already removed).

| group | videos not yet processed |
|---|---|
| Nov 5-10 sessions (Pixel 125, WhatsApp 5, other phone 5 + 2 long recordings) | 137 |
| Other phone, 2026-11-15 | 60 |
| Other phone, 2026-11-23 (55 in the main folder + 5 in the `processed` subfolder) | 60 |
| Long recording `20261103_135315.mp4` (uploaded 2026-12-09) | 1 |
| **Total** | **258** |

The Nov 5-10 half was uploaded BEFORE the 2026-11-15 download, and 141 of 282 were missed (4 of them the pilot clips, already processed from `data/raw/pilot/`), spread through every
session. Most likely Drive split the folder download into two zips and only one was unzipped. Long recordings now on
Drive and not processed: `20261104_195103.mp4` (363 MB), `20261105_095858.mp4` (190 MB; recorded one minute before
`20261105_095957`, so probably the missing P01-P15 of speaker B, Open question 9) and `20261103_135315.mp4` (205 MB).

## Before you start (answer these; the pipeline cannot guess them)

1. Did the Nov 15 and Nov 23 recordings use the same 30-phrase sheet (P01-P30) or new phrases? If new, add the session
   patterns to `labels.session_phrase_sets` in `configs/pipeline.yaml` (otherwise they are matched to P01-P30 only).
2. Who are the speakers in the new sessions (new people, or some of S01-S13)?

## Steps

1. **Download.** In Drive, download `Ramz-videos` AND the 5 mp4 files in `Ramz-videos/processed` (not the v1 zips).
   Drive may give you **several zip files**: unzip **all** of them. Copy only the 258 files listed in `docs/new_videos_2026-12-10.csv` into
   `data/raw/Ramz-videos/` (flat, never replace or rename the existing 141). About 2.6 GB.
2. **Ingest.** `ramz ingest --workers 4`. The manifest diff must show exactly 258 added and 0 removed or changed files
   (`git diff --stat data/metadata/raw_manifest.csv`). Commit it with a one-line reason (hard rule 14).
3. **Audio.** `ramz audio --workers 4`.
4. **Segments (long recordings).** `ramz segments`, then open `data/interim/segments/review.html`, approve or fix the
   new segments, save the download as `data/metadata/segment_labels.csv`.
5. **Speakers.** `ramz label speakers`, open the page, assign speaker IDs (existing S01-S13 where it is the same
   person, S14 onwards for new people), save `data/metadata/speakers.csv`.
6. **Labels.** `ramz label draft` (Whisper `small` on the laptop, roughly 30-60 min for ~260 clips), review
   `data/interim/labels/review.html` (approve the high-confidence ones quickly, check the flagged ones), save the
   review, then `ramz label finalize` and `ramz label encode`.
7. **Landmarks, views, QC.** `ramz landmarks --workers 4` (~10 min per 190 clips), `ramz views --workers 4`,
   `ramz qc`. Look at the contact sheets (hard rule 8).
8. **Splits.** `ramz splits` (sticky: S01-S13 keep their folds, new speakers are placed). Freeze as v2 only after you
   look at the balance table: `ramz splits --freeze --by Mahnoor`.
9. **Export.** `ramz export` and `ramz export --mp4`, upload to Drive `processed/v2`.

## For tomorrow's evaluation (realistic)

Steps 1-4 and 7 are machine work. Steps 5-6 need your eyes and are the slow part. Retraining A, B and C on the new data
and re-scoring takes the lab GPU. If time runs out, present the v1 results (188 clips, 13 speakers) as the measured
numbers, and say the dataset has grown to 403 raw videos, with the new ones preprocessed / being labelled for the next
round. That is honest and still shows progress.
