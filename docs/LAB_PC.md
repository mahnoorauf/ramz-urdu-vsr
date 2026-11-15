# Lab PC (Machine 1) runbook: re-check with Whisper large-v3

Why: Machine 2 (Mahnoor's laptop, 7.8 GB RAM) cannot run Whisper large-v3, so every Whisper-based label was drafted
with `small` and is marked `needs_large_v3_check` (D018). The lab PC (31.7 GB RAM) runs large-v3. Mahnoor's manual
work does NOT have to be repeated: speakers, segment review, golden set and label review are committed CSVs in
`data/metadata/`. She only looks at the clips where large-v3 disagrees with a label she already approved.

## Before going to the lab PC (on Machine 2, not built yet)

1. **Freeze the approved segment ranges** in a committed file (`data/metadata/segments_frozen.csv`: segment_id,
   clip_id, parent_clip_id, start/end and padded times, frames, phrase_id, take). Today the ranges only live in the
   git-ignored `data/manifests/segments.parquet`, and re-cutting on another machine (other Whisper model, other CPU)
   can move a boundary by a few milliseconds: the segment then gets a new clip_id and her approval no longer matches.
   `ramz segments` must reuse the frozen ranges and never re-cut approved recordings (only with an explicit
   `--resegment`).
2. **Build `ramz label recheck`**: re-transcribes the APPROVED clips and segments (same lip windows, same frozen ranges)
   with large-v3, matches against phrases.csv, and lists only the clips where large-v3's best phrase differs from the
   approved label (or is not confident). Output: a short review page with the same three buttons (keep / wrong phrase /
   exclude) and a committed `data/metadata/large_v3_recheck.csv`. `ramz label finalize` then clears
   `needs_large_v3_check` for every clip that was re-checked.

## On the lab PC

1. `git pull` on `main`. Never use the old lab checkout's own data folders as the truth: the tracked
   `data/metadata/raw_manifest.csv` is (hard rule 14).
2. Environment: Python 3.12 `.venv`, `python -m pip install -r requirements.lock.txt` then
   `python -m pip install -e . --no-deps` (faster-whisper is now a core dependency). `ramz env`, `python -m pytest -q`.
3. Raw videos (add-only, never delete or rename anything):
   - Copy the lab's old `data/interim/inventory.csv` aside, then run `ramz compare-manifest <that inventory.csv>`.
     It lists the lab files missing from the Drive set and vice versa (the Drive set differs from the lab set:
     pixel -1, whatsapp +2, other_phone -1).
   - Files that exist only on the lab PC are real recordings: upload them to Drive (add-only) and tell Mahnoor; they
     become new clips (Stages 1-3 for them only).
   - Put the Drive set in `data/raw/Ramz-videos/` and the 6 pilot clips in `data/raw/pilot/`. Run `ramz ingest`:
     it must report `raw manifest ... file set unchanged (147 files)` (plus any newly added files, as a visible diff).
4. Recompute the git-ignored caches (automatic, no review needed): `ramz ingest`, `ramz audio`.
   The face model and Whisper large-v3 (~3 GB, approved) download on first use into `.cache/`.
5. `ramz label recheck` (large-v3 is chosen automatically: `whisper.use: auto`, RAM >= 12 GB). Mahnoor reviews only the
   listed disagreements, saves the CSV, then `ramz label finalize`.
6. `python -m pytest -q`, update the Status log, commit the CSVs (never media) and push to `main`.
