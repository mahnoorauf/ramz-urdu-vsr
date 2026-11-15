# Stage 7 plan: speaker-disjoint splits

Status: PLAN, waiting for Mahnoor's OK (2026-11-16). The fold table below comes from a prototype run on the current data: 188 approved clips, 13 speakers, QC applied. Nothing is frozen yet.

## 1. Inputs and policies
- **Clips:** every approved, non-excluded clip in `data/metadata/labels.csv` (today 188).
- **QC** (`data/manifests/qc.parquet`):
  - `fail` stays out of training (none today).
  - `warn` stays in training (Mahnoor, 2026-11-16) and is reported separately.
- **WhatsApp** (`splits.whatsapp_in_eval: false`):
  - S13's 6 WhatsApp clips are used for TRAINING when S13 is a training speaker.
  - They are never scored in validation or test.
  - They are reported separately as a natural "degraded" test set.
- **A speaker belongs to exactly one partition per fold** (train, val or test), always.
- **Seed:** 1337.

## 2. Schemes
1. **`kfold5`**: 5 folds grouped by speaker. Every speaker is in the test set of exactly one fold.
2. **`loso`**: leave one speaker out, 13 folds.
3. **Validation inside every fold:** one TRAINING speaker is held out for early stopping and tuning; the test fold is never used for tuning.

   **Rule** (deterministic): among the training speakers with at least 10 clips, take the one whose removal leaves the most phrases with 3 or more training clips. Ties are broken by: not yet used as validation in another fold, then most phrases covered, then a clip count close to 15, then speaker id.

   With the WhatsApp policy, S13's 6 WhatsApp clips do not count as validation clips.
4. **`novel_phrase`** (word / character / phoneme models only): inside each fold, the withheld phrases (`split=withheld` in phrases.csv: P04, P18, P30) are removed from training and scored separately on the test speakers. Checked: every word of P04 *khirki band karo*, P18 *wahan baitho* and P30 *mujhe dekho* occurs in the training phrases.
5. **`debug`**: 2 speakers x 5 phrases, for pipeline smoke tests.

## 3. How the 5 folds are chosen (needs Mahnoor's choice)
Requested: `StratifiedGroupKFold` (scikit-learn, grouped by speaker, stratified by phrase).

**Problem.** It is a greedy method, and with 13 speakers of very different sizes it balances poorly. S01 alone has 30 of the 188 clips.

**Comparison** (prototype; "shortfall" = training clips missing below 3 per phrase, summed over folds):

| Method | Clips per fold | Women per fold | Shortfall | Phrases with 0 training clips |
|---|---|---|---|---|
| `StratifiedGroupKFold`, best of 1,000 seeded random states | 32 / 57 / 33 / 33 / 33 | 1 / 1 / 0 / 0 / 1 | 11 | 0 |
| **Recommended:** seeded search (200 restarts of move / swap local search) | 44 / 33 / 43 / 35 / 33 | 1 / 1 / 0 / 0 / 1 | 10 | 0 |

The recommended search keeps the same guarantees (grouped by speaker, stratified by phrase) and minimises one stated cost:
- clip-count imbalance,
- at most 1 woman per fold,
- QC warns spread out,
- every test fold covering many phrases,
- the training-clip shortfall per phrase, with a heavy penalty for a phrase with no training clip at all.

`StratifiedGroupKFold` stays in the report as the baseline.

## 4. Fold table (recommended search; prototype on today's data)

| fold | test speakers | test clips (scored) | test phrases | test F/M | test beard y/n | test QC warns | val speaker (clips) | train speakers | train clips | train F/M | phrases with < 3 train clips |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | S01 S06 | 44 (44) | 30 | 1/1 | 1/1 | 1 | S13 (16, 10 scored) | 10 | 128 | 2/8 | P10:1 P21:2 P27:1 |
| 1 | S02 S04 S09 | 33 (33) | 24 | 1/2 | 2/1 | 2 | S05 (19) | 9 | 136 | 2/7 | P10:2 P27:2 |
| 2 | S03 S07 S11 | 43 (43) | 25 | 0/3 | 1/2 | 3 | S12 (16) | 9 | 129 | 3/6 | P01:2 P10:1 |
| 3 | S05 S12 | 35 (35) | 24 | 0/2 | 2/0 | 2 | S03 (14) | 10 | 139 | 3/7 | P10:1 |
| 4 | S08 S10 S13 | 33 (27) | 25 | 1/2 | 0/3 | 2 | S07 (16) | 9 | 139 | 2/7 | P10:2 P27:2 |

- "scored" excludes S13's WhatsApp clips.
- **P10** (*kitab lao*) has only 2 clips in the whole dataset (S01, S12), and **P27** has 3, so no split can give them 3 training clips in every fold.
- Collecting more recordings of P10, P27, P07 and P22 would fix this.

## 5. LOSO table (prototype)

| fold | test speaker | test clips (scored) | test phrases | val speaker | train clips | phrases with < 3 train clips |
|---|---|---|---|---|---|---|
| 0 | S01 | 30 (30) | 30 | S13 | 142 | P10:1 P27:1 |
| 1 | S02 | 15 (15) | 14 | S01 | 143 | P10:1 P27:1 |
| 2 | S03 | 14 (14) | 14 | S05 | 155 | P10:2 |
| 3 | **S04** | **1 (1)** | 1 | S12 | 171 | P10:1 |
| 4 | S05 | 19 (19) | 19 | S07 | 153 | P10:2 |
| 5 | S06 | 14 (14) | 13 | S09 | 157 | P10:2 |
| 6 | S07 | 16 (16) | 16 | S08 | 158 | P10:2 |
| 7 | S08 | 14 (14) | 14 | S06 | 160 | P10:2 |
| 8 | S09 | 17 (17) | 16 | S11 | 158 | P10:2 |
| 9 | **S10** | **3 (3)** | 3 | S03 | 171 | P10:2 |
| 10 | S11 | 13 (13) | 13 | S12 | 159 | P10:1 |
| 11 | S12 | 16 (16) | 16 | S05 | 153 | P10:1 |
| 12 | S13 | 16 (10) | 16 | S02 | 157 | P10:2 P27:1 |

**Reporting rule** (CLAUDE.md Section 9): S04's fold has 1 clip, so its accuracy is 0% or 100%; S10's has 3. Results are therefore always reported as:
- mean +/- std over folds,
- the clip-weighted (pooled) accuracy over all test clips,
- a per-speaker table.

A plain mean over LOSO folds alone is never quoted.

## 6. Files, hashes, regeneration
- **`ramz splits`** writes `data/manifests/splits/<scheme>.csv` in long format (`scheme, fold, clip_id, speaker_id, phrase_id, source_type, qc_status, role` = train / val / test, `scored`, `dataset_hash`) and a JSON sidecar (seed, method, cost, per-fold table, created).
- **Dataset manifest hash:** sha256 of the sorted rows (`clip_id, speaker_id, phrase_id, take, source_type, qc_status`) plus the official phrases hash. It is recorded in every row and in the sidecar.
- **Automatic regeneration:** when new recordings are added (the dataset hash changes), `ramz splits` regenerates the generated files.
  - **Recommended: "sticky" assignment.** Speakers already in a frozen split keep their fold, so earlier results stay comparable. New clips of an existing speaker join that speaker's fold. New speakers go to the folds that balance best. A full re-optimisation happens only on request, as a new version.
- **Freezing:** after Mahnoor approves, the files are copied to `data/metadata/splits/<scheme>_v<n>.csv` (committed) and are never changed silently. A new version gets a new number.
- **Leakage tests (pytest):**
  - no speaker in two partitions of any fold;
  - no clip_id or sha256 in two partitions;
  - in `kfold5`, every clip is tested exactly once;
  - no phrase without training clips in any fold;
  - phrases below `splits.min_train_reps` (3) are listed, not hidden;
  - the frozen files match their recorded dataset hash.

## 7. Caveats for the report
- **Gender is confounded with device:** all 3 women were recorded on the other phone, so a "female vs male" result is also an "other phone vs Pixel" result.
- **Beards:** S05, S06, S09, S11 and S12 have beards and are spread over 4 of the 5 folds; S04 also has a beard.
- **13 speakers is small.** Fold-to-fold variance will be large, so the std must always be reported.

## 8. Decisions needed from Mahnoor
1. Fold method: the recommended balanced search (with `StratifiedGroupKFold` as the reported baseline), or `StratifiedGroupKFold` as is.
2. Sticky assignment when new recordings arrive (recommended), or a full re-optimisation for every new version.
3. OK on the validation-speaker rule, the WhatsApp policy (train yes, score no) and the reporting rule.
