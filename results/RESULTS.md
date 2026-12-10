# Ramz results (for the final evaluation)

Fill the blanks from your own runs. Every number must come from a file you can open (the run's predictions CSV or
the console output of `compare_runs.py`), never typed from memory.

## 1. Data the numbers are based on

| item | value |
|---|---|
| Raw videos used | 147 files (141 Drive + 6 pilot), `data/metadata/raw_manifest.csv` |
| Labelled clips | 188 (143 whole files + 45 segments of 2 long recordings), `data/metadata/labels.csv` |
| Speakers | 13 (S01-S13) |
| Phrases | 30 (P01-P30) |
| Export used for training | `ramz_export_v1_6b20306.zip` / `ramz_export_v1_8e4ae72_mp4.zip` (Drive `processed/v1`) |
| Split | frozen kfold5 v1 (speaker-disjoint), dataset hash 993ce7f490083140 |
| Chance level | 1 / 30 = 3.3% |

## 2. Speaker-independent accuracy (5 folds, test speakers never seen in training)

Source: report Chapter 7 draft (2026-11-21), from the run files of `experiments/testing_phase`. Pooled over the
**182 scored clips** (the 188 minus clips the split rules do not score, e.g. WhatsApp in test), 95% interval by
resampling whole speakers. Chance = 3.3%.

| model | what it is | accuracy (%) | 95% interval | folds, mean (SD) | macro F1 |
|---|---|---|---|---|---|
| C-SVM | lip landmarks (170 features) + linear SVM | 13.2 | 9.0-17.4 | 12.8 (4.4) | 0.106 |
| C-TCN | lip landmarks + TCN, 3 seeds | 15.2 +/- 0.3 | 10.0-19.9 | 15.1 (4.6) | 0.122 |
| A | frozen pretrained auto-AVSR encoder + linear SVM | 83.0 | 78.0-87.6 | 82.7 (6.0) | 0.789 |
| B | same encoder + BiGRU + attention, 3 seeds | **85.2 +/- 1.2** | 81.9-89.0 | 85.4 (5.6) | 0.820 |

- B is 2.2 points above A (paired speaker bootstrap; fold SDs of ~6 points are larger than the A-B gap).
- Hardest fold: fold 1 (S02, S04, S09): A 72.7%, B 76.8%. Easiest: fold 3 (S05, S12): both 91.4%.
- Per speaker: 11 of 13 speakers >= 74% with both models; lowest S09 (76.5 / 74.5); S07 (least lip movement) 87.5 / 83.3.
- Women 72.9 (A) / 80.6 (B) vs men 86.6 / 86.8, but gender = device here, so this cannot be read as a gender effect.
- Checkpoint named in the chapter: `vsr_trlrs2lrs3vox2avsp_base.pth` (LRS2+LRS3+VoxCeleb2+AVSpeech). NOTE: D029 says the
  main/demo model should be `vsr_trlrs3vox2_base.pth` and the LRS2 (BBC) one only for comparison. Check which one the
  numbers and the demo actually used.

## 3. General AI models (supervisor's baseline)

| setting | result | source |
|---|---|---|
| GPT / Claude / Gemini / Qwen on mouth-only clips | near chance, best ~16.7% | Models_Comparison reports |
| Ramz on the same clips | 76.7% (A) and 84.4% (B) | same comparison |

## 4. Demo models (`experiments/end_to_end/train_final.py`)

The demo's A, B and C are retrained on ALL 188 clips and every speaker, so they have no held-out accuracy of their own.
The accuracy to quote is section 2. Model files live outside git (`RAMZ_MODELS` folder: `A.joblib`, `B.pt`,
`C_tcn.pt`, `labels.json`, `meta.json`); keep a copy on Drive.

## 5. Honest limits to state

- 13 speakers and 188 clips; P10 (2 clips) and P27 (3) can never have 3 training clips.
- Gender equals device (all women on the other phone), so a gender effect cannot be separated from a phone effect.
- 262 more videos are on Drive but not yet in these numbers (see the status log, 2026-12-10).
