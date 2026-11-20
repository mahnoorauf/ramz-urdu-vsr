# Models comparison: can general-purpose AI models lip-read Urdu?

Baseline for the supervisor's request: GPT, Claude, Llama and Gemini are shown the same **silent** clips and asked which Urdu phrase was said.
The result is a yardstick for Ramz's own model. These numbers are about the four public models only. They are not Ramz results.

## The task (same as Ramz)

Closed set. For each clip the model gets the list of candidate phrases (default: the 30-phrase recording script from `data/metadata/phrases.csv`) and must pick exactly one, as JSON `{"phrase_id": "P07", "confidence": 0.4}`. The answer is scored against the human label in `data/metadata/labels.csv`.

## Free alternative: by hand in the chat apps (mouth-only)

`prepare_manual.py` makes mouth-only materials for 30 clips (one per phrase) to upload BY HAND to the free ChatGPT, Claude and Gemini chat apps; `score_manual.py` scores the typed answers. Step-by-step instructions are written to `manual/HOW_TO.md`. Everything in `manual/` (images, videos, the answer key, the answers) is git-ignored. This upload is a one-time, limited exception to the privacy rule (docs/DECISIONS.md D041): mouth crops only, no audio, no full faces, no names.

```
python Models_Comparison/prepare_manual.py      # writes Models_Comparison/manual/
python Models_Comparison/score_manual.py        # after answers.csv is filled in
```

## Before you run it for real: faces leave this computer

A real run sends frames (or, for Gemini, the whole silent video) of people's faces to OpenAI, Anthropic, the Llama host and Google. The project rule (`CLAUDE.md` rule 4, and the open ethics/IRB item) says face videos are not uploaded without consent and approval. So real runs refuse to start unless you pass `--confirm-upload`. Get the supervisor's and the speakers' OK first. Safer first step: the cartoon clip (no real person).

Audio is always removed (`ffmpeg -an`) and the script checks that no audio track is left, so no model can hear the answer. Add `--save-muted` to keep the muted copies in `videos/muted/` and check them yourself. Frames are written to a temporary folder and deleted at once. Only the model's answers are saved.

## Setup (one time)

No Python packages are needed. It uses only the standard library, plus `ffmpeg` and `ffprobe` on PATH (already required by the project).

1. Copy `Models_Comparison/.env.example` to `Models_Comparison/.env` and paste the keys you have. `.env` is git-ignored. Never commit keys. Models without a key are skipped.
2. The model names in `.env.example` are starting points. Providers rename models often, so check each provider's model list.
3. The fourth slot (named "llama" in the code) is any host with an OpenAI-style API. It needs a model that **accepts images**: Groq's `llama-3.1-8b-instant` is text-only and cannot be used. Current setup is Groq with `qwen/qwen3.8-27b` (max 3 images). That is a Qwen model, not Llama, so `LLAMA_LABEL=groq-qwen` makes every table say so. For a true Llama run, point `LLAMA_BASE_URL`, `LLAMA_MODEL`, `LLAMA_API_KEY` at a host that serves a Llama vision model, and set `LLAMA_LABEL=llama`.
4. **Put your videos in `Models_Comparison/videos/`** and name each file with its phrase id (`P08_ali.mp4`) or fill `videos/labels.csv`. See `videos/README.md`. Nothing in that folder is committed to git.

## Run

```
python Models_Comparison/compare_models.py --dry-run                     # random answers, no keys, no videos: tests the pipeline
python Models_Comparison/compare_models.py --confirm-upload --limit 2 --save-muted   # tiny real run first
python Models_Comparison/compare_models.py --confirm-upload              # all clips, every model with a key
python Models_Comparison/compare_models.py --metrics-only                # re-score saved predictions
python -m pytest -q Models_Comparison                                    # tests for the metrics and the reply parser
```

Useful options: `--providers claude,gemini`, `--candidates recorded|all`, `--frames 12`, `--gemini-input frames`, `--env-file Models_Comparison/.env.gemini` (keys from another file, template: `.env.gemini.example`), `--out <folder>` (keep each run's results apart).
A model that fails twice in a row (no credits, quota, outage) is skipped for the rest of the run, and its failed calls are reported separately, never counted as wrong answers. Network time-outs are retried once.
A run can be stopped and started again: finished (model, clip) pairs are not asked twice, so you do not pay twice.

## What each model receives

| Model | Input | Note |
|---|---|---|
| GPT, Claude | 8 evenly spaced frames (512 px wide) | APIs take images, not video |
| Llama / Groq slot | up to `LLAMA_MAX_IMAGES` of those frames (3 for Groq Qwen) | hosts cap images per request |
| Gemini | the silent video file (default) | the only one that sees real motion. For the strictest comparison use `--gemini-input frames` |

State this difference in the report: a model that sees 5 still frames is at a disadvantage against one that sees motion.

## Output (`Models_Comparison/results/`)

- `predictions.csv`: one row per model and clip: answer, confidence, delay, tokens, errors, raw reply.
- `metrics_summary.csv` and `report.md`: one row per model.
- `per_phrase.csv`: accuracy per phrase and the most common wrong answer.

Dry-run output goes to `results/dry_run/` and must never be quoted as a result.

## Metrics

| Metric | Meaning |
|---|---|
| Accuracy (top-1) | share of clips where the chosen phrase is the right one, with a 95% Wilson interval |
| Macro precision, recall, F1 | averaged over phrases, so rare phrases count as much as common ones |
| WER | word-level edit distance on Roman Urdu / words in the true phrase. A reply with no valid answer counts as every word missing |
| Valid reply rate | share of replies that named one candidate phrase. Refusals ("I can't read lips") lower it |
| Chance and majority baselines | random pick (1 / number of candidates) and always guessing the most common phrase |
| Confidence, correct vs wrong | whether the model's own confidence means anything |
| Latency, tokens | cost and speed |

## Read the results honestly

- **Sample size.** With 6 clips, one right answer moves accuracy by 17 points, and the interval is very wide (6 of 6 only proves the true accuracy is above about 60%). Record more clips before quoting a number.
- **Compare with chance**, not with 100%. With 30 candidates chance is 3.3%.
- **Same speakers and clips for every model.** Do not change the candidate list between models.
- **Models are not deterministic** and are updated by their providers. Record the model name and the date of the run (both are in `predictions.csv` and `report.md`).
- The models may have seen these phrases' text but not these speakers. Speaker-independent evaluation of Ramz itself is separate.
- If a provider reports a refusal about faces, keep the row in the results. Do not drop it, and report the valid reply rate.
