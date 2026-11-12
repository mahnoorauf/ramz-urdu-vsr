# Ramz (F26-121): Full Project Context

> Background briefing for Claude Code. `CLAUDE.md` holds the rules and the pipeline spec; this file holds everything else about the FYP: why it exists, who is involved, what was promised, what happened so far, and what is coming.
> Read it in full in the first session, and again whenever a decision depends on project background.
> Last updated: 2026-11-12.

## 1. Identity
- **Name:** Ramz (Urdu: رمز, meaning "cipher" or "hidden sign").
- **Official FYP ID:** F26-121.
- **Institution:** FAST-NUCES Lahore, BS Data Science, Final Year Project (class of 2027).
- **Team:** Mahnoor Rauf (owner of this repo and of the preprocessing pipeline), Rabail, Abdullah. Mahnoor and Rabail are the currently active members; Abdullah has helped with dataset collection (he uploads videos to the shared Drive folder).
- **Supervisor:** Mr. Muhammad Kamran.
- **Midterm evaluator:** Abdul Qadeer, who is very technical and a perfectionist. Assume every design choice will be questioned by someone like him.
- **Repo:** github.com/mahnoorauf/ramz-urdu-vsr (private).
- **Timeline:** about eight months in total. Implementation started in mid-October 2026.

## 2. What Ramz is
Ramz is a **Visual Speech Recognition (VSR)** system, which means lip reading. Its input is a short, silent, front-facing video of a cooperative speaker. Its output is the most likely **Urdu command or short phrase** from a fixed vocabulary, in Urdu script, optionally with Roman Urdu transliteration and a confidence score.

**Why it matters (the motivation).** The supervisor requires the project to be justified as a practical application, not only as a research gap. Use these reasons:
- Audio speech recognition fails in noisy places, and it is useless when the speaker cannot produce sound, for example after laryngeal surgery or with some speech impairments.
- High-resource languages such as English and Arabic have advanced VSR. Urdu, with well over 200 million speakers, has almost nothing: existing work is limited to tiny vocabularies of isolated words, digits or letters.
- A controlled, well-documented Urdu visual-speech corpus plus a working baseline is a reusable contribution in itself.

The midterm evaluator said the motivation was weak. Whenever you write documentation, a README or report text, make the practical motivation explicit.

## 3. Central research question
**Does Urdu phonology make VSR harder than English?** Urdu has sound contrasts that are made mostly invisibly, inside the mouth or throat:
- aspiration (for example p vs ph, t vs th),
- dental vs retroflex consonants (t vs ʈ, d vs ɖ),
- uvular vs velar consonants (q vs k),
- nasalization.

A camera cannot see most of these. The hypothesis is that these contrasts are where visual recognition fails, and that **language context** (grammar or a language model) is what recovers them. Abdullah independently identified this "invisible phoneme" problem, and it is the core of the project.

**Consequence for the code:** the phrase table carries minimal-pair groups and target-contrast labels, so results can later be broken down per contrast. Never drop that metadata.

## 4. Planned system (two stages)
1. **Vision model:** mouth-region video goes to a spatiotemporal encoder (3D conv front end + ResNet + BiGRU/Transformer), which produces phoneme or character candidates, trained with CTC or as a classifier.
2. **Language-aware decoding:** the candidates are turned into a valid Urdu phrase using a constrained Urdu phrase grammar and, where feasible, a lightweight Urdu language model.

The proposal compares three systems on speaker-disjoint train/validation/test sets: **visual-only, grammar-constrained, and language-model-assisted**. It also tests generalisation to **unseen speakers** and to **novel combinations of known words**.

**Results over report.** The report is not the priority right now; the best results are. Where the report describes something weaker than a better option, build the better option (or make both switchable), measure, and tell Mahnoor what to change in the report.

Known example: the report says the vision model is trained from scratch. With only ~1,200+ clips, a lip-reading encoder pretrained on large English data (e.g. auto-AVSR on LRS3) and fine-tuned on Ramz will very likely beat a from-scratch model, because lip movements for shared sounds are similar across languages. Plan: train both, report both; the pretrained model is the main result if it wins, and the from-scratch model becomes the baseline. The preprocessing therefore produces a `mouth_pretrained` view that exactly matches the pretrained model's preprocessing.

## 5. Proposal: goals, scope and exclusions (stay inside these)
**Goals (from the approved proposal):**
1. Review research on VSR, sentence-level lip reading, language-aware decoding and low-resource speech technology, and assess existing Urdu visual-speech datasets.
2. Create a controlled vocabulary of common Urdu commands and short phrases, and collect a multi-speaker dataset with repeated utterances and metadata.
3. **Design a preprocessing pipeline for face and mouth-region extraction, alignment, normalisation and quality control. (This is Mahnoor's current task.)**
4. Build a visual-only baseline from spatiotemporal mouth-region features.
5. Develop language-aware decoding with a constrained Urdu phrase grammar and, where feasible, a lightweight Urdu language model.
6. Compare visual-only, grammar-constrained and LM-assisted recognition on speaker-disjoint partitions.
7. Assess generalisation to unseen speakers and novel word combinations, and analyse errors by visual ambiguity, speaker variation, phrase length and recording conditions.
8. Build a demo interface: upload a short silent video and get the most probable Urdu phrase, optionally with a confidence score. A live webcam demo only if technically feasible.
9. Document the dataset, pipeline, model, experiments, limitations and reproduction steps.

**Functional scope:** silent, front-facing video focused on the mouth area; short phrases of 2 to 5 words; about 25 to 40 reusable Urdu words and 30 to 60 valid commands or expressions; Urdu script output.

**Dataset scope in the proposal:** 20 to 30 consenting speakers of different gender and facial appearance, about 8 to 10 repetitions per phrase, front-facing at about 50 to 70 cm, consistent or semi-controlled lighting, 4,000 to 10,000 usable clips with speaker IDs, phrase labels, recording info and QC status. Audio may be recorded for pronunciation checking and timing analysis, but **it is never an input to the recognition model.**

**Explicit exclusions:** open-vocabulary Urdu speech-to-text; natural conversation; distant, side-view, covert or uncontrolled video; surveillance use; clinically validated assistive use; covering all Urdu dialects; training large Urdu language models or visual-speech foundation models from scratch; guaranteed real-time performance in uncontrolled conditions. Ramz is a **controlled research prototype**, not a production system.

## 6. Dataset: actual state
- **Phrase list:** `data/metadata/phrases.csv` is the single source of truth: 40 recorded phrases (P01-P40; P01-P30 are the 30-phrase recording script, `in_30_phrase_script=1`) plus 27 grammar-only phrases that nobody has recorded. `split=withheld` marks the novel-phrase test (P04, P18, P30). `minimal_pair_group` and `target_contrast` are drafts (`phonetics_status=draft`) until Mahnoor verifies them.
- **Revised collection target (October 2026, group decision):** about 20 speakers x 30 phrases, at least one repetition each, so about 1,200+ clips, treated as a realistic minimum; more if feasible. This differs from the proposal's 4,000 to 10,000. The final target is an open question for Mahnoor; never hard-code counts.
- Speakers are stratified by gender and facial hair (beards matter for lip visibility, and are part of the analysis).
- Videos are being collected in plain Urdu and stored in a Google Drive folder ("Ramz-videos"). See `CLAUDE.md` section 5 for the known file facts (Pixel originals, a few WhatsApp-compressed files and a few files from another phone; no labels in filenames). Clips were recorded in random phrase order; the phrase per clip is noted on the recording sheet.
- Videos are of human subjects, so consent and ethics (IRB) apply. Treat them as sensitive: they never leave gitignored folders and are never sent to external services.

## 7. Related work the team relies on (from the project's paper summary)
- **VALLR** (Thomas, Fish, Bowden, ICCV 2025): MediaPipe face crop (224x224), ViT encoder, CTC over phonemes, then an LLM (Llama 3.2-3B, LoRA) turns phonemes into a sentence. LRS3 WER 18.7%. This is the closest model to Ramz's two-stage idea.
- **Faisal & Manzoor 2018 (ITU Lahore), Urdu lip reading:** Viola-Jones face/mouth detection, 100x50 lip crop, LipNet-style STCNN + Bi-GRU + CTC. The video model **could not be trained because the CTC loss would not compute.** Ramz's pipeline includes a CTC feasibility check for exactly this reason.
- **Urdu Visual-Speech Corpus** (linked from the paper above): 10 speakers, 10 words + 10 phrases, 10 repetitions each, about 1,000 word videos. The only prior Urdu corpus, and it is tiny.
- **Kim et al., ICCV 2023**, lip reading for low-resource languages: shows that general speech knowledge plus language-specific knowledge helps low-resource VSR.
- **UNLT** (Urdu Natural Language Toolkit, 2023): Urdu tokenisation and POS tagging, useful later for the language side.
- An important background citation is the Stafylakis & Tzimiropoulos lip-reading work (3D conv + ResNet + LSTM front end). Its exact reference in the report is still being verified.
- The team's toolset: PyTorch, MediaPipe, OpenCV, ffmpeg, Montreal Forced Aligner (whether an Urdu acoustic model exists for it is an open question), all open-source.

## 8. Status (as of 2026-11-12)
- The proposal and FYP report are submitted.
- **Midterm (end of October 2026):** all three members got B+. The evaluator's remarks: the report was not resubmitted, **no proof-of-concept demo was shown**, and **the motivation was weak.** The remaining work has to fix exactly these points.
- The project is now in implementation and development. The supervisor wants a working proof of concept; focus on building a correct, high-quality pipeline, and run a quick end-to-end slice on a few speakers early so problems surface early.
- **Supervisor's extra request:** test whether general LLMs (GPT, Llama) can lip-read at all, and find where they break down, as a baseline. If this means sending face video to an external API, consent has to be confirmed first. Flag it; do not do it on your own.
- A lab GPU is now available for training.
- **Roles:** Mahnoor builds the preprocessing pipeline (this repo, now) and also works on the front end (demo interface). Dataset collection runs in parallel.

## 9. How Mahnoor wants you to work
- Optimise for the **best possible results**, not just a report-ready pipeline. Proactively suggest better data choices, techniques or models, clearly marked as suggestions, even if they are not in the report.
- Explain in depth and in plain language alongside the technical detail. She has to defend every step in front of technical evaluators, so record each non-obvious decision in `docs/DECISIONS.md` with a short plain-words answer she can say aloud.
- Be honest about problems and uncertainty. If the data looks wrong, say so clearly.
- Verify claims against the actual papers or the actual data before writing them down; never invent numbers or citations.
- Language: plain English in code, docs and replies. She may write in a Roman Urdu / English mix. Never use Hindi (Devanagari) script.
- Report-writing rules from the supervisor (if you ever draft report text): numbered headings only, paragraphs of roughly 150 to 250 words, no bold, italic or underline in body text.

## 10. Open questions (ask Mahnoor; never guess)
1. The 30 phrases (Urdu text, Roman, minimal-pair groups, target contrasts).
2. The recording protocol: sheet order? Repetitions per phrase? How each clip maps to speaker and phrase.
3. The speaker list with anonymous IDs and attributes.
4. Camera settings, and whether WhatsApp-compressed clips may ever be used for evaluation.
5. Consent/IRB status and who may access the videos.
6. Final dataset size target (1,200+ vs 4,000 to 10,000).
7. Repetitions target per speaker per phrase (more repetitions improve results more than any model change).
