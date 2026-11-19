# Can General-Purpose AI Models Read Urdu Phrases From Silent Video? First Test, and What We Expect From Ramz

Project F26-121, Ramz. Test date: 19 November 2026. Status: first run, one clip (true phrase: yahan ruko), results incomplete.

## 1. Purpose

The supervisor asked for a baseline: can well-known general-purpose AI models (GPT, Claude, Llama and Gemini) tell which Urdu phrase a person says when they only see the video and hear nothing? The answer tells us how hard the task is and gives Ramz a yardstick. If these models cannot do it, then a small model trained on our own data has a clear reason to exist. If they can, Ramz has to be better in a way we can show.

This document records what we ran, what each model answered, what did not work, and what we expect from the Ramz model. It reports only what happened. No reliable accuracy figure is claimed, because only one of the four models answered and only one clip was used.

## 2. What was tested

The test follows the same task Ramz solves. The model sees one silent clip of one speaker and must choose exactly one phrase from a fixed list of 30 candidate phrases (the 30-phrase recording script in phrases.csv). It also gives a confidence from 0 to 1. Its choice is compared with the phrase the speaker was asked to say, which is written by a person and never guessed.

The sound is removed from the video before anything is sent, and the program checks that no audio track is left, so no model can hear the answer. The clip was v1-video.mp4, 2.05 seconds long, 1920 by 1080 pixels, with one speaker facing the camera. The team states that consent was taken from all speakers for their faces to be used to train and test the models. Because the video shows a face, sending it to outside providers was done only after the team lead confirmed this consent.

## 3. How each model received the clip

The programs differ in what they accept, so the input was not identical for every model.

GPT and Claude accept images only, so they received 8 frames spread evenly over the clip, each 512 pixels wide. The Llama slot was filled with a Groq-hosted model. Groq's Llama 3.1 8B Instant does not accept images, so the Qwen vision model qwen/qwen3.8-27b was used instead. It is therefore a Qwen model and not a Llama model, and it accepts at most 3 images, so it received 3 frames. Gemini accepts video, so it was set to receive the muted video file itself.

This difference matters for the comparison. A model that sees three still frames cannot see lip movement the way one that sees the full video can. Any later comparison must state this.

## 4. Results of the first run

Only one model produced an answer. The other three failed for reasons that have nothing to do with lip reading.

| Model | Model name used | Outcome |
|---|---|---|
| GPT (OpenAI) | gpt-4o | No answer. The OpenAI account has no credits left (HTTP 429). |
| Claude (Anthropic) | claude-sonnet-5-5 | No answer. The Anthropic credit balance is too low (HTTP 400). |
| Qwen on Groq (Llama slot) | qwen/qwen3.8-27b | Answered P26, "zara ruko" (Wait a moment), with confidence 0.18, in 2.05 seconds. Wrong: the true phrase was P27, "yahan ruko" (Stop here). |
| Gemini (Google) | gemini-2.5-pro, then gemini-pro-latest, then gemini-flash-latest | No answer. The first model is closed to new users (HTTP 404). The second exceeded its quota (HTTP 429). Requests to the third timed out, even for a one-word text request, so this looks like a network or service problem and not a problem with the video. |

The Groq model first failed with HTTP 403 error code 1010. This was a fault in our own program, which sent a default Python identifier that Groq's firewall blocks. It was fixed and the call then worked. The full raw replies and error messages are saved in results/responses.md and results/predictions.csv.

## 5. What the one answer means

The speaker said yahan ruko (P27, Stop here). Qwen answered zara ruko (P26, Wait a moment), so the answer is wrong. Its confidence was 0.18, which is low, so the model itself signalled that it was guessing. The answer is not completely unrelated: both phrases contain the word ruko, so one of the two words is correct, which gives a word error rate of 0.5. This is a point to watch, because the two phrases also differ only in their first word, and the first word may be the one a model could not read from the lips.

One clip proves very little. With a single clip, accuracy can only be 0 percent or 100 percent, and the 95 percent interval for 0 out of 1 runs from 0 to 79 percent. A random pick from 30 phrases is right 3.3 percent of the time, so one wrong answer cannot separate a weak model from an unlucky one. GPT, Claude and Gemini produced no answer, so they are left out of the accuracy figures. A failed call is not a wrong answer.

No conclusion about the four models should be drawn from this run. It shows that the pipeline works end to end: the sound is removed and verified, the frames are prepared, the model replies are read and scored, and every response is written to a file. It does not yet show how well any of the models can lip-read.

## 6. How the models will be scored

The program computes the following for every model: top-1 accuracy with a 95 percent confidence interval, macro precision, recall and F1 over the phrases, word error rate on the Roman Urdu words, the share of replies that named one valid phrase, the average confidence when right and when wrong, and the response time. It also reports two baselines: a random guess (3.3 percent with 30 candidates) and always guessing the most common phrase.

The 95 percent interval matters because the clip count is small. With 6 clips, one right or wrong answer moves accuracy by about 17 points, and even 6 correct out of 6 only shows that true accuracy is probably above 60 percent. A meaningful comparison needs many clips from many speakers, and the same clips and candidate list must be given to every model.

## 7. What we expect from the Ramz model

These are expectations and targets for the team to confirm, not results. Ramz has not been trained yet, so none of them has been measured.

First, Ramz should be far above chance. It is trained only on this closed set of phrases, from mouth crops (96 by 96 grayscale at 25 frames per second), with a phrase grammar that allows only valid commands, so its answer is always a real phrase from the list.

Second, we expect Ramz to beat the general-purpose models on the same clips. They were not trained to read Urdu lips, and the first run shows at least one of them guessing with low confidence. If instead they perform close to Ramz, we should say so plainly, since that changes the argument for building Ramz.

Third, we expect accuracy on speakers the model has never seen to be lower than on speakers it was trained on. The evaluation is speaker-independent: the train, validation and test sets must not share speakers. We expect most errors on phrases that look alike on the lips, such as pairs that differ only in aspiration or in retroflex versus dental sounds. That is the central research question of the project, so per-phrase results should be reported, not only the overall figure.

Fourth, we expect the confidence score to mean something: higher when the answer is right than when it is wrong. We also expect a reading time short enough for a live demo. The exact accuracy target should be agreed with the supervisor once the dataset size is known, because it depends on how many speakers and clips we record.

## 8. Next steps

1. Done: the true phrase of v1-video.mp4 (P27, yahan ruko) is recorded in videos/labels.csv and the answers have been scored.
2. Add credits to the OpenAI and Anthropic accounts, or agree to leave those two out.
3. Fix Gemini: try again when the service responds, or switch to a model the key can use. The current Gemini model name list changes often.
4. Replace the Qwen model with a true Llama vision model on another host if the supervisor needs Llama specifically.
5. Run all four models on many clips from many speakers, using the same candidate list for each, and report accuracy with its confidence interval.
6. Compare the results with Ramz on the same speaker-disjoint test clips once the model is trained.
7. Mark every result clearly. Output from these outside models must not be presented as Ramz results, and the demo's sample results must stay labelled until the real model is connected.
