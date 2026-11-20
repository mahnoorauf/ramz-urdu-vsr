# Can General-Purpose AI Models Read Urdu Phrases From Silent Video? Test on 11 Videos

Project F26-121, Ramz. Test period: 19 to 21 November 2026. Status: complete for the models that could be reached; two of the four planned models could not be tested.

## 1. Purpose

The supervisor asked for a baseline: can well-known general-purpose AI models tell which Urdu phrase a person says when they only see the video and hear nothing? This report gives the result of the first test on 11 recorded videos. It states which models answered, what they answered for every video, how the answers score, and what can and cannot be concluded from so small a test. It does not present any of these numbers as a result of the Ramz model, which is not trained yet.

## 2. Method

Each video shows one speaker saying one short Urdu phrase. The sound is removed first with ffmpeg, and the program checks that no audio track is left, so no model can hear the answer. The model then sees the silent clip and must choose exactly one phrase from a fixed list of 30 candidates (the 30-phrase recording script), and give a confidence from 0 to 1. The true phrase is the phrase written in the video's file name, and it was matched to the phrase list by hand. The same prompt and the same candidate list were used for every model.

The programs differ in what they accept, so the input was not identical. Qwen on Groq accepts images only, up to 3 per request, so it received 3 frames spread evenly over the clip. Gemini accepts video, so it received the muted video file itself. GPT and Claude were planned to receive 8 frames each. Because Gemini sees the full movement and Qwen sees three still frames, the comparison favours Gemini, and this must be kept in mind. The team states that consent was taken from all speakers for their faces to be used to train and test models.

## 3. The 11 test videos

| Video file | Phrase id | True phrase (Roman Urdu) | English |
|---|---|---|---|
| ahista_bolo.mp4 | P23 | aahista bolo | Speak slowly |
| dobara_bolo.mp4 | P25 | dobara bolo | Speak again |
| jldi_ao.mp4 | P24 | jaldi aao | Come quickly |
| madad_kro.mp4 | P28 | madad karo | Help |
| mujhe_dekho.mp4 | P30 | mujhe dekho | Look at me |
| mujhe_suno.mp4 | P29 | mujhe suno | Listen to me |
| neechay_dekho.mp4 | P22 | neeche dekho | Look down |
| uper_dekho.mp4 | P21 | ooper dekho | Look up |
| yahan_ruko.mp4 | P27 | yahan ruko | Stop here |
| yahan_ruko_2.mp4 | P27 | yahan ruko | Stop here |
| zara_ruko.mp4 | P26 | zara ruko | Wait a moment |

There are 11 videos and 10 different phrases. The phrase yahan ruko was recorded twice (yahan_ruko and yahan_ruko_2).

## 4. Models tested and what happened

Only two of the models produced answers. The others failed for reasons that have nothing to do with lip reading, so they are left out of every score. A failed call is not a wrong answer.

| Model | Model name | Videos answered | Correct | What happened |
|---|---|---|---|---|
| GPT (OpenAI) | gpt-4o | 0 of 11 | none | Not tested. The OpenAI account has no credits left (HTTP 429). |
| Claude (Anthropic) | claude-sonnet-5-5 | 0 of 11 | none | Not tested. The Anthropic credit balance is too low (HTTP 400). |
| Gemini Pro (Google) | gemini-pro-latest | 0 of 11 | none | Not tested. The API key has no quota for the Pro models (HTTP 429). A second Pro model, gemini-3.1-pro-preview, gave the same error. |
| Gemini Flash (Google) | gemini-3.5-flash | 11 of 11 | 1 | Answered every video. |
| Qwen on Groq (the Llama slot) | qwen/qwen3.8-27b | 9 of 11 | 0 | Answered 9 videos. The other 2 (mujhe_suno and yahan_ruko_2) were blocked by Groq's rate limit (HTTP 429). |

The Llama slot was filled with a Qwen model, because Groq's Llama 3.1 8B Instant does not accept images. It is therefore not a Llama model. Earlier attempts with gemini-2.5-pro (closed to new users) and gemini-flash-latest (time-outs and high-demand errors) also gave no answers and are not counted.

## 5. Answers for every video

| Video | True phrase | Qwen on Groq | Gemini Flash |
|---|---|---|---|
| ahista_bolo.mp4 | aahista bolo | darwaza band karo, conf 0.30 | light jalao, conf 0.75 |
| dobara_bolo.mp4 | dobara bolo | khirki band karo, conf 0.45 | mujhe dekho, conf 0.45 |
| jldi_ao.mp4 | jaldi aao | zara ruko, conf 0.30 | bahar jao, conf 0.65 |
| madad_kro.mp4 | madad karo | phone lao, conf 0.15 | jaldi aao, conf 0.45 |
| mujhe_dekho.mp4 | mujhe dekho | zara ruko, conf 0.27 | ooper dekho, conf 0.45 |
| mujhe_suno.mp4 | mujhe suno | no answer (rate limit) | aahista bolo, conf 0.45 |
| neechay_dekho.mp4 | neeche dekho | kitab rakho, conf 0.25 | light jalao, conf 0.45 |
| uper_dekho.mp4 | ooper dekho | kitab lao, conf 0.15 | ooper dekho, conf 0.85 (correct) |
| yahan_ruko.mp4 | yahan ruko | darwaza band karo, conf 0.30 | yahan aao, conf 0.45 |
| yahan_ruko_2.mp4 | yahan ruko | no answer (rate limit) | darwaza kholo, conf 0.75 |
| zara_ruko.mp4 | zara ruko | mujhe dekho, conf 0.30 | pani lao, conf 0.45 |

conf is the confidence the model gave itself, from 0 to 1.

## 6. Scores

| Model | Videos scored | Correct | Accuracy (95% interval) | Macro F1 | Word error rate | Valid replies | Mean time per call |
|---|---|---|---|---|---|---|---|
| Qwen on Groq | 9 | 0 | 0.0% (0% to 30%) | 0.000 | 1.17 | 100% | 15.1 s |
| Gemini Flash | 11 | 1 | 9.1% (2% to 38%) | 0.067 | 0.82 | 100% | 30.6 s |

A random pick from 30 phrases is right 3.3% of the time. Accuracy is the share of videos where the chosen phrase is exactly right. The 95 percent interval shows how little a small sample proves. Macro F1 averages precision and recall over the phrases. The word error rate counts word-level edits on the Roman Urdu words against the number of words in the true phrase, so a value above 1 is possible when a wrong answer has more words than the true phrase. Valid replies is the share of replies that named one phrase from the list. The mean time for Qwen includes waiting after rate-limit errors, so it does not show the model's real speed.

## 7. What the results show

Neither model can be told apart from random guessing. Qwen got none of its 9 answered videos right. With one chance in 30 per video, zero correct answers is what guessing usually gives: the probability of getting none right in 9 guesses is about 74 percent. Gemini Flash got one of 11 right (ooper dekho, with confidence 0.85). The probability of getting at least one right in 11 random guesses is about 31 percent, so one correct answer is easily luck. The wide intervals (0% to 30% and 2% to 38%) both include the chance level.

The answers show signs of guessing. Both models returned the same few phrases for different videos: Qwen answered zara ruko twice and darwaza band karo twice, and Gemini answered light jalao twice. Gemini gave two different wrong answers for the two recordings of yahan ruko (yahan aao and darwaza kholo). Qwen's own confidence was low, between 0.15 and 0.45, which matches a model that is guessing. Gemini's confidence was higher on average (0.53 when wrong), and it was 0.85 on the one right answer, but one point is too few to say its confidence is meaningful.

Some wrong answers share a word with the true phrase: Gemini answered yahan aao for yahan ruko and ooper dekho for mujhe dekho. This lowers its word error rate (0.82) below Qwen's (1.17). It should not be read as partial lip reading, because the 30 phrases reuse the same words (yahan, dekho, aao and others), so a random pick often shares a word with the truth.

## 8. Limits of this test

The sample is very small: 11 videos, 10 phrases, mostly one recording per phrase, and the number of different speakers is not recorded in the labels. Two of the four planned models could not be reached, and Qwen is missing 2 of the 11 videos, so the comparison is incomplete. The inputs differ between models (3 frames for Qwen, full video for Gemini). Models are not deterministic and providers update them, so a rerun may give different answers. The model names and the run dates are saved in the results files. Gemini Flash is a smaller model than Gemini Pro, so the Gemini result may not represent Gemini Pro.

## 9. What this means for Ramz

On these 11 videos the general-purpose models perform close to chance on silent Urdu lip reading. This supports building a model trained on this task, but only as a first indication, since a larger test could change the picture. These results are a baseline only. They must not be reported as Ramz results, and the demo's sample answers must stay labelled until the real model is connected. When Ramz is trained, it should be tested on the same speaker-disjoint clips as any baseline. Videos used to train Ramz cannot also be used to test it, so these 11 videos should be assigned to the test set before any training starts, or a new test set should be recorded.

## 10. Next steps

1. Add credits to the OpenAI and Anthropic accounts, or agree to leave those two out of the comparison.
2. Enable API billing for the Gemini key so that Gemini Pro can be tested, then rerun the 11 videos.
3. Rerun the two Qwen videos that were blocked, after waiting for the rate limit to clear, or move to a Llama vision model on another host if the supervisor needs Llama specifically.
4. Record many more videos from many speakers and rerun all models on the same candidate list, reporting accuracy with its interval.
5. Compare the baselines with Ramz on the same speaker-disjoint test clips once the model is trained.
