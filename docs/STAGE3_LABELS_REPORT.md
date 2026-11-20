# Stage 3 labels

Generated 2026-11-15T15:36:14+00:00. Urdu text: phrases.csv only.

## 1. Status

| status | source | clips |
|---|---|---|
| approved | manual | 31 |
| approved | segment_review | 45 |
| approved | whisper | 112 |

## 2. How good are the automatic labels?

Golden set (20 whole files labelled blind by Mahnoor) (proposals frozen as they were then):

- original rule (lip window first): **14 of 20** - a blind score;
- whole-clip rule (used since 2026-11-15): **19 of 20** - NOT a blind score: this rule was chosen after looking at the golden set.

| clip_id | Mahnoor (blind) | original rule | whole-clip rule |
|---|---|---|---|
| 00d87d62332a | P07 | P07 | P16 |
| 03d6ffccff5a | P23 | P09 | P23 |
| 05fff2530075 | P30 | P30 | P30 |
| 09cefa82008d | P18 | P18 | P18 |
| 0a5d3bc05ce8 | P08 | P08 | P08 |
| 3baa29c9b772 | P17 | P17 | P17 |
| 47942d12edb0 | P29 | P24 | P29 |
| 5b9688a37cdf | P12 | P35 | P12 |
| 7590f3e60ab3 | P17 | P17 | P17 |
| 8673e30228ee | P20 | P20 | P20 |
| a18f424b3ba9 | P20 | P20 | P20 |
| ab7120118a42 | P24 | P24 | P24 |
| afe64ebc6593 | P18 | P16 | P18 |
| c9918c2d4684 | P16 | P16 | P16 |
| cf71ef79d768 | P16 | P16 | P16 |
| d87fc1c95d9a | P14 | P14 | P14 |
| dce98f9d6929 | P13 | P15 | P13 |
| e679f0595e68 | P03 | P03 | P03 |
| f950c631de60 | P25 | P25 | P25 |
| f9e2254a1a8b | P09 | P20 | P09 |

Independent check on the other 123 whole files with a final label from Mahnoor's review (proposals frozen as they were then): original rule **88 of 123**, whole-clip rule **112 of 123**. The review page showed the whole-clip proposal, so this check is not fully blind either.

Current rules (refined AFTER the review, D026: each session matched only against its phrase set, deterministic tie-breaking) on the same 143 labels: original rule 104, whole-clip rule 134. These are IN-SAMPLE numbers (the refinements were made after seeing the labels) and must never be quoted as test scores.

### Confused phrase pairs (automatic proposal as used in the review vs final label)

Whole files, whole-clip rule: 131 of 143 right, 12 wrong.

| times | phrase |  | confused with |  |
|---|---|---|---|---|
| 2 | P19 | dayen muro | P20 | bayen muro |
| 2 | P17 | yahan baitho | P18 | wahan baitho |
| 1 | P07 | pankha chalao | P16 | bahar jao |
| 1 | P11 | kitab rakho | P25 | dobara bolo |
| 1 | P26 | zara ruko | P33 | zara yahan baith kar intezar karo |
| 1 | P20 | bayen muro | P31 | barah karam darwaza khol do |
| 1 | P09 | pani lao | P26 | zara ruko |
| 1 | P10 | kitab lao | P12 | phone lao |
| 1 | P19 | dayen muro | P31 | barah karam darwaza khol do |
| 1 | P22 | neeche dekho | P30 | mujhe dekho |

Whole files, original rule (lip window first): 102 of 143 right, 41 wrong.

| times | phrase |  | confused with |  |
|---|---|---|---|---|
| 4 | P13 | yahan aao | P15 | andar aao |
| 2 | P12 | phone lao | P35 | pani ki botal yahan rakho |
| 1 | P09 | pani lao | P23 | aahista bolo |
| 1 | P24 | jaldi aao | P29 | mujhe suno |
| 1 | P16 | bahar jao | P18 | wahan baitho |
| 1 | P09 | pani lao | P20 | bayen muro |
| 1 | P11 | kitab rakho | P27 | yahan ruko |
| 1 | P09 | pani lao | P11 | kitab rakho |
| 1 | P30 | mujhe dekho | P38 | pehle darwaza band kar do |
| 1 | P26 | zara ruko | P27 | yahan ruko |
| 1 | P12 | phone lao | none |  |
| 1 | P16 | bahar jao | P20 | bayen muro |
| 1 | P25 | dobara bolo | P26 | zara ruko |
| 1 | P12 | phone lao | P33 | zara yahan baith kar intezar karo |
| 1 | P14 | wahan jao | P16 | bahar jao |
| 1 | P15 | andar aao | P26 | zara ruko |
| 1 | P04 | khirki band karo | P06 | light band karo |
| 1 | P17 | yahan baitho | P18 | wahan baitho |
| 1 | P22 | neeche dekho | P30 | mujhe dekho |
| 1 | P08 | pankha band karo | none |  |
| 1 | P13 | yahan aao | P27 | yahan ruko |
| 1 | P19 | dayen muro | P25 | dobara bolo |
| 1 | P16 | bahar jao | P25 | dobara bolo |
| 1 | P20 | bayen muro | P25 | dobara bolo |
| 1 | P03 | khirki kholo | P10 | kitab lao |
| 1 | P14 | wahan jao | P29 | mujhe suno |
| 1 | P17 | yahan baitho | none |  |
| 1 | P09 | pani lao | P12 | phone lao |
| 1 | P15 | andar aao | P24 | jaldi aao |
| 1 | P04 | khirki band karo | P34 | mujhe woh kitab abhi do |
| 1 | P14 | wahan jao | P24 | jaldi aao |
| 1 | P01 | darwaza kholo | P35 | pani ki botal yahan rakho |
| 1 | P14 | wahan jao | P18 | wahan baitho |
| 1 | P07 | pankha chalao | P16 | bahar jao |
| 1 | P15 | andar aao | none |  |
| 1 | P10 | kitab lao | P29 | mujhe suno |
| 1 | P19 | dayen muro | P20 | bayen muro |

Long-recording segments (Stage 2b proposals): 44 of 45 right, 1 wrong.

| times | phrase |  | confused with |  |
|---|---|---|---|---|
| 1 | P29 | mujhe suno | none |  |

## 3. Clips per speaker

| speaker | clips |
|---|---|
| S01 | 30 |
| S02 | 15 |
| S03 | 14 |
| S04 | 1 |
| S05 | 19 |
| S06 | 14 |
| S07 | 16 |
| S08 | 14 |
| S09 | 17 |
| S10 | 3 |
| S11 | 13 |
| S12 | 16 |
| S13 | 16 |

## 4. Clips per phrase and phrases x speakers

| phrase | roman | clips | speakers | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 | S10 | S11 | S12 | S13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P01 | darwaza kholo | 5 | 5 | 1 |  |  |  | 1 |  | 1 |  |  |  | 1 | 1 |  |
| P02 | darwaza band karo | 5 | 5 | 1 |  |  |  | 1 |  | 1 |  | 1 |  |  | 1 |  |
| P03 | khirki kholo | 7 | 7 | 1 |  |  |  | 1 |  | 1 | 1 | 1 |  |  | 1 | 1 |
| P04 | khirki band karo | 7 | 7 | 1 |  | 1 |  |  | 1 | 1 |  | 1 |  | 1 |  | 1 |
| P05 | light jalao | 5 | 5 | 1 |  |  |  | 1 | 1 | 1 |  |  |  |  | 1 |  |
| P06 | light band karo | 5 | 5 | 1 |  | 1 |  |  |  | 1 | 1 | 1 |  |  |  |  |
| P07 | pankha chalao | 4 | 4 | 1 |  |  |  | 1 |  |  | 1 |  |  | 1 |  |  |
| P08 | pankha band karo | 7 | 7 | 1 |  | 1 | 1 | 1 |  |  | 1 |  |  | 1 |  | 1 |
| P09 | pani lao | 5 | 5 | 1 |  |  |  |  |  | 1 | 1 | 1 |  | 1 |  |  |
| P10 | kitab lao | 2 | 2 | 1 |  |  |  |  |  |  |  |  |  |  | 1 |  |
| P11 | kitab rakho | 6 | 6 | 1 |  |  |  | 1 |  |  | 1 | 1 |  |  | 1 | 1 |
| P12 | phone lao | 8 | 8 | 1 |  | 1 |  | 1 | 1 | 1 |  | 1 |  |  | 1 | 1 |
| P13 | yahan aao | 6 | 6 | 1 |  | 1 |  |  | 1 | 1 | 1 |  |  | 1 |  |  |
| P14 | wahan jao | 6 | 6 | 1 |  |  |  | 1 |  | 1 |  | 1 |  | 1 |  | 1 |
| P15 | andar aao | 6 | 6 | 1 |  | 1 |  |  |  |  | 1 |  |  | 1 | 1 | 1 |
| P16 | bahar jao | 9 | 8 | 1 | 1 | 1 |  | 1 | 2 |  | 1 | 1 |  |  | 1 |  |
| P17 | yahan baitho | 7 | 7 | 1 | 1 | 1 |  |  | 1 |  | 1 |  |  | 1 | 1 |  |
| P18 | wahan baitho | 8 | 8 | 1 | 1 | 1 |  | 1 |  | 1 |  |  |  | 1 | 1 | 1 |
| P19 | dayen muro | 9 | 9 | 1 | 1 | 1 |  | 1 | 1 | 1 | 1 | 1 |  |  |  | 1 |
| P20 | bayen muro | 7 | 7 | 1 | 1 | 1 |  | 1 | 1 |  |  |  |  |  | 1 | 1 |
| P21 | ooper dekho | 5 | 5 | 1 | 1 |  |  |  | 1 |  |  |  |  |  | 1 | 1 |
| P22 | neeche dekho | 4 | 4 | 1 |  | 1 |  |  |  |  | 1 | 1 |  |  |  |  |
| P23 | aahista bolo | 7 | 7 | 1 | 1 | 1 |  | 1 |  | 1 | 1 | 1 |  |  |  |  |
| P24 | jaldi aao | 6 | 6 | 1 | 1 |  |  | 1 | 1 |  |  |  | 1 |  | 1 |  |
| P25 | dobara bolo | 9 | 8 | 1 | 1 |  |  | 1 |  | 1 |  | 2 | 1 | 1 |  | 1 |
| P26 | zara ruko | 6 | 6 | 1 | 1 |  |  |  |  | 1 |  | 1 |  |  | 1 | 1 |
| P27 | yahan ruko | 3 | 3 | 1 | 1 |  |  |  |  |  |  |  |  |  |  | 1 |
| P28 | madad karo | 8 | 8 | 1 | 1 | 1 |  | 1 | 1 | 1 | 1 |  |  |  |  | 1 |
| P29 | mujhe suno | 8 | 7 | 1 | 2 |  |  | 1 | 1 |  |  | 1 |  | 1 | 1 |  |
| P30 | mujhe dekho | 8 | 8 | 1 | 1 |  |  | 1 | 1 |  |  | 1 | 1 | 1 |  | 1 |

## 5. Phrases with fewer than 3 speakers

P10 (2)
