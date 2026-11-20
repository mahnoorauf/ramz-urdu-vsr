# Stage 3 encodings and CTC check

Encodings hash `d6135d5be14a2106` | phonemes **approved for 36 words (the 30-phrase sheet), provisional for 17** | 30 classes, 31 character tokens, 55 word tokens, 38 phoneme tokens (each incl. <blank>, <pad>; chars and phonemes incl. the word separator). Characters and words come only from phrases.csv.

## 1. Phonemes per phrase

Status per phrase: approved = every word approved and locked (`data/metadata/lexicon.lock.json`); provisional = at least one word not approved yet (phrases not recorded yet); draft = nothing approved. Notation: see `src/preprocessing/lexicon_draft.py` (T/D = retroflex, t/d = dental, kh/th/Th/ph = aspirated, jh/bh = breathy, R = retroflex flap, N = velar nasal, a trailing ~ = nasalised vowel, E = long ae).

| phrase | roman | phonemes (/ = word break) | status | notes |
|---|---|---|---|---|
| P01 | darwaza kholo | d a r w aa z aa / kh o l o | approved |  |
| P02 | darwaza band karo | d a r w aa z aa / b a n d / k a r o | approved |  |
| P03 | khirki kholo | kh i R k ii / kh o l o | approved | khirki: middle consonant: retroflex flap R (as written), not a plain r |
| P04 | khirki band karo | kh i R k ii / b a n d / k a r o | approved | khirki: middle consonant: retroflex flap R (as written), not a plain r |
| P05 | light jalao | l aa i T / j a l aa o | approved | light: English loanword: the t is RETROFLEX (T), the vowel a diphthong written aa + i; check both |
| P06 | light band karo | l aa i T / b a n d / k a r o | approved | light: English loanword: the t is RETROFLEX (T), the vowel a diphthong written aa + i; check both |
| P07 | pankha chalao | p a N kh aa / c a l aa o | approved | pankha: n before kh: pronounced as velar N (ng); aspirated kh |
| P08 | pankha band karo | p a N kh aa / b a n d / k a r o | approved | pankha: n before kh: pronounced as velar N (ng); aspirated kh |
| P09 | pani lao | p aa n ii / l aa o | approved |  |
| P10 | kitab lao | k i t aa b / l aa o | approved |  |
| P11 | kitab rakho | k i t aa b / r a kh o | approved |  |
| P12 | phone lao | f o n / l aa o | approved | phone: English loanword: f, not aspirated ph |
| P13 | yahan aao | y a h aa~ / aa o | approved | yahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech; aao: two vowels; some speakers insert a glide (aa w o) |
| P14 | wahan jao | w a h aa~ / j aa o | approved | wahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech |
| P15 | andar aao | a n d a r / aa o | approved | aao: two vowels; some speakers insert a glide (aa w o) |
| P16 | bahar jao | b aa h a r / j aa o | approved | bahar: middle h: full h or only breathiness on the vowels |
| P17 | yahan baitho | y a h aa~ / b E Th o | approved | yahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech; baitho: ai = long ae (E); retroflex ASPIRATED Th |
| P18 | wahan baitho | w a h aa~ / b E Th o | approved | wahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech; baitho: ai = long ae (E); retroflex ASPIRATED Th |
| P19 | dayen muro | d aa e~ / m u R o | approved | dayen: NASALISED final vowel (e~); some speakers insert y (d aa y e~); muro: retroflex flap R |
| P20 | bayen muro | b aa e~ / m u R o | approved | bayen: NASALISED final vowel (e~); some speakers insert y (b aa y e~); muro: retroflex flap R |
| P21 | ooper dekho | uu p a r / d e kh o | approved |  |
| P22 | neeche dekho | n ii c e / d e kh o | approved |  |
| P23 | aahista bolo | aa h i s t aa / b o l o | approved | aahista: dental t; h after the long vowel may be only breathiness |
| P24 | jaldi aao | j a l d ii / aa o | approved | aao: two vowels; some speakers insert a glide (aa w o) |
| P25 | dobara bolo | d o b aa r aa / b o l o | approved |  |
| P26 | zara ruko | z a r aa / r u k o | approved |  |
| P27 | yahan ruko | y a h aa~ / r u k o | approved | yahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech |
| P28 | madad karo | m a d a d / k a r o | approved |  |
| P29 | mujhe suno | m u jh e / s u n o | approved | mujhe: jh = BREATHY-VOICED (aspirated) j: the aspiration contrast tagged in phrases.csv |
| P30 | mujhe dekho | m u jh e / d e kh o | approved | mujhe: jh = BREATHY-VOICED (aspirated) j: the aspiration contrast tagged in phrases.csv |
| P31 | barah karam darwaza khol do | b a r aa h / k a r a m / d a r w aa z aa / kh o l / d o | provisional | barah: final h often silent or only breathiness; barah karam may be pronounced with the izafat vowel (barah-e karam), not drafted; PROVISIONAL until P31/P32/P36 are recorded and listened to; karam: PROVISIONAL until P31/P32/P36 are recorded and listened to (barah-e karam?) |
| P32 | barah karam khirki band karo | b a r aa h / k a r a m / kh i R k ii / b a n d / k a r o | provisional | barah: final h often silent or only breathiness; barah karam may be pronounced with the izafat vowel (barah-e karam), not drafted; PROVISIONAL until P31/P32/P36 are recorded and listened to; karam: PROVISIONAL until P31/P32/P36 are recorded and listened to (barah-e karam?); khirki: middle consonant: retroflex flap R (as written), not a plain r |
| P33 | zara yahan baith kar intezar karo | z a r aa / y a h aa~ / b E Th / k a r / i n t i z aa r / k a r o | provisional | yahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech; baith: ai = long ae (E); retroflex ASPIRATED Th; intezar: short vowels are not written: i / e in the first two syllables is a guess |
| P34 | mujhe woh kitab abhi do | m u jh e / w o / k i t aa b / a bh ii / d o | provisional | mujhe: jh = BREATHY-VOICED (aspirated) j: the aspiration contrast tagged in phrases.csv; woh: final h is silent; the vowel may be o or O; abhi: breathy bh |
| P35 | pani ki botal yahan rakho | p aa n ii / k ii / b o t a l / y a h aa~ / r a kh o | provisional | botal: dental t; yahan: final vowel NASALISED (aa~); the h is often breathy or dropped in fast speech |
| P36 | barah karam aahista aahista bolo | b a r aa h / k a r a m / aa h i s t aa / aa h i s t aa / b o l o | provisional | barah: final h often silent or only breathiness; barah karam may be pronounced with the izafat vowel (barah-e karam), not drafted; PROVISIONAL until P31/P32/P36 are recorded and listened to; karam: PROVISIONAL until P31/P32/P36 are recorded and listened to (barah-e karam?); aahista: dental t; h after the long vowel may be only breathiness; aahista: dental t; h after the long vowel may be only breathiness |
| P37 | light band kar ke aao | l aa i T / b a n d / k a r / k e / aa o | provisional | light: English loanword: the t is RETROFLEX (T), the vowel a diphthong written aa + i; check both; aao: two vowels; some speakers insert a glide (aa w o) |
| P38 | pehle darwaza band kar do | p E h l e / d a r w aa z aa / b a n d / k a r / d o | provisional | pehle: e before h is pronounced as long ae (E); the h may be only breathiness |
| P39 | phone mez par rakh do | f o n / m e z / p a r / r a kh / d o | provisional | phone: English loanword: f, not aspirated ph |
| P40 | bahar ja kar darwaza band karo | b aa h a r / j aa / k a r / d a r w aa z aa / b a n d / k a r o | provisional | bahar: middle h: full h or only breathiness on the vowels |

## 2. CTC length check

188 approved clips. Frames = 25 fps frames inside the speaker's own lip-movement window, padded 0.25 s (the off-camera prompt is never counted). Needed = label length + a blank between equal neighbours. Configured model stride (`ctc.downsample_factor`): 1.

| label | too short at stride 1 | too short at stride 2 | too short at stride 4 | min frames/needed | median frames/needed |
|---|---|---|---|---|---|
| chars | 0 | 0 | 94 | 2.40 | 3.96 |
| phonemes | 0 | 0 | 112 | 2.12 | 3.78 |
| words | 0 | 0 | 0 | 10.67 | 17.00 |

Clips too short at the configured stride 1: **none**

Tightest clips (characters):

| clip_id | kind | speaker | phrase | trim | frames | need chars | need phonemes | chars ok x1 | chars ok x2 | chars ok x4 |
|---|---|---|---|---|---|---|---|---|---|---|
| 03d6ffccff5a | file | S07 | P23 | lip_window | 24 | 10 | 11 | yes | yes | NO |
| 9b85917b9c72 | file | S06 | P19 | lip_window | 22 | 9 | 8 | yes | yes | NO |
| 7a6066ae603d | file | S13 | P08 | lip_window | 32 | 13 | 15 | yes | yes | NO |
| fba82478f115 | segment | S01 | P08 | lip_window | 33 | 13 | 15 | yes | yes | NO |
| fa3d05d1bf79 | segment | S01 | P02 | lip_window | 36 | 14 | 17 | yes | yes | NO |
| f8f449689d36 | segment | S01 | P21 | lip_window | 26 | 10 | 9 | yes | yes | NO |
| 89858e4eee84 | file | S07 | P04 | lip_window | 34 | 13 | 15 | yes | yes | NO |
| 967b1738695a | file | S09 | P25 | lip_window | 29 | 11 | 11 | yes | yes | NO |
| c249929a8d11 | segment | S01 | P01 | lip_window | 32 | 12 | 12 | yes | yes | NO |
| 742e6fe87c4d | file | S09 | P04 | lip_window | 35 | 13 | 15 | yes | yes | NO |

Clips without a lip window (full range used): none
