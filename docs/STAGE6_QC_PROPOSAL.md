# Stage 6: QC (approved; 2026-11-15 19:45 UTC)

**Applied.** Thresholds approved by Mahnoor on 2026-11-16; `ramz qc` writes pass / warn / fail to `data/manifests/qc.parquet`. A status never deletes a clip: `fail` only keeps it out of training (Stage 7); `warn` keeps it in training (blur and low lip motion included, Mahnoor 2026-11-16) and is tracked in the evaluation.

All metrics are measured INSIDE each clip's trim (the speaker's own lip window, Stage 5), on the aligned crops. Images: `reports/qc/plots/` (histogram + per speaker, with the proposed lines) and `reports/qc/galleries/` (the 24 worst clips per metric).

## 1. Distributions and proposed thresholds

| metric | min | p1 | p5 | median | p95 | max | proposed | would warn | would fail |
|---|---|---|---|---|---|---|---|---|---|
| face_found | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | fail below 0.9 | 0 | 0 |
| longest_gap | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | warn above 5 | 0 | 0 |
| effective_mouth_px | 102.8 | 107.779 | 113.04 | 144.95 | 210.96 | 219.0 | warn below 53, fail below 25 | 0 | 0 |
| yaw_abs_max | 0.4 | 0.4 | 0.735 | 2.5 | 5.5 | 8.7 | warn above 20, fail above 30 | 0 | 0 |
| yaw_rel_p90 | 0.2 | 0.278 | 0.3 | 0.87 | 2.94 | 6.4 | warn above 10 | 0 | 0 |
| pitch_down_rel_p90 | -2.3 | -1.517 | -0.576 | 1.43 | 4.582 | 9.19 | warn above 15 | 0 | 0 |
| lip_motion_score | 0.492 | 0.551 | 0.67 | 1.0 | 1.454 | 2.356 | warn below 0.65 | 8 | 0 |
| sharpness_rel | 0.636 | 0.752 | 0.884 | 1.0 | 1.167 | 1.644 | warn below 0.75, fail below 0.5 | 2 | 0 |
| occluded_frac | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | warn above 0.0, fail above 0.2 | 0 | 0 |
| trim_rel | 0.634 | 0.672 | 0.775 | 1.0 | 1.318 | 1.671 | warn below 0.6, warn above 1.8 | 0 | 0 |
| brightness | 71.225 | 71.415 | 73.051 | 103.234 | 139.091 | 141.458 | warn below 40, warn above 220 | 0 | 0 |
| exposure_clip_frac | 0.0 | 0.0 | 0.0 | 0.0 | 0.008 | 0.009 | warn above 0.05 | 0 | 0 |

## 2. Why these thresholds

- **face_found** (fail below 0.9): Below 90% of frames with landmarks the crop cannot follow the mouth. Today every clip has 100%.
- **longest_gap** (warn above 5): A gap longer than landmarks.max_gap_frames (5) was not interpolated, so the crop holds still frames there.
- **effective_mouth_px** (warn below 53, fail below 25): The 112 px mouth crop spans 1.2 IOD and the mouth is ~0.57 IOD, about 53 px in the crop. A mouth narrower than 53 px in the ORIGINAL video is upsampled, so the crop shows less detail than it seems (warn). Below ~25 px the lip shape itself is lost (fail). The data has 103-219 px.
- **yaw_abs_max** (warn above 20, fail above 30): 30 deg = quality.max_yaw_deg: the far side of the mouth is hidden (fail). 20 deg: noticeably turned (warn).
- **yaw_rel_p90** (warn above 10): Turned more than 10 deg away from this speaker's own usual pose for a tenth of the trim.
- **pitch_down_rel_p90** (warn above 15): Looking down more than 15 deg against the speaker's own pose (camera height shifts whole sessions, Stage 4). The upper lip is foreshortened. Stage 4's 8 deg note-level flags stay notes.
- **lip_motion_score** (warn below 0.65): Lips move less than 65% of what other speakers do ON THE SAME PHRASE (mean of vertical opening and width change). This is a warn only, never a fail: low movement is a real property of the speaker or the take, and part of the research question (Mahnoor: keep and track).
- **sharpness_rel** (warn below 0.75, fail below 0.5): Blur on the ALIGNED mouth crop relative to the speaker's own clips: raw sharpness depends on the face (beard and stubble are sharp, smooth skin is not; D011, D016). Below 0.75x the speaker's median: warn; below 0.5x: fail (the lips are smeared).
- **occluded_frac** (warn above 0.0, fail above 0.2): Any occluded frame inside the trim is a warn; more than 20% is a fail (the lips are not visible).
- **trim_rel** (warn below 0.6, warn above 1.8): A trim under 0.6x or over 1.8x the median of the same phrase may have cut or included the wrong movement. This is a guard: today's range is 0.63-1.67.
- **brightness** (warn below 40, warn above 220): A mean gray below 40 is too dark to see the lips; above 220 is washed out.
- **exposure_clip_frac** (warn above 0.05): More than 5% of the mouth-crop pixels are pure black or white (clipped).

## 3. Statuses (applied): pass 178, warn 10, fail 0

quality_score = 1 - 0.25 per warn reason (at least 0.25); fail = 0.

| clip_id | speaker | phrase | source | would be | score | reasons |
|---|---|---|---|---|---|---|
| 2a55330bd895 | S02 | P27 | other_phone | warn | 0.75 | warn: lip_motion_score 0.641 |
| 0792baf6f097 | S05 | P30 | pilot | warn | 0.75 | warn: lip_motion_score 0.492 |
| 9915781f2ec0 | S05 | P28 | pixel | warn | 0.75 | warn: lip_motion_score 0.559 |
| 98ba02284b27 | S06 | P28 | pilot | warn | 0.75 | warn: lip_motion_score 0.587 |
| 03d6ffccff5a | S07 | P23 | pixel | warn | 0.75 | warn: lip_motion_score 0.499 |
| 181e520b672b | S07 | P12 | pixel | warn | 0.75 | warn: lip_motion_score 0.562 |
| 9453282ad759 | S07 | P28 | pixel | warn | 0.75 | warn: lip_motion_score 0.604 |
| 73220aa05fb2 | S08 | P28 | pixel | warn | 0.75 | warn: sharpness_rel 0.636 |
| 2a67baeea1e5 | S09 | P29 | pixel | warn | 0.75 | warn: lip_motion_score 0.636 |
| 49421da4bb05 | S13 | P21 | whatsapp | warn | 0.75 | warn: sharpness_rel 0.736 |

## 4. Low lip motion: S07 P12, S09 P29 and the phrase effect

- Lip motion depends on the PHRASE, not only on the speaker. The phrases with the smallest vertical opening are P21 (0.165 opening, 0.245 width change), P02 (0.182 opening, 0.122 width change), P03 (0.206 opening, 0.182 width change), P29 (0.213 opening, 0.136 width change), P04 (0.214 opening, 0.132 width change). Rounded vowels move the lips forward and narrow them instead of opening them, so the score combines opening AND width change, each relative to the same phrase spoken by the other speakers.
- `181e520b672b` S07 P12: opening 0.183 (0.76x the phrase median, 0.98x the speaker's), width change 0.066 (0.37x the phrase), score 0.56; sharpness 0.99x the speaker's; trim 1.00 s (0.68x the phrase median); would be **warn**. Stage 4 reported 0.048 because it measured over the whole clip: he opens his mouth for only 6 frames (0.24 s) of 61, so the 90th percentile of the whole clip is still 'closed'. Inside the trim his opening is normal for him; what is low is the WIDTH change on this phrase.
- `2a67baeea1e5` S09 P29: opening 0.116 (0.55x the phrase median, 0.50x the speaker's), width change 0.099 (0.73x the phrase), score 0.64; sharpness 1.03x the speaker's; trim 1.48 s (1.00x the phrase median); would be **warn**.
- Per speaker (to track whether low-movement speakers do worse, as Mahnoor asked):

| speaker | clips | lip motion score median | min | opening (raw) median | sharpness (raw) median | beard |
|---|---|---|---|---|---|---|
| S01 | 30 | 1.21 | 0.89 | 0.268 | 96.1 | no |
| S02 | 15 | 1.06 | 0.64 | 0.287 | 144.5 | no |
| S03 | 14 | 0.89 | 0.66 | 0.288 | 157.6 | no |
| S04 | 1 | 1.67 | 1.67 | 0.373 | 151.9 | yes |
| S05 | 19 | 0.96 | 0.49 | 0.244 | 79.5 | yes |
| S06 | 14 | 0.85 | 0.59 | 0.221 | 198.9 | yes |
| S07 | 16 | 0.75 | 0.5 | 0.186 | 105.2 | no |
| S08 | 14 | 1.31 | 1.02 | 0.325 | 50.9 | no |
| S09 | 17 | 0.9 | 0.64 | 0.232 | 106.6 | yes |
| S10 | 3 | 1.11 | 0.78 | 0.236 | 121.3 | no |
| S11 | 13 | 1.0 | 0.78 | 0.268 | 123.8 | yes |
| S12 | 16 | 1.06 | 0.79 | 0.258 | 99.5 | yes |
| S13 | 16 | 1.11 | 0.78 | 0.228 | 89.1 | no |

## 5. Already clean in this data (guards for new recordings and the demo)

- face found 100% in every clip; no landmark gap; no occluded frame inside any trim; abs(yaw) <= 8.7 deg; mouth width 103-219 px; brightness 71-141; exposure clipping <= 0.009.
- Audio (information only, never a model input): SNR 7.5-45.7 dB; no clipping.

## 6. Images

- `reports/qc/plots/effective_mouth_px.png`
- `reports/qc/galleries/worst_effective_mouth_px.png`
- `reports/qc/plots/yaw_rel_p90.png`
- `reports/qc/galleries/worst_yaw_rel_p90.png`
- `reports/qc/plots/pitch_down_rel_p90.png`
- `reports/qc/galleries/worst_pitch_down_rel_p90.png`
- `reports/qc/plots/lip_motion.png`
- `reports/qc/galleries/worst_lip_motion.png`
- `reports/qc/plots/lip_motion_score.png`
- `reports/qc/galleries/worst_lip_motion_score.png`
- `reports/qc/plots/sharpness_rel.png`
- `reports/qc/galleries/worst_sharpness_rel.png`
- `reports/qc/plots/occluded_frac.png`
- `reports/qc/plots/trim_s.png`
- `reports/qc/galleries/worst_trim_s.png`
- `reports/qc/plots/trim_rel.png`
- `reports/qc/galleries/worst_trim_rel.png`
- `reports/qc/plots/brightness.png`
- `reports/qc/galleries/worst_brightness.png`
- `reports/qc/plots/exposure_clip_frac.png`
- `reports/qc/galleries/worst_exposure_clip_frac.png`

## 7. What the images show (notes)

Viewed 2026-11-16: the plots of every metric, the galleries of the 24 clips with the most blur and the least lip motion, and the head-down and trim-length plots.

- **Blur.** Even the softest clips relative to their own speaker show clearly readable lips: S08 P28 0.64x, S13 P21 (WhatsApp) 0.74x, S02 P21 0.755x. They are softer, not smeared, so warn rather than fail. S08's skin is smooth (raw sharpness 51, the lowest speaker), which is why blur is measured within each speaker.
- **S02's long recording refocuses.** From 34.9 s on, her sharpness is about 1.6x her earlier segments, with the same brightness: the phone refocused mid-recording. Her first half is slightly soft; P21 sits right at the 0.75 warn line.
- **Lip motion depends on the phrase.**
  - Rounded-vowel phrases open the mouth least: P21 *ooper dekho* has the smallest vertical opening but the largest width change. The score therefore combines opening and width change, each relative to the same phrase spoken by the other speakers.
  - S07 is the lowest-movement speaker: every one of his clips scores 0.5-0.9.
  - S08 is the highest.
- **S07 P12** (*phone lao*): one short, wide opening (6 frames). His opening is normal for him, but his width change on this phrase is low; score 0.56, warn. Stage 4's 0.048 came from measuring over the whole clip.
- **S09 P29** (*mujhe suno*): 0.55x the phrase's typical opening and 0.73x its width change; score 0.64, warn.
- **Head pose:** no clip is turned or tipped beyond 10 deg against its own speaker. S02 varies most (up to 9 deg down while reading).
- **Trim length follows speaking rate:** S02 and S11 are slow (up to 1.67x the phrase median), S06 and S07 fast (down to 0.65x).

