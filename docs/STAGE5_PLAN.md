# Stage 5 plan: align, crop, views, trim

Status: PLAN, waiting for Mahnoor's OK (2026-11-15). Nothing is built or downloaded yet. Licences: D029.

## 1. What the pretrained visual model expects (auto-AVSR, read from its code)

Source: github.com/mpc001/auto_avsr (Apache 2.0), `preparation/detectors/*/video_process.py`, `preparation/preprocess_lrs2lrs3.py`, `preparation/utils.py`, `datamodule/transforms.py`, `espnet/nets/pytorch_backend/frontend/resnet.py`, `encoder/conformer_encoder.py`, read 2026-11-15.

| Step | auto-AVSR |
|---|---|
| Frame rate | 25 fps (videos are read as they are; LRS3 is already 25 fps, no resampling in their code) |
| Landmarks | Default: RetinaFace (resnet50) + FAN, 68-point layout. Alternative: MediaPipe face DETECTION (BlazeFace, full-range model, else short-range), 4 key points (eyes, nose tip, mouth centre) |
| Missing frames | Landmarks linearly interpolated; leading/trailing gaps copy the nearest frame |
| Smoothing | Per frame: mean of the landmarks over +/-6 frames (window_margin 12, shrinking at the ends), shifted so its centroid equals the current frame's |
| Alignment | Similarity transform (`cv2.estimateAffinePartial2D`, LMEDS) from stable points to the `20words_mean_face.npy` reference (68 points, 256 x 256 frame). RetinaFace: points 28, 33, 36, 39, 42, 45, 48, 54 (nose bridge, nose, 4 eye corners, 2 mouth corners). MediaPipe: the eye centres, nose and mouth means of the reference vs the 4 key points. `warpAffine` to 256 x 256, bilinear, black border |
| Crop | 96 x 96 patch centred on the mouth (mean of the 20 mouth points 48-67, or the mouth-centre key point), clipped at the border; refuses a centre more than 53 px from the image centre |
| Saved | RGB, 25 fps mp4 via `torchvision.io.write_video` (lossy, default codec) |
| At load (test) | /255, centre crop 88 x 88, grayscale, normalise mean 0.421, std 0.165 |
| At load (train) | /255, random crop 88, grayscale, time masking (up to 9 frames per second of video), same normalisation; no flip |
| Model input | 1 channel, 88 x 88, [B, T, 1, H, W] |
| Time stride | 1: Conv3d kernel (5,7,7) stride (1,2,2), max-pool stride (1,2,2), 2-D ResNet-18 per frame, conformer without subsampling: one output per 25 fps frame. So it fits the CTC rule of D027 (stride <= 2) |

## 2. Our `mouth_pretrained` view: how we match it

Our landmarks are MediaPipe Face Landmarker (478 points), not FAN (68 points). Two switchable ways, both written from their code:

- **A, `fan68` (default):** take the 68-point positions the training data used from our 478 points (each of the 8 stable points and the 20 mouth points mapped to its MediaPipe counterpart, e.g. eye corners 33/133/362/263, mouth corners 61/291; every mapping verified against the mesh map and drawn on overlays, as in Stage 4), then their exact smoothing, LMEDS similarity to the mean face, 256 x 256 warp and 96 x 96 cut. This copies the training data's alignment most closely.
- **B, `blazeface4`:** their own MediaPipe path: run MediaPipe face DETECTION (BlazeFace, ships inside the installed mediapipe, nothing to download) for the 4 key points, then the same steps. This is their exact code path, but it was probably not the one used for their training data (RetinaFace is the default and the one their provided landmarks come from; not stated explicitly, so treated as likely, not certain).

Both need `20words_mean_face.npy` from the auto-AVSR repo (Apache 2.0, a few KB). **Needs Mahnoor's OK to download** (small, not weights). Which of A and B works better is measured on the lab PC when the model is fine-tuned (validation speakers), not guessed.

Two deliberate differences, both in the direction of better input:
- **Shrinking without aliasing:** LRS3 faces are about 224 px tall, ours 500-1000 px, so a direct bilinear warp would alias. We first shrink with area averaging to about the target scale, then warp. Visual check: our crops vs their tutorial look.
- **No lossy save:** we store the crops losslessly (npy). Their training crops went through YouTube and mp4 compression; Stage 8's compression augmentation covers that gap.

Load-time constants (crop 88, gray, mean 0.421, std 0.165) go into the config for Stage 8, so the dataset reproduces their transform exactly.

## 3. One preprocess function, used everywhere

`preprocessing.preprocess.preprocess_video(path, config, start_s=None, end_s=None, landmarks=None) -> (views, metadata, quality)`

- **Decode:** the Stage 4 `decode()` (ffmpeg, rotation applied, `fps=25` filter = resampling by timestamps, deinterlace if needed, 8-bit RGB, nothing written to disk). Segments are time ranges inside the original.
- **Landmarks:** the dataset build passes the cached Stage 4 landmarks (no detection again); the demo passes none and the Stage 4 two-pass landmarker runs inside (refactored into a function both use).
- **Returns:** the 4 views for the full clip, metadata (fps, size, versions, config hash, git commit), quality fields (`effective_mouth_px` = MEDIAN mouth width in original pixels, yaw/pitch, flags), and the trim.
- `ramz views` loops over `clips.parquet` with the usual `--limit/--clip-id/--force/--workers/--dry-run`, failures to `failures.csv`. The demo moves onto this function in Stage 9.

## 4. Geometry for our own views (`mouth`, `face`)

- **Similarity transform per frame:** our canonical template (eye corners and nose tip; scale from the inter-ocular distance), so mouth size and position are the same at any resolution or distance.
- **Smoothing:** the transform parameters (centre x/y, scale, angle) are smoothed over time. Savitzky-Golay (7, 2) and One-Euro are both run, and median frame-to-frame crop-centre jitter is measured before and after on still stretches. The winner is picked by the numbers (reported).
- **Crop window from data:** the 99th percentile of the lip extent in template coordinates over all frames, plus a margin. Lips, jaw and cheeks must always be inside, checked on the sheet.
- **Resampling:** INTER_AREA when shrinking (always, here: mouths are 100-220 px), cubic when enlarging. No AI super-resolution.

## 5. Views (each a config entry)

All views cover the full clip; the trim is stored separately.

| View | Content |
|---|---|
| `mouth` | 112 x 112 RGB uint8 (training random-crops 96 / 88) |
| `face` | 224 x 224 RGB uint8 |
| `mouth_pretrained` | 96 x 96 RGB uint8, auto-AVSR alignment (section 2); gray and normalised at load |
| `landmarks` | [T, F] float32: 40 lip-contour points (outer + inner) in template coordinates, inner / outer aperture, mouth width, the mouth blendshapes (jawOpen, mouth*), head yaw / pitch / roll. Column names are saved alongside |

Storage: about 215 KB per frame for all views, so about 2.5 GB for the 11,574 frames, in `data/processed/<dataset_version>/views/<view>/<clip_id>.npy` (memory-mappable). Free space on D: is 326 GB.

## 6. Trim: the speaker's own lip-movement window

- **Lip movement from this speaker's lips only:** the same `segments.lip_episodes` rule used in Stages 2b and 3 (smoothed inner-lip opening above the clip's own closed / open percentiles, short gaps bridged, short runs dropped). It now runs on the precise Stage 4 landmarks at 25 fps instead of the downscaled lip track.
- **Audio counts only where it overlaps lip movement:** the off-camera prompter (who speaks while the speaker's lips are still) never sets the window, and the 11-10 room's background voices do not either.
- **One window per clip:** the lip episode that overlaps the speaker's speech most (else the longest), padded by `trim.pad_s` = 0.25 s and clamped to the clip.
- **`trim_source`:** `both` (lip movement confirmed by overlapping speech), `visual` (lips only, e.g. the noisy room), or `full_fallback` (no lip movement found: the whole clip, flagged). Never audio alone.
- **Re-check:** the CTC length check (D027) is re-run with these trims; any clip that gets too short is listed.
- **Visual check:** a sheet of trim start / end frames, and a short look at about 10 trimmed mouth clips on a local page, before the full run.

## 7. Occlusion and quality per frame

- **Occlusion flag:** MediaPipe gives no per-point confidence, so a frame is flagged when the lip shape changes abruptly (robust z-score of the frame-to-frame lip-shape change) or the face fit is missing. Stage 4 found no such frames, so this is a guard for demo videos.
- **Quality fields:** `effective_mouth_px`, yaw / pitch, `low_res`, `side_view`, plus the per-clip lip-motion score Mahnoor asked for (reported in Stage 6). Thresholds are set in Stage 6, after Mahnoor sees the distributions.

## 8. Outputs, checks, order of work

1. `preprocess.py`, `views.py` (`ramz views`), `views_report.py`; config sections `views`, `alignment`, `smoothing`, `trim` (the cache hash covers only these + `decode`).
2. Tests (each on synthetic input):
   - the similarity transform recovers a known scale / rotation;
   - the same face at two resolutions gives the same crop;
   - both smoothers;
   - the 478-to-68 mapping lands on the right features;
   - our re-implementation of their smoothing / `cut_patch` gives their numbers on a synthetic track;
   - the trim excludes a "prompter" stretch (speech before the lips move);
   - view shapes and dtypes;
   - cached vs fresh landmarks give the same views;
   - re-runs skip finished clips.
3. **Pilot** `ramz views --limit 5`: sheets (5 clips x 8 frames for `mouth`, `mouth_pretrained` and `face`), the jitter table and the trims. Show Mahnoor; wait.
4. **Full run** (188 clips): `manifest_views.parquet`; contact sheet (12 clips x 8 mouth frames, including WhatsApp, the 11-10 room, beards, S01/S02, S07 P12), viewed; REPORT.md + committed copy `docs/STAGE5_VIEWS_REPORT.md`; D030 (alignment / pretrained match), D031 (smoother choice), D032 (trim rule); commit, push.

## 9. Needs from Mahnoor before building

1. OK on this plan.
2. OK to download `20words_mean_face.npy` (a few KB, Apache 2.0) from the auto-AVSR repo. Without it the `mouth_pretrained` view cannot match exactly.
3. Checkpoint choice for later (lab PC, about 1 GB each, downloaded only after asking): recommended `vsr_trlrs3vox2_base.pth` (LRS3 + VoxCeleb2) for the demo; the 3291 h model (includes BBC LRS2) only for research comparison.
