"""Raw clip -> the two inputs the models need, using the team's OWN preprocessing (nothing re-implemented).

    result = preprocess_raw_clip("clip.mp4", repo_root=r"A:\\GPU_Projects\\ramz\\ramz-urdu-vsr")
    result.roi   (T, 96, 96) uint8   grayscale mouth sequence  (input of A and B)
    result.lmk   (T, 170)  float32   lip features              (input of C)

It does exactly what `ramz views` + `ramz export` do for the training data, for one clip:
  1. preprocessing.preprocess.preprocess_video(path, cfg)    -> views, metadata, quality   (landmarks computed inside)
  2. trim to the speaker's own lip window (metadata["trim"]: start_frame, end_frame)
  3. roi = export.to_gray(views["mouth_pretrained"][trim], cfg["export"]["gray_weights"])
  4. lmk = export.lip_features(views["landmarks"][trim], metadata["landmark_features"])

Audio is never used (speech_regions=None), so the trim comes from the lips only, as the report says for the demo.

The repository's own code and files must be available on the machine that runs this: the repo folder, its Python
packages (mediapipe, opencv, ffmpeg/ffprobe on PATH, ...), configs/pipeline.yaml and the auto-AVSR mean-face
file it checks by sha256. Run this inside the same Python environment that runs `ramz`.
"""
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HARD_FAIL = {"no_face", "low_res", "side_view", "no_lip_movement"}     # the clip is not read
MIN_FRAMES, MAX_FRAMES = 12, 120                                       # hard limits on the trimmed length
TRAIN_RANGE = (24, 61)                                                 # trimmed length of the training clips


@dataclass
class PreprocessResult:
    roi: np.ndarray                      # (T, 96, 96) uint8
    lmk: np.ndarray                      # (T, 170) float32
    n_frames_in: int = 0                 # frames of the raw clip after 25 fps decoding
    trim: tuple = (0, 0)                 # first and (exclusive) last frame kept
    quality: str = "unknown"             # "pass" / "warning: ..." / "fail: ..."
    notes: list = field(default_factory=list)


_REPO = {}


def _repo_modules(repo_root, config_path=None):
    """Import the team's preprocessing package from the repository (src layout) and load its config once."""
    if "mods" in _REPO:
        return _REPO["mods"]
    src = os.path.join(repo_root, "src")
    assert os.path.isdir(os.path.join(src, "preprocessing")), \
        f"{src}\\preprocessing not found: --repo-root must be the ramz-urdu-vsr folder"
    if src not in sys.path:
        sys.path.insert(0, src)
    from preprocessing.config import load_config
    from preprocessing.export import lip_features, to_gray
    from preprocessing.preprocess import preprocess_video
    cfg = load_config(config_path) if config_path else load_config()
    _REPO["mods"] = (cfg, preprocess_video, to_gray, lip_features)
    return _REPO["mods"]


def preprocess_raw_clip(path: str, repo_root: str = None, config_path: str = None) -> PreprocessResult:
    assert repo_root, "preprocess_raw_clip needs repo_root (the ramz-urdu-vsr folder)"
    assert os.path.isfile(path), f"clip not found: {path}"
    cfg, preprocess_video, to_gray, lip_features = _repo_modules(repo_root, config_path)

    try:
        views, meta, q = preprocess_video(path, cfg, speech_regions=None)
    except ValueError as e:                                            # "no face in any frame", "no frames decoded"
        return PreprocessResult(np.zeros((0, 96, 96), np.uint8), np.zeros((0, 170), np.float32),
                                quality=f"fail: {e}", notes=[str(e)])

    s0, s1 = int(meta["trim"]["start_frame"]), int(meta["trim"]["end_frame"])
    roi = to_gray(np.asarray(views["mouth_pretrained"][s0:s1]), cfg["export"]["gray_weights"])
    lmk, _ = lip_features(np.asarray(views["landmarks"][s0:s1]), meta["landmark_features"])
    assert len(roi) == len(lmk), "roi and landmark features must have the same number of frames"

    reasons = list(q.get("quality_reasons", []))
    notes = [f"trim source: {meta['trim'].get('trim_source')}", f"mouth width: {q.get('effective_mouth_px')} px"]
    problems = [r for r in reasons if r in HARD_FAIL]
    if len(roi) < MIN_FRAMES:
        problems.append(f"too_short({len(roi)} frames)")
    if len(roi) > MAX_FRAMES:
        problems.append(f"too_long({len(roi)} frames: more than one phrase?)")
    warns = [r for r in reasons if r not in HARD_FAIL]
    if not (TRAIN_RANGE[0] <= len(roi) <= TRAIN_RANGE[1]) and not problems:
        warns.append(f"length {len(roi)} frames is outside the training range {TRAIN_RANGE[0]}-{TRAIN_RANGE[1]}")
    quality = ("fail: " + ", ".join(problems)) if problems else \
              ("warning: " + ", ".join(warns)) if warns else "pass"
    return PreprocessResult(roi=roi, lmk=lmk, n_frames_in=int(meta["frames"]), trim=(s0, s1), quality=quality,
                            notes=notes)
