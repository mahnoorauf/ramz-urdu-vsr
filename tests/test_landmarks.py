"""Stage 4: landmark indices, geometry helpers, jump rejection, gap filling, decoding (fps, segment range, rotation),
per-clip stats, pitch sign, flags (never failures), work order."""
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import config_hash, load_config, resolve_path  # noqa: E402
from preprocessing.inventory import head_pose_deg  # noqa: E402
from preprocessing.landmarks import (DET_CROP, DET_FULL, DET_INTERP, DET_NONE, HASH_SECTIONS, IDX, clip_stats,  # noqa: E402
                                     crop_square, decode, fill_gaps, longest_run, reject_jumps, verify_indices, work_order)
from preprocessing.landmarks_report import BLEND, FLAG_TEXT, clip_flags  # noqa: E402
from preprocessing.tools import ToolNotFound, find_tool  # noqa: E402

CFG = load_config()


def face(T: int, shift=(0.0, 0.0), mouth_w=100.0, gap=None) -> np.ndarray:
    """A fake [T,478,3] track: every point at the origin + shift, eyes 200 px apart, mouth corners mouth_w apart,
    inner lips `gap[t]` apart."""
    lm = np.zeros((T, 478, 3), np.float32)
    lm[:, :, 0] += shift[0]
    lm[:, :, 1] += shift[1]
    lm[:, IDX["eye_outer_right"], 0] -= 100
    lm[:, IDX["eye_outer_left"], 0] += 100
    lm[:, IDX["mouth_left"], 0] -= mouth_w / 2
    lm[:, IDX["mouth_right"], 0] += mouth_w / 2
    if gap is not None:
        lm[:, IDX["inner_lower"], 1] += np.asarray(gap, np.float32)
    return lm


# ----------------------------------------------------------------------------- indices
def test_landmark_indices_match_the_installed_mesh_map():
    assert verify_indices() == []


def test_landmarks_section_is_hashed_but_report_settings_are_not():
    import copy
    cfg = copy.deepcopy(CFG)
    cfg["landmarks_report"]["flags"]["pitch_down_deg"] += 7      # a report threshold never re-runs the expensive stage
    assert config_hash(cfg, HASH_SECTIONS) == config_hash(CFG, HASH_SECTIONS)
    cfg["landmarks"]["crop_scale"] += 0.1
    assert config_hash(cfg, HASH_SECTIONS) != config_hash(CFG, HASH_SECTIONS)


# ----------------------------------------------------------------------------- geometry
def test_crop_square_centres_on_the_box_and_pads_outside_the_frame():
    frame = np.full((100, 200, 3), 9, np.uint8)
    crop, x0, y0, side = crop_square(frame, (90, 40, 20, 10), 2.0)       # centre (100, 45), side 40
    assert (x0, y0, side) == (80.0, 25.0, 40.0) and crop.shape == (40, 40, 3) and (crop == 9).all()
    crop, x0, y0, side = crop_square(frame, (0, 0, 20, 20), 2.0)         # half of it is outside: black padding
    assert (x0, y0) == (-10.0, -10.0) and crop.shape == (40, 40, 3)
    assert (crop[:10] == 0).all() and (crop[:, :10] == 0).all() and (crop[10:, 10:] == 9).all()


def test_an_isolated_spike_is_rejected_but_a_real_move_is_not():
    lm = face(9)
    lm[2, :, 0] += 150                                                   # one frame jumps 0.75 x inter-ocular and back
    lm[5:, :, 0] += 150                                                  # the head moves and stays: not a spike
    bad = reject_jumps(lm, np.ones(9, bool), 0.35)
    assert np.where(bad)[0].tolist() == [2]
    assert not reject_jumps(face(7), np.ones(7, bool), 0.35).any()


def test_short_gaps_are_interpolated_long_gaps_and_edges_are_not():
    lm = np.zeros((14, 478, 3), np.float32)
    lm[:, :, 0] = np.arange(14)[:, None]
    ok = np.ones(14, bool)
    ok[[0, 3, 4]] = False                                                # an edge frame and a 2-frame gap
    ok[7:13] = False                                                     # a 6-frame gap (> 5)
    lm[~ok] = np.nan
    out, filled = fill_gaps(lm, ok, 5)
    assert filled.tolist() == [False] * 3 + [True, True] + [False] * 9
    assert np.allclose(out[3:5, 0, 0], [3, 4])                           # linear between frames 2 and 5
    assert np.isnan(out[0]).all() and np.isnan(out[7:13]).all()
    assert longest_run(~ok & ~filled) == 6


# ----------------------------------------------------------------------------- stats, pose, flags
def test_clip_stats_counts_detectors_and_measures_mouth_and_lip_opening():
    T = 10
    lm = face(T, mouth_w=80.0, gap=np.linspace(0, 40, T))
    det = np.array([DET_CROP] * 6 + [DET_FULL, DET_INTERP, DET_NONE, DET_CROP], np.int8)
    lm[8] = np.nan
    st = clip_stats(lm, det, np.full((T, 4, 4), np.nan, np.float32), CFG)
    assert (st["frames"], st["from_crop"], st["from_downscaled"], st["interpolated"], st["missing"], st["longest_gap"]) == (10, 7, 1, 1, 1, 1)
    assert st["face_found"] == 0.8 and st["with_landmarks"] == 0.9
    assert st["mouth_px_median"] == 80.0 and st["interocular_px_median"] == 200.0
    assert st["aperture_p10"] < 0.1 and st["aperture_p90"] > 0.4          # inner gap / mouth width
    assert st["yaw_median"] is None and st["frames_yaw_over"] == 0


def test_positive_pitch_means_head_tipped_down():
    """Rotation about +x tips the face's forward axis (+z, towards the camera) to -y (down, y is up in MediaPipe's
    canonical face). Checked on real clips: pitch follows the nose dropping below the eye line (r = 0.87 / 0.92)."""
    a = math.radians(15)
    rx = np.array([[1, 0, 0, 0], [0, math.cos(a), -math.sin(a), 0], [0, math.sin(a), math.cos(a), 0], [0, 0, 0, 1]])
    forward = rx[:3, :3] @ np.array([0, 0, 1.0])
    assert forward[1] < 0                                                # points down
    yaw, pitch, roll = head_pose_deg(rx)
    assert pitch == 15.0 and yaw == 0.0 and roll == 0.0


def test_flags_mark_problems_and_never_fail_a_clip():
    clean = {"missing": 0, "longest_gap": 0, "interpolated": 0, "jumps_rejected": 0, "from_downscaled": 0, "frames_yaw_over": 0,
             "pitch_p90": 5.0, "pitch_rel_p90": 2.0, "eye_down_median": 0.4, "eye_down_rel": 0.0, "mouth_px_min": 120.0, "aperture_p10": 0.02, "aperture_p90": 0.3, "max_faces": 1}
    assert clip_flags(clean, CFG) == []
    fc = CFG["landmarks_report"]["flags"]
    bad = {**clean, "missing": 3, "longest_gap": CFG["landmarks"]["max_gap_frames"] + 1, "interpolated": 2, "jumps_rejected": 1,
           "from_downscaled": 1, "frames_yaw_over": 4, "pitch_p90": fc["pitch_down_deg"] + 1,
           "pitch_rel_p90": fc["pitch_down_rel_deg"] + 1, "eye_down_rel": fc["eye_down_rel"] + 0.01,
           "mouth_px_min": CFG["quality"]["min_mouth_px"] - 1, "aperture_p90": 0.02 + fc["min_aperture_range"] / 2, "max_faces": 2}
    assert set(clip_flags(bad, CFG)) == set(FLAG_TEXT)                   # every flag has a meaning in the report
    assert clip_flags({**clean, "pitch_p90": None, "mouth_px_min": float("nan")}, CFG) == []


def test_work_order_takes_one_clip_per_session_in_turn():
    clips = [{"clip_id": f"{s}{i}", "session_id": s} for s, n in (("b", 3), ("a", 1), ("c", 2)) for i in range(n)]
    assert [c["clip_id"] for c in work_order(clips)] == ["a0", "b0", "c0", "b1", "c1", "b2"]


def test_blendshape_indices_match_the_model():
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    model = resolve_path(CFG, "face_model") if "face_model" in CFG["paths"] else ROOT / ".cache" / "models" / "face_landmarker.task"
    clip = ROOT / "data" / "raw" / "Ramz-videos" / "PXL_20261105_115147827.TS.mp4"
    if not Path(model).is_file() or not clip.is_file():
        pytest.skip("face model or raw clip not on this machine")
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(model)), running_mode=vision.RunningMode.IMAGE, output_face_blendshapes=True))
    frame = next(decode(clip, 1.0, 1.04, 25, 1080, 1920, False))
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame)))
    names = [c.category_name for c in r.face_blendshapes[0]]
    assert len(names) == 52 and all(names[i] == n for n, i in BLEND.items())


# ----------------------------------------------------------------------------- decoding
@pytest.fixture(scope="module")
def ffmpeg():
    try:
        return find_tool("ffmpeg")
    except ToolNotFound:
        pytest.skip("ffmpeg not installed")


def _make(ffmpeg, out: Path, rate=30, seconds=2, size="64x48"):
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}:duration={seconds}",
                    "-c:v", "mpeg4", "-pix_fmt", "yuv420p", str(out)], check=True)
    return out


def test_decode_resamples_to_25_fps_and_reads_a_time_range(ffmpeg, tmp_path):
    p = _make(ffmpeg, tmp_path / "c30.mp4")
    frames = list(decode(p, None, None, 25, 64, 48, False))
    assert len(frames) == 50 and frames[0].shape == (48, 64, 3) and frames[0].dtype == np.uint8
    assert len(list(decode(p, 0.5, 1.5, 25, 64, 48, False))) == 25         # a segment: 1 s at 25 fps
    assert len(list(decode(p, None, None, 25, 64, 48, True))) == 50        # deinterlace keeps the frame count


def test_decode_applies_the_rotation_tag(ffmpeg, tmp_path):
    src = _make(ffmpeg, tmp_path / "land.mp4", rate=25, seconds=1)
    rot = tmp_path / "rot.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-y", "-display_rotation", "90", "-i", str(src), "-c", "copy", str(rot)], check=True)
    frames = list(decode(rot, None, None, 25, 48, 64, False))              # displayed size: portrait
    assert len(frames) == 25 and frames[0].shape == (64, 48, 3)
    assert DET_NONE == 0 and len({DET_NONE, DET_CROP, DET_FULL, DET_INTERP}) == 4
