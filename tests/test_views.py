"""Stage 5: similarity transforms, smoothing, anti-aliased crops, the auto-AVSR replica, the lip-window trim (never the
prompter), occlusion guard, landmark features, config hashing, and preprocess_video end to end."""
import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import align  # noqa: E402
from preprocessing.config import config_hash, load_config  # noqa: E402
from preprocessing.preprocess import (BLENDSHAPES, MOUTH_BLENDSHAPES, landmark_feature_names, lip_ids,  # noqa: E402
                                      occluded_frames, trim_window)
from preprocessing.views import HASH_SECTIONS, hash_cfg, segment_speech  # noqa: E402

CFG = load_config()
RAW = ROOT / "data" / "raw" / "Ramz-videos" / "PXL_20261105_115147827.TS.mp4"


# ----------------------------------------------------------------------------- transforms
def test_fit_similarity_recovers_a_known_transform():
    src = np.array([[0, 0], [1, 0], [0, 1], [2, 3], [-1, 2]], float)
    m = align.params_to_matrix(2.5, 0.3, 10.0, -4.0)
    s, a, tx, ty = align.fit_similarity(src, align.apply(m, src))
    assert np.allclose([s, a, tx, ty], [2.5, 0.3, 10.0, -4.0])


def test_the_mouth_crop_is_the_same_at_any_resolution():
    """The same synthetic face at 1x and 2x resolution gives (nearly) the same 112 px mouth crop."""
    import cv2
    rng = np.random.default_rng(0)
    small = cv2.GaussianBlur(rng.integers(0, 255, (400, 300, 3), dtype=np.uint8), (0, 0), 3)
    big = cv2.resize(small, (600, 800), interpolation=cv2.INTER_CUBIC)
    tpl = {int(k): v for k, v in CFG["alignment"]["template"].items()}
    lm = np.zeros((1, 478, 2))
    true = (120.0, 0.05, 150.0, 120.0)                      # template -> small image
    for k, v in tpl.items():
        lm[0, k] = align.apply(align.params_to_matrix(*true), np.array(v, float))
    mc = CFG["alignment"]["mouth_crop"]
    crops = []
    for img, f in ((small, 1.0), (big, 2.0)):
        p = align.image_params(lm * f, tpl)[0]
        crops.append(align.warp_crop(img, align.crop_matrix(p, mc["center"], mc["side"], 112), 112).astype(float))
    assert np.abs(crops[0] - crops[1]).mean() < 6.0


def test_warp_crop_shrinks_without_aliasing():
    """A fine stripe pattern shrunk 6x averages to grey (area averaging), instead of aliasing into stripes."""
    frame = np.zeros((600, 600, 3), np.uint8)
    frame[:, ::2] = 255
    m = np.array([[1 / 6, 0, 0], [0, 1 / 6, 0]])
    out = align.warp_crop(frame, m, 100)
    assert out[10:90, 10:90].std() < 10 and abs(out[10:90, 10:90].mean() - 127.5) < 10


# ----------------------------------------------------------------------------- smoothing
def test_savgol_has_no_lag_and_one_euro_lags_a_moving_head():
    t = np.arange(60, dtype=float)
    params = np.column_stack([np.full(60, 100.0), np.zeros(60), 2.0 * t, np.zeros(60)])   # head moving 2 px / frame
    sg = align.smooth_params(params, CFG["smoothing"], 25, "savgol")
    oe = align.smooth_params(params, CFG["smoothing"], 25, "one_euro")
    assert np.allclose(sg[:, 2], params[:, 2], atol=1e-6)                       # a straight motion passes unchanged
    assert (params[20:, 2] - oe[20:, 2]).mean() > 0.5                           # the causal filter trails behind


def test_smoothing_reduces_noise_and_fills_missing_frames():
    rng = np.random.default_rng(1)
    params = np.column_stack([np.full(80, 100.0), np.zeros(80), 50 + rng.normal(0, 1, 80), 50 + rng.normal(0, 1, 80)])
    params[10:13] = np.nan
    sg = align.smooth_params(params, CFG["smoothing"], 25)
    assert np.isfinite(sg).all()
    assert align.noise(sg[:, 2:]) < 0.5 * align.noise(np.nan_to_num(params[:, 2:], nan=50.0))


# ----------------------------------------------------------------------------- 68-point mapping and auto-AVSR replica
def test_the_68_point_mapping_lands_on_the_right_features():
    from mediapipe.python.solutions import face_mesh_connections as fm
    S = lambda c: {i for e in c for i in e}
    m = {**align.MP_TO_68_CONTOUR, **align.MP_TO_68}
    assert set(m) | {27, 28, 29} == set(range(68))
    assert {m[k] for k in range(48, 68)} <= S(fm.FACEMESH_LIPS)
    assert {m[k] for k in (36, 37, 38, 39, 40, 41)} <= S(fm.FACEMESH_RIGHT_EYE)
    assert {m[k] for k in (42, 43, 44, 45, 46, 47)} <= S(fm.FACEMESH_LEFT_EYE)
    assert {m[k] for k in range(17)} <= S(fm.FACEMESH_FACE_OVAL)
    assert (m[48], m[54], m[36], m[45]) == (61, 291, 33, 263)
    out = align.to68(np.random.default_rng(0).normal(size=(2, 478, 3)))
    assert out.shape == (2, 68, 2) and np.isfinite(out).all()


def test_avsr_smoothing_and_interpolation_follow_their_code():
    lm = np.arange(5 * 2 * 2, dtype=float).reshape(5, 2, 2)
    lm[1] = np.nan
    full = align.avsr_interpolate(lm)
    assert np.allclose(full[1], (lm[0] + lm[2]) / 2)
    edge = lm.copy()
    edge[0] = np.nan
    assert np.allclose(align.avsr_interpolate(edge)[0], edge[1] if np.isfinite(edge[1]).all() else edge[2])
    sm = align.avsr_smooth(full, 12)
    i = 2                                                  # window = min(6, 2, 2) = 2 -> frames 0..4
    s = full[0:5].mean(0)
    assert np.allclose(sm[i], s + (full[i].mean(0) - s.mean(0)))
    assert np.allclose(sm[0], full[0]) and np.allclose(sm[4], full[4])


def test_avsr_crop_maps_a_face_onto_their_mean_face():
    ref = np.load(ROOT / CFG["views"]["mouth_pretrained"]["reference"], allow_pickle=False) if (ROOT / CFG["views"]["mouth_pretrained"]["reference"]).is_file() else None
    if ref is None:
        pytest.skip("auto-AVSR mean face not downloaded")
    face = np.repeat((ref * 3.0 + [400.0, 250.0])[None], 4, axis=0)    # the mean face, 3x larger and shifted
    pc = CFG["views"]["mouth_pretrained"]
    mats, boxes, notes = align.avsr_matrices(face, ref, pc)
    assert notes == [] and (boxes == 96).all()
    mouth = align.apply(mats[0], face[0][48:68].mean(0))
    cx, cy = ref[48:68].mean(0)
    assert np.allclose(mouth, [cx - int(round(cx - 48)), cy - int(round(cy - 48))], atol=1e-3)   # their rounding
    assert abs(math.sqrt(abs(np.linalg.det(mats[0][:, :2]))) - 1 / 3) < 1e-6


def test_load_transform_matches_their_test_transform():
    v = np.full((3, 96, 96, 3), 128, np.uint8)
    lc = CFG["views"]["mouth_pretrained"]["load"]
    x = align.avsr_load_transform(v, lc)
    assert x.shape == (3, 1, 88, 88) and x.dtype == np.float32
    assert np.allclose(x, ((128 / 255.0) * (0.2989 + 0.587 + 0.114) - 0.421) / 0.165, atol=1e-4)


# ----------------------------------------------------------------------------- trim, occlusion, features
def _aperture(moves: list[tuple[float, float]], T: int = 75, fps: int = 25) -> np.ndarray:
    a = np.full(T, 0.02)
    for s, e in moves:
        a[int(s * fps):int(e * fps)] = 0.3
    return a


def test_trim_keeps_the_speakers_lips_and_never_the_prompter():
    """The prompter speaks 0.1-0.9 s while these lips are still; the speaker repeats at 1.6-2.5 s."""
    tr = trim_window(_aperture([(1.6, 2.5)]), 25, [(0.1, 0.9), (1.6, 2.6)], CFG)
    pad, slack = CFG["trim"]["pad_s"], 0.1                 # slack: the lip-opening smoothing widens an episode by ~1 frame
    assert tr["trim_source"] == "both" and tr["start_frame"] / 25 > 0.9               # the prompter (until 0.9 s) is outside
    assert 1.6 - pad - slack <= tr["start_frame"] / 25 <= 1.6 and 2.5 <= tr["end_frame"] / 25 <= 2.5 + pad + slack


def test_trim_falls_back_to_the_lips_when_the_audio_cannot_help():
    tr = trim_window(_aperture([(0.2, 0.4), (1.5, 2.6)]), 25, [(0.0, 3.0)], CFG)   # background voices everywhere
    assert tr["trim_source"] == "visual" and tr["start_frame"] / 25 > 1.0           # the bigger lip movement wins
    tr = trim_window(np.full(75, 0.02), 25, [(0.5, 1.5)], CFG)
    assert tr["trim_source"] == "full_fallback" and (tr["start_frame"], tr["end_frame"]) == (0, 75)


def test_segment_speech_is_shifted_into_segment_time():
    assert segment_speech([[0.5, 1.5], [2.0, 4.0], [9.0, 10.0]], 1.0, 3.0) == [[0.0, 0.5], [1.0, 2.0]]


def test_occlusion_guard_ignores_fast_speech_but_flags_a_jump():
    n = 2 * len(lip_ids())
    feat = np.zeros((30, len(landmark_feature_names())), np.float32)
    step = 0.07 / math.sqrt(2)                                     # mouth opening fast: 0.07 IOD per point per frame
    feat[10:, :n] += np.minimum(np.arange(20), 4)[:, None] * step  # 4 frames of opening, then it stays open
    assert not occluded_frames(feat, CFG["views"]["occlusion"]).any()
    feat[20, :n] += 0.4                                            # a hand: the contour jumps
    assert occluded_frames(feat, CFG["views"]["occlusion"])[20]


def test_landmark_features_and_blendshape_names():
    names = landmark_feature_names()
    assert len(lip_ids()) == 40 and len(names) == 80 + 3 + len(MOUTH_BLENDSHAPES) + 3 and len(set(names)) == len(names)
    assert len(BLENDSHAPES) == 52 and (BLENDSHAPES[11], BLENDSHAPES[12], BLENDSHAPES[25]) == ("eyeLookDownLeft", "eyeLookDownRight", "jawOpen")
    assert "bs_jawOpen" in names and all(not n.startswith("bs_eye") for n in names)


def test_views_hash_covers_the_lip_settings_but_not_whisper():
    cfg = copy.deepcopy(CFG)
    h = config_hash(hash_cfg(cfg), HASH_SECTIONS)
    cfg["segments"]["whisper_note"] = "changed"
    assert config_hash(hash_cfg(cfg), HASH_SECTIONS) == h
    cfg["segments"]["lips"]["open_rel"] += 0.05
    assert config_hash(hash_cfg(cfg), HASH_SECTIONS) != h


# ----------------------------------------------------------------------------- end to end
def test_preprocess_video_on_a_real_clip_with_cached_and_fresh_landmarks():
    from preprocessing.config import resolve_path
    from preprocessing.preprocess import preprocess_video
    cached = resolve_path(CFG, "landmarks_dir") / "59163d4f0890.npz"
    ref = ROOT / CFG["views"]["mouth_pretrained"]["reference"]
    if not (RAW.is_file() and cached.is_file() and ref.is_file()):
        pytest.skip("raw clip, Stage 4 landmarks or mean face not on this machine")
    probe = {"display_width": 1080, "display_height": 1920, "is_interlaced": False, "is_vfr": False}
    v1, m1, q1 = preprocess_video(RAW, CFG, landmarks=dict(np.load(cached)), speech_regions=[[0.064, 2.57]], probe_info=probe)
    v2, m2, q2 = preprocess_video(RAW, CFG, landmarks=None, speech_regions=[[0.064, 2.57]], probe_info=probe)
    assert v1["mouth"].shape == (65, 112, 112, 3) and v1["face"].shape == (65, 224, 224, 3)
    assert v1["mouth_pretrained"].shape == (65, 96, 96, 3) and v1["landmarks"].shape == (65, len(landmark_feature_names()))
    assert all(v1[k].dtype == np.uint8 for k in ("mouth", "face", "mouth_pretrained")) and v1["landmarks"].dtype == np.float32
    for k in v1:
        assert np.array_equal(v1[k], v2[k]), k                     # the demo path (fresh landmarks) = the dataset path
    assert m1["trim"] == m2["trim"] and 0 <= m1["trim"]["start_frame"] < m1["trim"]["end_frame"] <= 65
    assert q1["quality_reasons"] == [] and q1["effective_mouth_px"] > 100


def test_without_antialiasing_the_crop_equals_their_two_step_pipeline():
    """antialias: false = auto-AVSR exactly: warp the frame into 256 x 256, then slice the 96 x 96 patch; the default
    (antialias: true) differs on purpose."""
    import cv2
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 255, (900, 700, 3), dtype=np.uint8)
    m = align.params_to_matrix(0.31, 0.08, -40.0, -25.0)[:2]           # a similarity into the 256 frame
    x0, y0 = 81, 110
    theirs = cv2.warpAffine(frame, m, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[y0:y0 + 96, x0:x0 + 96]
    ours = align.avsr_exact_crop(frame, (m, x0, y0, x0 + 96, y0 + 96), 96, 256)
    assert np.array_equal(ours, theirs)
    assert not np.array_equal(align.warp_crop(frame, (np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ np.vstack([m, [0, 0, 1]]))[:2], 96), theirs)


def test_boundary_check_reports_clip_edges_and_left_out_speech():
    from preprocessing.views import boundary_check
    tc = CFG["trim"]
    trim = {"trim_source": "both", "start_frame": 0, "end_frame": 50, "duration_s": 3.0, "lip_start_s": 0.0, "lip_end_s": 1.75,
            "clusters": [{"start_s": 0.0, "end_s": 1.75, "speech_overlap_s": 1.0, "activity": 4.0, "chosen": True},
                         {"start_s": 2.5, "end_s": 2.9, "speech_overlap_s": 0.3, "activity": 2.0, "chosen": False}]}
    b = boundary_check(trim, 25, tc)
    assert b["lips_at_clip_start"] and not b["lips_at_clip_end"] and b["dropped_speech_clusters"] == 1
    assert b["pad_before_s"] == 0.0 and b["pad_after_s"] == 0.25 and b["boundary_check"] != "ok"
    trim["lip_start_s"] = trim["clusters"][0]["start_s"] = 0.5
    trim["clusters"][1]["speech_overlap_s"] = 0.0
    trim["start_frame"] = 6
    assert boundary_check(trim, 25, tc)["boundary_check"] == "ok"


def test_the_lab_pc_switches_run_end_to_end():
    """mouth_pretrained with their MediaPipe alignment (blazeface4) and their exact warp (antialias off) gives a crop of
    the same mouth as our default (fan68, antialias on)."""
    from preprocessing.config import resolve_path
    from preprocessing.preprocess import preprocess_video
    cached = resolve_path(CFG, "landmarks_dir") / "59163d4f0890.npz"
    if not (RAW.is_file() and cached.is_file() and (ROOT / CFG["views"]["mouth_pretrained"]["reference"]).is_file()):
        pytest.skip("raw clip, Stage 4 landmarks or mean face not on this machine")
    probe = {"display_width": 1080, "display_height": 1920, "is_interlaced": False, "is_vfr": False}
    lm = dict(np.load(cached))
    base, _, _ = preprocess_video(RAW, CFG, landmarks=lm, probe_info=probe)
    for align_, aa in (("blazeface4", True), ("fan68", False), ("blazeface4", False)):
        cfg = copy.deepcopy(CFG)
        cfg["views"]["mouth_pretrained"].update(align=align_, antialias=aa)
        v, _, q = preprocess_video(RAW, cfg, landmarks=lm, probe_info=probe)
        assert v["mouth_pretrained"].shape == base["mouth_pretrained"].shape and q["avsr_notes_count"] == 0
        diff = np.abs(v["mouth_pretrained"].astype(float) - base["mouth_pretrained"].astype(float)).mean()
        assert diff < 40, (align_, aa, diff)                           # same mouth, slightly different framing / sharpness
        assert np.array_equal(v["mouth"], base["mouth"])               # our own views do not depend on these switches


def test_preroll_walks_back_to_the_closure_only():
    from preprocessing.views import preroll_onset
    # mouth open at rest (0.2), closes at frame 3, then the phrase opens from frame 4; the segment starts at frame 5
    a = np.array([0.2, 0.2, 0.1, 0.0, 0.05, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3, 0.3])
    assert preroll_onset(a, 5, 1) == 2                        # frames 3-4: the closure and the start of the opening
    assert preroll_onset(np.array([0.3, 0.2, 0.1, 0.0, 0.0, 0.1, 0.2]), 3, 1) == 0   # already at the closure
    assert preroll_onset(np.linspace(0, 0.3, 12), 5, 1) == 5  # rising since before the window: capped by the frames given


def test_preroll_approvals_are_a_committed_list_with_measured_frames():
    import csv
    from preprocessing.config import resolve_path
    p = resolve_path(CFG, "view_preroll_csv")
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    assert {r["phrase_id"] for r in rows} == {"P15", "P17", "P23"} and all(r["approved_by"] == "Mahnoor" for r in rows)
    assert all(r["measured_preroll_frames"] == "" or 0 <= int(r["measured_preroll_frames"]) <= CFG["trim"]["preroll_max_frames"] for r in rows)


def test_per_clip_settings_do_not_invalidate_every_clip():
    from preprocessing.views import clip_settings
    cfg = copy.deepcopy(CFG)
    h = config_hash(hash_cfg(cfg), HASH_SECTIONS)
    cfg["trim"]["preroll_max_frames"] += 3                       # affects only the approved segments ...
    assert config_hash(hash_cfg(cfg), HASH_SECTIONS) == h        # ... so the global key does not change
    assert clip_settings({"preroll_max": 5}) != clip_settings({"preroll_max": 8})   # but those clips re-run
    assert clip_settings({}) == clip_settings({"preroll_max": 0})                   # and the others do not
    cfg["trim"]["pad_s"] += 0.05                                 # a setting for every clip still changes the key
    assert config_hash(hash_cfg(cfg), HASH_SECTIONS) != h
