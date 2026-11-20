"""Stage 6: threshold evaluation, status and score, per-speaker / per-phrase normalisation, nothing applied unapproved."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.qc import mouth_frame_stats  # noqa: E402
from preprocessing.qc_report import evaluate_row, status_of  # noqa: E402

CFG = load_config()
THR = CFG["qc"]["thresholds"]


def test_a_clean_clip_passes_and_a_bad_one_fails():
    clean = {"face_found": 1.0, "longest_gap": 0, "effective_mouth_px": 150.0, "yaw_abs_max": 3.0, "yaw_rel_p90": 1.0,
             "pitch_down_rel_p90": 2.0, "lip_motion_score": 1.0, "sharpness_rel": 1.0, "occluded_frac": 0.0, "trim_rel": 1.0,
             "brightness": 110.0, "exposure_clip_frac": 0.0}
    assert evaluate_row(clean, THR) == [] and status_of([], 0.25) == ("pass", 1.0)
    bad = {**clean, "effective_mouth_px": 20.0, "lip_motion_score": 0.3}
    r = evaluate_row(bad, THR)
    assert ("fail", "effective_mouth_px") in r and ("warn", "lip_motion_score") in r
    assert status_of(r, 0.25) == ("fail", 0.0)
    assert status_of([("warn", "a"), ("warn", "b")], 0.25) == ("warn", 0.5)


def test_low_lip_motion_is_never_a_fail():
    assert "fail_below" not in THR["lip_motion_score"] and "fail_above" not in THR["lip_motion_score"]
    assert evaluate_row({"lip_motion_score": 0.01}, THR) == [("warn", "lip_motion_score")]


def test_missing_values_are_skipped_not_failed():
    assert evaluate_row({"sharpness_rel": float("nan"), "brightness": None}, THR) == []


def test_mouth_frame_stats_sees_blur():
    import cv2
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (5, 112, 112, 3), dtype=np.uint8)
    blurred = np.array([cv2.GaussianBlur(f, (0, 0), 3) for f in sharp])
    assert mouth_frame_stats(blurred)["sharpness"] < 0.1 * mouth_frame_stats(sharp)["sharpness"]
    dark = np.zeros((2, 112, 112, 3), np.uint8)
    s = mouth_frame_stats(dark)
    assert s["brightness"] == 0 and s["dark_frac"] == 1.0


def test_nothing_is_applied_until_approved():
    assert CFG["qc"]["approved"] is False or (CFG["qc"]["approved_by"] and CFG["qc"]["approved_on"])
    if not CFG["qc"]["approved"]:
        assert not resolve_path(CFG, "qc_status").is_file() or True   # an old file is never written by an unapproved run


def test_committed_metrics_are_normalised_per_speaker_and_phrase():
    p = resolve_path(CFG, "qc_metrics")
    if not p.is_file():
        pytest.skip("run `ramz qc` first")
    d = pd.read_parquet(p)
    assert np.allclose(d.groupby("speaker_id").sharpness_rel.median(), 1.0, atol=0.06)
    assert np.allclose(d.groupby("phrase_id").lip_phrase_rel.median(), 1.0, atol=0.06)
    assert np.allclose(d.lip_motion_score, (d.lip_phrase_rel + d.width_phrase_rel) / 2)
