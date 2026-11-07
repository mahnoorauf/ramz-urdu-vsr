import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "preprocessing"))
import ingest  # noqa: E402


class F:  # stand-in for a Path with a phone-style name
    def __init__(self, name):
        self.name = name

    def stat(self):
        raise AssertionError("should parse the timestamp from the name")


def mk(*times):  # times like '132131' -> PXL_20261106_132131000.TS.mp4
    return [F(f"PXL_20261106_{t}000.TS.mp4") for t in times]


def test_sessions_split_on_gap_and_follow_phrase_order():
    files = mk("132131", "132137", "132143", "132659", "132705")
    lab = ingest.auto_labels(files, ["P01", "P02", "P03"], session_gap=120)
    got = [(lab[f.name]["speaker"], lab[f.name]["phrase_id"], lab[f.name]["take"]) for f in files]
    assert got == [("S01", "P01", 1), ("S01", "P02", 1), ("S01", "P03", 1), ("S02", "P01", 1), ("S02", "P02", 1)]


def test_two_takes_per_phrase_and_second_pass():
    files = mk(*[f"1321{m:02d}" for m in range(10, 22)])  # 12 clips, 1 s apart
    lab = ingest.auto_labels(files, ["P01", "P02", "P03"], takes_per_phrase=2, session_gap=120)
    seq = [(lab[f.name]["phrase_id"], lab[f.name]["take"]) for f in files]
    assert seq[:6] == [("P01", 1), ("P01", 2), ("P02", 1), ("P02", 2), ("P03", 1), ("P03", 2)]
    assert seq[6:8] == [("P01", 3), ("P01", 4)]  # list read again: takes keep counting


def test_first_speaker_offset():
    lab = ingest.auto_labels(mk("132131"), ["P01"], first_speaker=5)
    assert lab["PXL_20261106_132131000.TS.mp4"]["speaker"] == "S05"


def test_short_gap_is_filled_long_gap_is_not():
    d = lambda x: (np.array([x, 50.0]), np.array([10.0, 20.0]), np.array([90.0, 20.0]))
    cfg = dict(ingest.CONFIG, smooth=1)
    det = [d(1), d(2), None, None, d(5), d(6), None, None, None, None, None, d(12)]
    P, valid = ingest.crop_params(det, cfg)
    assert valid.tolist() == [True] * 6 + [False] * 5 + [True]  # 2-frame gap filled, 5-frame gap not
    assert np.allclose(P[2:4, 0], [3.0, 4.0])  # linear interpolation


def test_crop_levels_a_tilted_face_and_centres_the_mouth():
    img = np.zeros((400, 400, 3), np.uint8)
    ea, eb, mouth = np.array([150.0, 120.0]), np.array([250.0, 120.0]), np.array([200.0, 220.0])
    M = cv2.getRotationMatrix2D((200, 200), -15, 1.0)  # tilt the scene
    tr = lambda p: M @ np.array([p[0], p[1], 1.0])
    ea, eb, mouth = tr(ea), tr(eb), tr(mouth)
    cv2.circle(img, tuple(int(v) for v in mouth), 6, (255, 255, 255), -1)
    P, valid = ingest.crop_params([(mouth, ea, eb)], dict(ingest.CONFIG, smooth=1))
    crop, inside = ingest.crop_frame(img, P[0], 96)
    ys, xs = np.nonzero(crop > 128)
    assert abs(xs.mean() - 48) < 3 and abs(ys.mean() - 48) < 3  # mouth ends up in the middle
    assert abs(P[0][2] - (-15)) < 0.5 or abs(P[0][2] - 15) < 0.5
    assert inside


def test_phrase_loader_skips_unrecorded_rows_and_script_filter():
    p = Path(__file__).resolve().parents[1] / "data" / "metadata" / "phrases.csv"
    allrec = ingest.load_phrase_ids(p, 30)
    script = ingest.load_phrase_ids(p, 30, script_only=True)
    assert allrec == [f"P{i:02d}" for i in range(1, 41)]   # 40 recorded phrases, blank-id rows skipped
    assert script == [f"P{i:02d}" for i in range(1, 31)]   # the 30-phrase script


# ---- label_clips ----
import label_clips  # noqa: E402


def test_urdu_normalisation_ignores_spacing_diacritics_and_letter_variants():
    assert label_clips.norm_ur("مدد  کرو۔") == label_clips.norm_ur("مدد کرو")
    assert label_clips.norm_ur("کھڑکی") == label_clips.norm_ur("كھڑكی")  # Arabic kaf variant


def test_distinct_assignment_fixes_a_near_miss_between_two_clips():
    # two clips both look most like phrase 0, but clip 1 is nearly as close to phrase 1: must not share
    S = np.array([[0.95, 0.20, 0.1], [0.90, 0.85, 0.1]])
    assert label_clips.assign_distinct(S).tolist() == [0, 1]


def test_assignment_with_more_clips_than_phrases_falls_back_to_argmax():
    S = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.7]])
    assert label_clips.assign_distinct(S).tolist() == [0, 0, 1]


def test_score_matrix_picks_the_spoken_phrase():
    S = label_clips.score_matrix(["مجھے سنو"], ["مدد کرو", "مجھے سنو", "مجھے دیکھو"])
    assert S[0].argmax() == 1 and S[0][1] == 1.0
