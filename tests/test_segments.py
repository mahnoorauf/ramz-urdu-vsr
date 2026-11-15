"""Stage 2b: utterances, padding, sheet-order alignment, no invented phrases, frames, ids, clips table, review page."""
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config  # noqa: E402
from preprocessing.segments import (align_to_order, build_clips, find_utterances, frame_range, lip_episodes,  # noqa: E402
                                    merge_intervals, order_check, overlap_fraction, pad_ranges, propose,
                                    segment_clip_id, segment_recording, split_long, write_review)
from preprocessing.text_match import norm_ur, similarity  # noqa: E402
from preprocessing.whisper_local import chosen_model  # noqa: E402

CFG = load_config()
SC = CFG["segments"]

PHRASES = [  # 4 sheet phrases + 1 recorded phrase that is not on the sheet
    {"id": "P01", "urdu": "دروازہ کھولو", "roman": "darwaza kholo", "english": "Open the door", "recorded": "1", "in_30_phrase_script": "1"},
    {"id": "P02", "urdu": "دروازہ بند کرو", "roman": "darwaza band karo", "english": "Close the door", "recorded": "1", "in_30_phrase_script": "1"},
    {"id": "P03", "urdu": "پانی لاؤ", "roman": "pani lao", "english": "Bring water", "recorded": "1", "in_30_phrase_script": "1"},
    {"id": "P04", "urdu": "کتاب لاؤ", "roman": "kitab lao", "english": "Bring the book", "recorded": "1", "in_30_phrase_script": "1"},
    {"id": "P31", "urdu": "لائٹ چلاؤ", "roman": "light chalao", "english": "-", "recorded": "1", "in_30_phrase_script": "0"},
]


# ----------------------------------------------------------------------------- intervals
def test_merge_overlap_and_padding_never_overlaps_neighbours():
    assert merge_intervals([(2, 3), (0, 1), (1.2, 1.5)], 0.3) == [(0.0, 1.5), (2.0, 3.0)]
    assert overlap_fraction((0, 2), [(0, 0.5), (1.5, 3)]) == 0.5
    padded = pad_ranges([(0.1, 1.0), (1.2, 2.0), (5.0, 5.9)], 0.25, 6.0)
    assert padded[0] == (0.0, 1.1) and padded[1] == (1.1, 2.25) and padded[2] == (4.75, 6.0)
    assert all(a[1] <= b[0] for a, b in zip(padded, padded[1:]))


def test_split_long_cuts_at_the_quietest_point():
    env = np.full(600, -20.0)
    env[300:310] = -60.0                                   # a pause at 3.0-3.1 s (hop 0.01 s)
    parts = split_long((0.0, 6.0), env, 0.01, 4.0, 0.35)
    assert len(parts) == 2 and 2.9 <= parts[0][1] <= 3.2


def test_lip_episodes_follow_mouth_opening():
    t = np.arange(0, 10, 0.04)
    a = np.full(t.size, 0.01)
    for s, e in [(1, 2), (4, 5.2), (8, 8.04)]:             # the last one (one frame) is too short to count
        a[(t >= s) & (t < e)] = 0.3
    eps = lip_episodes(t, a, {**SC["lips"], "min_run_s": 0.2})
    assert len(eps) == 2 and eps[0][0] == pytest.approx(1.0, abs=0.1) and eps[1][1] == pytest.approx(5.2, abs=0.1)


def test_quiet_recordings_are_led_by_the_lips_and_words_only_fill_gaps():
    audio = [(0.5, 1.5), (9.0, 9.4)]                       # 9.0-9.4: noise with no lip movement
    lips = [(0.4, 1.6), (3.0, 4.0)]                        # 3-4 s: spoken too quietly for the VAD
    words = [(3.2, 3.6), (6.0, 6.5)]                       # 6.0-6.5: only Whisper heard something
    quiet = find_utterances(audio, words, lips, True, None, 0.01, SC)
    loud = find_utterances(audio, words, lips, False, None, 0.01, SC)
    assert quiet == [(0.4, 1.6), (3.0, 4.0), (6.0, 6.5)]
    assert loud == [(0.5, 1.5), (3.2, 3.6), (6.0, 6.5), (9.0, 9.4)]


# ----------------------------------------------------------------------------- matching
def test_alignment_follows_the_sheet_and_skips_what_is_missing():
    S = np.zeros((3, 4))
    S[0, 0], S[1, 2], S[2, 3] = 0.9, 0.9, 0.9             # phrase 2 (index 1) was never said
    assert align_to_order(S, 0.15) == [0, 2, 3]
    S = np.zeros((4, 3))
    S[0, 0], S[1, 1], S[2, 1], S[3, 2] = 0.9, 0.9, 0.5, 0.9   # utterance 3 is a weaker retake of phrase 2
    assert align_to_order(S, 0.15) == [0, 1, -1, 2]
    assert align_to_order(np.zeros((3, 3)), 0.15) == [0, 1, 2]   # no text at all: order only (flagged low later)


def test_order_check_detects_a_shuffled_recording():
    S = np.eye(6) * 0.9
    assert order_check(S, 0.55, 5)[0] is True
    assert order_check(S[::-1], 0.55, 5)[0] is False
    assert order_check(S[:3], 0.55, 5)[0] is None           # too few confident matches to judge


def test_proposals_carry_confidence_and_flag_disagreement():
    S = np.array([[0.95, 0.2, 0.1], [0.3, 0.2, 0.1], [0.1, 0.8, 0.9]])
    p = propose(S, S, [0, 1, 2], SC["match"], SC["confidence"])
    pr = p["proposals"]
    assert pr[0]["level"] == "high" and pr[0]["source"] == "order+text"
    assert pr[1]["source"].startswith("order") and pr[1]["level"] in ("low", "medium") and pr[1]["confidence"] < pr[0]["confidence"]
    assert 0.0 <= min(x["confidence"] for x in pr) and max(x["confidence"] for x in pr) <= 1.0


def test_norm_ur_is_only_a_matching_tolerance():
    assert norm_ur("کھولو") == "کولو"                       # aspiration dropped FOR MATCHING ONLY
    assert similarity("دروازہ کھولو", "دروازہ کھولو") == 1.0 and similarity("", "پانی") == 0.0


# ----------------------------------------------------------------------------- one recording
def _row():
    return {"clip_id": "aaaaaaaaaaaa", "sha256": "a" * 64, "rel_path": "data/raw/Ramz-videos/20261104_184637.mp4",
            "session_id": "other_phone_20261104_1846", "audio_duration_s": 12.0, "duration_s": 12.0, "snr_db": 25.0,
            "speech_regions": json.dumps([[0.5, 1.5], [3.0, 4.0], [6.0, 7.0]])}


def test_segment_recording_proposes_in_order_and_never_invents_missing_phrases():
    texts = {0: "دروازہ کھولو", 1: "پانی لاؤ", 2: "کتاب لاؤ"}  # P02 was skipped by the speaker
    calls = []

    def fake_whisper(ps, pe):
        calls.append((ps, pe))
        return texts[len(calls) - 1]

    lips = {"t": np.arange(0, 12, 0.04), "aperture": np.zeros(300)}
    rows, summ = segment_recording(_row(), CFG, PHRASES, {"words": [], "model": "small", "needs_recheck": True}, lips, None,
                                   np.arange(0, 12, 1 / 30), transcribe_range=fake_whisper)
    assert [r["proposed_phrase_id"] for r in rows] == ["P01", "P03", "P04"]
    assert summ["missing"] == ["P02"] and summ["n_segments"] == 3 and summ["needs_recheck"]
    r = rows[0]
    assert r["padded_start_s"] == 0.25 and r["padded_end_s"] == 1.75 and calls[0] == (0.25, 1.75)
    assert (r["start_frame"], r["end_frame"]) == (6, 44) and (r["src_start_frame"], r["src_end_frame"]) == (8, 53)
    assert r["clip_id"] == segment_clip_id("a" * 64, 0.25, 1.75, 12) and r["segment_id"] == "aaaaaaaaaaaa_s01"
    assert r["parent_clip_id"] == "aaaaaaaaaaaa" and r["confidence_level"] == "high" and r["needs_recheck"]


def test_frame_range_and_segment_ids():
    assert frame_range(1.0, 2.0, 25) == {"start_frame": 25, "end_frame": 50}
    fr = frame_range(0.5, 1.0, 25, np.array([0.0, 0.33, 0.5, 0.66, 0.99, 1.2]))
    assert fr["src_start_frame"] == 2 and fr["src_end_frame"] == 5
    a = segment_clip_id("f" * 64, 1.0, 2.0, 12)
    assert a == segment_clip_id("f" * 64, 1.0, 2.0, 12) != segment_clip_id("f" * 64, 1.0, 2.1, 12) and len(a) == 12


# ----------------------------------------------------------------------------- clips table and review
def _seg(i, ps, pe, phrase):
    return {"segment_id": f"aaaaaaaaaaaa_s{i:02d}", "clip_id": segment_clip_id("a" * 64, ps, pe, 12), "parent_clip_id": "aaaaaaaaaaaa",
            "parent_rel_path": "data/raw/Ramz-videos/20261104_184637.mp4", "start_s": ps + 0.25, "end_s": pe - 0.25,
            "padded_start_s": ps, "padded_end_s": pe, "start_frame": int(ps * 25), "end_frame": int(pe * 25), "transcript": "x",
            "proposed_phrase_id": phrase, "proposed_roman": "", "confidence": 0.9, "confidence_level": "high",
            "label_source": "order+text", "whisper_model": "small", "needs_recheck": True, "notes": "", "review_clip": ""}


def test_clips_table_replaces_long_parents_with_their_segments(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["segment_labels"] = str(tmp_path / "segment_labels.csv")
    segs = [_seg(1, 0.0, 2.0, "P01"), _seg(2, 2.0, 4.0, "P02")]
    with open(tmp_path / "segment_labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["segment_id", "clip_id", "parent_clip_id", "start_s", "end_s", "phrase_id", "approved", "notes"])
        w.writerow([segs[0]["segment_id"], segs[0]["clip_id"], "aaaaaaaaaaaa", 0, 2, "P01", 1, ""])
    inv = [{"clip_id": "aaaaaaaaaaaa", "rel_path": "x/long.mp4", "duration_s": 79.6, "source_type": "other_phone", "session_id": "s1"},
           {"clip_id": "bbbbbbbbbbbb", "rel_path": "x/a.mp4", "duration_s": 2.5, "source_type": "pixel", "session_id": "s2"},
           {"clip_id": "bbbbbbbbbbbb", "rel_path": "x/copy.mp4", "duration_s": 2.5, "source_type": "pilot", "session_id": "s2",
            "duplicate_of": "bbbbbbbbbbbb"}]
    clips = build_clips(inv, segs, cfg)
    used = [c for c in clips if c["use"]]
    assert [c["kind"] for c in used] == ["file", "segment", "segment"]           # parent and duplicate not used
    assert next(c for c in clips if c["kind"] == "parent")["use"] is False
    s1, s2 = [c for c in clips if c["kind"] == "segment"]
    assert s1["phrase_id"] == "P01" and s1["label_status"] == "approved"
    assert s2["phrase_id"] is None and s2["label_status"].startswith("proposed") and s2["proposed_phrase_id"] == "P02"
    assert s1["rel_path"] == "data/raw/Ramz-videos/20261104_184637.mp4" and s1["start_s"] == 0.0


def test_review_page_and_csv(tmp_path):
    cfg = copy.deepcopy(CFG)
    for k, v in [("segments_review_csv", "rv.csv"), ("segments_dir", "seg"), ("segment_labels", "labels.csv")]:
        cfg["paths"][k] = str(tmp_path / v)
    segs = [_seg(1, 0.0, 2.0, "P01")]
    rv, page = write_review(segs, [{"rel_path": "long.mp4", "n_segments": 1, "missing": ["P02"]}], PHRASES, cfg)
    text = page.read_text(encoding="utf-8")
    assert "segment_labels.csv" in text and "aaaaaaaaaaaa_s01" in text and "clips/${r.segment_id}.mp4" in text
    assert "P02" in text and "re-checked with large-v3" in text
    with open(rv, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert row["proposed_phrase_id"] == "P01" and row["approved"] == ""


def test_whisper_model_choice_by_memory():
    assert chosen_model(CFG, ram_gb=7.8) == (CFG["whisper"]["draft_model"], True)
    assert chosen_model(CFG, ram_gb=31.7) == (CFG["whisper"]["model"], False)
    cfg = copy.deepcopy(CFG)
    cfg["whisper"]["use"] = "model"
    assert chosen_model(cfg, ram_gb=4.0) == (CFG["whisper"]["model"], False)
