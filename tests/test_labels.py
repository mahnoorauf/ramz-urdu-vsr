"""Stage 3: speaker suggestions and checks, whole-file proposals (lip window, other voices), golden set, final labels."""
import copy
import json
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.labels import (LABEL_COLUMNS, build_labels, check_speakers, coverage, filename_label, lip_sync,  # noqa: E402
                                  lip_words, propose_phrase, select_golden, speaker_counts, speech_outside_lips,
                                  suggest_speakers)
from preprocessing.text_match import load_phrases  # noqa: E402
from preprocessing.urdu import ARABIC_BLOCK, official_urdu  # noqa: E402

CFG = load_config()
PHRASES = [p for p in load_phrases(resolve_path(CFG, "phrases_csv")) if p["recorded"] == "1"]
OFFICIAL = official_urdu(resolve_path(CFG, "phrases_csv"))


def _clip(cid, session, kind="file", source="pixel", parent=None):
    return {"clip_id": cid, "session_id": session, "kind": kind, "source_type": source, "parent_clip_id": parent,
            "rel_path": f"x/{cid}.mp4", "segment_id": None, "start_s": None, "end_s": None}


# ----------------------------------------------------------------------------- speakers
def test_suggestions_come_from_session_only_in_capture_order_whatsapp_last():
    clips = [_clip("w1", "whatsapp_20261110_day", source="whatsapp"), _clip("b1", "pixel_20261106_1318"),
             _clip("a1", "pixel_20261105_1151"), _clip("a2", "pixel_20261105_1151"),
             _clip("s1", "other_phone_20261104_1846", kind="segment", parent="L")]
    order = {"w1": "2026-11-10", "b1": "2026-11-06T13:18:46", "a1": "2026-11-05T11:51:47", "a2": "2026-11-05T11:52:00",
             "L": "2026-11-04T18:46:37"}
    s = suggest_speakers(clips, order)
    assert (s["s1"], s["a1"], s["a2"], s["b1"], s["w1"]) == ("S01", "S02", "S02", "S03", "S04")


def test_speaker_file_checks_one_id_and_one_set_of_attributes_per_person():
    clips = [_clip("a", "s1"), _clip("b", "s1"), _clip("c", "s2")]
    spk = {"a": {"speaker_id": "S01", "gender": "male", "beard": "yes", "glasses": ""},
           "b": {"speaker_id": "S01", "gender": "male", "beard": "no", "glasses": ""},
           "c": {"speaker_id": "M", "gender": "", "beard": "", "glasses": ""}}
    problems = check_speakers(spk, clips)
    assert any("not in the form S01: M" in p for p in problems) and any("S01: beard differs" in p for p in problems)
    assert any("1 clip(s) in use have no speaker ID" in p for p in check_speakers({"a": spk["a"], "b": spk["a"]}, clips))
    assert speaker_counts({"a": spk["a"], "b": spk["a"], "c": {"speaker_id": "S02"}}, clips) == {
        "S01": {"files": 2, "segments": 0, "whatsapp": 0, "total": 2}, "S02": {"files": 1, "segments": 0, "whatsapp": 0, "total": 1}}


# ----------------------------------------------------------------------------- proposals
def test_filename_label_only_when_the_name_carries_one():
    assert filename_label("S03_P12_T2.mp4", CFG["labels"]["filename_patterns"]) == {"phrase_id": "P12", "speaker": "03", "take": "2"}
    assert filename_label("PXL_20261105_115147827.TS.mp4", CFG["labels"]["filename_patterns"]) is None


def test_lip_checks_separate_this_speaker_from_another_voice():
    words = [{"word": "a", "start": 0.0, "end": 0.4}, {"word": "b", "start": 0.4, "end": 0.9},     # off-camera prompt
             {"word": "c", "start": 1.4, "end": 1.8}, {"word": "d", "start": 1.8, "end": 2.2}]    # the speaker
    lips = [(1.3, 2.3)]
    assert [w["word"] for w in lip_words(words, lips, 0.25)] == ["c", "d"]
    assert lip_sync(words, lips, 0.0) == pytest.approx(0.8 / 1.7, abs=0.01)
    assert speech_outside_lips([(0.0, 0.9), (1.3, 2.3)], lips, 0.0) == pytest.approx(0.9)
    assert lip_sync([], lips, 0.25) is None


def test_propose_phrase_scores_against_the_official_text():
    exact = propose_phrase(OFFICIAL["P12"], PHRASES, CFG["labels"]["confidence"])
    assert exact["phrase_id"] == "P12" and exact["level"] == "high" and exact["score"] == 1.0
    assert propose_phrase("", PHRASES, CFG["labels"]["confidence"])["level"] == "none"


def _p(pid, score=0.9, level="high"):
    return {"phrase_id": pid, "score": score, "confidence": score, "level": level, "margin": 0.3, "second_id": ""}


NONE = {"phrase_id": "", "score": 0.0, "confidence": 0.0, "level": "none", "margin": 0.0, "second_id": ""}
CTX = {"has_lips": True, "speech_outside_lips_s": 0.0, "earlier": "", "lips_at_start": False, "audio_flags": ""}


def test_whole_clip_first_with_the_lip_window_as_cross_check():
    from preprocessing.labels import decide_label
    lc = CFG["labels"]
    d = decide_label(None, _p("P13"), _p("P15", 0.6, "medium"), NONE, CTX, lc, 0.55)
    assert (d["proposed_phrase_id"], d["basis"], d["label_source"]) == ("P13", "whole clip", "whisper")
    assert any("cross-check" in f and "P15" in f for f in d["flag_list"])            # disagreement goes to review
    agree = decide_label(None, _p("P13"), _p("P13"), NONE, CTX, lc, 0.55)
    assert agree["flag_list"] == []
    fallback = decide_label(None, NONE, _p("P07", 0.7, "medium"), NONE, CTX, lc, 0.55)
    assert fallback["proposed_phrase_id"] == "P07" and fallback["basis"] == "lip window"
    assert any("matched no phrase" in f for f in fallback["flag_list"])
    named = decide_label({"phrase_id": "P02"}, _p("P03"), NONE, NONE, CTX, lc, 0.55)
    assert named["label_source"] == "filename" and any("filename says P02" in f for f in named["flag_list"])


def test_another_voice_flag_only_when_the_prompt_is_not_the_same_phrase():
    from preprocessing.labels import decide_label
    lc, ctx = CFG["labels"], {**CTX, "speech_outside_lips_s": 1.0}
    same = decide_label(None, _p("P09"), _p("P09"), _p("P09"), ctx, lc, 0.55)
    assert same["prompt_matches"] is True and not any("another voice" in f for f in same["flag_list"])
    other = decide_label(None, _p("P09"), _p("P09"), _p("P12"), ctx, lc, 0.55)
    assert other["prompt_matches"] is False and any("another voice says P12" in f for f in other["flag_list"])
    unclear = decide_label(None, _p("P09"), _p("P09"), _p("P12", 0.3, "low"), ctx, lc, 0.55)
    assert any("words unclear" in f for f in unclear["flag_list"])
    quiet = decide_label(None, _p("P09"), _p("P09"), NONE, CTX, lc, 0.55)
    assert quiet["prompt_matches"] is None and quiet["flag_list"] == []


def test_both_rules_are_scored_and_the_whole_clip_score_is_marked_not_blind():
    from preprocessing.labels_pages import rule_scores
    draft = {"a": {"lip_phrase_id": "P01", "whole_clip_phrase_id": "P01"}, "b": {"lip_phrase_id": "P05", "whole_clip_phrase_id": "P02"},
             "c": {"lip_phrase_id": "P03", "whole_clip_phrase_id": "P04"}, "d": {"lip_phrase_id": "P07", "whole_clip_phrase_id": "P07"}}
    golden = {"a": {"phrase_id": "P01"}, "b": {"phrase_id": "P02"}}
    labels = [{"clip_id": "c", "phrase_id": "P03", "approved_by": "Mahnoor", "excluded": 0},
              {"clip_id": "d", "phrase_id": "P07", "approved_by": "Mahnoor", "excluded": 0}]
    text = "\n".join(rule_scores(labels, {"a", "b"}, golden, draft))
    assert "original rule (lip window first): **1 of 2** - a blind score" in text
    assert "whole-clip rule (used since 2026-11-15): **2 of 2** - NOT a blind score" in text
    assert "original rule **2 of 2**, whole-clip rule **1 of 2**" in text and "not fully blind" in text


def test_blind_and_review_scores_come_from_the_frozen_proposals_not_from_later_rules():
    from preprocessing.labels_pages import rule_scores
    # today's (refined) draft gets everything right; the frozen proposals of the time did not
    draft = {c: {"lip_phrase_id": p, "whole_clip_phrase_id": p} for c, p in (("a", "P01"), ("b", "P02"), ("c", "P03"))}
    frozen = {"a": {"original_rule": "P09", "whole_clip_rule": "P01"}, "b": {"original_rule": "P02", "whole_clip_rule": "P02"},
              "c": {"original_rule": "P05", "whole_clip_rule": "P06"}}
    golden = {"a": {"phrase_id": "P01"}, "b": {"phrase_id": "P02"}}
    labels = [{"clip_id": "c", "phrase_id": "P03", "approved_by": "Mahnoor", "excluded": 0}]
    text = "\n".join(rule_scores(labels, {"a", "b"}, golden, draft, frozen))
    assert "original rule (lip window first): **1 of 2** - a blind score" in text and "frozen" in text
    assert "original rule **0 of 1**, whole-clip rule **0 of 1**" in text
    assert "IN-SAMPLE" in text and "original rule 3, whole-clip rule 3" in text


def test_committed_frozen_proposals_reproduce_the_recorded_scores():
    import csv
    root = Path(__file__).resolve().parents[1]
    frozen = {r["clip_id"]: r for r in csv.DictReader(open(root / "data" / "metadata" / "label_proposals_frozen.csv", encoding="utf-8"))}
    golden = {r["clip_id"]: r["phrase_id"] for r in csv.DictReader(open(root / "data" / "metadata" / "golden_labels.csv", encoding="utf-8-sig"))}
    review = {r["clip_id"]: r for r in csv.DictReader(open(root / "data" / "metadata" / "label_review.csv", encoding="utf-8-sig"))}
    assert sum(frozen[c]["original_rule"] == p for c, p in golden.items()) == 14       # blind (D024)
    assert sum(frozen[c]["whole_clip_rule"] == p for c, p in golden.items()) == 19
    # the whole-clip proposal Mahnoor saw: equal to her label exactly where she pressed "approve"
    assert all((review[c]["decision"] == "approve") == (frozen[c]["whole_clip_rule"] == (review[c]["phrase_id"] or frozen[c]["whole_clip_rule"]))
               for c in review)
    assert sum(r["decision"] == "approve" for r in review.values()) == 112


def test_confused_pairs_are_unordered_and_counted():
    from preprocessing.labels_pages import confused_pairs
    c, miss = confused_pairs([("P19", "P20"), ("P20", "P19"), ("P17", "P17"), ("", "P12")])
    assert miss == 3 and c[("P19", "P20")] == 2 and c[("P12", "none")] == 1


def test_golden_set_is_spread_over_sessions_reproducible_and_skips_known_labels():
    rows = [{"clip_id": f"{s}{i}", "session_id": s, "earlier_phrase_id": ""} for s in "abcde" for i in range(10)]
    rows.append({"clip_id": "known", "session_id": "a", "earlier_phrase_id": "P28"})
    g = select_golden(rows, 20, 1337)
    assert len(g) == len(set(g)) == 20 and "known" not in g
    assert all(sum(c.startswith(s) for c in g) == 4 for s in "abcde")
    assert g == select_golden(rows, 20, 1337) != select_golden(rows, 20, 7)
    # with speakers known, the spread is over speakers, not sessions (one session can hold several people)
    spk = {r["clip_id"]: ("S01" if r["session_id"] in "ab" else "S02") for r in rows}
    g2 = select_golden(rows, 10, 1337, spk)
    assert sum(spk[c] == "S01" for c in g2) == sum(spk[c] == "S02" for c in g2) == 5


# ----------------------------------------------------------------------------- final labels
def test_build_labels_uses_the_right_source_for_every_clip():
    clips = [_clip("f1", "s"), _clip("f2", "s"), _clip("f3", "s"), _clip("f4", "s"), _clip("g1", "s"),
             _clip("seg1", "L", kind="segment", parent="L")]
    draft = {c: {"proposed_phrase_id": "P01", "label_source": "whisper", "confidence": 0.9, "needs_large_v3_check": True}
             for c in ("f1", "f2", "f3", "f4", "g1")}
    spk = {c["clip_id"]: {"speaker_id": "S01"} for c in clips}
    review = {"f1": {"decision": "approve", "phrase_id": "", "reason": ""}, "f2": {"decision": "wrong_phrase", "phrase_id": "P02", "reason": ""},
              "f3": {"decision": "exclude", "phrase_id": "", "reason": "two phrases"}}
    golden = {"g1": {"phrase_id": "P03", "notes": ""}}
    segs = [{"clip_id": "seg1", "phrase_id": "P01", "confidence": 1.0}]
    rows = {r["clip_id"]: r for r in build_labels(CFG, clips, draft, segs, spk, review, golden, {"g1"})}
    assert list(rows["f1"]) == LABEL_COLUMNS
    assert (rows["f1"]["label_source"], rows["f1"]["approved_by"], rows["f1"]["needs_large_v3_check"]) == ("whisper", "Mahnoor", 1)
    assert (rows["f2"]["phrase_id"], rows["f2"]["label_source"]) == ("P02", "manual")
    assert rows["f3"]["excluded"] == 1 and rows["f3"]["exclude_reason"] == "two phrases"
    assert rows["f4"]["approved_by"] == "" and rows["f4"]["take"] == ""                 # not reviewed: not usable yet
    assert (rows["g1"]["phrase_id"], rows["g1"]["label_source"]) == ("P03", "manual")
    assert (rows["seg1"]["label_source"], rows["seg1"]["parent_clip_id"], rows["seg1"]["approved_by"]) == ("segment_review", "L", "Mahnoor")
    assert (rows["f1"]["take"], rows["seg1"]["take"]) == (1, 2)                         # S01 says P01 twice
    assert not any(ARABIC_BLOCK.search(str(v)) for r in rows.values() for v in r.values())   # labels carry no Urdu


def test_coverage_counts_and_thin_phrases():
    labels = [{"speaker_id": s, "phrase_id": p, "approved_by": "Mahnoor", "excluded": 0}
              for s, p in [("S01", "P01"), ("S02", "P01"), ("S03", "P01"), ("S01", "P02"), ("S01", "P02")]]
    labels.append({"speaker_id": "S02", "phrase_id": "P02", "approved_by": "", "excluded": 0})   # not approved: ignored
    cov = coverage(labels, ["P01", "P02", "P03"])
    assert cov["per_phrase"] == {"P01": 3, "P02": 2, "P03": 0} and cov["speakers_per_phrase"] == {"P01": 3, "P02": 1, "P03": 0}
    assert cov["per_speaker"] == {"S01": 3, "S02": 1, "S03": 1} and cov["table"]["P02"]["S01"] == 2


# ----------------------------------------------------------------------------- pages
def test_pages_take_urdu_only_from_phrases_csv_and_golden_page_is_blind(tmp_path):
    from preprocessing.labels_pages import golden_page, review_page, speakers_page
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["labels_dir"] = str(tmp_path)
    tmp_path.mkdir(exist_ok=True)
    whisper = "اون لو"                           # a misspelled Whisper draft
    rows = [{"clip_id": "c1", "filename": "PXL_A.mp4", "session_id": "s", "proposed_phrase_id": "P12", "label_source": "whisper",
             "confidence": 0.7, "level": "medium", "whisper_text": whisper, "whisper_lip_text": whisper, "flags": "x"},
            {"clip_id": "g1", "filename": "PXL_SECRET.mp4", "session_id": "s", "proposed_phrase_id": "P07", "label_source": "whisper",
             "confidence": 0.9, "level": "high", "whisper_text": "", "whisper_lip_text": "", "flags": ""}]
    rp = review_page(cfg, rows, {"g1"}, {}).read_text(encoding="utf-8")
    assert json.loads(re.search(r"const OFFICIAL=(\{.*?\});", rp).group(1)) == OFFICIAL
    data = json.loads(re.search(r"const D=(\[.*?\]);const OFFICIAL", rp).group(1))
    assert [d["clip_id"] for d in data] == ["c1"]                              # golden clips are not on the review page
    assert {k for k, v in data[0].items() if isinstance(v, str) and ARABIC_BLOCK.search(v)} == {"whisper", "whisper_lip"}
    gp = golden_page(cfg, ["g1"], {"g1": rows[1]}, {}).read_text(encoding="utf-8")
    gdata = json.loads(re.search(r"const D=(\[.*?\]);", gp).group(1))
    assert gdata == [{"clip_id": "g1", "n": 1, "phrase": "", "notes": ""}]          # blind: no proposal ...
    assert "PXL_SECRET" not in gp and "whisper" not in gp.lower()                 # ... no file name, no transcript
    clips = [_clip("c1", "s")]
    sp = speakers_page(cfg, clips, {"c1": "S01"}, {"c1": ""}, {}, {"c1": "2026"}).read_text(encoding="utf-8")
    assert '"suggested": "S01"' in sp and "speakers.csv" in sp and not ARABIC_BLOCK.search(sp)


def test_proposals_stay_hidden_until_every_golden_clip_is_answered():
    from preprocessing.labels_pages import golden_complete
    assert not golden_complete(["a", "b"], {})
    assert not golden_complete(["a", "b"], {"a": {"phrase_id": "P01", "notes": ""}})
    assert not golden_complete(["a", "b"], {"a": {"phrase_id": "P01"}, "b": {"phrase_id": "", "notes": " "}})
    assert golden_complete(["a", "b"], {"a": {"phrase_id": "P01"}, "b": {"phrase_id": "", "notes": "two phrases"}})
    assert not golden_complete([], {})


def test_finalize_needs_speakers_first(tmp_path, capsys):
    from preprocessing.labels_pages import run_finalize
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["speakers_csv"] = str(tmp_path / "speakers.csv")
    assert run_finalize(cfg, [], []) == 1 and "assign speakers first" in capsys.readouterr().out


def test_label_steps_parse():
    from preprocessing import cli
    a = cli.build_parser().parse_args(["label", "speakers"])
    assert a.step == "speakers" and Namespace
