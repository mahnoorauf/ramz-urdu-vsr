"""Stage 3 steps 6-7: lexicon, encodings (stable ids, only from phrases.csv), CTC length check; phrase sets per session."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.encodings import (SPECIALS, build_encodings, char_tokens, check_lexicon, draft_lexicon,  # noqa: E402
                                     extend_vocab, lexicon_hash, lip_window_frames, load_lexicon, min_ctc_length,
                                     read_existing)
from preprocessing.labels import phrase_set_name, phrases_for_session, propose_phrase  # noqa: E402
from preprocessing.lexicon_draft import DRAFT, NASAL_SUFFIX, PHONEMES  # noqa: E402
from preprocessing.text_match import load_phrases  # noqa: E402
from preprocessing.urdu import official_urdu  # noqa: E402

CFG = load_config()
PHRASES = [p for p in load_phrases(resolve_path(CFG, "phrases_csv")) if p["urdu"].strip()]
ENC = resolve_path(CFG, "encodings_dir")


# ----------------------------------------------------------------------------- phrase sets (D026)
def test_every_current_session_is_matched_only_against_the_30_phrase_sheet():
    assert phrase_set_name(CFG, "pixel_20261110_0619") == "sheet30" == phrase_set_name(CFG, "whatsapp_20261110_day")
    allp = [p for p in load_phrases(resolve_path(CFG, "phrases_csv")) if p["recorded"] == "1"]
    ids = [p["id"] for p in phrases_for_session(CFG, "pixel_20261109_1815", allp)]
    assert ids == [f"P{i:02d}" for i in range(1, 31)]
    cfg = copy.deepcopy(CFG)
    cfg["labels"]["session_phrase_sets"] = {"pixel_2027*": "all_recorded", "*": "sheet30"}
    assert len(phrases_for_session(cfg, "pixel_20270101_0900", allp)) == 40      # a future session with new phrases


def test_ties_are_reported_and_resolved_in_sheet_order():
    allp = [p for p in load_phrases(resolve_path(CFG, "phrases_csv")) if p["recorded"] == "1"]
    lao = official_urdu(resolve_path(CFG, "phrases_csv"))["P09"].split()[1]        # the word "lao", taken from phrases.csv
    a = propose_phrase(lao, allp, CFG["labels"]["confidence"])
    b = propose_phrase(lao, list(reversed(allp)), CFG["labels"]["confidence"])
    assert len(a["tied"]) > 1 and a["level"] != "high"
    assert a["phrase_id"] == a["tied"][0] and set(a["tied"]) == set(b["tied"])


def test_a_tie_is_broken_by_the_lip_window_and_flagged():
    from preprocessing.labels import decide_label
    whole = {"phrase_id": "P19", "score": 0.5, "confidence": 0.35, "level": "low", "margin": 0.0, "second_id": "P21", "tied": ["P19", "P21"]}
    lip = {"phrase_id": "P21", "score": 0.7, "confidence": 0.7, "level": "medium", "margin": 0.2, "second_id": "", "tied": []}
    none = {"phrase_id": "", "score": 0.0, "confidence": 0.0, "level": "none", "margin": 0.0, "second_id": "", "tied": []}
    ctx = {"has_lips": True, "speech_outside_lips_s": 0.0, "earlier": "", "lips_at_start": False, "audio_flags": ""}
    d = decide_label(None, whole, lip, none, ctx, CFG["labels"], 0.55)
    assert d["proposed_phrase_id"] == "P21" and "tie broken" in d["basis"] and any("equally" in f for f in d["flag_list"])


def test_an_approved_label_is_never_changed_by_a_new_draft():
    from preprocessing.labels import build_labels
    clips = [{"clip_id": "a", "kind": "file", "session_id": "s", "parent_clip_id": None}]
    changed = []
    rows = build_labels(CFG, clips, {"a": {"proposed_phrase_id": "P21", "label_source": "whisper"}}, [],
                        {"a": {"speaker_id": "S01"}}, {"a": {"decision": "approve", "phrase_id": "", "reason": ""}}, {}, set(),
                        previous={"a": {"approved_by": "Mahnoor", "phrase_id": "P19"}}, changed=changed)
    assert rows[0]["phrase_id"] == "P19" and changed and "kept P19" in changed[0]


# ----------------------------------------------------------------------------- lexicon
def test_draft_lexicon_covers_every_word_and_copies_urdu_from_phrases_csv():
    rows = draft_lexicon(PHRASES)
    by = {r["roman"]: r for r in rows}
    for p in PHRASES:
        for u, r in zip(p["urdu"].split(), p["roman"].lower().split()):
            assert by[r]["urdu"] == u                      # copied from the official text, never typed
    assert all(r["status"] == "draft" for r in rows)
    assert all(t.rstrip(NASAL_SUFFIX) in PHONEMES for ph, _ in DRAFT.values() for t in ph.split())


def test_uncertain_sounds_carry_a_note():
    for w in ("light", "mujhe", "dayen", "bayen", "pankha", "yahan", "baitho"):
        assert DRAFT[w][1], w
    assert "T" in DRAFT["light"][0].split() and "jh" in DRAFT["mujhe"][0].split() and DRAFT["dayen"][0].endswith("~")


def test_committed_lexicon_matches_phrases_csv():
    lex = load_lexicon(resolve_path(CFG, "lexicon_csv"))
    assert check_lexicon(lex, PHRASES) == []
    lock = resolve_path(CFG, "lexicon_lock")
    if lock.is_file():                                     # once approved, any change to an APPROVED phoneme must be re-approved
        assert json.loads(lock.read_text(encoding="utf-8"))["sha256"] == lexicon_hash(lex, only_approved=True)
        from preprocessing.encodings import approval_words
        sheet = approval_words(CFG, PHRASES)
        assert {w for w, r in lex.items() if r["status"] == "approved"} == sheet          # every word of P01-P30
        assert all(r["status"] == "provisional" for w, r in lex.items() if w not in sheet)  # P31-P40 only: not locked
        assert "izafat" in lex["barah"]["note"]
    else:
        assert {r["status"] for r in lex.values()} == {"draft"}


def test_provisional_phonemes_can_change_without_breaking_the_lock():
    lex = load_lexicon(resolve_path(CFG, "lexicon_csv"))
    if not any(r["status"] == "provisional" for r in lex.values()):
        pytest.skip("no provisional words")
    before = lexicon_hash(lex, only_approved=True)
    word = next(w for w, r in lex.items() if r["status"] == "provisional")
    changed = {**lex, word: {**lex[word], "phonemes": lex[word]["phonemes"] + " a"}}
    assert lexicon_hash(changed, only_approved=True) == before
    approved = next(w for w, r in lex.items() if r["status"] == "approved")
    changed = {**lex, approved: {**lex[approved], "phonemes": lex[approved]["phonemes"] + " a"}}
    assert lexicon_hash(changed, only_approved=True) != before


# ----------------------------------------------------------------------------- encodings
def test_tokens_and_ctc_minimum_length():
    assert char_tokens("ab c", "|", True) == ["a", "b", "|", "c"]
    assert char_tokens("aِb", "|", True) == ["a", "b"] and char_tokens("aِb", "|", False) == ["a", "ِ", "b"]
    assert min_ctc_length(list("abc")) == 3 and min_ctc_length(list("aab")) == 4 and min_ctc_length(list("aaa")) == 5


def test_vocab_ids_are_never_renumbered():
    v1 = extend_vocab({}, ["b", "a"], SPECIALS + ["|"])
    assert v1 == {"<blank>": 0, "<pad>": 1, "|": 2, "a": 3, "b": 4}
    v2 = extend_vocab(v1, ["c", "a", "0"], SPECIALS + ["|"])
    assert {k: v2[k] for k in v1} == v1 and v2["0"] == 5 and v2["c"] == 6


def test_committed_encodings_are_reproducible_from_phrases_csv_and_the_lexicon():
    lex = load_lexicon(resolve_path(CFG, "lexicon_csv"))
    enc = build_encodings(CFG, PHRASES, lex, read_existing(ENC))
    for k in ("classes", "vocab_char", "vocab_word", "vocab_phoneme"):
        assert json.loads((ENC / f"{k}.json").read_text(encoding="utf-8")) == enc[k], k
    assert list(enc["classes"]) == [f"P{i:02d}" for i in range(1, 31)] and list(enc["classes"].values()) == list(range(30))
    official_chars = {c for p in PHRASES for c in p["urdu"] if c != " "}
    assert set(enc["vocab_char"]) - set(SPECIALS) - {"|"} == official_chars      # characters only from phrases.csv
    assert set(enc["vocab_word"]) - set(SPECIALS) == {w for p in PHRASES for w in p["urdu"].split()}
    m = json.loads((ENC / "manifest.json").read_text(encoding="utf-8"))
    assert (m["phonemes_status"] in ("draft", "approved") or m["phonemes_status"].startswith("approved for ")) and len(m["content_hash"]) == 16


def test_ctc_window_uses_the_speakers_lip_movement_only():
    assert lip_window_frames([(1.0, 2.0)], 0.25, 3.0, 25) == (37, "lip_window")          # 0.75-2.25 s
    assert lip_window_frames([], 0.25, 3.0, 25) == (75, "full_fallback")
    assert lip_window_frames([(0.5, 1.0), (5.0, 6.0)], 0.25, 10.0, 25, lo=4.0, hi=7.0) == (37, "lip_window")   # 4.75-6.25 s
    assert lip_window_frames([(5.0, 6.9)], 0.25, 10.0, 25, lo=4.0, hi=7.0) == (56, "lip_window")                # end clamped at 7.0


def test_committed_ctc_check_has_no_clip_too_short_at_the_configured_stride():
    import pandas as pd
    p = resolve_path(CFG, "ctc_check")
    if not p.is_file():
        pytest.skip("run `ramz label encode` first (git-ignored table)")
    df = pd.read_csv(p)
    f = CFG["ctc"]["downsample_factor"]
    assert df[[f"ok_chars_x{f}", f"ok_phonemes_x{f}", f"ok_words_x{f}"]].all().all()
