"""Official Urdu text (hard rule 15): standard form, spelling heuristics, the approval lock, and the guarantee that every
review page, report, demo screen and label file takes Urdu only from phrases.csv by phrase_id, never from Whisper.

Urdu in this file is written as \\u escapes on purpose, like everywhere else in the code."""
import copy
import csv
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config, resolve_path  # noqa: E402
from preprocessing.urdu import (ARABIC_BLOCK, check_text, consistency, lock_problem, normalise, official_urdu,  # noqa: E402
                                read_lock, spelling_suspicions, urdu_hash, write_lock)

CFG = load_config()
PHRASES = resolve_path(CFG, "phrases_csv")
LOCK = resolve_path(CFG, "phrases_lock")

PANKHA = "\u067E\u0646\u06A9\u06BE\u0627"              # official word with do-chashmi he (aspirated kh)
KHOLO = "\u06A9\u06BE\u0648\u0644\u0648"
MUJHE = "\u0645\u062C\u06BE\u06D2"
PANI = "\u067E\u0627\u0646\u06CC"


# ----------------------------------------------------------------------------- standard form
def test_normalise_uses_urdu_letters_and_single_spaces_and_keeps_aspiration():
    arabic = "\u0643\u062A\u0627\u0628  \u064A\u06C1\u0627\u06BA\u00A0\u0627\u0648\u0631 \u0647"   # Arabic kaf, yeh, heh; double space, NBSP
    assert normalise(arabic) == "\u06A9\u062A\u0627\u0628 \u06CC\u06C1\u0627\u06BA \u0627\u0648\u0631 \u06C1"
    assert normalise(" " + PANKHA + "\u200C ") == PANKHA            # zero-width non-joiner and edge spaces removed
    assert "\u06BE" in normalise(PANKHA) and "\u06BE" in normalise(KHOLO)   # do-chashmi he is never touched


@pytest.mark.parametrize("bad, expected", [
    ("\u0643\u062A\u0627\u0628", "Arabic look-alike"),
    ("\u064A\u06C1\u0627\u06BA", "Arabic look-alike"),
    (PANI + "  " + KHOLO, "double space"),
    (" " + PANI, "leading/trailing space"),
    (PANI + "\u200F", "invisible"),
    ("pani", "Latin"),
])
def test_check_text_flags_non_standard_text(bad, expected):
    assert any(expected in p for p in check_text(bad))


def test_every_official_phrase_is_in_the_standard_form():
    for pid, u in official_urdu(PHRASES).items():
        assert check_text(u) == [], (pid, check_text(u))
        assert normalise(u) == u, pid


# ----------------------------------------------------------------------------- spelling heuristics
def test_spelling_heuristics_catch_typical_mistakes():
    wrong_kholo = "\u06A9\u06C1\u0648\u0644\u0648"                 # heh goal instead of do-chashmi he
    assert any("no do-chashmi" in s for s in spelling_suspicions(wrong_kholo, "kholo"))
    assert any("bari ye" in s for s in spelling_suspicions("\u067E\u0627\u0646\u06D2", "pani"))          # pani with bari ye
    assert any("choti ye" in s for s in spelling_suspicions("\u0645\u062C\u06BE\u06CC", "mujhe"))       # mujhe with choti ye
    assert any("starts with" in s for s in spelling_suspicions("\u06BE\u0627\u0644", "hal"))
    assert any("HAH" in s for s in spelling_suspicions("\u0645\u062D\u0628\u062A", "mohabbat"))
    assert any("word count" in s for s in spelling_suspicions(PANI, "pani lao"))
    assert spelling_suspicions(KHOLO, "kholo") == [] and spelling_suspicions(MUJHE, "mujhe") == [] and spelling_suspicions(PANI, "pani") == []


def test_consistency_finds_a_word_spelled_two_ways():
    rows = [{"id": "P01", "urdu": PANKHA + " " + KHOLO, "roman": "pankha kholo"},
            {"id": "P02", "urdu": "\u067E\u0646\u06A9\u0627 " + KHOLO, "roman": "pankha kholo"}]
    assert list(consistency(rows)) == ["pankha"]


def test_official_phrases_have_no_unexplained_suspicions():
    rows = list(csv.DictReader(open(PHRASES, encoding="utf-8-sig")))
    assert consistency([r for r in rows if r["urdu"].strip()]) == {}
    for r in rows:
        if r["urdu"].strip():
            left = [s for s in spelling_suspicions(r["urdu"], r["roman"]) if "checked, no U+06BE expected" not in s]
            assert left == [], (r["id"], left)


# ----------------------------------------------------------------------------- the lock
def test_official_urdu_text_matches_the_locked_hash():
    """Fails whenever the Urdu text in phrases.csv changes until Mahnoor approves and the lock is updated."""
    assert lock_problem(PHRASES, LOCK) is None, lock_problem(PHRASES, LOCK)
    assert read_lock(LOCK)["status"] in ("pending_approval", "approved")


def test_any_change_to_the_urdu_text_breaks_the_lock(tmp_path):
    p, lock = tmp_path / "phrases.csv", tmp_path / "lock.json"
    shutil.copy(PHRASES, p)
    write_lock(p, lock, "approved", "test")
    assert lock_problem(p, lock) is None
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    rows[6]["urdu"] = rows[6]["urdu"].replace("\u06BE", "\u06C1", 1)     # drop the aspiration in one word
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert urdu_hash(p) != read_lock(lock)["sha256"] and "changed" in lock_problem(p, lock)
    assert "no lock file" in lock_problem(p, tmp_path / "missing.json")


# ----------------------------------------------------------------------------- Urdu only from phrases.csv
BRAND = "\u0631\u0645\u0632"     # the app name shown in the demo header; not phrase text


def _code_files():
    for ext in ("*.py", "*.ts", "*.tsx", "*.js", "*.html"):
        for p in (ROOT / "src").rglob(ext):
            if "node_modules" not in p.parts and "dist" not in p.parts:
                yield p


def test_no_urdu_is_typed_in_code_or_the_demo():
    found = {}
    for p in _code_files():
        runs = set(re.findall(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+", p.read_text(encoding="utf-8")))
        runs -= {BRAND} if "demo" in p.parts else set()
        if runs:
            found[p.relative_to(ROOT).as_posix()] = sorted(runs)
    assert found == {}, f"Urdu typed in code (take it from phrases.csv by phrase_id instead): {found}"


def test_demo_phrase_text_is_the_official_text():
    spec = importlib.util.spec_from_file_location("demo_phrases", ROOT / "src" / "demo" / "backend" / "phrases.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["demo_phrases"] = mod
    spec.loader.exec_module(mod)
    table = mod.load_phrase_table(PHRASES)
    official = official_urdu(PHRASES)
    assert {p.id: p.urdu for p in table.phrases} == official


def test_label_files_carry_no_urdu_except_reviewer_notes():
    # lexicon.csv's `urdu` column is allowed: each value is a word COPIED from phrases.csv (checked here and in test_encodings)
    official_words = {w for u in official_urdu(PHRASES).values() for w in u.split()}
    for p in (ROOT / "data" / "metadata").glob("*.csv"):
        if p.name == "phrases.csv":
            continue
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            for col, v in r.items():
                if p.name == "lexicon.csv" and col == "urdu":
                    assert v in official_words, f"lexicon.csv word not taken from phrases.csv: {v!r}"
                    continue
                if col != "notes" and v and ARABIC_BLOCK.search(v):
                    pytest.fail(f"{p.name}: column {col} contains Urdu text ({v!r}); labels use phrase_id only")


def test_review_page_and_report_show_official_text_and_keep_whisper_separate(tmp_path):
    from preprocessing.segments import REVIEW_COLUMNS, write_review
    from preprocessing.segments_report import write_report
    from preprocessing.text_match import load_phrases
    cfg = copy.deepcopy(CFG)
    for k, v in [("segments_review_csv", "rv.csv"), ("segments_dir", "seg"), ("reports_dir", "reports")]:
        cfg["paths"][k] = str(tmp_path / v)
    whisper = "\u067E\u0646\u06A9\u0627\u0631 \u0686\u0644\u0627\u0648"      # what Whisper wrote for P07 (misspelled)
    seg = {"segment_id": "x_s01", "clip_id": "c1", "reviewed_clip_id": "c1", "parent_clip_id": "x", "parent_rel_path": "a.mp4",
           "seg_index": 1, "start_s": 1.0, "end_s": 2.0, "padded_start_s": 0.75, "padded_end_s": 2.25, "start_frame": 18, "end_frame": 57,
           "fps": 25, "audio_overlap": 1.0, "lips_overlap": 1.0, "n_words": 2, "whisper_text": whisper, "whisper_model": "small",
           "needs_recheck": True, "proposed_phrase_id": "P07", "proposed_roman": "pankha chalao", "confidence": 0.97,
           "confidence_level": "high", "label_source": "order+text", "notes": "", "review_clip": "", "review_decision": "approved",
           "phrase_id": "P07", "take": 1, "trim_start_s": 0.0, "review_reason": "rule 5"}
    summ = {"rel_path": "a.mp4", "parent_clip_id": "x", "n_segments": 1, "missing": [], "duration_s": 3.0, "snr_db": 20,
            "lead": "audio", "evidence": {"audio_regions": 1, "whisper_words": 2, "lip_episodes": 1}, "mode": "order+text",
            "order_rho": None, "n_confident": 1, "levels": {"high": 1, "medium": 0, "low": 0, "none": 0}, "unassigned_segments": [],
            "whisper_model": "small", "needs_recheck": True}
    official = official_urdu(PHRASES)
    rv, page = write_review([seg], [summ], load_phrases(PHRASES), cfg)
    text = page.read_text(encoding="utf-8")
    off = json.loads(re.search(r"const OFFICIAL=(\{.*?\});", text).group(1))
    data = json.loads(re.search(r"const D=(\[.*?\]);const OPTS", text).group(1))
    assert off == official                                              # the page's Urdu IS phrases.csv
    assert [k for k, v in data[0].items() if isinstance(v, str) and ARABIC_BLOCK.search(v)] == ["whisper_text"]
    with open(rv, newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    assert list(row) == REVIEW_COLUMNS and [k for k, v in row.items() if ARABIC_BLOCK.search(v or "")] == ["whisper_text"]
    report = write_report([seg], [summ], load_phrases(PHRASES), cfg, [], {"git_commit": "t", "config_hash": "h"}).read_text(encoding="utf-8")
    assert f"P07 {official['P07']}" in report                           # proposal and label shown with the official text
    assert report.count(whisper) == 1 and "Whisper heard (draft, not official)" in report


def test_segment_tables_have_no_copied_urdu_columns():
    from preprocessing.segments import REVIEW_COLUMNS
    assert "proposed_urdu" not in REVIEW_COLUMNS and "transcript" not in REVIEW_COLUMNS and "whisper_text" in REVIEW_COLUMNS
