"""Run:  python -m pytest -q Models_Comparison   (fake files only: no real clip, answer or key)"""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manual_to_csv as Q  # noqa: E402

HEADER = "code,app,condition,answer_letter,confidence,date,model_name_shown_in_app,notes\r\n"


@pytest.fixture()
def manual(tmp_path):
    rows = [f"{c},{a},{k},,,,," for a in ("chatgpt", "claude", "gemini") for k, cs in (("K30", ("C01", "C02", "C03", "C04")),
            ("K2", ("C02",))) for c in cs] + [f"N1,{a},noimage,,,,," for a in ("chatgpt", "claude", "gemini")]
    rows[0] = "C01,chatgpt,K30,C01,chatgpt,K30,G,0.30,2026-11-21,GPT-6.2 Astra Max, no notes"   # the real shifted row
    rows[1] = "C02,chatgpt,K30,C02,chatgpt,K30,B,0.5,2026-11-21,GPT-6.2 Astra Max,"
    (tmp_path / "answers.csv").write_text(HEADER + "\r\n".join(rows) + "\r\n", encoding="utf-8")
    (tmp_path / "k30_letters.csv").write_text("letter,phrase_id\nA,P02\nB,P03\nG,P01\nQ,P04\nAB,P05\n", encoding="utf-8")
    for c in ("C01", "C02"):
        (tmp_path / "clips" / c).mkdir(parents=True)
        (tmp_path / "clips" / c / "frames.png").write_bytes(b"fake png " + c.encode())
    return tmp_path


def rows_by_key(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return {(r["code"], r["app"], r["condition"]): r for r in csv.DictReader(fh)}


def test_shifted_rows_are_repaired(manual):
    res = Q.run(manual, manual / "missing.txt", today="2026-11-21")
    assert len(res["fixes"]) == 2
    r = rows_by_key(manual / "answers.csv")[("C01", "chatgpt", "K30")]
    assert (r["answer_letter"], r["confidence"], r["date"], r["model_name_shown_in_app"], r["notes"]) == \
        ("G", "0.30", "2026-11-21", "GPT-6.2 Astra Max", "no notes")
    assert rows_by_key(manual / "answers.csv")[("C02", "chatgpt", "K30")]["answer_letter"] == "B"
    assert len(list(manual.glob("answers.backup_*.csv"))) == 1


def test_quick_lines(manual):
    quick = manual / "quick_answers.txt"
    quick.write_text(
        "# comment line\n"
        "model chatgpt = GPT-6.2 Astra Max\n"
        "model claude = Claude X\n"
        "chatgpt K30 C04 G 0.3\n"
        "claude k30 c1 ab 25%   # said it was guessing\n"       # lower case, C1 -> C01, percent
        "K30 C02 claude REFUSED # cannot read lips\n"           # words in any order
        "claude K2 C02 A ,6\n"                                  # decimal comma
        "chatgpt N1 Q 0.1\n"                                    # no-image: condition not needed
        "date = 2026-11-22\n"
        "gemini K30 C03 Z 0.4\n"                                # letter not in the list: warned, kept
        "chatgpt K30 C04 G 0.35\n"                              # repeated: the later line wins
        "claude K30 C03 B 0.2 0.3\n"                            # two numbers: cannot read
        "gemini K30 G 0.4\n"                                    # no code: cannot read
        "claude K2 C09 A 0.5\n"                                 # no such row
        "chatgpt K30 C03 B 1.7\n",                              # confidence out of range: cannot read
        encoding="utf-8")
    res = Q.run(manual, quick, today="2026-11-21")
    got = rows_by_key(manual / "answers.csv")
    assert got[("C04", "chatgpt", "K30")]["answer_letter"] == "G" and got[("C04", "chatgpt", "K30")]["confidence"] == "0.35"
    assert got[("C04", "chatgpt", "K30")]["date"] == "2026-11-22"
    assert (got[("C01", "claude", "K30")]["answer_letter"], got[("C01", "claude", "K30")]["confidence"]) == ("AB", "0.25")
    assert got[("C01", "claude", "K30")]["notes"] == "said it was guessing"
    assert got[("C01", "claude", "K30")]["model_name_shown_in_app"] == "Claude X"
    assert got[("C02", "claude", "K30")]["answer_letter"] == "REFUSED"
    assert got[("C02", "claude", "K2")]["confidence"] == "0.6"
    assert got[("N1", "chatgpt", "noimage")]["answer_letter"] == "Q"
    assert got[("C03", "gemini", "K30")]["answer_letter"] == "Z"
    assert got[("C03", "gemini", "K30")]["model_name_shown_in_app"] == ""
    assert got[("C03", "claude", "K30")]["answer_letter"] == ""          # unreadable line wrote nothing
    assert got[("C03", "chatgpt", "K30")]["answer_letter"] == ""
    assert len(res["problems"]) == 4
    assert any("not an option" in w for w in res["warnings"])
    assert any("later line wins" in w for w in res["warnings"])
    assert any("no 'model gemini" in w for w in res["warnings"])


def test_rerun_is_stable_and_dry_run_writes_nothing(manual):
    quick = manual / "quick_answers.txt"
    quick.write_text("model claude = Claude X\nclaude K30 C04 B 0.5\n", encoding="utf-8")
    Q.run(manual, quick, today="2026-11-21")
    first = (manual / "answers.csv").read_bytes()
    assert Q.run(manual, quick, today="2026-11-21")["changed"] == 0
    assert (manual / "answers.csv").read_bytes() == first
    quick.write_text("claude K30 C04 A 0.9\n", encoding="utf-8")
    Q.run(manual, quick, dry_run=True, today="2026-11-21")
    assert (manual / "answers.csv").read_bytes() == first


def test_setup_copies_images_and_writes_template_once(manual):
    Q.setup(manual)
    assert (manual / "upload" / "C01.png").read_bytes() == b"fake png C01"
    assert sorted(p.name for p in (manual / "upload").iterdir()) == ["C01.png", "C02.png"]
    text = (manual / "quick_answers.txt").read_text(encoding="utf-8")
    assert "model chatgpt = GPT-6.2 Astra Max" in text                   # taken from the (repaired) answers row
    (manual / "quick_answers.txt").write_text("mine", encoding="utf-8")
    Q.setup(manual)
    assert (manual / "quick_answers.txt").read_text(encoding="utf-8") == "mine"
