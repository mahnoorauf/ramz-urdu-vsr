"""Run:  python -m pytest -q Models_Comparison   (fake key and answers only: no real clip, no real answer)"""
import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_manual as S  # noqa: E402


def write(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture()
def manual(tmp_path):
    write(tmp_path / "k30_letters.csv", ["letter", "phrase_id"], [["A", "P02"], ["B", "P03"], ["C", "P01"]])
    write(tmp_path / "key.csv", ["code", "clip_id", "speaker_id", "phrase_id", "roman", "k30_letter",
                                 "k2_partner_phrase_id", "k2_true_letter", "k2_A_phrase_id", "k2_B_phrase_id"],
          [["C01", "x1", "S01", "P01", "darwaza kholo", "C", "P03", "B", "P03", "P01"],
           ["C02", "x2", "S02", "P02", "darwaza band karo", "A", "", "", "", ""],
           ["C03", "x3", "S03", "P03", "khirki kholo", "B", "", "", "", ""]])
    write(tmp_path / "answers.csv", ["code", "app", "condition", "answer_letter", "confidence", "date",
                                     "model_name_shown_in_app", "notes"],
          [["C01", "chatgpt", "K30", "c", "0.8", "2026-11-21", "m1", ""],      # right (lower case accepted)
           ["C02", "chatgpt", "K30", "B", "0.3", "2026-11-21", "m1", ""],      # wrong
           ["C03", "chatgpt", "K30", "REFUSED", "", "2026-11-21", "m1", ""],   # refusal = invalid reply
           ["C01", "chatgpt", "K2", "B", "0,6", "2026-11-21", "m1", ""],       # right; decimal comma accepted
           ["C01", "claude", "K30", "Z", "0.5", "", "", ""],                   # letter not in the list = invalid
           ["C02", "claude", "K30", "A", "2", "", "", ""],                     # right; confidence > 1 ignored
           ["C02", "claude", "K30", "B", "0.2", "", "", "typed twice"],        # duplicate: last row wins (wrong)
           ["C03", "claude", "K30", "", "", "", "", ""],                       # not done yet
           ["N1", "chatgpt", "noimage", "A", "0.1", "", "", ""],
           ["N2", "chatgpt", "noimage", "A", "0.2", "", "", ""]])
    return tmp_path


def by(res, app, cond):
    return next(s for s in res["summary"] if s["app"] == app and s["condition"] == cond)


def test_k30_scores(manual):
    res = S.score(manual, quiet=True)
    s = by(res, "chatgpt", "K30")
    assert (s["n_clips"], s["correct"], s["refused"]) == (3, 1, 1)
    assert s["accuracy"] == pytest.approx(1 / 3) and s["valid_reply_rate"] == pytest.approx(2 / 3)
    assert s["chance_accuracy"] == pytest.approx(1 / 3)                 # 3 letters in this fake list
    assert s["mean_conf_when_correct"] == 0.8 and s["mean_conf_when_wrong"] == 0.3
    assert s["acc_ci_low"] < 1 / 3 < s["acc_ci_high"]
    assert 0 <= s["macro_f1"] <= 1


def test_k2_uses_the_clip_letters_and_chance_half(manual):
    s = by(S.score(manual, quiet=True), "chatgpt", "K2")
    assert (s["n_clips"], s["correct"], s["chance_accuracy"]) == (1, 1, 0.5)
    assert s["mean_conf_when_correct"] == 0.6
    assert s["p_vs_chance"] == pytest.approx(0.5)


def test_invalid_duplicate_and_pending(manual):
    res = S.score(manual, quiet=True)
    s = by(res, "claude", "K30")
    assert (s["n_clips"], s["correct"], s["pending"]) == (2, 0, 1)      # duplicate replaced, empty row skipped
    assert s["valid_reply_rate"] == 0.5 and s["refused"] == 0
    assert res["dupes"] == [("C02", "claude", "K30")]


def test_noimage_control(manual):
    v = S.score(manual, quiet=True)["noimage"]["chatgpt"]
    assert v["answers"] == {"P02": 2} and v["valid"] == 2
    assert v["expected_acc"] == pytest.approx(1 / 3)                     # one clip per phrase: a fixed guess = chance
    assert v["k30_same_as_noimage"] == 0 and v["k30_valid"] == 2


def test_report_and_clip_table(manual):
    res = S.score(manual, quiet=True)
    c01 = next(c for c in res["clips"] if c["code"] == "C01")
    assert c01["chatgpt_K30"] == "P01 ok 0.80" and c01["chatgpt_K2"] == "P01 ok 0.60"
    assert c01["claude_K30"] == "invalid (Z)"
    text = (manual / "results" / "score_report.md").read_text(encoding="utf-8")
    assert "No-image control" in text and "Clip by clip" in text


def test_binomial_tail():
    assert S.binom_p_at_least(0, 30, 1 / 30) == pytest.approx(1.0)
    assert S.binom_p_at_least(30, 30, 0.5) == pytest.approx(0.5 ** 30)
    assert S.binom_p_at_least(1, 11, 1 / 30) == pytest.approx(1 - (29 / 30) ** 11)
