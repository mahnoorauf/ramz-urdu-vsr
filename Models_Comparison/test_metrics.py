"""Run:  python -m pytest -q Models_Comparison"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as C  # noqa: E402
import metrics as M  # noqa: E402


def row(truth, pred, truth_roman="darwaza kholo", pred_roman="", conf=None):
    return {"truth_id": truth, "pred_id": pred, "truth_roman": truth_roman, "pred_roman": pred_roman,
            "confidence": conf, "latency_s": 1.0}


def test_accuracy_and_interval():
    rows = [row("P01", "P01"), row("P01", "P02"), row("P02", "P02"), row("P02", "")]
    s = M.summarise(rows, n_candidates=30)
    assert s["accuracy"] == 0.5
    assert s["valid_reply_rate"] == 0.75
    assert s["acc_ci_low"] < 0.5 < s["acc_ci_high"]
    assert abs(s["chance_accuracy"] - 1 / 30) < 1e-9


def test_wilson_is_wide_for_tiny_samples():
    lo, hi = M.wilson_interval(6, 6)
    assert hi > 0.999 and lo < 0.7  # 6 of 6 does NOT prove a model is near-perfect


def test_wer_counts_words_and_unusable_replies():
    ok = row("P01", "P01", "darwaza kholo", "darwaza kholo")
    one_word_wrong = row("P01", "P03", "darwaza kholo", "khirki kholo")
    no_reply = row("P01", "", "darwaza kholo", "")
    assert M.word_error_rate([ok]) == 0
    assert M.word_error_rate([one_word_wrong]) == 0.5
    assert M.word_error_rate([no_reply]) == 1.0


def test_macro_f1_perfect_and_all_wrong():
    assert M.macro_prf([row("P01", "P01"), row("P02", "P02")])[2] == 1.0
    assert M.macro_prf([row("P01", "P02"), row("P02", "P01")])[2] == 0.0


def test_per_phrase_reports_most_common_wrong_answer():
    out = M.per_phrase([row("P01", "P02"), row("P01", "P02"), row("P01", "P01")])
    assert out[0]["correct"] == 1 and out[0]["most_common_wrong_answer"] == "P02"


def test_parse_reply_variants():
    by_id = {"P01": {}, "P02": {}}
    assert C.parse_reply('{"phrase_id": "P02", "confidence": 0.7}', by_id) == ("P02", 0.7)
    assert C.parse_reply('Sure! ```json\n{"phrase_id":"p01","confidence":0.2}\n```', by_id) == ("P01", 0.2)
    assert C.parse_reply("I think it is P02.", by_id) == ("P02", None)
    assert C.parse_reply("It could be P01 or P02", by_id)[0] == ""      # two answers: not usable
    assert C.parse_reply('{"phrase_id": "P99"}', by_id)[0] == ""        # not a candidate
    assert C.parse_reply("I can't help with that.", by_id)[0] == ""


def test_subsample_keeps_ends_and_spreads():
    from providers import subsample
    assert subsample(list(range(10)), 5) == [0, 2, 4, 7, 9]
    assert subsample(list(range(4)), 8) == [0, 1, 2, 3]
