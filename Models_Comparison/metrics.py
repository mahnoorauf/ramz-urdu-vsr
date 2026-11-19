"""Evaluation metrics for the closed-set lip-reading comparison. Standard library only.

Each prediction row is a dict with at least:
  truth_id, pred_id ("" when the model's reply was unusable), confidence (float or None),
  latency_s (float or None), truth_roman, pred_roman.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for an accuracy. Honest about small n (6 clips gives a very wide range)."""
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def word_error_rate(rows: list[dict]) -> float:
    """Word-level edit distance over Roman Urdu words / number of reference words.
    An unusable reply counts as an empty hypothesis (every word deleted)."""
    errors = total = 0
    for r in rows:
        ref = r["truth_roman"].lower().split()
        hyp = r["pred_roman"].lower().split() if r["pred_id"] else []
        errors += edit_distance(ref, hyp)
        total += len(ref)
    return errors / total if total else 0.0


def macro_prf(rows: list[dict]) -> tuple[float, float, float]:
    """Macro precision / recall / F1 over the phrases that occur in the ground truth.
    A phrase that is never predicted gets precision 0 for that phrase."""
    truth_classes = sorted({r["truth_id"] for r in rows})
    tp, fp, fn = Counter(), Counter(), Counter()
    for r in rows:
        t, p = r["truth_id"], r["pred_id"]
        if p == t:
            tp[t] += 1
        else:
            fn[t] += 1
            if p:
                fp[p] += 1
    ps, rs, fs = [], [], []
    for c in truth_classes:
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        ps.append(prec), rs.append(rec), fs.append(f1)
    k = len(truth_classes) or 1
    return sum(ps) / k, sum(rs) / k, sum(fs) / k


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarise(rows: list[dict], n_candidates: int) -> dict:
    """One model's headline numbers."""
    n = len(rows)
    correct = sum(r["pred_id"] == r["truth_id"] for r in rows)
    valid = sum(bool(r["pred_id"]) for r in rows)
    lo, hi = wilson_interval(correct, n)
    prec, rec, f1 = macro_prf(rows)
    truth_counts = Counter(r["truth_id"] for r in rows)
    conf_ok = [r["confidence"] for r in rows if r["pred_id"] == r["truth_id"] and r["confidence"] is not None]
    conf_bad = [r["confidence"] for r in rows if r["pred_id"] != r["truth_id"] and r["pred_id"] and r["confidence"] is not None]
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    return {
        "n_clips": n,
        "accuracy": correct / n if n else 0.0,
        "acc_ci_low": lo,
        "acc_ci_high": hi,
        "macro_precision": prec,
        "macro_recall": rec,
        "macro_f1": f1,
        "wer": word_error_rate(rows),
        "valid_reply_rate": valid / n if n else 0.0,
        "chance_accuracy": 1 / n_candidates if n_candidates else 0.0,
        "majority_class_accuracy": max(truth_counts.values()) / n if n else 0.0,
        "mean_conf_when_correct": _mean(conf_ok),
        "mean_conf_when_wrong": _mean(conf_bad),
        "mean_latency_s": _mean(lat),
    }


def per_phrase(rows: list[dict]) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["truth_id"]].append(r)
    out = []
    for pid, rs in sorted(by.items()):
        ok = sum(r["pred_id"] == pid for r in rs)
        wrong = Counter(r["pred_id"] or "(no valid reply)" for r in rs if r["pred_id"] != pid)
        out.append({"phrase_id": pid, "roman": rs[0]["truth_roman"], "n": len(rs), "correct": ok,
                    "accuracy": ok / len(rs), "most_common_wrong_answer": wrong.most_common(1)[0][0] if wrong else ""})
    return out
