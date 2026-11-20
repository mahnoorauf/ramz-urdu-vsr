"""Score the MANUAL chat-app baseline (answers typed by hand from ChatGPT, Claude and Gemini; see prepare_manual.py).

    python Models_Comparison/score_manual.py                 # reads Models_Comparison/manual/{answers,key,k30_letters}.csv
    python Models_Comparison/score_manual.py --manual DIR    # another folder (the tests use a fake one)

Per app and condition (K30 = pick 1 of 30, K2 = pick 1 of 2 look-alikes): answered clips, accuracy with its 95% Wilson
interval, chance (1/30 or 1/2), one-sided binomial p-value against chance, valid reply rate, macro F1 (K30), confidence
when right vs wrong, how concentrated the answers are. The no-image control shows what each app guesses with no
input at all. Writes manual/results/: score_report.md (incl. a clip-by-clip table, which SHOWS THE ANSWERS),
summary.csv, clips.csv. Empty answer rows are "not done yet" and are skipped; REFUSED or an unknown letter counts as
an invalid reply (a wrong answer that named no phrase).
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import metrics as M  # noqa: E402

N_CANDIDATES = {"K30": None, "K2": 2}  # K30: the number of letters in k30_letters.csv
APP_ORDER = ("chatgpt", "claude", "gemini", "gemini_frames")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return [{k.strip(): (v or "").strip() for k, v in r.items() if k} for r in csv.DictReader(fh)]


def parse_conf(text: str) -> float | None:
    try:
        v = float(text.replace(",", "."))
    except ValueError:
        return None
    return v if 0 <= v <= 1 else None


def binom_p_at_least(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p): how likely this many right answers are by pure guessing."""
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)) if n else 1.0


def load(manual: Path, answers_path: Path | None = None, phrases_csv: Path | None = None):
    key = {r["code"]: r for r in read_csv(manual / "key.csv")}
    k30 = {r["letter"].upper(): r["phrase_id"] for r in read_csv(manual / "k30_letters.csv")}
    roman = {r["phrase_id"]: r["roman"] for r in key.values()}
    if phrases_csv and phrases_csv.exists():
        roman.update({r["id"]: r["roman"] for r in read_csv(phrases_csv)})
    raw = read_csv(answers_path or manual / "answers.csv")
    latest, dupes, pending = {}, [], Counter()
    for r in raw:
        cond = r["condition"].strip()
        app = r["app"].strip().lower()
        if not r.get("answer_letter"):
            pending[(app, cond)] += 1
            continue
        k = (r["code"].upper(), app, cond)
        if k in latest:
            dupes.append(k)
        latest[k] = r  # the last row wins
    return key, k30, roman, list(latest.items()), dupes, pending


def to_rows(items, key, k30, roman):
    """Answer rows -> metric rows (truth_id, pred_id, ...). noimage rows have no truth."""
    out = []
    for (code, app, cond), r in items:
        letter = r["answer_letter"].strip().upper().rstrip(".")
        if cond == "K2":
            kr = key.get(code, {})
            mapping = {"A": kr.get("k2_A_phrase_id", ""), "B": kr.get("k2_B_phrase_id", "")}
        else:
            mapping = k30
        pred = mapping.get(letter, "")
        truth = key[code]["phrase_id"] if cond in ("K30", "K2") and code in key else ""
        if cond in ("K30", "K2") and code not in key:
            print(f"  warning: {code} is not in key.csv; row skipped")
            continue
        out.append({"code": code, "app": app, "condition": cond, "letter": letter, "truth_id": truth,
                    "pred_id": pred, "truth_roman": roman.get(truth, ""), "pred_roman": roman.get(pred, ""),
                    "confidence": parse_conf(r.get("confidence", "")), "latency_s": None,
                    "refused": letter == "REFUSED", "model": r.get("model_name_shown_in_app", ""),
                    "date": r.get("date", "")})
    return out


def summarise_group(rows: list[dict], n_cand: int) -> dict:
    s = M.summarise(rows, n_cand)
    correct = sum(r["pred_id"] == r["truth_id"] for r in rows)
    preds = Counter(r["pred_id"] for r in rows if r["pred_id"])
    top = preds.most_common(1)[0] if preds else ("", 0)
    s.update(correct=correct, p_vs_chance=binom_p_at_least(correct, len(rows), 1 / n_cand),
             refused=sum(r["refused"] for r in rows), distinct_answers=len(preds),
             most_common_answer=top[0], most_common_count=top[1],
             models="; ".join(sorted({r["model"] for r in rows if r["model"]})),
             dates="; ".join(sorted({r["date"] for r in rows if r["date"]})))
    return s


def fmt(v, pct=False, nd=2):
    if v is None or v == "":
        return "-"
    return f"{v:.1%}" if pct else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def app_sort(a: str) -> tuple:
    return (APP_ORDER.index(a) if a in APP_ORDER else len(APP_ORDER), a)


def score(manual: Path, answers_path: Path | None = None, phrases_csv: Path | None = None, quiet: bool = False) -> dict:
    key, k30, roman, items, dupes, pending = load(manual, answers_path, phrases_csv)
    rows = to_rows(items, key, k30, roman)
    n_k30 = len(k30)
    summary = []
    for cond in ("K30", "K2"):
        for app in sorted({r["app"] for r in rows if r["condition"] == cond}, key=app_sort):
            g = [r for r in rows if r["app"] == app and r["condition"] == cond]
            s = summarise_group(g, N_CANDIDATES[cond] or n_k30)
            s.update(app=app, condition=cond, pending=pending.get((app, cond), 0))
            summary.append(s)

    # no-image control: what each app guesses with no input
    noimg = {}
    clip_truths = Counter(k["phrase_id"] for k in key.values())
    for app in sorted({r["app"] for r in rows if r["condition"] == "noimage"}, key=app_sort):
        g = [r for r in rows if r["app"] == app and r["condition"] == "noimage"]
        guesses = [r["pred_id"] for r in g if r["pred_id"]]
        # accuracy these guesses would get if used as the answer for every clip (equals chance when each phrase has one clip)
        exp_acc = (sum(clip_truths[p] for p in guesses) / len(key) / len(guesses)) if guesses else None
        k30_ans = [r["pred_id"] for r in rows if r["app"] == app and r["condition"] == "K30" and r["pred_id"]]
        same = sum(p in set(guesses) for p in k30_ans)
        noimg[app] = {"n": len(g), "valid": len(guesses), "answers": Counter(guesses), "expected_acc": exp_acc,
                      "k30_same_as_noimage": same, "k30_valid": len(k30_ans),
                      "mean_conf": M._mean([r["confidence"] for r in g if r["confidence"] is not None])}

    out = manual / "results"
    out.mkdir(exist_ok=True)
    cols = ["app", "condition", "n_clips", "correct", "accuracy", "acc_ci_low", "acc_ci_high", "chance_accuracy",
            "p_vs_chance", "valid_reply_rate", "refused", "macro_f1", "wer", "mean_conf_when_correct",
            "mean_conf_when_wrong", "distinct_answers", "most_common_answer", "most_common_count", "pending", "models", "dates"]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for s in summary:
            w.writerow({c: (round(s[c], 4) if isinstance(s.get(c), float) else s.get(c)) for c in cols})

    # clip-by-clip table
    apps = sorted({r["app"] for r in rows if r["condition"] in ("K30", "K2")}, key=app_sort)
    by = {(r["code"], r["app"], r["condition"]): r for r in rows}
    clip_rows = []
    for code in sorted(key):
        k = key[code]
        cr = {"code": code, "truth": k["phrase_id"], "roman": roman.get(k["phrase_id"], ""),
              "k2_partner": k.get("k2_partner_phrase_id", "")}
        for app in apps:
            for cond in ("K30", "K2"):
                r = by.get((code, app, cond))
                if r is None:
                    cr[f"{app}_{cond}"] = ""
                elif not r["pred_id"]:
                    cr[f"{app}_{cond}"] = "REFUSED" if r["refused"] else f"invalid ({r['letter']})"
                else:
                    ok = "ok" if r["pred_id"] == r["truth_id"] else "x"
                    conf = "" if r["confidence"] is None else f" {r['confidence']:.2f}"
                    cr[f"{app}_{cond}"] = f"{r['pred_id']} {ok}{conf}"
        clip_rows.append(cr)
    if clip_rows:
        with (out / "clips.csv").open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(clip_rows[0]))
            w.writeheader()
            w.writerows(clip_rows)

    L = ["# Manual chat-app baseline: can general AI chat apps lip-read Urdu?", "",
         "Answers typed by hand from the free chat apps (silent mouth-only clips, closed set). "
         "K30 = choose 1 of the 30 script phrases; K2 = choose between the true phrase and its look-alike partner. "
         "Chance is 1/30 (3.3%) for K30 and 1/2 (50%) for K2. p = one-sided binomial probability of getting at least "
         "this many right by pure guessing.", ""]
    if dupes:
        L += [f"Note: {len(dupes)} answer row(s) were entered twice; the last one was used: "
              + ", ".join("/".join(d) for d in dupes), ""]
    L += ["## Scores", "",
          "| App | Cond. | Clips | Correct | Accuracy (95% CI) | Chance | p vs chance | Valid replies | Macro F1 | Conf. right / wrong | Distinct answers (top) | Not done |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        top = f"{s['distinct_answers']} ({s['most_common_answer']} x{s['most_common_count']})" if s["most_common_answer"] else "0"
        L.append(f"| {s['app']} | {s['condition']} | {s['n_clips']} | {s['correct']} | {fmt(s['accuracy'], True)} "
                 f"({s['acc_ci_low']:.0%} to {s['acc_ci_high']:.0%}) | {fmt(s['chance_accuracy'], True)} | "
                 f"{s['p_vs_chance']:.3f} | {fmt(s['valid_reply_rate'], True)} | "
                 f"{fmt(s['macro_f1'], nd=3) if s['condition'] == 'K30' else '-'} | "
                 f"{fmt(s['mean_conf_when_correct'])} / {fmt(s['mean_conf_when_wrong'])} | {top} | {s['pending']} |")
    if not summary:
        L.append("| (no answers yet) | | | | | | | | | | | |")
    L += ["", "Model names shown in the apps: " + ("; ".join(f"{s['app']}: {s['models'] or '?'}" for s in summary if s['condition'] == 'K30') or "-"), ""]
    L += ["## No-image control", "",
          "The same 30-phrase prompt with NO image or video. Any answer is a pure guess, so this shows each app's "
          "favourite phrases. With one clip per phrase, any fixed guess would be right exactly 1 time in 30 (chance). "
          "If the K30 answers often equal the no-image answers, the app is probably guessing from the list, not reading lips.", "",
          "| App | Replies | Valid | Answers given | Accuracy these guesses would get | K30 answers equal to a no-image answer | Mean conf. |",
          "|---|---|---|---|---|---|---|"]
    for app, v in noimg.items():
        ans = ", ".join(f"{p} {roman.get(p, '')} x{n}" for p, n in v["answers"].most_common()) or "-"
        L.append(f"| {app} | {v['n']} | {v['valid']} | {ans} | {fmt(v['expected_acc'], True)} | "
                 f"{v['k30_same_as_noimage']} of {v['k30_valid']} | {fmt(v['mean_conf'])} |")
    if not noimg:
        L.append("| (no answers yet) | | | | | | |")
    L += ["", "## Clip by clip (shows the answers)", "",
          "Cell = phrase the app chose, ok / x, confidence. Empty = not done."]
    if clip_rows:
        hdr = list(clip_rows[0])
        L += ["", "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        L += ["| " + " | ".join(str(c[h]) for h in hdr) + " |" for c in clip_rows]
    L += ["", "## Read honestly", "",
          "- 30 clips, one per phrase: one right answer moves K30 accuracy by 3.3 points; look at the interval and p, not the bare number.",
          "- The apps are not deterministic and change over time: the model names and dates above belong to the result.",
          "- Gemini (video) sees motion while ChatGPT and Claude see 8 still frames; gemini_frames (if done) is the like-for-like comparison.",
          "- These are baselines of general chat apps, not Ramz results."]
    (out / "score_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    if not quiet:  # the console shows only the summary, never the clip-by-clip answers
        print("\n".join(l for l in L[:L.index("## Clip by clip (shows the answers)")]))
        print(f"Written to {out}: score_report.md (incl. clip-by-clip answers), summary.csv, clips.csv")
    return {"summary": summary, "noimage": noimg, "clips": clip_rows, "dupes": dupes}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manual", type=Path, default=HERE / "manual")
    ap.add_argument("--answers", type=Path, default=None, help="answers file (default: <manual>/answers.csv)")
    ap.add_argument("--phrases", type=Path, default=HERE.parent / "data/metadata/phrases.csv")
    args = ap.parse_args()
    for f in ("key.csv", "k30_letters.csv"):
        if not (args.manual / f).exists():
            sys.exit(f"{args.manual / f} not found: run prepare_manual.py first")
    score(args.manual, args.answers, args.phrases)


if __name__ == "__main__":
    main()
