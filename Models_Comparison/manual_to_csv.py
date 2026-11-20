"""Fill manual/answers.csv from short typed lines in manual/quick_answers.txt (faster than typing into Excel).

    python Models_Comparison/manual_to_csv.py --setup      # once: manual/upload/C01.png ... + quick_answers.txt template
    python Models_Comparison/manual_to_csv.py --dry-run    # show what would change, write nothing
    python Models_Comparison/manual_to_csv.py              # fill answers.csv (a timestamped backup is kept first)

quick_answers.txt, one answer per line (order of the words does not matter, upper/lower case does not matter):

    model chatgpt = GPT-6.2 Astra Max         <- applies to the chatgpt lines BELOW it
    chatgpt K30 C04 G 0.3
    claude K30 C01 B 0.25 # anything after # goes into notes
    gemini K2 C02 A .6
    chatgpt K30 C05 REFUSED # said it cannot read lips
    chatgpt N1 Q 0.1                          <- N1..N5 are the no-image rows (condition not needed)
    date = 2026-11-22                         <- optional, for the lines below; default: today

The script also repairs rows of answers.csv where code, app and condition were typed twice (values shifted 3 columns
to the right), and prints every line it cannot read. Re-running is safe: the same lines give the same answers.csv.
Close answers.csv in Excel / the editor before running, or an unsaved copy there could overwrite the result.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ["code", "app", "condition", "answer_letter", "confidence", "date", "model_name_shown_in_app", "notes"]
CONDITIONS = {"k30": "K30", "k2": "K2", "noimage": "noimage"}
TEMPLATE = """# Quick answers: one line per answer, then run  .venv\\Scripts\\python.exe Models_Comparison\\manual_to_csv.py
#   app condition code letter confidence      e.g.  chatgpt K30 C04 G 0.3
#   refusal:                                  chatgpt K30 C05 REFUSED
#   notes after #:                            claude K30 C01 B 0.25 # said it was guessing
#   no-image control (N1..N5):                gemini N1 Q 0.1
# Apps: chatgpt, claude, gemini, gemini_frames. Conditions: K30, K2. A "model" line applies to the lines below it.

model chatgpt = {chatgpt}
model claude =
model gemini =
model gemini_frames =

"""


# ----------------------------------------------------------------------------- setup
def setup(manual: Path) -> None:
    """Flat upload folder (C01.png ... in the file picker) and the quick_answers.txt template. Never overwrites."""
    up = manual / "upload"
    up.mkdir(exist_ok=True)
    n = 0
    for d in sorted((manual / "clips").glob("C*")):
        src, dst = d / "frames.png", up / f"{d.name}.png"
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
            n += 1
    print(f"{up}: {n} image(s) copied, {len(list(up.glob('C*.png')))} in total")
    q = manual / "quick_answers.txt"
    if q.exists():
        print(f"{q} exists: left unchanged")
    else:
        known = ""
        for r in read_answers(manual / "answers.csv")[0]:
            if r["app"] == "chatgpt" and r["model_name_shown_in_app"]:
                known = r["model_name_shown_in_app"]
                break
        q.write_text(TEMPLATE.format(chatgpt=known), encoding="utf-8")
        print(f"{q}: template written")


# ----------------------------------------------------------------------------- answers.csv
def read_answers(path: Path) -> tuple[list[dict], list[str]]:
    """Rows of answers.csv; rows with code/app/condition typed twice are shifted back (reported in `fixes`)."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        raw = list(csv.reader(fh))
    if not raw or [h.strip() for h in raw[0]] != FIELDS:
        sys.exit(f"{path}: unexpected header {raw[0] if raw else '(empty file)'}")
    rows, fixes = [], []
    for line_no, f in enumerate(raw[1:], start=2):
        if not any(x.strip() for x in f):
            continue
        f = [x.strip() for x in f]
        if len(f) > len(FIELDS) and [x.lower() for x in f[3:6]] == [x.lower() for x in f[0:3]]:
            f = f[:3] + f[6:]
            fixes.append(f"line {line_no}: {f[0]} {f[1]} {f[2]} had code/app/condition typed twice; shifted back")
        if len(f) > len(FIELDS):  # an unquoted comma in the last field (notes)
            f = f[:len(FIELDS) - 1] + [", ".join(x for x in f[len(FIELDS) - 1:] if x)]
        f += [""] * (len(FIELDS) - len(f))
        rows.append(dict(zip(FIELDS, f)))
    return rows, fixes


def write_answers(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------- quick lines
def parse_conf(tok: str) -> float | None:
    t = tok.replace(",", ".")
    pct = t.endswith("%")
    try:
        v = float(t.rstrip("%"))
    except ValueError:
        return None
    v = v / 100 if pct else v
    return v if 0 <= v <= 1 else None


def parse_quick(text: str, apps: set[str], k30_letters: set[str], today: str) -> tuple[list[dict], list[str], list[str]]:
    """-> (answers, problems, warnings). Each answer: code, app, condition, letter, confidence, date, model, notes, line."""
    models: dict[str, str] = {}
    cur_date = today
    answers, problems, warnings = [], [], []
    for n, line in enumerate(text.splitlines(), 1):
        body, _, note = line.partition("#")
        body, note = body.strip(), note.strip()
        if not body:
            continue
        m = re.fullmatch(r"(?i)model\s+(\S+)\s*[=:]\s*(.*)", body)
        if m:
            app = m.group(1).lower()
            if app not in apps:
                problems.append(f"line {n}: unknown app '{m.group(1)}' in: {line.strip()}")
            models[app] = m.group(2).strip()
            continue
        m = re.fullmatch(r"(?i)date\s*[=:]\s*(\d{4}-\d{2}-\d{2})", body)
        if m:
            cur_date = m.group(1)
            continue
        app = cond = code = letter = None
        conf, unknown = None, []
        for tok in body.split():
            low = tok.lower()
            if low in apps and app is None:
                app = low
            elif low in CONDITIONS and cond is None:
                cond = CONDITIONS[low]
            elif re.fullmatch(r"(?i)[cn]\d{1,2}", tok) and code is None:
                code = f"{tok[0].upper()}{int(tok[1:]):02d}" if tok[0] in "cC" else f"N{int(tok[1:])}"
            elif low == "refused" and letter is None:
                letter = "REFUSED"
            elif re.fullmatch(r"[A-Za-z]{1,2}\.?", tok) and letter is None:
                letter = tok.rstrip(".").upper()
            elif conf is None and parse_conf(tok) is not None:
                conf = parse_conf(tok)
            else:
                unknown.append(tok)
        if code and code.startswith("N") and cond is None:
            cond = "noimage"
        missing = [w for w, v in (("app", app), ("condition", cond), ("code", code), ("letter or REFUSED", letter)) if v is None]
        if missing or unknown:
            why = ("missing " + ", ".join(missing)) if missing else ""
            why += ("; " if why and unknown else "") + (f"cannot read: {' '.join(unknown)}" if unknown else "")
            problems.append(f"line {n}: {why}  ->  {line.strip()}")
            continue
        if letter != "REFUSED":
            valid = {"A", "B"} if cond == "K2" else k30_letters
            if letter not in valid:
                warnings.append(f"line {n}: letter {letter} is not an option for {cond}: it will count as an invalid reply  ->  {line.strip()}")
        if not models.get(app):
            warnings.append(f"line {n}: no 'model {app} = ...' line above it: model name left empty")
        answers.append({"code": code, "app": app, "condition": cond, "letter": letter,
                        "confidence": "" if conf is None else f"{conf:g}", "date": cur_date,
                        "model": models.get(app, ""), "notes": note, "line": n})
    return answers, problems, warnings


def apply(rows: list[dict], answers: list[dict]) -> tuple[int, list[str], list[str]]:
    """Write the answers into the matching rows. -> (rows changed, problems, warnings)."""
    index = {(r["code"].upper(), r["app"].lower(), r["condition"]): r for r in rows}
    seen: dict[tuple, int] = {}
    changed, problems, warnings = 0, [], []
    for a in answers:
        key = (a["code"], a["app"], a["condition"])
        r = index.get(key)
        if r is None:
            problems.append(f"line {a['line']}: no row {' '.join(key)} in answers.csv")
            continue
        if key in seen:
            warnings.append(f"line {a['line']}: {' '.join(key)} was already given on line {seen[key]}: the later line wins")
        seen[key] = a["line"]
        new = {"answer_letter": a["letter"], "confidence": a["confidence"], "date": a["date"],
               "model_name_shown_in_app": a["model"] or r["model_name_shown_in_app"], "notes": a["notes"] or r["notes"]}
        if r["answer_letter"] and (r["answer_letter"].upper(), r["confidence"]) != (a["letter"], a["confidence"]):
            warnings.append(f"line {a['line']}: {' '.join(key)} had {r['answer_letter']} {r['confidence']} in answers.csv: replaced")
        if any(r[k] != v for k, v in new.items()):
            r.update(new)
            changed += 1
    return changed, problems, warnings


# ----------------------------------------------------------------------------- main
def run(manual: Path, quick: Path, dry_run: bool = False, today: str | None = None) -> dict:
    ans_path = manual / "answers.csv"
    rows, fixes = read_answers(ans_path)
    apps = {r["app"].lower() for r in rows}
    with (manual / "k30_letters.csv").open(encoding="utf-8-sig", newline="") as fh:
        k30 = {r["letter"].strip().upper() for r in csv.DictReader(fh)}
    text = quick.read_text(encoding="utf-8-sig") if quick.exists() else ""
    answers, problems, warnings = parse_quick(text, apps, k30, today or date.today().isoformat())
    changed, p2, w2 = apply(rows, answers)
    problems += p2
    warnings += w2

    for f in fixes:
        print("FIXED  ", f)
    for w in warnings:
        print("CHECK  ", w)
    for p in problems:
        print("CANNOT READ", p)
    filled = sum(bool(r["answer_letter"]) for r in rows)
    print(f"\n{len(answers)} line(s) read from {quick.name}, {len(problems)} not readable; "
          f"{changed} row(s) changed, {len(fixes)} shifted row(s) repaired; {filled} of {len(rows)} rows now have an answer.")
    if dry_run:
        print("Dry run: answers.csv NOT written.")
    elif changed or fixes:
        backup = manual / f"answers.backup_{datetime.now():%Y%m%d_%H%M%S}.csv"
        shutil.copy2(ans_path, backup)
        write_answers(ans_path, rows)
        print(f"answers.csv written (previous version kept as {backup.name}).")
    else:
        print("Nothing to change.")
    return {"rows": rows, "fixes": fixes, "problems": problems, "warnings": warnings, "changed": changed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manual", type=Path, default=HERE / "manual")
    ap.add_argument("--quick", type=Path, default=None, help="default: <manual>/quick_answers.txt")
    ap.add_argument("--setup", action="store_true", help="make upload/C01.png ... and the quick_answers.txt template")
    ap.add_argument("--dry-run", action="store_true", help="show what would change, write nothing")
    args = ap.parse_args()
    if args.setup:
        setup(args.manual)
        return
    run(args.manual, args.quick or args.manual / "quick_answers.txt", args.dry_run)


if __name__ == "__main__":
    main()
