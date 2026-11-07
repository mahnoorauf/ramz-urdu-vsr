#!/usr/bin/env python3
"""Check data/metadata/phrases.csv against the grammar (src/decoding/grammar.py).

phrases.csv columns: id,urdu,roman   (30 rows, in the order the speakers read them)
Every roman phrase must be a phrase the grammar permits, so a typo like 'kholo darwaza' or
'khirki band kro' is caught now and not during evaluation. Run:
    python src/preprocessing/check_phrases.py data/metadata/phrases.csv
"""
import csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "decoding"))
from grammar import all_phrases  # noqa: E402


def norm(s):
    return " ".join(s.lower().split())


def check(path):
    permitted = {norm(p) for _, p in all_phrases()}
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8-sig")))
    problems, seen = [], set()
    for r in rows:
        if not (r.get("id") or "").strip():  # grammar-only phrase, never recorded: nothing to check
            continue
        rid, roman = r["id"].strip(), norm(r.get("roman", ""))
        if not roman:
            problems.append(f"{rid}: roman phrase is empty")
        elif roman not in permitted:
            problems.append(f"{rid}: '{roman}' is not in the grammar")
        if roman and roman in seen:
            problems.append(f"{rid}: '{roman}' appears twice")
        seen.add(roman)
    return rows, problems


if __name__ == "__main__":
    rows, problems = check(sys.argv[1] if len(sys.argv) > 1 else "data/metadata/phrases.csv")
    print(f"{len(rows)} phrases checked")
    for p in problems:
        print("  PROBLEM", p)
    print("all good" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)
