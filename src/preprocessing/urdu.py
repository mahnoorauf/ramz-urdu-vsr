"""Official Urdu text: normalisation, checks, spelling suspicions and the approval lock.

Rule (CLAUDE.md hard rule 15): Urdu text is never typed or generated freshly in code, labels, reports, review pages
or the demo. It always comes from the approved data/metadata/phrases.csv, looked up by phrase_id (`official_urdu`).
Whisper output is a DRAFT transcript: stored only in data/interim/transcripts/ and in columns named whisper_*, never
used as label text.

This module contains no Urdu literals on purpose: every letter is written as a \\u escape.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
from datetime import date
from pathlib import Path
from typing import Optional

# Arabic look-alikes -> the Urdu letter (Urdu text uses the right-hand side only)
ARABIC_TO_URDU = {
    "\u064A": "\u06CC",   # ARABIC YEH -> FARSI YEH (choti ye)
    "\u0649": "\u06CC",   # ALEF MAKSURA -> FARSI YEH
    "\u0643": "\u06A9",   # ARABIC KAF -> KEHEH
    "\u0647": "\u06C1",   # ARABIC HEH -> HEH GOAL (never used for aspiration: that is U+06BE)
    "\u06D5": "\u06C1",   # AE -> HEH GOAL
    "\u0629": "\u06C3",   # TEH MARBUTA -> TEH MARBUTA GOAL
}
INVISIBLE = "\u200B\u200C\u200D\u200E\u200F\u202A\u202B\u202C\u202D\u202E\u2066\u2067\u2068\u2069\uFEFF\u0640"
DO_CHASHMI = "\u06BE"      # aspiration mark (kh, ph, th, ...)
HEH_GOAL = "\u06C1"
HAH = "\u062D"
CHOTI_YE = "\u06CC"
BARI_YE = "\u06D2"
ARABIC_BLOCK = re.compile("[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
# Roman spellings of aspirated consonants (the Urdu word should then contain U+06BE)
ASPIRATES = ("chh", "kh", "gh", "ph", "th", "dh", "bh", "jh")
# Roman words whose h-digraph is NOT an Urdu aspirate (English loanwords, vowel + h)
NOT_ASPIRATED = {"light": "English loanword (silent gh)", "phone": "English loanword: ph = f"}


def normalise(text: str) -> str:
    """The one standard form of Urdu text: NFC, Urdu letters instead of Arabic look-alikes, no invisible marks,
    single spaces, no leading/trailing space. Keeps U+06BE (aspiration) exactly as written."""
    t = unicodedata.normalize("NFC", text or "")
    t = "".join(ARABIC_TO_URDU.get(c, c) for c in t if c not in INVISIBLE)
    t = t.replace("\u00A0", " ")
    return re.sub(r"\s+", " ", t).strip()


def check_text(text: str) -> list[str]:
    """Problems that make text NON-standard (the check that must stay empty for every official phrase)."""
    out = []
    bad = sorted({c for c in text if c in ARABIC_TO_URDU})
    if bad:
        out.append("Arabic look-alike letter(s): " + ", ".join(f"U+{ord(c):04X} {unicodedata.name(c, '?')}" for c in bad))
    if "  " in text:
        out.append("double space")
    if text != text.strip():
        out.append("leading/trailing space")
    if any(c in INVISIBLE for c in text) or "\u00A0" in text:
        out.append("invisible/bidi character or non-breaking space")
    if unicodedata.normalize("NFC", text) != text:
        out.append("not in Unicode NFC form")
    if re.search("[A-Za-z0-9]", text):
        out.append("Latin letters or digits")
    if text and not ARABIC_BLOCK.search(text):
        out.append("no Urdu letters")
    return out


def spelling_suspicions(urdu: str, roman: str) -> list[str]:
    """LIKELY spelling errors for a person to check (heuristics, not rules): word count, missing/extra U+06BE in
    aspirated sounds, word-initial U+06BE, HAH used where HEH is usual, and choti ye / bari ye at the word end."""
    out = []
    uw, rw = urdu.split(), roman.lower().split()
    if len(uw) != len(rw):
        return [f"word count differs (Urdu {len(uw)}, Roman {len(rw)}): cannot compare word by word"]
    for u, r in zip(uw, rw):
        asp_roman = any(a in r for a in ASPIRATES) and r not in NOT_ASPIRATED
        if asp_roman and DO_CHASHMI not in u:
            out.append(f"'{r}': Roman has an aspirate ({', '.join(a for a in ASPIRATES if a in r)}) but the Urdu word has no do-chashmi he (U+06BE)")
        if DO_CHASHMI in u and not any(a in r for a in ASPIRATES):
            out.append(f"'{r}': Urdu has do-chashmi he (U+06BE) but the Roman shows no aspirate")
        if u.startswith(DO_CHASHMI):
            out.append(f"'{r}': word starts with do-chashmi he (U+06BE)")
        if HAH in u:
            out.append(f"'{r}': contains HAH (U+062D); usual for Arabic loanwords only, check against HEH (U+06C1/U+06BE)")
        if r.endswith(("e", "ay")) and not r.endswith(("ee",)) and u.endswith(CHOTI_YE):
            out.append(f"'{r}': Roman ends in -e but the Urdu word ends in choti ye (U+06CC); bari ye (U+06D2) is usual")
        if r.endswith(("i", "ee")) and u.endswith(BARI_YE):
            out.append(f"'{r}': Roman ends in -i/-ee but the Urdu word ends in bari ye (U+06D2); choti ye (U+06CC) is usual")
        if r in NOT_ASPIRATED and any(a in r for a in ASPIRATES):
            out.append(f"'{r}': checked, no U+06BE expected ({NOT_ASPIRATED[r]})")
    return out


def consistency(rows: list[dict]) -> dict[str, list[str]]:
    """Roman words written with more than one Urdu spelling across phrases (word-by-word where counts match)."""
    seen: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        uw, rw = (r.get("urdu") or "").split(), (r.get("roman") or "").lower().split()
        if uw and len(uw) == len(rw):
            for u, w in zip(uw, rw):
                seen.setdefault(w, {}).setdefault(u, []).append(r["id"])
    return {w: [f"{u} ({', '.join(ids)})" for u, ids in sp.items()] for w, sp in seen.items() if len(sp) > 1}


# ----------------------------------------------------------------------------- official text and lock
def load_phrase_rows(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def official_urdu(path: str | Path) -> dict[str, str]:
    """phrase_id -> official Urdu text from phrases.csv. The ONLY way any output gets Urdu text."""
    return {r["id"].strip(): r["urdu"] for r in load_phrase_rows(path) if (r.get("id") or "").strip() and (r.get("urdu") or "").strip()}


def urdu_hash(path: str | Path) -> str:
    """sha256 over 'id<TAB>urdu' lines (sorted by id) of every phrase with Urdu text."""
    lines = sorted(f"{pid}\t{u}" for pid, u in official_urdu(path).items())
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def read_lock(lock_path: str | Path) -> Optional[dict]:
    p = Path(lock_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def lock_problem(phrases_path: str | Path, lock_path: str | Path) -> Optional[str]:
    """None when the official Urdu text matches the recorded hash, else the reason (missing lock / text changed)."""
    lock = read_lock(lock_path)
    if lock is None:
        return f"no lock file ({lock_path}): run `ramz phrases --approve` after Mahnoor approves the spellings"
    now = urdu_hash(phrases_path)
    if now != lock.get("sha256"):
        return (f"the Urdu text in {Path(phrases_path).name} changed since it was locked ({lock.get('status')}, {lock.get('date')}): "
                "Mahnoor must approve the new spellings, then run `ramz phrases --approve` and commit both files")
    return None


def spelling_table(phrases_path: str | Path) -> list[dict]:
    """One row per phrases.csv row with Urdu: normalised form, standard-form problems and spelling suspicions."""
    rows = load_phrase_rows(phrases_path)
    cons = consistency([r for r in rows if (r.get("urdu") or "").strip()])
    out = []
    for r in rows:
        u = r.get("urdu") or ""
        if not u.strip():
            continue
        sus = spelling_suspicions(u, r.get("roman") or "")
        sus += [f"'{w}' is spelled in more than one way: {'; '.join(v)}" for w, v in cons.items() if w in (r.get("roman") or "").lower().split()]
        out.append({"id": r["id"], "urdu": u, "roman": r.get("roman", ""), "normalised": normalise(u),
                    "problems": check_text(u), "suspicions": sus})
    return out


def run_cli(cfg: dict, approve: bool = False, approved_by: str = "") -> int:
    """`ramz phrases [--approve --by NAME]`: print the spelling table and lock status; --approve records the hash."""
    from .config import resolve_path
    pp, lp = resolve_path(cfg, "phrases_csv"), resolve_path(cfg, "phrases_lock")
    table = spelling_table(pp)
    bad = 0
    for r in table:
        flag = ""
        if r["problems"] or r["normalised"] != r["urdu"]:
            bad += 1
            flag = "  PROBLEM: " + "; ".join(r["problems"] or ["not in the standard form"])
        sus = ("  check: " + " | ".join(r["suspicions"])) if r["suspicions"] else ""
        print(f"{r['id']:4} {r['urdu']}  ({r['roman']}){flag}{sus}")
    problem = lock_problem(pp, lp)
    print(f"\n{len(table)} phrases with Urdu text; {bad} not in the standard form; lock: {problem or 'OK (' + read_lock(lp)['status'] + ')'}")
    if approve:
        if bad:
            print("refusing to lock: fix the standard-form problems first")
            return 1
        rec = write_lock(pp, lp, "approved", approved_by, "spellings approved by Mahnoor")
        print(f"locked: {rec['sha256'][:16]}... ({rec['phrases']} phrases, approved by {approved_by or '?'}, {rec['date']})")
        return 0
    return 0 if bad == 0 else 1


def write_lock(phrases_path: str | Path, lock_path: str | Path, status: str, approved_by: str = "", note: str = "") -> dict:
    """Record the hash of the official Urdu text. status: 'pending_approval' or 'approved'."""
    rec = {"sha256": urdu_hash(phrases_path), "phrases": len(official_urdu(phrases_path)), "status": status,
           "approved_by": approved_by, "date": date.today().isoformat(), "note": note,
           "how_to_change": "edit phrases.csv only after Mahnoor approves; then `ramz phrases --approve` and commit both files"}
    Path(lock_path).write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec
