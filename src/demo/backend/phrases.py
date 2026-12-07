"""Phrase table for the demo.

The single source of truth is data/metadata/phrases.csv, the same file the preprocessing scripts
and check_phrases.py use, so the demo can never drift away from the dataset or the grammar.

A phrase is "recorded" when its row has an id and Urdu script (P01..P40). The remaining rows are
phrases the grammar allows but nobody has recorded yet; they only count towards the totals.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CSV = REPO_ROOT / "data" / "metadata" / "phrases.csv"


@dataclass(frozen=True)
class Phrase:
    id: str
    urdu: str
    roman: str
    english: str
    word_count: int


@dataclass(frozen=True)
class PhraseTable:
    phrases: tuple[Phrase, ...]  # recorded phrases, in file order
    grammar_phrases: int         # every phrase the grammar allows, recorded or not
    words_recorded: int          # distinct words across the recorded phrases
    words_grammar: int           # distinct words across all grammar phrases

    def by_id(self, phrase_id: str) -> Optional[Phrase]:
        return next((p for p in self.phrases if p.id == phrase_id), None)


def _clean(value: Optional[str]) -> str:
    return " ".join((value or "").split())


def restrict_to(table: PhraseTable, ids) -> PhraseTable:
    """The table with only the phrases whose id is in `ids` (the phrases the trained model can read).
    The grammar total stays as it is: it describes the grammar, not the recorded list."""
    keep = tuple(p for p in table.phrases if p.id in set(ids))
    return PhraseTable(
        phrases=keep,
        grammar_phrases=table.grammar_phrases,
        words_recorded=len({w for p in keep for w in p.roman.split()}),
        words_grammar=table.words_grammar,
    )


def load_phrase_table(path: Optional[os.PathLike] = None) -> PhraseTable:
    csv_path = Path(path or os.environ.get("RAMZ_PHRASES_CSV") or DEFAULT_CSV)
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    recorded: list[Phrase] = []
    for r in rows:
        pid, urdu, roman = _clean(r.get("id")), _clean(r.get("urdu")), _clean(r.get("roman")).lower()
        if pid and urdu and roman:
            recorded.append(Phrase(pid, urdu, roman, _clean(r.get("english")), len(roman.split())))

    all_roman = [_clean(r.get("roman")).lower() for r in rows if _clean(r.get("roman"))]
    return PhraseTable(
        phrases=tuple(recorded),
        grammar_phrases=len(set(all_roman)),
        words_recorded=len({w for p in recorded for w in p.roman.split()}),
        words_grammar=len({w for roman in all_roman for w in roman.split()}),
    )
