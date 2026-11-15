"""Fuzzy matching of Whisper transcripts to the phrases in phrases.csv.

`norm_ur` is a MATCHING TOLERANCE only (same rules as label_clips.py: it drops diacritics, punctuation and the
aspiration letter \u06BE and unifies letter variants). It must never be used as the text normalisation for training
labels, or aspiration would be erased (CLAUDE.md Stage 3).
"""
from __future__ import annotations

import csv
import difflib
import unicodedata
from pathlib import Path

import numpy as np

# Matching tolerance only (written as escapes: no Urdu is typed in code, hard rule 15). On top of the standard form
# (urdu.ARABIC_TO_URDU) it folds letters Whisper often confuses: yeh barree with hamza, teh marbuta goal, superscript
# alef, hamza, waw with hamza, alef variants; and it drops do-chashmi he (aspiration).
_MAP = str.maketrans({"\u064A": "\u06CC", "\u0649": "\u06CC", "\u0643": "\u06A9", "\u06D3": "\u06D2", "\u06C3": "\u06C1",
                      "\u0647": "\u06C1", "\u0670": "", "\u0621": "", "\u0624": "\u0648", "\u0623": "\u0627", "\u0625": "\u0627",
                      "\u0622": "\u0627"})
_DO_CHASHMI = "\u06BE"


def norm_ur(s: str) -> str:
    """Urdu text for fuzzy matching: NFKC, drop marks/punctuation/spaces, unify letter variants, drop do-chashmi he."""
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(c for c in s if not unicodedata.category(c).startswith(("M", "P", "S", "Z", "C")))
    return s.translate(_MAP).replace(_DO_CHASHMI, "")


def similarity(a: str, b: str) -> float:
    """0..1 similarity of two Urdu strings after norm_ur (difflib ratio)."""
    a, b = norm_ur(a), norm_ur(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def score_matrix(texts: list[str], phrases_ur: list[str]) -> np.ndarray:
    """texts x phrases similarity matrix."""
    return np.array([[similarity(t, p) for p in phrases_ur] for t in texts]).reshape(len(texts), len(phrases_ur))


def load_phrases(path: str | Path) -> list[dict]:
    """Rows of phrases.csv that have an id, in file order (the recording-sheet order)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if (r.get("id") or "").strip()]
