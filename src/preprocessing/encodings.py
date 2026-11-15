"""Stage 3 steps 6-7: text encodings and the CTC length check (`ramz label encode`).

Encodings (data/metadata/encodings/, committed, content-hashed):
  classes.json        phrase_id -> class id for the classifier (phrases of `encodings.class_set`, phrases.csv order)
  vocab_char.json     Urdu characters of the OFFICIAL text (phrases.csv) -> id; ids 0/1 = <blank>/<pad>, 2 = word separator
  vocab_word.json     Urdu words -> id (0/1 = <blank>/<pad>)
  vocab_phoneme.json  phonemes (ASCII, lexicon.csv) -> id (0/1 = <blank>/<pad>, 2 = word separator)
  phrase_encodings.csv  per phrase: class id and the char / word / phoneme id sequences (phrase_id only, no Urdu)
  manifest.json       content hash, inputs' hashes, phoneme status (draft until Mahnoor approves the lexicon)
Existing ids are never renumbered: new tokens are appended (models trained on old ids stay valid).

Characters and words come ONLY from the approved phrases.csv (hard rule 15). Phonemes come from data/metadata/lexicon.csv,
drafted from lexicon_draft.py and approved by Mahnoor (`ramz label encode --approve-phonemes --by Mahnoor`).

CTC check: for every labelled clip, the frames at 25 fps inside the SPEAKER'S OWN lip-movement window (padded; the off-camera
prompt is excluded, CLAUDE.md Stage 5) after the model's temporal downsampling must be >= the minimum CTC input length of
the label (label length + one blank between every pair of equal neighbouring tokens).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import unicodedata
from datetime import date
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import REPO_ROOT, resolve_path

SPECIALS = ["<blank>", "<pad>"]
LEXICON_COLUMNS = ["roman", "urdu", "phonemes", "status", "note"]


# ----------------------------------------------------------------------------- tokens
def char_tokens(text: str, sep: str, strip_diacritics: bool) -> list[str]:
    """Characters of the official text; spaces become the word separator. Diacritics (combining marks) dropped if asked."""
    t = unicodedata.normalize("NFC", text)
    if strip_diacritics:
        t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return [sep if c == " " else c for c in t]


def phoneme_tokens(roman: str, lexicon: dict[str, dict], sep: str, with_sep: bool) -> list[str]:
    out: list[str] = []
    for k, w in enumerate(roman.lower().split()):
        if k and with_sep:
            out.append(sep)
        if w not in lexicon:
            raise KeyError(f"word '{w}' is not in lexicon.csv")
        out += lexicon[w]["phonemes"].split()
    return out


def min_ctc_length(tokens: list) -> int:
    """Shortest input a CTC model needs for this label: one frame per token plus a blank between equal neighbours."""
    return len(tokens) + sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)


def extend_vocab(existing: dict[str, int], tokens: list[str], first: list[str]) -> dict[str, int]:
    """Keep every existing id; add the fixed first tokens, then new tokens in sorted order at the end."""
    vocab = dict(existing)
    for t in first + sorted(set(tokens) - set(vocab) - set(first)):
        if t not in vocab:
            vocab[t] = len(vocab)
    return vocab


# ----------------------------------------------------------------------------- lexicon
def draft_lexicon(phrases: list[dict]) -> list[dict]:
    """Lexicon rows for every word of the phrases with official Urdu text: the Urdu word is COPIED from phrases.csv (aligned
    word by word with the Roman text), the phonemes are the DRAFT from lexicon_draft.py."""
    from .lexicon_draft import DRAFT
    rows: dict[str, dict] = {}
    for p in phrases:
        uw, rw = p["urdu"].split(), p["roman"].lower().split()
        if len(uw) != len(rw):
            raise ValueError(f"{p['id']}: Urdu and Roman word counts differ; cannot build the lexicon")
        for u, r in zip(uw, rw):
            if r not in DRAFT:
                raise KeyError(f"no draft phonemes for '{r}' ({p['id']}); add it to lexicon_draft.py")
            ph, note = DRAFT[r]
            rows.setdefault(r, {"roman": r, "urdu": u, "phonemes": ph, "status": "draft", "note": note})
    return [rows[k] for k in sorted(rows)]


def load_lexicon(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {r["roman"]: r for r in csv.DictReader(f)}


def write_lexicon(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEXICON_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def lexicon_hash(lex: dict[str, dict], only_approved: bool = False) -> str:
    """sha256 over 'roman TAB phonemes' lines; with only_approved, over the approved words only (the locked part)."""
    keys = sorted(k for k in lex if not only_approved or lex[k]["status"] == "approved")
    return hashlib.sha256(chr(10).join(f"{k}{chr(9)}{lex[k]['phonemes']}" for k in keys).encode("utf-8")).hexdigest()


def approval_words(cfg: dict, phrases: list[dict]) -> set[str]:
    """Words whose phonemes are approved together: every word of the phrases in `encodings.phoneme_approval_set`
    (the recorded 30-phrase sheet). Words only in other phrases stay provisional until those phrases are recorded."""
    spec = cfg["labels"]["phrase_sets"][cfg["encodings"]["phoneme_approval_set"]]
    return {w for p in phrases if (p.get(spec["column"]) or "").strip() == str(spec["value"]) for w in p["roman"].lower().split()}


def check_lexicon(lex: dict[str, dict], phrases: list[dict]) -> list[str]:
    """Every phrase word present, Urdu spelling equal to phrases.csv, every phoneme token known."""
    from .lexicon_draft import NASAL_SUFFIX, PHONEMES
    out = []
    for p in phrases:
        for u, r in zip(p["urdu"].split(), p["roman"].lower().split()):
            if r not in lex:
                out.append(f"{p['id']}: '{r}' missing from lexicon.csv")
            elif lex[r]["urdu"] != u:
                out.append(f"{p['id']}: lexicon Urdu for '{r}' differs from phrases.csv")
    for r, row in lex.items():
        bad = [t for t in row["phonemes"].split() if t.rstrip(NASAL_SUFFIX) not in PHONEMES]
        if bad:
            out.append(f"'{r}': unknown phoneme token(s) {bad}")
    return out


# ----------------------------------------------------------------------------- encodings
def build_encodings(cfg: dict, phrases: list[dict], lex: dict[str, dict], existing: dict[str, dict]) -> dict[str, Any]:
    from .labels import phrases_for_session  # noqa: F401  (phrase sets are defined with the labels config)
    ec = cfg["encodings"]
    sep = ec["word_separator"]
    sets = cfg["labels"]["phrase_sets"]

    def in_set(p, name):
        spec = sets[name]
        return (p.get(spec["column"]) or "").strip() == str(spec["value"])
    vocab_phr = [p for p in phrases if in_set(p, ec["vocab_set"]) and p["urdu"].strip()]
    class_phr = [p for p in phrases if in_set(p, ec["class_set"])]
    classes = dict(existing.get("classes", {}))
    for p in class_phr:
        if p["id"] not in classes:
            classes[p["id"]] = len(classes)
    rows, all_c, all_w, all_p = [], [], [], []
    for p in vocab_phr:
        c = char_tokens(p["urdu"], sep, ec["strip_diacritics"])
        w = p["urdu"].split()
        ph = phoneme_tokens(p["roman"], lex, sep, ec["phoneme_word_separator"])
        all_c += c
        all_w += w
        all_p += ph
        rows.append({"phrase_id": p["id"], "roman": p["roman"], "chars": c, "words": w, "phonemes": ph})
    vc = extend_vocab(existing.get("vocab_char", {}), all_c, SPECIALS + [sep])
    vw = extend_vocab(existing.get("vocab_word", {}), all_w, SPECIALS)
    vp = extend_vocab(existing.get("vocab_phoneme", {}), all_p, SPECIALS + [sep])
    table = []
    for r in rows:
        table.append({"phrase_id": r["phrase_id"], "class_id": classes.get(r["phrase_id"], ""), "roman": r["roman"],
                      "n_chars": len(r["chars"]), "n_words": len(r["words"]), "n_phonemes": len(r["phonemes"]),
                      "char_ids": " ".join(str(vc[t]) for t in r["chars"]), "word_ids": " ".join(str(vw[t]) for t in r["words"]),
                      "phoneme_ids": " ".join(str(vp[t]) for t in r["phonemes"]), "phonemes": " ".join(r["phonemes"]),
                      "min_ctc_chars": min_ctc_length(r["chars"]), "min_ctc_words": min_ctc_length(r["words"]),
                      "min_ctc_phonemes": min_ctc_length(r["phonemes"])})
    return {"classes": classes, "vocab_char": vc, "vocab_word": vw, "vocab_phoneme": vp, "table": table}


def content_hash(enc: dict, extra: dict) -> str:
    blob = json.dumps({k: enc[k] for k in ("classes", "vocab_char", "vocab_word", "vocab_phoneme", "table")} | extra,
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def write_encodings(out: Path, enc: dict, manifest: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k in ("classes", "vocab_char", "vocab_word", "vocab_phoneme"):
        (out / f"{k}.json").write_text(json.dumps(enc[k], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    cols = list(enc["table"][0])
    with (out / "phrase_encodings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(enc["table"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


def read_existing(out: Path) -> dict[str, dict]:
    ex = {}
    for k in ("classes", "vocab_char", "vocab_word", "vocab_phoneme"):
        p = out / f"{k}.json"
        if p.is_file():
            ex[k] = json.loads(p.read_text(encoding="utf-8"))
    return ex


# ----------------------------------------------------------------------------- CTC check
def lip_window_frames(episodes: list, pad: float, duration: float, fps: float, lo: float = 0.0,
                      hi: Optional[float] = None) -> tuple[int, str]:
    """Frames in the speaker's own lip-movement window (padded), optionally inside [lo, hi]; full range as a fallback."""
    hi = duration if hi is None else hi
    eps = [(max(s, lo), min(e, hi)) for s, e in episodes if e > lo and s < hi]
    if not eps:
        return int(math.floor((hi - lo) * fps)), "full_fallback"
    s, e = max(lo, eps[0][0] - pad), min(hi, eps[-1][1] + pad)
    return int(math.floor((e - s) * fps)), "lip_window"


def ctc_rows(cfg: dict, labels: list[dict], table: dict[str, dict]) -> list[dict]:
    """One row per approved, non-excluded clip: frames after the lip-window trim and the CTC margin per label mode."""
    import pandas as pd
    from .segments import lip_episodes
    fps, pad = cfg["decode"]["target_fps"], cfg["trim"]["pad_s"]
    factors = cfg["ctc"]["check_factors"]
    draft = {r["clip_id"]: r for r in pd.read_parquet(resolve_path(cfg, "labels_draft")).to_dict("records")}
    clips = {r["clip_id"]: r for r in pd.read_parquet(resolve_path(cfg, "clips_table")).to_dict("records")}
    inv = {r["clip_id"]: r for r in pd.read_parquet(resolve_path(cfg, "inventory_parquet")).to_dict("records")}
    lips_dir = resolve_path(cfg, "segments_dir") / "lips"
    cache: dict[str, list] = {}
    out = []
    for r in labels:
        if not r["approved_by"] or str(r["excluded"]) == "1" or not r["phrase_id"]:
            continue
        cid, c = r["clip_id"], clips.get(r["clip_id"], {})
        if c.get("kind") == "segment":
            parent = c["parent_clip_id"]
            if parent not in cache:
                npz = lips_dir / f"{parent}.npz"
                if npz.is_file():
                    d = np.load(npz)
                    cache[parent] = lip_episodes(d["t"], d["aperture"], cfg["segments"]["lips"])
                else:
                    cache[parent] = []
            frames, src = lip_window_frames(cache[parent], pad, float(c["end_s"]), fps, float(c["start_s"]), float(c["end_s"]))
        else:
            eps = json.loads(draft.get(cid, {}).get("lip_episodes") or "[]")
            frames, src = lip_window_frames(eps, pad, float(inv.get(cid, {}).get("duration_s") or 0), fps)
        t = table[r["phrase_id"]]
        row = {"clip_id": cid, "kind": c.get("kind", "file"), "speaker_id": r["speaker_id"], "phrase_id": r["phrase_id"],
               "trim_source": src, "frames": frames}
        for mode in ("chars", "phonemes", "words"):
            need = int(t[f"min_ctc_{mode}"])
            row[f"need_{mode}"] = need
            for f in factors:
                row[f"ok_{mode}_x{f}"] = (frames // f) >= need
            row[f"ratio_{mode}"] = round(frames / need, 2) if need else None
        out.append(row)
    return out


# ----------------------------------------------------------------------------- run
def run(cfg: dict, args) -> int:
    from .labels_pages import _read
    from .text_match import load_phrases
    from .urdu import lock_problem, normalise
    pp = resolve_path(cfg, "phrases_csv")
    problem = lock_problem(pp, resolve_path(cfg, "phrases_lock"))
    if problem:
        print("label encode: official Urdu text not approved:", problem)
        return 1
    phrases = [p for p in load_phrases(pp) if (p.get("urdu") or "").strip()]
    bad = [p["id"] for p in phrases if normalise(p["urdu"]) != p["urdu"]]
    if bad:
        print("label encode: phrases not in the standard form:", bad)
        return 1
    lp = resolve_path(cfg, "lexicon_csv")
    if not lp.is_file():
        write_lexicon(lp, draft_lexicon(phrases))
        print(f"  drafted {lp.relative_to(REPO_ROOT).as_posix()} (status draft: Mahnoor approves the phonemes)")
    lex = load_lexicon(lp)
    probs = check_lexicon(lex, phrases)
    if probs:
        print("label encode: lexicon problems:\n  " + "\n  ".join(probs))
        return 1
    lock_path = resolve_path(cfg, "lexicon_lock")
    if getattr(args, "approve_phonemes", False):
        words = approval_words(cfg, phrases)
        for k, r in lex.items():
            r["status"] = "approved" if k in words else "provisional"
        write_lexicon(lp, [lex[k] for k in sorted(lex)])
        lock_path.write_text(json.dumps({"sha256": lexicon_hash(lex, only_approved=True), "approved_words": len(words),
                                         "provisional_words": len(lex) - len(words),
                                         "phrase_set": cfg["encodings"]["phoneme_approval_set"], "status": "approved",
                                         "approved_by": getattr(args, "by", "") or "", "date": date.today().isoformat()},
                                        indent=1) + chr(10), encoding="utf-8")
        print(f"  phonemes approved and locked for {len(words)} words; {len(lex) - len(words)} words stay provisional")
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else None
    if lock and lock["sha256"] != lexicon_hash(lex, only_approved=True):
        print("label encode: approved phonemes in lexicon.csv changed since they were locked; re-approve with --approve-phonemes")
        return 1
    approved = {k for k, r in lex.items() if r["status"] == "approved"}
    if not lock:
        status = "draft"
    elif approved == set(lex):
        status = "approved"
    else:
        status = f"approved for {len(approved)} words (the 30-phrase sheet), provisional for {len(lex) - len(approved)}"
    out = resolve_path(cfg, "encodings_dir")
    enc = build_encodings(cfg, phrases, lex, read_existing(out))
    from .urdu import urdu_hash
    extra = {"phrases_urdu_sha256": urdu_hash(pp), "lexicon_sha256": lexicon_hash(lex), "phonemes_status": status,
             "encodings_config": cfg["encodings"]}
    manifest = {"content_hash": content_hash(enc, extra), **extra, "classes": len(enc["classes"]),
                "chars": len(enc["vocab_char"]), "words": len(enc["vocab_word"]), "phonemes": len(enc["vocab_phoneme"])}
    write_encodings(out, enc, manifest)
    labels = _read(resolve_path(cfg, "labels_csv"))
    table = {r["phrase_id"]: r for r in enc["table"]}
    rows = ctc_rows(cfg, labels, table)
    import pandas as pd
    cp = resolve_path(cfg, "ctc_check")
    cp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cp, index=False, encoding="utf-8")
    rep = write_report(cfg, enc, manifest, lex, rows)
    f0 = cfg["ctc"]["downsample_factor"]
    short = [r for r in rows if not all(r[f"ok_{m}_x{f0}"] for m in ("chars", "phonemes", "words"))]
    print(f"encodings: {out.relative_to(REPO_ROOT).as_posix()} (hash {manifest['content_hash']}; {manifest['classes']} classes, "
          f"{manifest['chars']} chars, {manifest['words']} words, {manifest['phonemes']} phonemes, phonemes {status})")
    print(f"CTC check: {len(rows)} clips; too short at stride {f0}: {len(short)}; table {cp.relative_to(REPO_ROOT).as_posix()}; report {rep}")
    return 0


def write_report(cfg: dict, enc: dict, manifest: dict, lex: dict[str, dict], rows: list[dict]) -> Path:
    from .inspection_report import _md_table
    factors, f0 = cfg["ctc"]["check_factors"], cfg["ctc"]["downsample_factor"]
    L = ["# Stage 3 encodings and CTC check", "",
         f"Encodings hash `{manifest['content_hash']}` | phonemes **{manifest['phonemes_status']}** | {manifest['classes']} classes, "
         f"{manifest['chars']} character tokens, {manifest['words']} word tokens, {manifest['phonemes']} phoneme tokens "
         "(each incl. <blank>, <pad>; chars and phonemes incl. the word separator). Characters and words come only from phrases.csv.", "",
         "## 1. Phonemes per phrase", "",
         "Status per phrase: approved = every word approved and locked (`data/metadata/lexicon.lock.json`); provisional = at least one "
         "word not approved yet (phrases not recorded yet); draft = nothing approved. "
         "Notation: see `src/preprocessing/lexicon_draft.py` (T/D = retroflex, t/d = dental, kh/th/Th/ph = aspirated, jh/bh = breathy, "
         "R = retroflex flap, N = velar nasal, a trailing ~ = nasalised vowel, E = long ae).", ""]

    def phrase_status(roman: str) -> str:
        st = {lex[w]["status"] for w in roman.lower().split()}
        return "approved" if st == {"approved"} else "provisional" if "approved" in st or "provisional" in st else "draft"
    L.append(_md_table(["phrase", "roman", "phonemes (/ = word break)", "status", "notes"],
                       [[r["phrase_id"], r["roman"], r["phonemes"], phrase_status(r["roman"]),
                         "; ".join(f"{w}: {lex[w]['note']}" for w in r["roman"].lower().split() if lex[w]["note"])] for r in enc["table"]]))
    n = len(rows)
    L += ["", "## 2. CTC length check", "",
          f"{n} approved clips. Frames = 25 fps frames inside the speaker's own lip-movement window, padded {cfg['trim']['pad_s']} s "
          "(the off-camera prompt is never counted). Needed = label length + a blank between equal neighbours. "
          f"Configured model stride (`ctc.downsample_factor`): {f0}.", ""]
    stat = []
    for m in ("chars", "phonemes", "words"):
        fails = {f: sum(1 for r in rows if not r[f"ok_{m}_x{f}"]) for f in factors}
        ratios = [r[f"ratio_{m}"] for r in rows if r[f"ratio_{m}"] is not None]
        stat.append([m, *[fails[f] for f in factors], f"{min(ratios):.2f}" if ratios else "", f"{np.median(ratios):.2f}" if ratios else ""])
    L.append(_md_table(["label", *[f"too short at stride {f}" for f in factors], "min frames/needed", "median frames/needed"], stat))
    short = [r for r in rows if not all(r[f"ok_{m}_x{f0}"] for m in ("chars", "phonemes", "words"))]
    L += ["", f"Clips too short at the configured stride {f0}: " + (", ".join(f"{r['clip_id']} ({r['phrase_id']}, {r['frames']} frames)" for r in short) or "**none**")]
    worst = sorted(rows, key=lambda r: r["ratio_chars"])[:10]
    L += ["", "Tightest clips (characters):", "", _md_table(["clip_id", "kind", "speaker", "phrase", "trim", "frames", "need chars",
                                                            "need phonemes", *[f"chars ok x{f}" for f in factors]],
                                                           [[r["clip_id"], r["kind"], r["speaker_id"], r["phrase_id"], r["trim_source"], r["frames"],
                                                             r["need_chars"], r["need_phonemes"], *["yes" if r[f"ok_chars_x{f}"] else "NO" for f in factors]]
                                                            for r in worst])]
    fb = [r["clip_id"] for r in rows if r["trim_source"] != "lip_window"]
    L += ["", f"Clips without a lip window (full range used): {', '.join(fb) or 'none'}"]
    out = resolve_path(cfg, "reports_dir") / "labels"
    out.mkdir(parents=True, exist_ok=True)
    p = out / "ENCODINGS.md"
    p.write_text(chr(10).join(L) + chr(10), encoding="utf-8")
    t = resolve_path(cfg, "encodings_report_tracked")
    t.write_text(chr(10).join(L) + chr(10), encoding="utf-8")
    return p
