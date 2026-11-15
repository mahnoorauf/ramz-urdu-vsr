"""Stage 3: speakers and labels for every clip in use (whole files + approved segments).

  ramz label speakers   build the speaker page (data/interim/labels/speakers.html); suggestions come from device and
                        session ONLY. Mahnoor assigns the IDs and saves data/metadata/speakers.csv; re-running then
                        checks the file and prints clips per speaker.
  ramz label draft      automatic label proposals for the whole files (segments are already reviewed): filename label
                        where the name has one, else local Whisper on that clip alone, keeping only the words that line
                        up with this speaker's lip movement, matched against phrases.csv with a confidence. Flags:
                        low confidence, disagreement with an earlier/filename label, background voices, start cut off.
                        Builds the label review page and the blind golden-set page.
  ramz label finalize   data/metadata/labels.csv from the segment review, Mahnoor's label review and golden labels and
                        speakers.csv, plus the coverage report (reports/labels/REPORT.md).
Labels store phrase_id only; Urdu text always comes from phrases.csv (hard rule 15). Whisper text = whisper_text, a draft.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import REPO_ROOT, resolve_path

STAGE = "label"
SPEAKER_RE = re.compile(r"^S\d{2,3}$")
SPEAKER_COLUMNS = ["clip_id", "kind", "segment_id", "parent_clip_id", "rel_path", "session_id", "speaker_id",
                   "gender", "beard", "glasses", "notes"]
REVIEW_COLUMNS = ["clip_id", "decision", "phrase_id", "reason"]          # decision: approve | wrong_phrase | exclude
GOLDEN_COLUMNS = ["clip_id", "phrase_id", "notes"]
LABEL_COLUMNS = ["clip_id", "parent_clip_id", "speaker_id", "phrase_id", "take", "label_source", "confidence", "approved_by",
                 "excluded", "exclude_reason", "needs_large_v3_check"]


def _nan_to_none(rows: list[dict]) -> list[dict]:
    return [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()} for r in rows]


# ----------------------------------------------------------------------------- clips
def clip_rows(cfg: dict) -> tuple[list[dict], list[dict]]:
    """(clips in use, duplicate files) from data/manifests/clips.parquet. Duplicates are byte copies of a clip in
    use: they inherit its speaker and label and are never labelled on their own."""
    import pandas as pd
    p = resolve_path(cfg, "clips_table")
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found; run `ramz segments` first")
    rows = _nan_to_none(pd.read_parquet(p).to_dict("records"))
    return [r for r in rows if r["use"]], [r for r in rows if not r["use"] and r.get("duplicate_of")]


def capture_order(cfg: dict) -> dict[str, str]:
    """clip_id -> capture time (or date) for sorting; segments sort inside their parent by start time."""
    import pandas as pd
    inv = pd.read_parquet(resolve_path(cfg, "inventory_parquet"))
    out = {}
    for r in inv.itertuples():
        t = r.capture_time if isinstance(r.capture_time, str) else None
        d = r.capture_date if isinstance(r.capture_date, str) else None
        out[r.clip_id] = t or d or "9999"     # WhatsApp: date only
    return out


def suggest_speakers(clips: list[dict], order: dict[str, str]) -> dict[str, str]:
    """Suggested speaker ID per clip from DEVICE + SESSION ONLY: one ID per session, numbered in capture order
    (sessions without a time of day, i.e. WhatsApp, last). Never a judgement about who is who."""
    first: dict[str, str] = {}
    for c in clips:
        t = order.get(c.get("parent_clip_id") or c["clip_id"], "9999")
        first[c["session_id"]] = min(first.get(c["session_id"], "9999"), t)
    sessions = sorted(first, key=lambda s: (first[s] == "9999" or "T" not in first[s], first[s], s))
    ids = {s: f"S{i:02d}" for i, s in enumerate(sessions, 1)}
    return {c["clip_id"]: ids[c["session_id"]] for c in clips}


def load_speakers(cfg: dict) -> dict[str, dict]:
    p = resolve_path(cfg, "speakers_csv")
    if not p.is_file():
        return {}
    with p.open(newline="", encoding="utf-8-sig") as f:
        return {r["clip_id"]: r for r in csv.DictReader(f) if r.get("clip_id")}


def check_speakers(speakers: dict[str, dict], clips: list[dict]) -> list[str]:
    """Problems in speakers.csv: clips without an ID, malformed IDs, unknown clips, and attributes that differ
    between clips of the same speaker (each person has ONE ID and one set of attributes)."""
    out = []
    used = {c["clip_id"] for c in clips}
    missing = [c for c in used if not (speakers.get(c, {}).get("speaker_id") or "").strip()]
    if missing:
        out.append(f"{len(missing)} clip(s) in use have no speaker ID")
    bad = sorted({r["speaker_id"] for r in speakers.values() if r.get("speaker_id") and not SPEAKER_RE.match(r["speaker_id"].strip())})
    if bad:
        out.append(f"speaker IDs not in the form S01: {', '.join(bad)}")
    unknown = sorted(set(speakers) - used)
    if unknown:
        out.append(f"{len(unknown)} row(s) for clips not in use (ignored): {', '.join(unknown[:5])}")
    by: dict[str, dict[str, set]] = {}
    for r in speakers.values():
        sid = (r.get("speaker_id") or "").strip()
        if sid:
            for a in ("gender", "beard", "glasses"):
                by.setdefault(sid, {}).setdefault(a, set()).add((r.get(a) or "").strip())
    for sid, attrs in sorted(by.items()):
        for a, vals in attrs.items():
            if len(vals - {""}) > 1:
                out.append(f"{sid}: {a} differs between its clips ({', '.join(sorted(vals - {''}))})")
    return out


def speaker_counts(speakers: dict[str, dict], clips: list[dict]) -> dict[str, dict[str, int]]:
    """speaker -> {files, segments, whatsapp, total} over the clips in use."""
    out: dict[str, dict[str, int]] = {}
    for c in clips:
        sid = (speakers.get(c["clip_id"], {}).get("speaker_id") or "?").strip() or "?"
        d = out.setdefault(sid, {"files": 0, "segments": 0, "whatsapp": 0, "total": 0})
        d["segments" if c["kind"] == "segment" else "files"] += 1
        d["whatsapp"] += c.get("source_type") == "whatsapp"
        d["total"] += 1
    return dict(sorted(out.items()))


def speaker_thumbs(cfg: dict, clips: list[dict]) -> dict[str, str]:
    """clip_id -> thumbnail path relative to labels_dir: Stage 1 middle frame for files, a frame grabbed at the middle of
    the segment for segments (cached in labels_dir/thumbs/)."""
    import cv2
    from .inventory import grab_frame
    base = resolve_path(cfg, "labels_dir")
    frames = resolve_path(cfg, "inspection_cache") / "frames"
    mid = len(cfg["ingest"]["inspection_frames"]) // 2
    out = {}
    for c in clips:
        if c["kind"] == "segment":
            p = base / "thumbs" / f"{c['clip_id']}.jpg"
            if not p.is_file():
                img = grab_frame(REPO_ROOT / c["rel_path"], (c["start_s"] + c["end_s"]) / 2)
                if img is not None:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    h = cfg["ingest"]["thumb_height_px"]
                    cv2.imwrite(str(p), cv2.resize(img, (max(1, int(img.shape[1] * h / img.shape[0])), h), interpolation=cv2.INTER_AREA))
        else:
            p = frames / f"{c['clip_id']}_{mid}.jpg"
        out[c["clip_id"]] = Path(_relpath(p, base)).as_posix() if p.is_file() else ""
    return out


def _relpath(p: Path, base: Path) -> str:
    import os
    return os.path.relpath(p, base)


# ----------------------------------------------------------------------------- whole-file label proposals
def filename_label(name: str, patterns: list[str]) -> Optional[dict]:
    for pat in patterns or []:
        m = re.search(pat, name)
        if m and m.groupdict().get("phrase"):
            g = m.groupdict()
            return {"phrase_id": f"P{int(g['phrase']):02d}", "speaker": g.get("speaker"), "take": g.get("take")}
    return None


def earlier_labels(cfg: dict) -> dict[str, str]:
    """clip_id -> phrase_id confirmed by Mahnoor on 2026-11-08 (legacy pilot labels.csv), matched by filename."""
    import pandas as pd
    p = resolve_path(cfg, "legacy_labels")
    if not p.is_file():
        return {}
    inv = pd.read_parquet(resolve_path(cfg, "inventory_parquet"))
    by_name: dict[str, set] = {}
    for r in inv.itertuples():
        by_name.setdefault(r.filename, set()).add(r.clip_id)
    out = {}
    with p.open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            for cid in by_name.get(r["file"], ()):
                out[cid] = r["phrase_id"]
    return out


def lip_words(words: list[dict], lip_iv: list[tuple[float, float]], pad: float) -> list[dict]:
    """Words whose middle lies inside this speaker's lip movement (padded): speech the person in the video said."""
    return [w for w in words if any(a - pad <= (w["start"] + w["end"]) / 2 <= b + pad for a, b in lip_iv)]


def lip_sync(words: list[dict], lip_iv: list[tuple[float, float]], pad: float) -> Optional[float]:
    """Share of the transcribed word time that falls inside the (padded) lip movement; None without words."""
    from .segments import overlap_fraction
    tot = sum(w["end"] - w["start"] for w in words if w["end"] > w["start"])
    if tot <= 0:
        return None
    padded = [(a - pad, b + pad) for a, b in lip_iv]
    inside = sum(overlap_fraction((w["start"], w["end"]), padded) * (w["end"] - w["start"]) for w in words if w["end"] > w["start"])
    return round(inside / tot, 3)


def speech_outside_lips(regions: list, lip_iv: list[tuple[float, float]], pad: float) -> float:
    """Seconds of detected speech (Silero) while this speaker's lips are NOT moving: someone else talking."""
    from .segments import overlap_fraction
    padded = [(a - pad, b + pad) for a, b in lip_iv]
    return round(sum((e - s) * (1 - overlap_fraction((s, e), padded)) for s, e in regions if e > s), 3)


def propose_phrase(text: str, phrases: list[dict], ccfg: dict) -> dict[str, Any]:
    """Best recorded phrase for a transcript: similarity score, margin over the second best, confidence and level.
    confidence = 0.7 x score + 0.3 x min(1, margin / 0.2)."""
    from .text_match import score_matrix
    if not text.strip():
        return {"phrase_id": "", "score": 0.0, "margin": 0.0, "second_id": "", "confidence": 0.0, "level": "none"}
    s = score_matrix([text], [p["urdu"] for p in phrases])[0]
    order = np.argsort(s)[::-1]
    best, second = int(order[0]), int(order[1]) if s.size > 1 else int(order[0])
    margin = float(s[best] - s[second]) if s.size > 1 else float(s[best])
    conf = 0.7 * float(s[best]) + 0.3 * min(1.0, max(0.0, margin) / 0.2)
    level = "high" if conf >= ccfg["high"] else "medium" if conf >= ccfg["medium"] else "low"
    return {"phrase_id": phrases[best]["id"], "score": round(float(s[best]), 3), "margin": round(margin, 3),
            "second_id": phrases[second]["id"], "confidence": round(conf, 3), "level": level}


def draft_clip(item: dict) -> dict:
    """Proposal for one whole file (runs in the stage runner; Whisper is loaded once per process)."""
    from .audio import audio_paths
    from .segments import lip_episodes, lip_track
    from .whisper_local import chosen_model, transcribe
    cfg, lc = item["cfg"], item["cfg"]["labels"]
    c, phrases = item["clip"], item["phrases"]
    wav = audio_paths(cfg, c["clip_id"])[0]
    out: dict[str, Any] = {"clip_id": c["clip_id"], "rel_path": c["rel_path"], "session_id": c["session_id"],
                           "source_type": c["source_type"], "filename": Path(c["rel_path"]).name}
    fl = filename_label(out["filename"], lc["filename_patterns"])
    out["filename_phrase_id"] = fl["phrase_id"] if fl else ""
    out["earlier_phrase_id"] = item.get("earlier") or ""
    lips = lip_track(cfg, c["clip_id"], REPO_ROOT / c["rel_path"], int(item.get("w") or 1080), int(item.get("h") or 1920))
    lip_iv = lip_episodes(lips["t"], lips["aperture"], cfg["segments"]["lips"])
    out["lip_episodes"] = json.dumps(lip_iv)
    out["face_found"] = round(float(np.isfinite(lips["aperture"]).mean()), 3) if lips["aperture"].size else 0.0
    from .audio import read_wav
    from .whisper_local import transcribe_array
    model, recheck = chosen_model(cfg)
    tr = transcribe(cfg, c["clip_id"], wav) if wav.is_file() else {"words": [], "segments": [], "model": model, "needs_recheck": recheck}
    words = tr.get("words", [])
    out["whisper_text"] = " ".join(w["word"] for w in words).strip()          # whole clip, every voice (draft)
    out["whisper_model"], out["needs_large_v3_check"] = tr.get("model", model), bool(tr.get("needs_recheck", recheck))
    pad = lc["lip_pad_s"]
    if lip_iv and wav.is_file():
        # what THIS speaker said: Whisper on the stretch where their lips move only (an off-camera voice reading the phrase
        # aloud before the speaker repeats it is common in these recordings)
        x, fs = read_wav(wav)
        s, e = max(0.0, lip_iv[0][0] - pad), min(x.size / fs, lip_iv[-1][1] + pad)
        out["lip_window_s"] = [round(s, 3), round(e, 3)]
        out["whisper_lip_text"] = transcribe_array(cfg, f"{c['clip_id']}_lips_{round(s * 1000)}_{round(e * 1000)}",
                                                   x[int(s * fs):int(e * fs)])["text"]
    else:
        out["lip_window_s"], out["whisper_lip_text"] = None, ""
    out["lip_sync"] = lip_sync(words, lip_iv, pad) if lip_iv else None
    regions = json.loads(item.get("speech_regions") or "[]")
    out["speech_outside_lips_s"] = speech_outside_lips(regions, lip_iv, pad) if lip_iv else None
    w_prop = propose_phrase(out["whisper_lip_text"], phrases, lc["confidence"])
    whole = propose_phrase(out["whisper_text"], phrases, lc["confidence"])
    out.update({f"whisper_{k}": v for k, v in w_prop.items()})
    out["whole_clip_phrase_id"], out["whole_clip_score"] = whole["phrase_id"], whole["score"]
    flags = []
    if whole["phrase_id"] and w_prop["phrase_id"] and whole["phrase_id"] != w_prop["phrase_id"] and whole["score"] >= cfg["segments"]["match"]["min_text_score"]:
        flags.append(f"whole clip (incl. other voices) sounds like {whole['phrase_id']} ({whole['score']:.2f}), "
                     f"this speaker's lip window like {w_prop['phrase_id']} ({w_prop['score']:.2f})")
    if fl:
        out.update(proposed_phrase_id=fl["phrase_id"], label_source="filename", confidence=1.0, level="high")
        if w_prop["phrase_id"] and w_prop["phrase_id"] != fl["phrase_id"]:
            flags.append(f"filename says {fl['phrase_id']}, Whisper says {w_prop['phrase_id']}")
    else:
        out.update(proposed_phrase_id=w_prop["phrase_id"], label_source="whisper", confidence=w_prop["confidence"], level=w_prop["level"])
    if out["earlier_phrase_id"] and out["earlier_phrase_id"] != out["proposed_phrase_id"]:
        flags.append(f"earlier confirmed label (2026-11-08) is {out['earlier_phrase_id']}, proposal is {out['proposed_phrase_id'] or 'none'}")
    if out["level"] != "high":
        flags.append(f"{out['level']} confidence ({out['confidence']:.2f})")
    if not lip_iv:
        flags.append("no lip movement found: speech cannot be checked against the lips")
    elif out["lip_sync"] is not None and out["lip_sync"] < lc["lip_sync_min"]:
        flags.append(f"only {out['lip_sync']:.0%} of the whole-clip transcript lines up with this speaker's lips (label uses the lip window)")
    if out["speech_outside_lips_s"] and out["speech_outside_lips_s"] > lc["background_speech_s"]:
        flags.append(f"another voice (off camera or background): {out['speech_outside_lips_s']:.1f} s of speech while the lips are still")
    if lip_iv and lip_iv[0][0] <= lc["cut_start_s"]:
        flags.append("start may be cut off: lips already moving in the first frame")
    if "beginning may be cut off" in (item.get("audio_flags") or ""):
        flags.append("start may be cut off: speech from the very start (audio)")
    out["flags"] = "; ".join(flags)
    return out


def select_golden(rows: list[dict], n: int, seed: int, group_of: Optional[dict[str, str]] = None) -> list[str]:
    """n whole files for blind labelling, spread across speakers (`group_of`: clip_id -> speaker_id; sessions when no
    speakers are known): round-robin over the groups in a seeded random order, one seeded random clip per group per round.
    Clips with an earlier confirmed label are left out (already known)."""
    rng = np.random.default_rng(seed)
    by: dict[str, list[str]] = {}
    for r in sorted(rows, key=lambda r: r["clip_id"]):
        if not r.get("earlier_phrase_id"):
            key = (group_of or {}).get(r["clip_id"]) or r["session_id"]
            by.setdefault(key, []).append(r["clip_id"])
    for v in by.values():
        rng.shuffle(v)
    sessions = sorted(by)
    rng.shuffle(sessions)
    out: list[str] = []
    while len(out) < n and any(by.values()):
        for s in sessions:
            if by[s] and len(out) < n:
                out.append(by[s].pop())
    return out


# ----------------------------------------------------------------------------- final labels
def _read(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_labels(cfg: dict, clips: list[dict], draft: dict[str, dict], seg_rows: list[dict], speakers: dict[str, dict],
                 review: dict[str, dict], golden: dict[str, dict], golden_ids: set[str]) -> list[dict]:
    """One row per clip in use. Segments: the reviewed segment label (segment_review). Golden-set files: Mahnoor's blind
    label (manual). Other files: the proposal once approved (filename/whisper), or her correction (manual), or excluded.
    Files without a decision yet are listed with an empty approved_by (not usable for training)."""
    seg = {s["clip_id"]: s for s in seg_rows}
    out = []
    for c in clips:
        cid = c["clip_id"]
        spk = (speakers.get(cid, {}).get("speaker_id") or "").strip()
        row = {"clip_id": cid, "parent_clip_id": c.get("parent_clip_id") or "", "speaker_id": spk, "phrase_id": "", "take": "",
               "label_source": "", "confidence": "", "approved_by": "", "excluded": 0, "exclude_reason": "", "needs_large_v3_check": 0}
        if c["kind"] == "segment":
            s = seg.get(cid, {})
            row.update(phrase_id=s.get("phrase_id") or c.get("phrase_id") or "", label_source="segment_review",
                       confidence=s.get("confidence", ""), approved_by="Mahnoor", needs_large_v3_check=0)
        else:
            d, rv, gd = draft.get(cid, {}), review.get(cid), golden.get(cid)
            row["confidence"] = d.get("confidence", "")
            if cid in golden_ids and gd and gd.get("phrase_id"):
                row.update(phrase_id=gd["phrase_id"], label_source="manual", approved_by="Mahnoor (blind golden set)")
            elif cid in golden_ids and gd is not None and not gd.get("phrase_id"):
                row.update(excluded=1, exclude_reason=gd.get("notes") or "golden set: no phrase", approved_by="Mahnoor")
            elif rv and rv["decision"] == "approve":
                row.update(phrase_id=d.get("proposed_phrase_id", ""), label_source=d.get("label_source", "whisper"), approved_by="Mahnoor",
                           needs_large_v3_check=int(d.get("label_source") == "whisper" and bool(d.get("needs_large_v3_check"))))
            elif rv and rv["decision"] == "wrong_phrase":
                row.update(phrase_id=rv["phrase_id"], label_source="manual", approved_by="Mahnoor")
            elif rv and rv["decision"] == "exclude":
                row.update(excluded=1, exclude_reason=rv.get("reason") or "excluded in review", approved_by="Mahnoor")
            else:
                row.update(phrase_id=d.get("proposed_phrase_id", ""), label_source=d.get("label_source", ""),
                           needs_large_v3_check=int(bool(d.get("needs_large_v3_check"))))
        out.append(row)
    count: dict[tuple, int] = {}
    for r in out:   # takes per speaker and phrase (approved, not excluded)
        if r["approved_by"] and not r["excluded"] and r["phrase_id"] and r["speaker_id"]:
            k = (r["speaker_id"], r["phrase_id"])
            count[k] = count.get(k, 0) + 1
            r["take"] = count[k]
    return out


def coverage(labels: list[dict], phrase_ids: list[str]) -> dict[str, Any]:
    """Approved, non-excluded labels: clips per speaker, per phrase, the phrase x speaker table, thin phrases."""
    ok = [r for r in labels if r["approved_by"] and not r["excluded"] and r["phrase_id"]]
    speakers = sorted({r["speaker_id"] for r in ok if r["speaker_id"]})
    table = {p: {s: 0 for s in speakers} for p in phrase_ids}
    for r in ok:
        if r["phrase_id"] in table and r["speaker_id"] in table[r["phrase_id"]]:
            table[r["phrase_id"]][r["speaker_id"]] += 1
    per_speaker = {s: sum(table[p][s] for p in phrase_ids) for s in speakers}
    per_phrase = {p: sum(table[p].values()) for p in phrase_ids}
    n_spk = {p: sum(1 for v in table[p].values() if v) for p in phrase_ids}
    return {"speakers": speakers, "table": table, "per_speaker": per_speaker, "per_phrase": per_phrase, "speakers_per_phrase": n_spk}
