"""Stage 2b: split long multi-phrase recordings into one segment per phrase. NON-destructive (D013).

For every file longer than quality.duration_s max:
  1. Evidence: Silero speech regions (Stage 2), local Whisper word timestamps (whisper_local.py) and lip movement
     (inner-lip opening from MediaPipe landmarks at segments.lips.fps; cached in segments_dir/lips/).
  2. Utterances: audio regions + Whisper words, merged across pauses shorter than segments.min_pause_s; when the
     recording is quiet (SNR < segments.quiet_snr_db) lip movement leads and audio regions that overlap it join.
     Utterances longer than max_utt_s are split at their quietest point; shorter than min_utt_s are dropped.
  3. Phrase proposal: each utterance's transcript is compared with phrases.csv; the utterances are aligned to the
     recording-sheet order (in_30_phrase_script rows in file order) by dynamic programming that allows missing
     phrases and extra utterances. If the confident text matches contradict that order, the order is not used.
     Every proposal gets a confidence; phrases with no utterance are reported MISSING, never invented.
  4. Outputs: data/manifests/segments.parquet (+ .csv) with time AND frame ranges into the ORIGINAL file (no cutting,
     no re-encode for training), review clips + review page in segments_dir (git-ignored), the review CSV,
     contact sheets in reports/segments/, reports/segments/REPORT.md and data/manifests/clips.parquet (every clip for
     later stages: whole files + segments; long parents are replaced by their segments).
Each segment has its own clip_id = first hex chars of sha256("<parent sha256>|<padded start ms>|<padded end ms>"):
stable for the same range, new when the range changes. segment_id = <parent clip_id>_s<nn> is the readable name.
Labels become final only after Mahnoor approves them (data/metadata/segment_labels.csv, committed).
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import REPO_ROOT, config_hash, resolve_path
from .runinfo import is_current, run_metadata, write_sidecar
from .tools import find_tool

STAGE = "segments"
LIP_HASH_SECTIONS = ("face_model",)


# ----------------------------------------------------------------------------- interval helpers
def merge_intervals(iv: list[tuple[float, float]], max_gap: float) -> list[tuple[float, float]]:
    """Sort and join intervals whose gap is < max_gap (overlaps always join)."""
    out: list[list[float]] = []
    for s, e in sorted((float(a), float(b)) for a, b in iv if b > a):
        if out and s - out[-1][1] < max_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in out]


def overlap_fraction(seg: tuple[float, float], ivs: list[tuple[float, float]]) -> float:
    """Share of `seg` covered by the union of `ivs`."""
    s, e = seg
    if e <= s:
        return 0.0
    cov = sum(max(0.0, min(e, b) - max(s, a)) for a, b in merge_intervals(ivs, 0.0))
    return round(min(1.0, cov / (e - s)), 3)


def split_long(seg: tuple[float, float], env: np.ndarray, hop: float, max_len: float, min_len: float) -> list[tuple[float, float]]:
    """Split an over-long utterance at its quietest envelope point inside the middle 60 %, recursively."""
    s, e = seg
    if e - s <= max_len or env is None or env.size == 0:
        return [seg]
    a, b = s + 0.2 * (e - s), e - 0.2 * (e - s)
    i0, i1 = int(a / hop), min(int(b / hop), env.size)
    if i1 - i0 < 3:
        return [seg]
    k = i0 + int(np.argmin(np.convolve(env[i0:i1], np.ones(5) / 5, mode="same")))
    cut = round(k * hop, 3)
    if cut - s < min_len or e - cut < min_len:
        return [seg]
    return split_long((s, cut), env, hop, max_len, min_len) + split_long((cut, e), env, hop, max_len, min_len)


def lip_episodes(t: np.ndarray, aperture: np.ndarray, lcfg: dict) -> list[tuple[float, float]]:
    """Intervals where the mouth is moving: smoothed inner-lip opening above closed + open_rel * (open - closed),
    where closed/open are the 20th/90th percentiles of this recording. Short gaps bridged, short runs dropped."""
    if aperture.size == 0 or np.all(np.isnan(aperture)):
        return []
    a = np.where(np.isfinite(aperture), aperture, np.nanmedian(aperture))
    k = max(1, int(lcfg["smooth"]))
    a = np.convolve(a, np.ones(k) / k, mode="same")
    closed, opened = np.percentile(a, 20), np.percentile(a, 90)
    moving = a > closed + lcfg["open_rel"] * (opened - closed)
    dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0 / lcfg["fps"]
    runs, start = [], None
    for i, m in enumerate(np.append(moving, False)):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((float(t[start]), float(t[i - 1]) + dt))
            start = None
    runs = merge_intervals(runs, lcfg["bridge_s"])
    return [(s, e) for s, e in runs if e - s >= lcfg["min_run_s"]]


def find_utterances(audio_iv: list, word_iv: list, lips_iv: list, quiet: bool, env: Optional[np.ndarray], hop: float,
                    scfg: dict) -> list[tuple[float, float]]:
    """Utterance intervals from the evidence (see module doc, step 2)."""
    if quiet and lips_iv:
        base = list(lips_iv) + [iv for iv in audio_iv if overlap_fraction(iv, lips_iv) > 0]
    else:
        base = list(audio_iv)
    # Whisper word times drift inside long Whisper segments, so words only fill gaps no detector covered
    base += [iv for iv in word_iv if overlap_fraction(iv, base) == 0]
    merged = merge_intervals(base, scfg["min_pause_s"])
    out: list[tuple[float, float]] = []
    for seg in merged:
        out += split_long(seg, env, hop, scfg["max_utt_s"], scfg["min_utt_s"])
    return [s for s in out if s[1] - s[0] >= scfg["min_utt_s"]]


def pad_ranges(utts: list[tuple[float, float]], pad: float, duration: float) -> list[tuple[float, float]]:
    """Padded ranges that never overlap a neighbour (cut at the midpoint of the pause) and stay inside the file."""
    out = []
    for i, (s, e) in enumerate(utts):
        lo = 0.0 if i == 0 else (utts[i - 1][1] + s) / 2
        hi = duration if i == len(utts) - 1 else (e + utts[i + 1][0]) / 2
        out.append((round(max(lo, s - pad, 0.0), 3), round(min(hi, e + pad, duration), 3)))
    return out


# ----------------------------------------------------------------------------- matching
def align_to_order(S: np.ndarray, skip_penalty: float) -> list[int]:
    """Monotonic alignment of utterances (rows) to the script phrases (columns, in sheet order). Gain = similarity
    for a match, -skip_penalty for an utterance left out (extra/retake/noise) or a phrase left out (missing).
    Returns the phrase index per utterance, -1 = not assigned."""
    n, m = S.shape
    D = np.full((n + 1, m + 1), -np.inf)
    B = np.zeros((n + 1, m + 1), dtype=np.int8)        # 1 = match, 2 = skip utterance, 3 = skip phrase
    D[0, :] = -skip_penalty * np.arange(m + 1)
    D[:, 0] = -skip_penalty * np.arange(n + 1)
    B[1:, 0], B[0, 1:] = 2, 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            opts = (D[i - 1, j - 1] + S[i - 1, j - 1], D[i - 1, j] - skip_penalty, D[i, j - 1] - skip_penalty)
            k = int(np.argmax(opts))
            D[i, j], B[i, j] = opts[k], k + 1
    out = [-1] * n
    i, j = n, m
    while i > 0 or j > 0:
        b = B[i, j]
        if b == 1:
            out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif b == 2:
            i -= 1
        else:
            j -= 1
    return out


def order_check(S: np.ndarray, min_score: float, min_n: int) -> tuple[Optional[bool], Optional[float], int]:
    """Do the confident text matches follow the sheet order? Spearman correlation between utterance position and
    best-matching phrase position over utterances whose best score >= min_score. (None, None, n) when fewer than
    min_n confident matches (the order cannot be tested)."""
    from scipy.stats import spearmanr
    best, top = S.argmax(axis=1), S.max(axis=1)
    idx = np.where(top >= min_score)[0]
    if idx.size < min_n:
        return None, None, int(idx.size)
    rho = float(spearmanr(idx, best[idx]).statistic)
    return bool(rho >= 0.5), round(rho, 3), int(idx.size)


def propose(S_script: np.ndarray, S_all: np.ndarray, script_idx: list[int], mcfg: dict, ccfg: dict) -> dict[str, Any]:
    """Phrase proposal per utterance. S_* are utterances x phrases similarities; script_idx maps script columns to
    columns of S_all. Returns per-utterance proposals plus the order verdict."""
    n = S_script.shape[0]
    plausible, rho, n_conf = order_check(S_script, mcfg["min_text_score"], mcfg["min_confident"]) if n else (None, None, 0)
    if plausible is False:   # confident transcripts contradict the sheet order: text only, distinct phrases
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-S_script)
        assign = [-1] * n
        for i, j in zip(r, c):
            if S_script[i, j] >= mcfg["min_text_score"]:
                assign[i] = int(j)
        mode = "text"
    else:
        assign = align_to_order(S_script, mcfg["skip_penalty"])
        mode = "order+text"
    out = []
    for i in range(n):
        j = assign[i]
        row = S_all[i]
        order_all = np.argsort(row)[::-1]
        best = int(order_all[0]) if row.size else -1
        s_best = float(row[best]) if best >= 0 else 0.0
        second = float(row[order_all[1]]) if row.size > 1 else 0.0
        if j < 0:
            out.append({"phrase_col": None, "score": 0.0, "best_col": best, "best_score": round(s_best, 3), "margin": round(s_best - second, 3),
                        "agree": False, "confidence": 0.0, "level": "none", "source": "unassigned"})
            continue
        col = script_idx[j]
        s = float(row[col])
        agree = best == col
        conf = 0.5 * s + 0.3 * float(agree) + 0.2 * min(1.0, max(0.0, (s_best - second) / 0.2)) * float(agree)
        if mode == "text":
            src = "text"
        elif s >= mcfg["min_text_score"] and agree:
            src = "order+text"
        elif s_best >= mcfg["min_text_score"] and not agree:
            src = "order, text disagrees"
        else:
            src = "order only (weak transcript)"
        level = "high" if conf >= ccfg["high"] else "medium" if conf >= ccfg["medium"] else "low"
        out.append({"phrase_col": col, "score": round(s, 3), "best_col": best, "best_score": round(s_best, 3),
                    "margin": round(s_best - second, 3), "agree": bool(agree), "confidence": round(conf, 3), "level": level, "source": src})
    return {"proposals": out, "mode": mode, "order_ok": plausible, "order_rho": rho, "n_confident": n_conf}


# ----------------------------------------------------------------------------- frames, ids
def packet_times(path: Path) -> np.ndarray:
    """Video packet timestamps (s), sorted, relative to the first frame."""
    r = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=300)
    ts = []
    for line in r.stdout.splitlines():
        try:
            ts.append(float(line.strip().rstrip(",")))
        except ValueError:
            pass
    ts = np.array(sorted(ts))
    return ts - ts[0] if ts.size else ts


def frame_range(start: float, end: float, fps: float, pts: Optional[np.ndarray] = None) -> dict[str, int]:
    """Frame indices for [start, end): at the canonical `fps` (what Stage 4 resamples to) and, if packet times are
    given, in the source file's own frame numbering. End indices are exclusive."""
    out = {"start_frame": int(math.floor(start * fps + 1e-9)), "end_frame": int(math.ceil(end * fps - 1e-9))}
    if pts is not None and pts.size:
        out["src_start_frame"] = int(np.searchsorted(pts, start - 1e-6, side="left"))
        out["src_end_frame"] = int(np.searchsorted(pts, end - 1e-6, side="left"))
    return out


def segment_clip_id(parent_sha256: str, start: float, end: float, n: int) -> str:
    return hashlib.sha256(f"{parent_sha256}|{round(start * 1000)}|{round(end * 1000)}".encode()).hexdigest()[:n]


# ----------------------------------------------------------------------------- lips (cached)
def lip_track(cfg: dict, clip_id: str, path: Path, display_w: int, display_h: int) -> dict[str, np.ndarray]:
    """Inner-lip opening per frame at segments.lips.fps on a downscaled copy (rotation applied by ffmpeg).
    aperture = |landmark 13 - 14| / |61 - 291| (NaN where no face). Cached; reused while config is unchanged."""
    from .inventory import ensure_face_model
    lcfg = cfg["segments"]["lips"]
    base = resolve_path(cfg, "segments_dir") / "lips"
    npz, side = base / f"{clip_id}.npz", base / f"{clip_id}.json"
    h = config_hash({**cfg, "_lips": lcfg}, (*LIP_HASH_SECTIONS, "_lips"))
    if is_current(side, h, [npz]):
        d = np.load(npz)
        return {"t": d["t"], "aperture": d["aperture"]}
    import cv2  # noqa: F401  (mediapipe needs it importable)
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    W = int(lcfg["width"])
    H = int(round(display_h * W / display_w / 2)) * 2
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(ensure_face_model(cfg))), running_mode=vision.RunningMode.VIDEO, num_faces=1))
    proc = subprocess.Popen([find_tool("ffmpeg"), "-v", "error", "-i", str(path), "-an", "-vf", f"fps={lcfg['fps']},scale={W}:{H}",
                             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    size, ap, i = W * H * 3, [], 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)), int(i * 1000 / lcfg["fps"]))
            if r.face_landmarks:
                p = np.array([[q.x * W, q.y * H] for q in r.face_landmarks[0]])
                ap.append(float(np.linalg.norm(p[13] - p[14]) / max(np.linalg.norm(p[61] - p[291]), 1e-6)))
            else:
                ap.append(float("nan"))
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()
        lm.close()
    t = np.arange(len(ap)) / lcfg["fps"]
    a = np.array(ap, dtype=np.float32)
    base.mkdir(parents=True, exist_ok=True)
    np.savez(npz, t=t, aperture=a)
    write_sidecar(side, {"config_hash": h, "clip_id": clip_id, "frames": len(ap), "face_found": round(float(np.isfinite(a).mean()), 3) if a.size else 0})
    return {"t": t, "aperture": a}


# ----------------------------------------------------------------------------- per recording
def segment_recording(row: dict, cfg: dict, phrases: list[dict], transcript: dict, lips: dict, env: Optional[np.ndarray],
                      pts: Optional[np.ndarray], transcribe_range=None) -> tuple[list[dict], dict]:
    """All segments of one long recording (rows for the segments table) and a summary. `transcribe_range(start, end)`
    returns the text of one padded segment (per-segment Whisper); without it the whole-file words are used."""
    from .text_match import score_matrix
    scfg = cfg["segments"]
    hop = cfg["audio"]["envelope_hop_s"]
    dur = float(row.get("audio_duration_s") or row.get("duration_s"))
    audio_iv = [tuple(x) for x in json.loads(row.get("speech_regions") or "[]")]
    words = [w for w in transcript.get("words", []) if w["prob"] >= scfg["word_min_prob"] and w["end"] > w["start"]]
    word_iv = [(w["start"], w["end"]) for w in words]
    lips_iv = lip_episodes(lips["t"], lips["aperture"], scfg["lips"]) if lips else []
    snr = row.get("snr_db")
    quiet = snr is None or snr < scfg["quiet_snr_db"]
    utts = find_utterances(audio_iv, word_iv, lips_iv, quiet, env, hop, scfg)
    padded = pad_ranges(utts, cfg["trim"]["pad_s"], dur)
    if transcribe_range is not None:
        texts = [transcribe_range(ps, pe) for ps, pe in padded]
    else:
        texts = [" ".join(w["word"] for w in words if s <= (w["start"] + w["end"]) / 2 < e).strip() for s, e in utts]
    recorded = [p for p in phrases if (p.get("recorded") or "").strip() == "1"]
    script = [p for p in recorded if (p.get(scfg["match"]["script_column"]) or "").strip() == "1"]
    script_idx = [recorded.index(p) for p in script]
    S_all = score_matrix(texts, [p["urdu"] for p in recorded]) if utts else np.zeros((0, len(recorded)))
    S_script = S_all[:, script_idx] if utts else np.zeros((0, len(script)))
    prop = propose(S_script, S_all, script_idx, scfg["match"], scfg["confidence"])
    fps = cfg["decode"]["target_fps"]
    n_hex = cfg["ingest"]["clip_id_hex_chars"]
    model = transcript.get("model")
    seg_rows = []
    for k, ((s, e), (ps, pe), txt, pr) in enumerate(zip(utts, padded, texts, prop["proposals"]), 1):
        ph = recorded[pr["phrase_col"]] if pr["phrase_col"] is not None else None
        best = recorded[pr["best_col"]] if pr["best_col"] is not None and pr["best_col"] >= 0 else None
        notes = []
        if pr["source"] == "order, text disagrees" and best:
            notes.append(f"transcript fits {best['id']} better ({pr['best_score']:.2f})")
        if best and best.get(scfg["match"]["script_column"], "").strip() != "1" and pr["best_score"] >= scfg["match"]["min_text_score"]:
            notes.append(f"best text match {best['id']} is not on the 30-phrase sheet")
        if not txt:
            notes.append("no words transcribed")
        seg_rows.append({
            "segment_id": f"{row['clip_id']}_s{k:02d}", "clip_id": segment_clip_id(row["sha256"], ps, pe, n_hex),
            "parent_clip_id": row["clip_id"], "parent_rel_path": row["rel_path"], "parent_sha256": row["sha256"],
            "parent_session_id": row.get("session_id"), "seg_index": k,
            "start_s": s, "end_s": e, "pad_s": cfg["trim"]["pad_s"], "padded_start_s": ps, "padded_end_s": pe,
            "duration_s": round(pe - ps, 3), "fps": fps,
            **{f"utt_{k2}": v for k2, v in frame_range(s, e, fps).items()},
            **frame_range(ps, pe, fps, pts),
            "audio_overlap": overlap_fraction((s, e), audio_iv), "lips_overlap": overlap_fraction((s, e), lips_iv),
            "n_words": sum(1 for w in words if s <= (w["start"] + w["end"]) / 2 < e),
            "whisper_text": txt, "whisper_model": model, "needs_recheck": bool(transcript.get("needs_recheck")),
            "proposed_phrase_id": ph["id"] if ph else "", "proposed_roman": ph["roman"] if ph else "",
            "text_score": pr["score"], "best_text_phrase_id": best["id"] if best else "",
            "best_text_score": pr["best_score"], "margin": pr["margin"], "confidence": pr["confidence"],
            "confidence_level": pr["level"], "label_source": pr["source"], "notes": "; ".join(notes),
        })
    used = {r["proposed_phrase_id"] for r in seg_rows if r["proposed_phrase_id"]}
    summary = {
        "parent_clip_id": row["clip_id"], "rel_path": row["rel_path"], "duration_s": round(dur, 2), "snr_db": snr, "quiet": quiet,
        "evidence": {"audio_regions": len(audio_iv), "whisper_words": len(words), "lip_episodes": len(lips_iv),
                     "lips_face_found": round(float(np.isfinite(lips["aperture"]).mean()), 3) if lips and lips["aperture"].size else None},
        "lead": "lips" if quiet and lips_iv else "audio + words",
        "n_segments": len(seg_rows), "mode": prop["mode"], "order_ok": prop["order_ok"], "order_rho": prop["order_rho"],
        "n_confident": prop["n_confident"], "whisper_model": model, "needs_recheck": bool(transcript.get("needs_recheck")),
        "missing": [p["id"] for p in script if p["id"] not in used],
        "unassigned_segments": [r["segment_id"] for r in seg_rows if not r["proposed_phrase_id"]],
        "levels": {lv: sum(r["confidence_level"] == lv for r in seg_rows) for lv in ("high", "medium", "low", "none")},
    }
    return seg_rows, summary


# ----------------------------------------------------------------------------- review outputs
def export_review_clip(src: Path, dst: Path, start: float, end: float, rcfg: dict) -> None:
    """A small H.264 + AAC copy of [start, end) for listening and watching during review ONLY (never training)."""
    if dst.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.mp4")
    subprocess.run([find_tool("ffmpeg"), "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
                    "-vf", f"scale=-2:{rcfg['height']}", "-c:v", "libx264", "-crf", str(rcfg["crf"]), "-preset", "veryfast",
                    "-c:a", "aac", "-b:a", f"{rcfg['audio_kbps']}k", "-movflags", "+faststart", str(tmp)], check=True, timeout=300)
    tmp.replace(dst)


DECISION_COLUMNS = ["segment_id", "reviewed_clip_id", "phrase_id", "decision", "trim_start_s", "reason"]


def load_decisions(cfg: dict) -> dict[str, dict]:
    """Mahnoor's review, interpreted (data/metadata/segment_label_decisions.csv), keyed by the clip_id she reviewed.
    decision: approved | excluded | ask. trim_start_s: seconds cut from the start of the clip she watched (the
    padded start). The raw file she downloaded is kept unchanged in data/metadata/segment_labels.csv."""
    p = resolve_path(cfg, "segment_decisions")
    if not p.is_file():
        return {}
    with p.open(newline="", encoding="utf-8-sig") as f:
        return {r["reviewed_clip_id"]: r for r in csv.DictReader(f) if r.get("reviewed_clip_id")}


def apply_decisions(seg_rows: list[dict], decisions: dict[str, dict], cfg: dict, pts: Optional[np.ndarray] = None) -> None:
    """Attach the review decision to each segment (in place). An approved trim moves the padded start later, so the
    segment's range, frames and content clip_id change; `reviewed_clip_id` keeps the link to what was reviewed.
    Takes are numbered per parent recording and phrase in time order."""
    fps, n_hex = cfg["decode"]["target_fps"], cfg["ingest"]["clip_id_hex_chars"]
    for r in seg_rows:
        r.setdefault("reviewed_clip_id", r["clip_id"])
        d = decisions.get(r["reviewed_clip_id"])
        r["review_decision"] = d["decision"] if d else "not reviewed"
        r["review_reason"] = d["reason"] if d else ""
        r["phrase_id"] = d["phrase_id"] if d and d["decision"] == "approved" else ""
        trim = float(d["trim_start_s"] or 0) if d and d["decision"] == "approved" else 0.0
        r["trim_start_s"] = trim
        if trim > 0:
            ps = round(r["padded_start_s"] + trim, 3)
            if ps >= r["padded_end_s"]:
                raise ValueError(f"{r['segment_id']}: trim {trim} s removes the whole segment")
            r["padded_start_s"] = ps
            r["start_s"] = max(r["start_s"], ps)
            r["duration_s"] = round(r["padded_end_s"] - ps, 3)
            r.update({f"utt_{k}": v for k, v in frame_range(r["start_s"], r["end_s"], fps).items()})
            r.update(frame_range(ps, r["padded_end_s"], fps, pts))
            r["clip_id"] = segment_clip_id(r["parent_sha256"], ps, r["padded_end_s"], n_hex)
    count: dict[tuple, int] = {}
    for r in sorted(seg_rows, key=lambda x: (x["parent_clip_id"], x["start_s"])):
        if r["phrase_id"]:
            k = (r["parent_clip_id"], r["phrase_id"])
            count[k] = count.get(k, 0) + 1
            r["take"] = count[k]
        else:
            r["take"] = None


REVIEW_COLUMNS = ["segment_id", "clip_id", "reviewed_clip_id", "parent_clip_id", "parent_rel_path", "start_s", "end_s",
                  "padded_start_s", "padded_end_s", "trim_start_s", "whisper_text", "proposed_phrase_id", "proposed_roman",
                  "confidence", "confidence_level", "label_source", "whisper_model", "needs_recheck", "notes", "review_clip",
                  "review_decision", "phrase_id", "take", "review_reason"]
LABEL_COLUMNS = ["segment_id", "clip_id", "parent_clip_id", "start_s", "end_s", "phrase_id", "approved", "notes"]


def write_review(seg_rows: list[dict], summaries: list[dict], phrases: list[dict], cfg: dict) -> tuple[Path, Path]:
    """The draft review CSV (data/manifests/) and an HTML page (segments_dir/review.html) to play each segment,
    fix its phrase, approve it and download segment_labels.csv (to be saved in data/metadata/).
    Urdu on the page comes ONLY from phrases.csv by phrase_id (`urdu.official_urdu`). Whisper's text is shown
    separately as a draft, never as the phrase text (hard rule 15)."""
    from .urdu import official_urdu
    rv = resolve_path(cfg, "segments_review_csv")
    rv.parent.mkdir(parents=True, exist_ok=True)
    with rv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(seg_rows)
    official = official_urdu(resolve_path(cfg, "phrases_csv"))
    recorded = [p for p in phrases if (p.get("recorded") or "").strip() == "1"]
    roman = {p["id"]: p["roman"] for p in recorded}
    opts = '<option value="">(not a phrase / unclear)</option>' + "".join(
        f'<option value="{p["id"]}">{p["id"]}  {html.escape(p["roman"])}  ({html.escape(p.get("english", ""))})</option>' for p in recorded)
    seg_dir = resolve_path(cfg, "segments_dir")
    data = []
    for r in seg_rows:
        clip = Path(REPO_ROOT / r["review_clip"]) if r.get("review_clip") else None
        data.append({"segment_id": r["segment_id"], "clip_id": r["clip_id"], "parent_clip_id": r["parent_clip_id"],
                     "start_s": r["padded_start_s"], "end_s": r["padded_end_s"], "whisper_text": r["whisper_text"],
                     "proposed_phrase_id": r["proposed_phrase_id"], "confidence_level": r["confidence_level"],
                     "label_source": r["label_source"], "notes": r["notes"], "decision": r.get("review_decision", "not reviewed"),
                     "reason": r.get("review_reason", ""), "phrase_id": r.get("phrase_id") or r["proposed_phrase_id"],
                     "approved": r.get("review_decision") == "approved",
                     "src": clip.relative_to(seg_dir).as_posix() if clip and clip.is_relative_to(seg_dir) else ""})
    miss = "".join(f"<li><b>{html.escape(s['rel_path'])}</b>: {s['n_segments']} segments; missing from the sheet: "
                   f"{', '.join(s['missing']) or 'none'}</li>" for s in summaries)
    model = html.escape(str(seg_rows[0]["whisper_model"])) if seg_rows else "-"
    recheck = " (to be re-checked with large-v3)" if any(r["needs_recheck"] for r in seg_rows) else ""
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Ramz segment review</title>
<style>body{{font:15px system-ui;margin:16px;max-width:1100px}}.row{{display:flex;gap:14px;align-items:center;border:1px solid #ccc;border-radius:8px;padding:8px;margin:8px 0}}
.low{{border-color:#d33;background:#fff4f4}}.medium{{border-color:#e90;background:#fffaf0}}.none{{border-color:#999;background:#f3f3f3}}.ok{{outline:3px solid #2a2}}
video{{width:240px;border-radius:6px}}small{{color:#555}}.ur{{font-size:22px;direction:rtl}}.wh{{color:#888;font-size:13px}}button{{padding:8px 14px;font-size:15px}}input[type=text]{{width:260px}}</style></head><body>
<h2>Ramz: review the segments of the long recordings</h2>
<p>Play each segment (it includes {cfg['trim']['pad_s']} s padding). Pick the phrase actually spoken, or "(not a phrase / unclear)", tick <b>approved</b>,
and press <b>Download</b>. Save the file as <b>data/metadata/segment_labels.csv</b>. Red = low confidence, orange = medium, grey = no proposal.</p>
<p>The large Urdu line is the <b>official text from phrases.csv</b> for the selected phrase. The grey line is what Whisper <b>{model}</b> heard:
a draft, often misspelled, never used as a label{recheck}. Nothing on this page leaves this computer.</p><ul>{miss}</ul>
<p><button onclick="dl()">Download segment_labels.csv</button> <span id="stat"></span></p><div id="rows"></div>
<script>const D={json.dumps(data, ensure_ascii=False)};const OPTS=`{opts}`;
const OFFICIAL={json.dumps(official, ensure_ascii=False)};const ROMAN={json.dumps(roman, ensure_ascii=False)};
const rows=document.getElementById('rows');
D.forEach((r,i)=>{{const d=document.createElement('div');d.className='row '+r.confidence_level;d.id='r'+i;
d.innerHTML=`<video controls preload="none" src="${{r.src}}"></video><div><b>${{r.segment_id}}</b> <small>${{r.start_s.toFixed(2)}}-${{r.end_s.toFixed(2)}} s | proposed ${{r.proposed_phrase_id||'none'}} (${{r.confidence_level}}, ${{r.label_source}}) | review: ${{r.decision}}</small><br>
<span class="ur" id="u${{i}}"></span> <small id="m${{i}}"></small><br><span class="wh">Whisper heard (draft, not official): ${{r.whisper_text||'(nothing)'}}</span><br><small>${{r.notes||''}} ${{r.reason||''}}</small><br>
<select id="s${{i}}" onchange="chk()">${{OPTS}}</select> <label><input type="checkbox" id="a${{i}}" onchange="chk()"> approved</label>
<input type="text" id="n${{i}}" placeholder="notes (e.g. retake, two phrases)"></div>`;
rows.appendChild(d);document.getElementById('s'+i).value=r.phrase_id;document.getElementById('a'+i).checked=r.approved;}});
function chk(){{let a=0;D.forEach((r,i)=>{{const ok=document.getElementById('a'+i).checked;a+=ok;document.getElementById('r'+i).classList.toggle('ok',ok);
const p=document.getElementById('s'+i).value;document.getElementById('u'+i).textContent=OFFICIAL[p]||'';document.getElementById('m'+i).textContent=p?(p+' '+(ROMAN[p]||'')):'';}});
document.getElementById('stat').textContent=a+' of '+D.length+' approved';}}
function esc(s){{return '"'+String(s).replace(/"/g,'""')+'"';}}
function dl(){{let out='{",".join(LABEL_COLUMNS)}\\n';D.forEach((r,i)=>{{out+=[r.segment_id,r.clip_id,r.parent_clip_id,r.start_s,r.end_s,
document.getElementById('s'+i).value,document.getElementById('a'+i).checked?1:0,esc(document.getElementById('n'+i).value)].join(',')+'\\n';}});
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([out],{{type:'text/csv'}}));a.download='segment_labels.csv';a.click();}}
chk();</script></body></html>"""
    page_path = seg_dir / "review.html"
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(page, encoding="utf-8")
    return rv, page_path


# ----------------------------------------------------------------------------- clips table
def build_clips(inv: list[dict], seg_rows: list[dict], cfg: dict) -> list[dict]:
    """Every clip later stages process: whole files (kind=file), long parents (kind=parent, use=False once they have
    segments) and segments (kind=segment, a time range into the parent). `use` = process it: excluded segments and
    those still awaiting a decision are kept as rows with use=False. Duplicates are kept as rows (use=False) too."""
    long_max = cfg["quality"]["duration_s"][1]
    seg_parents = {r["parent_clip_id"] for r in seg_rows}
    out = []
    for r in inv:
        is_long = (r.get("duration_s") or 0) > long_max
        kind = "parent" if is_long else "file"
        use = not r.get("duplicate_of") and not (is_long and r["clip_id"] in seg_parents)
        out.append({"clip_id": r["clip_id"], "kind": kind, "use": bool(use), "rel_path": r["rel_path"], "parent_clip_id": None,
                    "segment_id": None, "start_s": None, "end_s": None, "start_frame": None, "end_frame": None,
                    "source_type": r["source_type"], "session_id": r.get("session_id"), "duplicate_of": r.get("duplicate_of"),
                    "proposed_phrase_id": None, "phrase_id": None, "take": None, "label_status": "needs Stage 3"})
    src = {r["clip_id"]: r for r in inv}
    status = {"approved": "approved", "excluded": "excluded by reviewer", "ask": "awaiting Mahnoor"}
    for s in seg_rows:
        p = src.get(s["parent_clip_id"], {})
        dec = s.get("review_decision", "not reviewed")
        out.append({"clip_id": s["clip_id"], "kind": "segment", "use": dec in ("approved", "not reviewed"),
                    "rel_path": s["parent_rel_path"], "parent_clip_id": s["parent_clip_id"], "segment_id": s["segment_id"],
                    "start_s": s["padded_start_s"], "end_s": s["padded_end_s"], "start_frame": s["start_frame"], "end_frame": s["end_frame"],
                    "source_type": p.get("source_type"), "session_id": p.get("session_id"), "duplicate_of": None,
                    "proposed_phrase_id": s["proposed_phrase_id"] or None, "phrase_id": s.get("phrase_id") or None,
                    "take": s.get("take"), "label_status": status.get(dec, "proposed (needs review)")})
    return out


def load_clips(cfg: dict, only_used: bool = True) -> list[dict]:
    """The clip list for later stages (data/manifests/clips.parquet): whole files and segments."""
    import pandas as pd
    p = resolve_path(cfg, "clips_table")
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found; run `ramz segments`")
    df = pd.read_parquet(p)
    if only_used:
        df = df[df["use"]]
    return df.to_dict("records")


# ----------------------------------------------------------------------------- run
def run(cfg: dict, args) -> int:
    """`ramz segments`: segment every long recording (Stage 2 must be done)."""
    import pandas as pd
    from .audio import audio_paths, load_inventory, read_wav
    from .segments_report import render_segment_sheets, write_report
    from .text_match import load_phrases
    from .whisper_local import chosen_model, transcribe, transcribe_array
    ma = resolve_path(cfg, "manifest_audio")
    if not ma.is_file():
        raise FileNotFoundError(f"Stage 2 table not found ({ma}); run `ramz audio` first")
    arows = [{k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in r.items()}
             for r in pd.read_parquet(ma).to_dict("records")]
    long_max = cfg["quality"]["duration_s"][1]
    parents = [r for r in arows if (r.get("duration_s") or 0) > long_max and not r.get("duplicate_of") and r.get("status") == "ok"]
    if args.clip_id:
        parents = [r for r in parents if r["clip_id"] in set(args.clip_id)]
    if args.limit is not None:
        parents = parents[:args.limit]
    model, recheck = chosen_model(cfg)
    print(f"[segments] {len(parents)} long recording(s) (> {long_max} s); Whisper {model}{' (draft, needs re-check)' if recheck else ''}")
    if args.dry_run:
        print("dry run: would segment", ", ".join(r["rel_path"] for r in parents) or "nothing")
        return 0
    phrases = load_phrases(resolve_path(cfg, "phrases_csv"))
    decisions = load_decisions(cfg)
    meta = run_metadata(cfg, STAGE, ("segments", "audio", "whisper", "trim", "decode"))
    inv = load_inventory(cfg)
    disp = {r["clip_id"]: (r.get("display_width"), r.get("display_height")) for r in inv}
    all_rows, summaries = [], []
    for r in parents:
        src = REPO_ROOT / r["rel_path"]
        wav, _, envp = audio_paths(cfg, r["clip_id"])
        print(f"  {r['rel_path']}: whisper...", flush=True)
        tr = transcribe(cfg, r["clip_id"], wav, force=args.force)
        print(f"  {r['rel_path']}: lips...", flush=True)
        dw, dh = disp.get(r["clip_id"], (None, None))
        lips = lip_track(cfg, r["clip_id"], src, int(dw or 1920), int(dh or 1080))
        env = np.load(envp) if envp.is_file() else None
        x, fs = read_wav(wav)
        n_hex = cfg["ingest"]["clip_id_hex_chars"]

        def per_segment(ps: float, pe: float, _x=x, _fs=fs, _sha=r["sha256"]) -> str:
            key = segment_clip_id(_sha, ps, pe, n_hex)
            return transcribe_array(cfg, key, _x[int(ps * _fs):int(pe * _fs)], force=args.force)["text"]

        print(f"  {r['rel_path']}: segmenting + per-segment whisper...", flush=True)
        pts = packet_times(src)
        seg_rows, summ = segment_recording(r, cfg, phrases, tr, lips, env, pts, transcribe_range=per_segment)
        apply_decisions(seg_rows, decisions, cfg, pts)
        rc = cfg["segments"]["review"]
        for s in seg_rows:   # named by content id: a trimmed segment gets a fresh review clip
            dst = resolve_path(cfg, "segments_dir") / "clips" / f"{s['segment_id']}_{s['clip_id']}.mp4"
            export_review_clip(src, dst, s["padded_start_s"], s["padded_end_s"], rc)
            s["review_clip"] = dst.relative_to(REPO_ROOT).as_posix()
        summ["seconds_whisper"], summ["whisper_peak_memory_gb"] = tr.get("seconds"), tr.get("peak_memory_gb")
        print(f"  {r['rel_path']}: {len(seg_rows)} segments; levels {summ['levels']}; missing {len(summ['missing'])}", flush=True)
        all_rows += seg_rows
        summaries.append(summ)
    for s in all_rows:
        s["config_hash"], s["git_commit"] = meta["config_hash"], meta["git_commit"]
    tbl = resolve_path(cfg, "segments_table")
    tbl.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    df.to_parquet(tbl, index=False)
    df.to_csv(tbl.with_suffix(".csv"), index=False, encoding="utf-8")
    rv, page = write_review(all_rows, summaries, phrases, cfg)
    clips = pd.DataFrame(build_clips(inv, all_rows, cfg))
    ct = resolve_path(cfg, "clips_table")
    clips.to_parquet(ct, index=False)
    clips.to_csv(ct.with_suffix(".csv"), index=False, encoding="utf-8")
    sheets = render_segment_sheets(all_rows, cfg)
    report = write_report(all_rows, summaries, phrases, cfg, sheets, meta)
    (resolve_path(cfg, "segments_dir") / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"segments: {tbl} (+ .csv), {len(all_rows)} rows")
    print(f"review: {page} (save the download as {resolve_path(cfg, 'segment_labels').relative_to(REPO_ROOT).as_posix()}); draft {rv}")
    n_files = int(((clips["kind"] == "file") & clips["use"]).sum())
    n_seg = int(((clips["kind"] == "segment") & clips["use"]).sum())
    print(f"clips: {ct} ({int(clips['use'].sum())} to use = {n_files} whole files + {n_seg} segments; "
          f"{int((clips['kind'] == 'segment').sum()) - n_seg} segments excluded or awaiting review)")
    print(f"sheets: {len(sheets)}; report: {report}")
    return 0
