"""Stage 2: audio and sessions (no labels needed). Audio is for QC, trimming and labelling only, NEVER a model input.

Per distinct clip (duplicates share their clip_id and are processed once):
  - 16 kHz mono PCM WAV in paths.audio_dir/<clip_id>.wav (ffmpeg; the raw file is only read)
  - loudness (ITU-R BS.1770 integrated LUFS on the mono 16 kHz signal), peak and RMS level, clipping,
    noise floor, speech level, SNR, dynamic range
  - speech regions from an energy VAD (`audio` config, same rules as the 2026-11-08 ingest.py)
  - a log-energy envelope (paths.audio_dir/<clip_id>_env.npy) to compare takes, e.g. WhatsApp copies
Quiet or silent audio is FLAGGED, never a failure. A file without an audio track gets a row saying so.

Then, for all files: data/manifests/manifest_audio.parquet (+ .csv), the capture-gap distribution and
session table, take matching for WhatsApp clips, one contact sheet per session (reports/sessions/sheets/)
and reports/sessions/REPORT.md. Speaker IDs are never assigned here.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import REPO_ROOT, config_hash, resolve_path
from .runinfo import is_current, run_metadata, write_sidecar
from .tools import find_tool

STAGE = "audio"
HASH_SECTIONS = ("audio",)


# ----------------------------------------------------------------------------- signal measures
# ITU-R BS.1770-4 K-weighting at 48 kHz (Table 1 and 2 of the standard): pre-filter (high shelf) and RLB high-pass
K_SHELF_48K = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
K_HIGHPASS_48K = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


def integrated_loudness(x: np.ndarray, fs: int) -> Optional[float]:
    """ITU-R BS.1770-4 integrated loudness (LUFS) of a mono signal in [-1, 1]; None if shorter than one block
    or silent. K-weighting = high shelf (+4 dB above ~1.7 kHz) then high-pass (~38 Hz), applied at 48 kHz with the
    standard's coefficients; 400 ms blocks with 75 % overlap; absolute gate -70 LUFS, relative gate -10 LU."""
    from math import gcd

    from scipy.signal import lfilter, resample_poly
    if x.size < int(0.4 * fs):
        return None
    if fs != 48000:   # the standard's K-weighting coefficients are defined at 48 kHz: resample there (16 kHz -> x3)
        g = gcd(48000, fs)
        x, fs = resample_poly(np.asarray(x, np.float64), 48000 // g, fs // g), 48000
    block, step = int(0.4 * fs), int(0.1 * fs)
    y = lfilter(K_SHELF_48K[0], K_SHELF_48K[1], x)
    y = lfilter(K_HIGHPASS_48K[0], K_HIGHPASS_48K[1], y)
    z = np.array([np.mean(y[i:i + block] ** 2) for i in range(0, y.size - block + 1, step)])
    with np.errstate(divide="ignore"):
        lj = -0.691 + 10 * np.log10(z)
    z_abs = z[lj > -70]
    if z_abs.size == 0:
        return None
    gamma_r = -0.691 + 10 * np.log10(z_abs.mean()) - 10
    z_rel = z[(lj > -70) & (lj > gamma_r)]
    return round(float(-0.691 + 10 * np.log10(z_rel.mean())), 2) if z_rel.size else None


def window_db(x: np.ndarray, fs: int, window_s: float) -> np.ndarray:
    """RMS level per non-overlapping window, in dBFS."""
    n = max(1, int(round(window_s * fs)))
    m = x.size // n
    if m == 0:
        return np.array([])
    rms = np.sqrt(np.mean(x[: m * n].reshape(m, n) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-9))


def speech_regions(db: np.ndarray, acfg: dict) -> tuple[list[tuple[float, float]], float, float]:
    """Energy VAD on window levels: speech = windows more than speech_db_above_floor above the noise floor.
    Runs separated by <= bridge_gap_windows are joined, runs shorter than min_segment_windows dropped.
    Returns ([(start_s, end_s), ...], floor_db, dynamic_range_db). No speech is claimed when the dynamic
    range is below min_dynamic_range_db (a flat, noisy or silent track)."""
    if db.size == 0:
        return [], float("nan"), 0.0
    w = acfg["window_s"]
    floor = float(np.percentile(db, acfg["floor_percentile"]))
    rng = float(db.max() - floor)
    if rng < acfg["min_dynamic_range_db"]:
        return [], floor, rng
    act = db > floor + acfg["speech_db_above_floor"]
    runs, start = [], None
    for i, a in enumerate(np.append(act, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            runs.append([start, i])
            start = None
    merged: list[list[int]] = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= acfg["bridge_gap_windows"]:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    regions = [(round(s * w, 3), round(e * w, 3)) for s, e in merged if e - s >= acfg["min_segment_windows"]]
    return regions, floor, rng


def silero_regions(x: np.ndarray, fs: int, scfg: dict) -> Optional[list[tuple[float, float]]]:
    """Speech regions from the Silero VAD (a small neural model shipped inside faster-whisper as ONNX; runs
    locally on the CPU, nothing is downloaded or sent). None when faster-whisper is not installed."""
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError:
        return None
    if fs != 16000:
        raise ValueError("Silero VAD needs 16 kHz audio")
    ts = get_speech_timestamps(np.ascontiguousarray(x, dtype=np.float32), VadOptions(
        threshold=scfg["threshold"], min_silence_duration_ms=scfg["min_silence_ms"],
        min_speech_duration_ms=scfg["min_speech_ms"], speech_pad_ms=0))
    return [(round(t["start"] / fs, 3), round(t["end"] / fs, 3)) for t in ts]


def envelope(x: np.ndarray, fs: int, hop_s: float) -> np.ndarray:
    """Log-energy envelope (dB) with hop `hop_s`, used to recognise the same recording in two files."""
    return window_db(x, fs, hop_s).astype(np.float32)


def measure(x: np.ndarray, fs: int, acfg: dict) -> dict[str, Any]:
    """All Stage 2 numbers for one mono signal in [-1, 1]. Speech regions come from `audio.vad` (silero, falling
    back to energy when faster-whisper is missing); the energy regions are always kept as a second opinion."""
    dur = x.size / fs
    db = window_db(x, fs, acfg["window_s"])
    energy, floor10, rng = speech_regions(db, acfg)
    sil = silero_regions(x, fs, acfg["silero"]) if acfg.get("vad", "silero") == "silero" else None
    regions, method = (sil, "silero") if sil is not None else (energy, "energy")
    w = acfg["window_s"]
    sp = np.zeros(db.size, bool)
    for s, e in regions:
        sp[int(round(s / w)):int(round(e / w))] = True
    # speech level = 90th percentile of the speech windows (the loud parts of the words); noise floor = 10th
    # percentile of all windows. Robust when the VAD marks almost the whole clip as speech (short or noisy clips).
    speech_level = float(np.percentile(db[sp], 90)) if sp.any() else None
    floor = floor10
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    out = {
        "audio_duration_s": round(dur, 3),
        "peak_dbfs": round(20 * math.log10(max(peak, 1e-9)), 2),
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 2),
        "loudness_lufs": integrated_loudness(x, fs),
        "clipped_fraction": round(float(np.mean(np.abs(x) >= acfg["clip_level"])), 6) if x.size else 0.0,
        "noise_floor_dbfs": round(floor, 2) if math.isfinite(floor) else None,
        "speech_level_dbfs": round(speech_level, 2) if speech_level is not None else None,
        "snr_db": round(speech_level - floor, 2) if speech_level is not None else None,
        "dynamic_range_db": round(rng, 2),
        "vad_method": method,
        "speech_present": bool(regions),
        "speech_regions": regions,
        "energy_regions": energy,
        "n_speech_regions": len(regions),
        "speech_start_s": regions[0][0] if regions else None,
        "speech_end_s": regions[-1][1] if regions else None,
        "speech_duration_s": round(sum(e - s for s, e in regions), 3),
    }
    out["lead_in_s"] = out["speech_start_s"]
    out["tail_s"] = round(max(0.0, dur - out["speech_end_s"]), 3) if regions else None
    return out


# ----------------------------------------------------------------------------- per-clip work
def audio_paths(cfg: dict, clip_id: str) -> tuple[Path, Path, Path]:
    base = resolve_path(cfg, "audio_dir")
    return base / f"{clip_id}.wav", base / f"{clip_id}.json", base / f"{clip_id}_env.npy"


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    from scipy.io import wavfile
    fs, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        x = data.astype(np.float32) / 32768.0
    else:
        x = data.astype(np.float32)
    return (x.mean(axis=1) if x.ndim > 1 else x), int(fs)


def extract_wav(src: Path, dst: Path, sample_rate: int) -> bool:
    """16 kHz mono 16-bit PCM WAV. Returns False (no file) when the video has no audio stream."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.wav")
    r = subprocess.run([find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1",
                        "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(tmp)], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        tmp.unlink(missing_ok=True)
        if "does not contain any stream" in r.stderr or "matches no streams" in r.stderr or "Output file is empty" in r.stderr:
            return False
        raise RuntimeError(f"ffmpeg audio extraction failed: {r.stderr.strip()[:300]}")
    if not tmp.is_file() or tmp.stat().st_size <= 44:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dst)
    return True


def process_clip(item: dict) -> dict:
    """Extract and measure one clip. Top level so worker processes can run it."""
    cfg, acfg = item["cfg"], item["cfg"]["audio"]
    wav, rec, env = audio_paths(cfg, item["clip_id"])
    has = extract_wav(Path(item["path"]), wav, acfg["sample_rate"])
    out: dict[str, Any] = {**item["meta"], "clip_id": item["clip_id"], "rel_path": item["rel_path"], "has_audio_track": has}
    if has:
        x, fs = read_wav(wav)
        out["sample_rate"] = fs
        out.update(measure(x, fs, acfg))
        np.save(env, envelope(x, fs, acfg["envelope_hop_s"]))
    write_sidecar(rec, out)
    return {"clip_id": item["clip_id"], "speech_present": out.get("speech_present", False)}


# ----------------------------------------------------------------------------- flags
def audio_flags(row: dict, cfg: dict) -> list[str]:
    """Human-readable audio problems. Placeholders (audio_flags); none of them fails or drops a clip."""
    fl = cfg["audio_flags"]
    if row.get("status") != "ok":
        return [f"not processed ({row.get('status')}): {row.get('error') or 'see failures.csv'}"]
    if not row.get("has_audio_track"):
        return ["no audio track (speech timing and Whisper labelling impossible)"]
    out = []
    if not row.get("speech_present"):
        out.append(f"no speech detected (dynamic range {row.get('dynamic_range_db', 0):.0f} dB)")
    lufs = row.get("loudness_lufs")
    if lufs is None or lufs < fl["quiet_lufs_below"]:
        out.append(f"quiet audio: {'n/a' if lufs is None else f'{lufs:.0f}'} LUFS (< {fl['quiet_lufs_below']})")
    snr = row.get("snr_db")
    if snr is not None and snr < fl["low_snr_db_below"]:
        out.append(f"low SNR: {snr:.0f} dB (< {fl['low_snr_db_below']})")
    cf = row.get("clipped_fraction") or 0.0
    if cf > fl["clipping_fraction_above"]:
        out.append(f"clipping: {cf:.2%} of samples at full scale")
    # cut-off risk only when BOTH detectors put speech at the edge: Silero alone often runs into trailing noise
    energy = row.get("energy_regions")
    energy = json.loads(energy) if isinstance(energy, str) else [list(r) for r in (energy if energy is not None else [])]
    dur = row.get("audio_duration_s") or 0.0
    lead, tail = row.get("lead_in_s"), row.get("tail_s")
    if lead is not None and lead < fl["min_edge_s"] and len(energy) and energy[0][0] < fl["edge_energy_s"]:
        out.append(f"speech from the very start ({lead:.2f} s): beginning may be cut off")
    if tail is not None and tail < fl["min_edge_s"] and len(energy) and dur - energy[-1][1] < fl["edge_energy_s"]:
        out.append(f"speech to the very end (tail {tail:.2f} s): end may be cut off")
    return out


# ----------------------------------------------------------------------------- sessions and takes
def gap_table(rows: list[dict], candidates: list[float]) -> dict[str, Any]:
    """Capture-time gaps between consecutive files of the same device, and the session count for each
    candidate threshold. Duplicate files are left out (same content, same moment)."""
    from datetime import datetime
    by_dev: dict[str, list[datetime]] = {}
    for r in rows:
        if r.get("capture_time") and not r.get("duplicate_of"):
            by_dev.setdefault(r.get("name_type") or r["source_type"], []).append(datetime.fromisoformat(r["capture_time"]))
    per_dev = []
    for ts in by_dev.values():
        ts.sort()
        per_dev.append(np.array([(b - a).total_seconds() for a, b in zip(ts, ts[1:])]))
    counts = {c: int(sum(1 + int(np.sum(g > c)) for g in per_dev)) for c in candidates}
    gaps = np.sort(np.concatenate(per_dev)) if per_dev else np.array([])
    return {"gaps_s": gaps, "sessions_per_threshold": counts}


def best_matches(target: np.ndarray, others: dict[str, np.ndarray], top: int = 3) -> list[tuple[str, float, float]]:
    """Normalised cross-correlation of z-scored log-energy envelopes; (clip_id, max corr, lag_s) best first.
    A file that is a recompressed copy of another recording scores close to 1; a new take of the same phrase
    usually scores much lower."""
    res = []
    for cid, e in others.items():
        c = ncc_valid(np.asarray(target, float), np.asarray(e, float))
        if c is None:
            continue
        k = int(np.argmax(c))
        res.append((cid, round(float(c[k]), 3), k))
    return sorted(res, key=lambda r: -r[1])[:top]


def ncc_valid(x: np.ndarray, y: np.ndarray) -> Optional[np.ndarray]:
    """Pearson correlation of the shorter signal with every same-length window of the longer one (each window
    normalised on its own). Values in [-1, 1]; index = offset in the longer signal. None if too short or flat."""
    a, b = (x, y) if x.size <= y.size else (y, x)
    n = a.size
    if n < 10 or a.std() < 1e-9:
        return None
    a = (a - a.mean()) / a.std()
    cs, cs2 = np.concatenate([[0], np.cumsum(b)]), np.concatenate([[0], np.cumsum(b * b)])
    mu = (cs[n:] - cs[:-n]) / n
    sd = np.sqrt(np.maximum((cs2[n:] - cs2[:-n]) / n - mu ** 2, 0))
    dot = np.correlate(b, a, mode="valid") / n            # mean of a_z * b over each window (a_z has mean 0)
    return np.where(sd > 1e-9, dot / np.maximum(sd, 1e-9), 0.0)


# ----------------------------------------------------------------------------- run
def load_inventory(cfg: dict) -> list[dict]:
    import pandas as pd
    p = resolve_path(cfg, "inventory_parquet")
    if not p.is_file():
        raise FileNotFoundError(f"Stage 1 inventory not found ({p}); run `ramz ingest` first")
    df = pd.read_parquet(p)
    return [{k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()} for r in df.to_dict("records")]


def build_rows(inv: list[dict], cfg: dict, failed: dict[str, str]) -> list[dict]:
    rows = []
    for r in inv:
        base = {k: r.get(k) for k in ("clip_id", "filename", "rel_path", "sha256", "source_type", "name_type",
                                      "session_id", "capture_time", "capture_date", "duplicate_of", "duration_s", "orientation")}
        _, rec, _ = audio_paths(cfg, r["clip_id"])
        if rec.is_file():
            d = json.loads(rec.read_text(encoding="utf-8"))
            d["speech_regions"] = json.dumps(d.get("speech_regions", []))
            d["energy_regions"] = json.dumps(d.get("energy_regions", []))
            keep = {k: v for k, v in d.items() if k not in ("rel_path", "clip_id", "packages", "stage", "config_sections",
                                                           "created_at", "python", "ffmpeg", "seed")}
            rows.append({**base, "status": "ok", **keep})
        elif r["clip_id"] in failed:
            rows.append({**base, "status": "failed", "error": failed[r["clip_id"]]})
        else:
            rows.append({**base, "status": "pending"})
    return rows


def run(cfg: dict, args) -> int:
    """`ramz audio`: extract + measure each distinct clip (cached), then always rebuild manifest, sheets, report."""
    from .failures import read_failures
    from .runner import run_stage
    inv = load_inventory(cfg)
    expected = config_hash(cfg, HASH_SECTIONS)
    meta = run_metadata(cfg, STAGE, HASH_SECTIONS)
    work = [{"clip_id": r["clip_id"], "rel_path": r["rel_path"], "path": str(REPO_ROOT / r["rel_path"]), "cfg": cfg, "meta": meta}
            for r in inv if not r.get("duplicate_of")]

    def done(it: dict) -> bool:
        wav, rec, _ = audio_paths(cfg, it["clip_id"])
        if not rec.is_file():
            return False
        try:
            has = json.loads(rec.read_text(encoding="utf-8")).get("has_audio_track")
        except (OSError, json.JSONDecodeError):
            return False
        return is_current(rec, expected, [wav] if has else [])

    failures_csv = resolve_path(cfg, "failures_csv")
    workers = args.workers or cfg["runtime"]["workers"]
    print(f"[audio] {len(inv)} files ({len(work)} distinct clips); config hash {expected}; workers {workers}")
    summary = run_stage(STAGE, work, process_clip, is_done=done, clip_ids=args.clip_id, limit=args.limit,
                        force=args.force, workers=workers, dry_run=args.dry_run, failures_csv=failures_csv,
                        config_hash=expected, git_commit=meta["git_commit"],
                        progress=lambda cid, ok: print(f"  {cid} {'ok' if ok else 'FAILED'}", flush=True))
    print(summary.line())
    if args.dry_run:
        print("dry run: would process", ", ".join(summary.planned) or "nothing")
        return 0
    failed = {f["clip_id"]: f"{f['error_type']}: {f['message']}" for f in read_failures(failures_csv)
              if f["stage"] == STAGE and f["clip_id"] in summary.failed_ids}
    rows = build_rows(inv, cfg, failed)
    for r in rows:
        r["audio_flags"] = "; ".join(audio_flags(r, cfg)) if r["status"] != "pending" else ""
    from .audio_report import render_session_sheets, take_matches, write_report
    matches = take_matches(rows, cfg)
    pq = write_manifest(rows, cfg)
    sheets = render_session_sheets(rows, cfg)
    limited = bool(args.limit is not None or args.clip_id) or any(r["status"] == "pending" for r in rows)
    report = write_report(rows, cfg, sheets, matches, meta, limited)
    print(f"manifest: {pq} (+ .csv), {len(rows)} rows ({sum(r['status'] == 'ok' for r in rows)} processed)")
    print(f"sheets: {len(sheets)} in {sheets[0].parent if sheets else '-'}")
    print(f"report: {report}")
    return 0 if summary.failed == 0 else 3


def write_manifest(rows: list[dict], cfg: dict) -> Path:
    import pandas as pd
    pq = resolve_path(cfg, "manifest_audio")
    pq.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(pq, index=False)
    df.to_csv(pq.with_suffix(".csv"), index=False, encoding="utf-8")
    return pq
