"""Stage 2 outputs for people: session contact sheets (face + audio envelope per clip), take matching for
WhatsApp clips, and reports/sessions/REPORT.md. Sheets show faces: they stay in the git-ignored reports/."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .audio import audio_paths, best_matches, gap_table
from .config import resolve_path
from .inspection_report import _md_table, _rng


def take_matches(rows: list[dict], cfg: dict) -> dict[str, list[tuple[str, float, float]]]:
    """For every WhatsApp file: the most similar recordings among all non-WhatsApp clips (envelope correlation)."""
    hop = cfg["audio"]["envelope_hop_s"]
    envs: dict[str, np.ndarray] = {}
    for r in rows:
        if r["status"] == "ok" and r.get("has_audio_track") and not r.get("duplicate_of"):
            p = audio_paths(cfg, r["clip_id"])[2]
            if p.is_file():
                envs[r["clip_id"]] = np.load(p)
    out = {}
    for r in rows:
        if r.get("source_type") == "whatsapp" and r["clip_id"] in envs:
            others = {c: e for c, e in envs.items() if c != r["clip_id"] and
                      next(x for x in rows if x["clip_id"] == c)["source_type"] != "whatsapp"}
            out[r["clip_id"]] = [(c, s, round(lag * hop, 2)) for c, s, lag in best_matches(envs[r["clip_id"]], others)]
    return out


def render_session_sheets(rows: list[dict], cfg: dict) -> list[Path]:
    """One page (or more) per session: per clip the middle sample frame from Stage 1, and under it the audio
    log-energy envelope with the detected speech regions shaded. Red label = audio flags."""
    import cv2
    sh = cfg["audio_flags"]["sheet"]
    hop = cfg["audio"]["envelope_hop_s"]
    frames = resolve_path(cfg, "inspection_cache") / "frames"
    mid = len(cfg["ingest"]["inspection_frames"]) // 2
    out_dir = resolve_path(cfg, "sessions_reports") / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    tw, th, eh, lh, cols, per = sh["tile_w"], sh["tile_h"], sh["env_h"], sh["label_h"], sh["columns"], sh["clips_per_page"]
    sessions: dict[str, list[dict]] = {}
    for r in rows:
        if r["status"] == "ok":
            sessions.setdefault(r["session_id"], []).append(r)
    written = []
    for sid, srows in sessions.items():
        landscape = sum(r.get("orientation") == "landscape" for r in srows) > len(srows) / 2
        tw, th = (sh["tile_h"] * 2, sh["tile_w"] * 2 * 9 // 16) if landscape else (sh["tile_w"], sh["tile_h"])
        pages = [srows[i:i + per] for i in range(0, len(srows), per)]
        for pi, page in enumerate(pages, 1):
            cols = max(1, min(sh["columns"] if not landscape else 2, len(page)))
            nrow = -(-len(page) // cols)
            cell_h = lh + th + eh + 6
            canvas = np.full((34 + nrow * cell_h, max(cols * (tw + 6), 780), 3), 255, np.uint8)
            cv2.putText(canvas, f"session {sid}  page {pi}/{len(pages)}  files {len(srows)}  (audio; speaker not assigned)",
                        (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            for ci, r in enumerate(page):
                gy, gx = divmod(ci, cols)
                x, y = gx * (tw + 6), 34 + gy * cell_h
                bad = bool(r.get("audio_flags"))
                col = (0, 0, 200) if bad else (0, 110, 0)
                lufs = r.get("loudness_lufs")
                when = (r.get("capture_time") or "")[11:19] or r["filename"][-12:-4]
                cv2.putText(canvas, f"{r['clip_id'][:8]} {when}", (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
                cv2.putText(canvas, f"{'n/a' if lufs is None else f'{lufs:.0f}'}LU snr{(r.get('snr_db') or 0):.0f} "
                            f"{(r.get('speech_duration_s') or 0):.1f}/{(r.get('audio_duration_s') or 0):.1f}s",
                            (x + 2, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
                img = cv2.imread(str(frames / f"{r['clip_id']}_{mid}.jpg"))
                if img is not None:
                    h, w = img.shape[:2]
                    s = min(tw / w, th / h)
                    im = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
                    oy, ox = y + lh + (th - im.shape[0]) // 2, x + (tw - im.shape[1]) // 2
                    canvas[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
                ey = y + lh + th + 3
                cv2.rectangle(canvas, (x, ey), (x + tw - 1, ey + eh - 1), (235, 235, 235), -1)
                envp = audio_paths(cfg, r["clip_id"])[2]
                if r.get("has_audio_track") and envp.is_file():
                    e = np.load(envp)
                    dur = max(len(e) * hop, 1e-6)
                    for s0, s1 in json.loads(r.get("speech_regions") or "[]"):
                        cv2.rectangle(canvas, (x + int(s0 / dur * tw), ey), (x + int(s1 / dur * tw), ey + eh - 1), (190, 235, 190), -1)
                    lo, hi = float(np.percentile(e, 2)), float(e.max())
                    xs = np.linspace(0, len(e) - 1, tw).astype(int)
                    ys = ey + eh - 1 - ((np.clip(e[xs], lo, hi) - lo) / max(hi - lo, 1e-6) * (eh - 2)).astype(int)
                    pts = np.stack([x + np.arange(tw), ys], 1).astype(np.int32)
                    cv2.polylines(canvas, [pts], False, (60, 60, 60), 1, cv2.LINE_AA)
                else:
                    cv2.putText(canvas, "no audio", (x + 4, ey + eh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)
            p = out_dir / f"{sid}_p{pi}.png"
            cv2.imwrite(str(p), canvas)
            written.append(p)
    return written


def write_report(rows: list[dict], cfg: dict, sheets: list[Path], matches: dict, meta: dict, limited: bool) -> Path:
    out = resolve_path(cfg, "sessions_reports")
    out.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r["status"] == "ok"]
    distinct = [r for r in ok if not r.get("duplicate_of")]
    fl = cfg["audio_flags"]
    L = ["# Stage 2 audio and sessions report", "",
         f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} | git {meta.get('git_commit')}"
         f"{' (dirty)' if meta.get('git_dirty') else ''} | config hash {meta.get('config_hash')}", ""]
    if limited:
        L += ["> **PILOT RUN**: only some clips were processed (`--limit` / `--clip-id`). Totals cover processed clips.", ""]
    L += ["Audio is used for QC, trimming and labelling only, never as a model input. WAVs stay in `data/interim/audio/` "
          "and sheets in `reports/` (both git-ignored); nothing leaves this machine.", "", "## 1. Totals", ""]
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["source_type"], []).append(r)
    trows = [[s, len(g), sum(r["status"] == "ok" for r in g), sum(r["status"] == "failed" for r in g),
              sum(r["status"] == "pending" for r in g), sum(bool(r.get("has_audio_track")) for r in g),
              sum(bool(r.get("speech_present")) for r in g), sum(bool(r.get("audio_flags")) for r in g)] for s, g in sorted(by.items())]
    trows.append(["**all**", len(rows), len(ok), sum(r["status"] == "failed" for r in rows), sum(r["status"] == "pending" for r in rows),
                  sum(bool(r.get("has_audio_track")) for r in rows), sum(bool(r.get("speech_present")) for r in rows),
                  sum(bool(r.get("audio_flags")) for r in rows)])
    L.append(_md_table(["source", "files", "processed", "failed", "pending", "audio track", "speech found", "flagged"], trows))

    L += ["", "## 2. Levels by source (distinct processed clips)", "", "Ranges are min / median / max. Loudness is ITU-R BS.1770 "
          "integrated loudness of the mono 16 kHz track (gated, so silence does not pull it down).", ""]
    lrows = []
    for s, g in sorted(by.items()):
        g = [r for r in g if r["status"] == "ok" and not r.get("duplicate_of") and r.get("has_audio_track")]
        if g:
            lrows.append([s, len(g), _rng([r.get("loudness_lufs") for r in g]), _rng([r.get("speech_level_dbfs") for r in g]),
                          _rng([r.get("noise_floor_dbfs") for r in g]), _rng([r.get("snr_db") for r in g]),
                          _rng([r.get("peak_dbfs") for r in g]), sum((r.get("clipped_fraction") or 0) > 0 for r in g),
                          _rng([r.get("speech_duration_s") for r in g], "{:.2f}"), _rng([r.get("lead_in_s") for r in g], "{:.2f}"),
                          _rng([r.get("tail_s") for r in g], "{:.2f}")])
    L.append(_md_table(["source", "n", "loudness LUFS", "speech dBFS", "noise floor dBFS", "SNR dB", "peak dBFS",
                        "files with any clipped sample", "speech s", "lead-in s", "tail s"], lrows))

    want = cfg["quality"]["min_lead_in_s"]
    timed = [r for r in distinct if r.get("lead_in_s") is not None]
    L += ["", f"Lead-in (time before speech starts): {sum(r['lead_in_s'] < want for r in timed)} of {len(timed)} clips have less "
          f"than the wanted {want} s of closed mouth before speaking (median {np.median([r['lead_in_s'] for r in timed]) if timed else 0:.2f} s). "
          "Not a defect, but the recording guide should ask for a pause before each phrase."]
    L += ["", "## 3. Flagged clips", "", f"Placeholders (`audio_flags`): quiet < {fl['quiet_lufs_below']} LUFS, SNR < "
          f"{fl['low_snr_db_below']} dB, clipping > {fl['clipping_fraction_above']:.1%} of samples, speech within "
          f"{fl['min_edge_s']} s of the start or end (may be cut off). Flags inform; they never fail or drop a clip.", ""]
    from collections import Counter
    import re
    c = Counter(re.sub(r"[-0-9.]+", "#", f) for r in rows for f in filter(None, (r.get("audio_flags") or "").split("; ")))
    L += [f"- {n} x {k}" for k, n in c.most_common()] or ["- none"]
    prows = [[r["clip_id"], r["filename"], r["session_id"], r["audio_flags"]] for r in rows if r.get("audio_flags")]
    L += ["", _md_table(["clip_id", "filename", "session", "reasons"], prows) if prows else "_No flagged clips._"]

    gt = gap_table(rows, cfg["sessions"]["gap_candidates_s"])
    g = gt["gaps_s"]
    L += ["", "## 4. Sessions", "", "Sessions are PROVISIONAL groups of one device's files by capture-time gap "
          f"(currently > {cfg['sessions']['session_gap_s']} s starts a new one; WhatsApp files carry a date only and are "
          "grouped per day). They are a helper for Stage 3, never speaker IDs (D010).", "", "### 4.1 Gaps between consecutive files of one device", ""]
    if g.size:
        edges = [0, 10, 30, 60, 90, 120, 180, 300, 3600, float("inf")]
        hist = [[f"{a:g}-{b:g} s" if b != float('inf') else f"> {a:g} s", int(np.sum((g > a) & (g <= b)))] for a, b in zip(edges, edges[1:])]
        L.append(f"{g.size} gaps; median {np.median(g):.1f} s; 90th percentile {np.percentile(g, 90):.1f} s. Largest gaps under 1 h: "
                 + ", ".join(f"{v:.0f} s" for v in g[g < 3600][-8:]) + ".")
        L += ["", _md_table(["gap", "count"], hist), "", _md_table(["threshold (s)", "sessions (timed files)"],
                                                                     [[k, v] for k, v in gt["sessions_per_threshold"].items()])]
    L += ["", "### 4.2 Session sizes vs the recording sheet", ""]
    n_script = cfg["sessions"]["script_size"]
    long_max = cfg["quality"]["duration_s"][1]
    srows, sess = [], {}
    for r in rows:
        sess.setdefault(r["session_id"], []).append(r)
    for sid, gr in sess.items():
        uniq = [r for r in gr if not r.get("duplicate_of")]
        single = [r for r in uniq if (r.get("duration_s") or 0) <= long_max]
        longf = [r for r in uniq if (r.get("duration_s") or 0) > long_max]
        times = sorted(r["capture_time"] for r in gr if r.get("capture_time"))
        srows.append([sid, ", ".join(sorted({r["source_type"] for r in gr})), len(gr), len(uniq), len(single), len(longf),
                      times[0][11:19] if times else "", times[-1][11:19] if times else "",
                      "yes" if single and len(single) % n_script == 0 else "no",
                      sum(bool(r.get("audio_flags")) for r in uniq)])
    L.append(_md_table(["session", "sources", "files", "distinct", "single-phrase clips", "long files", "first", "last",
                        f"= N x {n_script}?", "audio-flagged"], srows))

    L += ["", "## 5. WhatsApp clips vs other recordings (same take?)", "",
          f"Correlation of the speech loudness envelopes (1.0 = identical). >= {fl['same_take_corr']} means the WhatsApp file is "
          "very likely a recompressed copy of that recording; a new take of the same phrase scores much lower.", ""]
    names = {r["clip_id"]: r for r in rows}
    mrows = []
    for cid, ms in matches.items():
        r = names[cid]
        best = ms[0] if ms else None
        mrows.append([r["filename"], *(["; ".join(f"{names[c]['filename']} ({s:.2f}, lag {lag:+.2f} s)" for c, s, lag in ms)]),
                      "same take" if best and best[1] >= fl["same_take_corr"] else "no copy found"])
    L.append(_md_table(["WhatsApp file", "best matches (corr, lag)", "verdict"], mrows) if mrows else "_No WhatsApp clips._")

    L += ["", "## 6. Contact sheets", "", "Each tile: middle sample frame (Stage 1) and the audio envelope with detected speech "
          "shaded green. Red label = audio flags."] + [f"- `{p.relative_to(out).as_posix()}`" for p in sheets]
    notes = out / "notes.md"
    L += ["", "## 7. Notes after viewing the sheets", "",
          notes.read_text(encoding="utf-8").strip() if notes.is_file() else "_To be written after every sheet has been viewed (reports/sessions/notes.md)._"]
    path = out / "REPORT.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
