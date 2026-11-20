"""Stage 2b outputs for people: one contact sheet per long recording (first / middle / last frame of every segment
with its proposed phrase) and reports/segments/REPORT.md. Sheets show faces: they stay in the git-ignored reports/."""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, resolve_path
from .inspection_report import _md_table


def render_segment_sheets(seg_rows: list[dict], cfg: dict) -> list[Path]:
    import cv2
    from .inventory import grab_frame
    sh = cfg["segments"]["sheet"]
    out_dir = resolve_path(cfg, "reports_dir") / "segments" / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    th, per, lab = sh["thumb_h"], sh["rows_per_page"], 380
    written = []
    parents: dict[str, list[dict]] = {}
    for r in seg_rows:
        parents.setdefault(r["parent_clip_id"], []).append(r)
    for pid, rows in parents.items():
        src = REPO_ROOT / rows[0]["parent_rel_path"]
        pages = [rows[i:i + per] for i in range(0, len(rows), per)]
        for pi, page in enumerate(pages, 1):
            tiles = []
            for r in page:
                imgs = []
                for t in (r["padded_start_s"] + 0.05, (r["start_s"] + r["end_s"]) / 2, r["padded_end_s"] - 0.05):
                    try:
                        f = grab_frame(src, t)
                    except (OSError, subprocess.SubprocessError):   # a slow/failed ffmpeg call never stops the sheet
                        f = None
                    if f is None:
                        f = np.full((th, th * 16 // 9, 3), 40, np.uint8)
                    f = cv2.resize(f, (max(1, int(f.shape[1] * th / f.shape[0])), th), interpolation=cv2.INTER_AREA)
                    imgs.append(f)
                strip = np.concatenate(imgs, axis=1)
                label = np.full((th, lab, 3), 255, np.uint8)
                col = {"high": (0, 110, 0), "medium": (0, 120, 220), "low": (0, 0, 200)}.get(r["confidence_level"], (90, 90, 90))
                lines = [f"{r['segment_id']}", f"{r['start_s']:.2f}-{r['end_s']:.2f} s (pad to {r['padded_start_s']:.2f}-{r['padded_end_s']:.2f})",
                         f"frames {r['start_frame']}-{r['end_frame']} @{r['fps']} fps",
                         f"proposed: {r['proposed_phrase_id'] or '-'} {r['proposed_roman']}",
                         f"review: {r.get('review_decision', '-')} {r.get('phrase_id') or ''}"
                         + (f" (start +{r['trim_start_s']:g} s)" if r.get("trim_start_s") else ""),
                         f"words {r['n_words']}  audio {r['audio_overlap']:.0%}  lips {r['lips_overlap']:.0%}"]
                for k, line in enumerate(lines):
                    cv2.putText(label, line, (6, 22 + k * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col if k in (0, 3, 4) else (40, 40, 40), 1, cv2.LINE_AA)
                tiles.append(np.concatenate([label, strip], axis=1))
            width = max(t.shape[1] for t in tiles)
            head = np.full((34, width, 3), 255, np.uint8)
            cv2.putText(head, f"{rows[0]['parent_rel_path']}  page {pi}/{len(pages)}  segments {len(rows)}  (start | middle | end frame)",
                        (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            body = [np.pad(t, ((0, 4), (0, width - t.shape[1]), (0, 0)), constant_values=255) for t in tiles]
            canvas = np.concatenate([head, *body], axis=0)
            p = out_dir / f"{pid}_p{pi}.png"
            cv2.imwrite(str(p), canvas)
            written.append(p)
    return written


def write_report(seg_rows: list[dict], summaries: list[dict], phrases: list[dict], cfg: dict, sheets: list[Path], meta: dict) -> Path:
    out = resolve_path(cfg, "reports_dir") / "segments"
    out.mkdir(parents=True, exist_ok=True)
    from .urdu import official_urdu
    byid = {p["id"]: p for p in phrases}
    official = official_urdu(resolve_path(cfg, "phrases_csv"))   # the ONLY source of Urdu text in this report
    sc = cfg["segments"]
    L = ["# Stage 2b: segments of the long recordings", "",
         f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} | git {meta.get('git_commit')}"
         f"{' (dirty)' if meta.get('git_dirty') else ''} | config hash {meta.get('config_hash')}", "",
         "Nothing was cut: every segment is a time / frame range into the original file (`data/manifests/segments.parquet`). "
         "Review clips in `data/interim/segments/clips/` are small copies for listening only. Mahnoor's review is "
         "`data/metadata/segment_labels.csv` (as she saved it) and `data/metadata/segment_label_decisions.csv` (how each row "
         "was read). Urdu text in this report comes only from `phrases.csv` by phrase_id; the Whisper column is a draft.", ""]
    dec = [r.get("review_decision", "not reviewed") for r in seg_rows]
    L += [f"Review: {dec.count('approved')} approved, {dec.count('excluded')} excluded, {dec.count('ask')} waiting for Mahnoor, "
          f"{dec.count('not reviewed')} not reviewed.", ""]
    if any(s["needs_recheck"] for s in summaries):
        L += [f"> **Draft transcripts:** Whisper `{summaries[0]['whisper_model']}` was used because `{cfg['whisper']['model']}` does not fit "
              "in this machine's memory (D018). Every segment is marked `needs_recheck`: re-run `ramz segments --force` on the lab PC "
              "(large-v3) before the labels are final.", ""]
    L += ["## 1. Recordings", ""]
    L.append(_md_table(["file", "duration s", "SNR dB", "led by", "audio regions", "Whisper words", "lip episodes", "segments",
                        "order", "high / medium / low / none", "missing sheet phrases"],
                       [[s["rel_path"], s["duration_s"], s["snr_db"], s["lead"], s["evidence"]["audio_regions"], s["evidence"]["whisper_words"],
                         s["evidence"]["lip_episodes"], s["n_segments"],
                         f"{s['mode']}; rho {s['order_rho']} over {s['n_confident']} confident" if s["order_rho"] is not None else f"{s['mode']} (order not testable)",
                         " / ".join(str(s["levels"][k]) for k in ("high", "medium", "low", "none")), len(s["missing"])] for s in summaries]))
    for s in summaries:
        L += ["", f"### {s['rel_path']}", "",
              f"- Missing from the 30-phrase sheet (no segment proposes them; NOT invented): "
              + (", ".join(f"{m} ({byid[m]['roman']})" for m in s["missing"]) or "none"),
              f"- Segments without a proposal (possible retakes, extra words or noise): {', '.join(s['unassigned_segments']) or 'none'}",
              f"- Whisper {s['whisper_model']}: {s.get('seconds_whisper')} s, peak memory {s.get('whisper_peak_memory_gb')} GB.", ""]
        rows = [r for r in seg_rows if r["parent_clip_id"] == s["parent_clip_id"]]
        L.append(_md_table(["#", "start-end s", "frames @25", "audio", "lips", "proposed (official text)", "conf", "source",
                            "review", "label (official text)", "Whisper heard (draft, not official)", "notes"],
                           [[r["seg_index"], f"{r['start_s']:.2f}-{r['end_s']:.2f}", f"{r['start_frame']}-{r['end_frame']}",
                             f"{r['audio_overlap']:.0%}", f"{r['lips_overlap']:.0%}",
                             f"{r['proposed_phrase_id']} {official.get(r['proposed_phrase_id'], '')}".strip(),
                             f"{r['confidence']:.2f} {r['confidence_level']}", r["label_source"],
                             f"{r.get('review_decision', '-')}" + (f", start +{r['trim_start_s']:g} s" if r.get("trim_start_s") else ""),
                             f"{r.get('phrase_id') or ''} {official.get(r.get('phrase_id') or '', '')}".strip()
                             + (f" (take {int(r['take'])})" if r.get("take") else ""),
                             r["whisper_text"], "; ".join(x for x in (r["notes"], r.get("review_reason", "")) if x)] for r in rows]))
    L += ["", "## 2. Method", "",
          f"- Utterances: Silero speech regions + Whisper words (prob >= {sc['word_min_prob']}), merged across pauses < {sc['min_pause_s']} s; "
          f"when SNR < {sc['quiet_snr_db']} dB, lip-movement episodes lead and overlapping audio regions join. Longer than {sc['max_utt_s']} s "
          f"is split at the quietest point; shorter than {sc['min_utt_s']} s is dropped. Padding {cfg['trim']['pad_s']} s, never into a neighbour.",
          "- Proposal: transcript similarity to every recorded phrase (Urdu, matching tolerance only), aligned to the sheet order "
          f"(P01..P30) by dynamic programming (skip penalty {sc['match']['skip_penalty']}); the order is dropped if confident matches "
          "contradict it. Confidence = 0.5 x similarity + 0.3 if the transcript's best phrase is the proposal + 0.2 x its margin; "
          f"high >= {sc['confidence']['high']}, medium >= {sc['confidence']['medium']}.",
          "- Frames: `start_frame`/`end_frame` index the 25 fps timeline Stage 4 resamples to; `src_start_frame`/`src_end_frame` "
          "index the original file's own frames (by packet timestamp). Ends are exclusive.", "",
          "## 3. Contact sheets", ""] + [f"- `{p.relative_to(out).as_posix()}`" for p in sheets]
    notes = out / "notes.md"
    L += ["", "## 4. Notes after viewing the sheets", "",
          notes.read_text(encoding="utf-8").strip() if notes.is_file() else "_To be written after every sheet has been viewed (reports/segments/notes.md)._"]
    p = out / "REPORT.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
