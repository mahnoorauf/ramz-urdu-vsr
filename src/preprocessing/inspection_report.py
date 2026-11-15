"""Stage 1 outputs for people: contact sheets per session and reports/inspection/REPORT.md.

Contact sheets show faces: they are written only under paths.inspection_reports (git-ignored) and
must never be uploaded anywhere.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import resolve_path


# ----------------------------------------------------------------------------- problem flags
def row_key(row: dict) -> str:
    """Key of one inventory row (one FILE). Not clip_id: byte-identical copies share a clip_id but are
    separate files with their own flags (only the copy is a duplicate)."""
    return row.get("rel_path") or row["filename"]


def clip_flags(row: dict, cfg: dict, sharp_cut: Optional[float]) -> list[str]:
    """Concrete, human-readable reasons to look at a clip. Thresholds are placeholders (inspection_flags,
    quality); Stage 6 sets the real QC thresholds from the distributions."""
    fl, q = cfg["inspection_flags"], cfg["quality"]
    out = []
    if row.get("status") != "ok":
        return [f"not inspected ({row.get('status')}): {row.get('error') or 'see failures.csv'}"]
    if not row.get("name_matched"):
        out.append("filename fits no known pattern")
    if row.get("duplicate_of"):
        out.append(f"duplicate of {row['duplicate_of']}")
    nf, nd = row.get("frames_with_face", 0), row.get("frames_decoded", 0)
    if nd < row.get("frames_checked", 0):
        out.append(f"only {nd}/{row['frames_checked']} sample frames decoded")
    if nd and nf == 0:
        out.append("no face found in any sample frame")
    elif nd and nf < nd:
        out.append(f"face missing in {nd - nf}/{nd} sample frames")
    if row.get("max_faces", 0) > 1:
        out.append(f"{row['max_faces']} faces in a frame")
    mw = row.get("mouth_width_px")
    if mw is not None and mw < q["min_mouth_px"]:
        out.append(f"small mouth: {mw:.0f} px wide (< {q['min_mouth_px']})")
    if row.get("mouth_in_frame_all") is False:
        out.append("mouth partly outside the frame")
    ya = row.get("yaw_abs_max")
    if ya is not None and ya > q["max_yaw_deg"]:
        out.append(f"head turned: |yaw| up to {ya:.0f} deg (> {q['max_yaw_deg']})")
    b = row.get("brightness_face")
    if b is not None and b < fl["dark_below"]:
        out.append(f"dark face: brightness {b:.0f} (< {fl['dark_below']})")
    if b is not None and b > fl["bright_above"]:
        out.append(f"very bright face: brightness {b:.0f} (> {fl['bright_above']})")
    ov = row.get("overexposed_face")
    if ov is not None and ov > fl["overexposed_fraction"]:
        out.append(f"blown-out highlights on {ov:.0%} of the face")
    s = row.get("sharpness_mouth")
    if s is not None and sharp_cut is not None and s <= sharp_cut:
        out.append(f"among the blurriest {fl['low_sharpness_percentile']}% (mouth sharpness {s:.0f})")
    d = row.get("duration_s")
    lo, hi = q["duration_s"]
    if d is not None and not (lo <= d <= hi):
        out.append(f"duration {d:.1f} s outside {lo}-{hi} s")
    if row.get("rotation") == 180:
        out.append("rotation 180 (upside-down unless corrected)")
    if row.get("decode_matches_probe") is False:
        out.append("decoded frame size differs from probed display size")
    if row.get("is_vfr"):
        out.append("variable frame rate (will be resampled by timestamps)")
    if row.get("is_interlaced"):
        out.append(f"interlaced ({row.get('field_order')})")
    if row.get("is_hdr") or (row.get("bit_depth") or 8) > 8:
        out.append(f"HDR / {row.get('bit_depth')}-bit video ({row.get('color_transfer')})")
    if not row.get("has_audio"):
        out.append("no audio track (Whisper labelling impossible)")
    if row.get("source_type") == "whatsapp":
        out.append("WhatsApp-recompressed")
    return out


def sharpness_cut(rows: list[dict], cfg: dict) -> Optional[float]:
    vals = [r["sharpness_mouth"] for r in rows if r.get("sharpness_mouth") is not None]
    return float(np.percentile(vals, cfg["inspection_flags"]["low_sharpness_percentile"])) if len(vals) >= 10 else None


# ----------------------------------------------------------------------------- contact sheets
def _fit(img, tw: int, th: int):
    import cv2
    h, w = img.shape[:2]
    s = min(tw / w, th / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    tile = np.full((th, tw, 3), 40, np.uint8)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return tile, s, x0, y0


def render_sheets(rows: list[dict], cfg: dict, flags: dict[str, list[str]]) -> list[Path]:
    """One or more PNG pages per session: each clip is a strip of its sample frames, mouth box drawn,
    clip_id and key facts printed above it. Red label = clip has problem flags."""
    import cv2
    sh = cfg["inspection_flags"]["sheet"]
    cache = resolve_path(cfg, "inspection_cache")
    out_dir = resolve_path(cfg, "inspection_reports") / "sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):   # sessions can be renamed (e.g. D020); never leave stale sheets behind
        old.unlink()
    k = len(cfg["ingest"]["inspection_frames"])
    lh, cols, per = sh["label_h"], sh["columns"], sh["clips_per_page"]
    written = []
    sessions: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("status") == "ok":
            sessions.setdefault(r["session_id"], []).append(r)
    for sid, srows in sessions.items():
        # tile box follows the session's orientation, so landscape video is not shrunk into a portrait box
        landscape = sum(r.get("orientation") == "landscape" for r in srows) > len(srows) / 2
        tw, th = (sh["tile_h"], sh["tile_w"]) if landscape else (sh["tile_w"], sh["tile_h"])
        cols = 1 if landscape else sh["columns"]  # keep the page about as wide as a portrait page
        strip_w = k * tw
        pages = [srows[i:i + per] for i in range(0, len(srows), per)]
        for pi, page in enumerate(pages, 1):
            nrows = -(-len(page) // cols)
            head = 34
            canvas = np.full((head + nrows * (th + lh), cols * strip_w + (cols - 1) * 8, 3), 255, np.uint8)
            cv2.putText(canvas, f"session {sid}   page {pi}/{len(pages)}   clips {len(srows)}   (provisional session; speaker not assigned)",
                        (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            for ci, r in enumerate(page):
                gy, gx = divmod(ci, cols)
                x, y = gx * (strip_w + 8), head + gy * (th + lh)
                bad = bool(flags.get(row_key(r)))
                color = (0, 0, 200) if bad else (0, 110, 0)
                l1 = f"{r['clip_id']}  {r['filename'][:34]}"
                l2 = (f"{r.get('display_width')}x{r.get('display_height')} rot{r.get('rotation')} "
                      f"{(r.get('fps_avg') or 0):.2f}fps {(r.get('duration_s') or 0):.1f}s "
                      f"face{r.get('frames_with_face')}/{r.get('frames_decoded')} mouth{r.get('mouth_width_px') or 0:.0f}px "
                      f"yaw{r.get('yaw_abs_max') or 0:.0f}")
                cv2.putText(canvas, l1, (x + 4, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                cv2.putText(canvas, l2, (x + 4, y + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
                rec = json.loads((cache / "records" / f"{r['clip_id']}.json").read_text(encoding="utf-8"))
                for fi, fm in enumerate(rec["frames"]):
                    tp = cache / "frames" / f"{r['clip_id']}_{fi}.jpg"
                    img = cv2.imread(str(tp)) if tp.is_file() else None
                    tx, ty = x + fi * tw, y + lh
                    if img is None:
                        cv2.putText(canvas, "no frame", (tx + 10, ty + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
                        continue
                    tile, s, ox, oy = _fit(img, tw, th)
                    mb = fm.get("mouth_box")
                    if mb:
                        f = fm.get("thumb_scale", 1.0) * s
                        cv2.rectangle(tile, (int(mb[0] * f) + ox, int(mb[1] * f) + oy),
                                      (int(mb[2] * f) + ox, int(mb[3] * f) + oy), (0, 255, 0), 1)
                    if fm.get("faces", 0) > 1:
                        cv2.rectangle(tile, (0, 0), (tw - 1, th - 1), (0, 0, 255), 3)
                    canvas[ty:ty + th, tx:tx + tw] = tile
            path = out_dir / f"{sid}_p{pi}.png"
            cv2.imwrite(str(path), canvas)
            written.append(path)
    return written


# ----------------------------------------------------------------------------- REPORT.md
def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        return str(v).replace("|", "/")
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def _rng(vals, fmt="{:.1f}"):
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    return f"{fmt.format(min(vals))} / {fmt.format(float(np.median(vals)))} / {fmt.format(max(vals))}"


def _uniq(vals) -> str:
    from collections import Counter
    c = Counter(str(v) for v in vals if v is not None)
    return ", ".join(f"{k} ({n})" for k, n in c.most_common())


def pilot_clips(cfg: dict) -> list[dict]:
    """The clips listed in the legacy 2026-11-08 pilot manifest (file, pilot label, sha256)."""
    meta = resolve_path(cfg, "metadata_dir")
    for name in ("manifest.csv", "legacy/manifest.csv"):
        p = meta / name
        if p.is_file():
            with p.open(newline="", encoding="utf-8-sig") as f:
                return [{"file": r["file"], "label": r.get("clip_id"), "sha256": r.get("sha256", "")}
                        for r in csv.DictReader(f) if r.get("sha256")]
    return []


def missing_pilot_clips(cfg: dict, raw_sha: set[str]) -> list[dict]:
    """Clips listed in the legacy pilot manifest whose sha256 is not among the current raw files."""
    return [m for m in pilot_clips(cfg) if m["sha256"] not in raw_sha]


def write_report(rows: list[dict], cfg: dict, flags: dict[str, list[str]], others: list[str], sheets: list[Path],
                 meta: dict, limited: bool) -> Path:
    out = resolve_path(cfg, "inspection_reports")
    out.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r.get("status") == "ok"]
    L: list[str] = ["# Stage 1 inspection report", ""]
    L.append(f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} | git {meta.get('git_commit')}"
             f"{' (dirty)' if meta.get('git_dirty') else ''} | config hash {meta.get('config_hash')} | {meta.get('ffmpeg')}")
    L.append("")
    if limited:
        L += ["> **PILOT RUN**: only some clips were inspected (`--limit` / `--clip-id`). Totals below cover inspected clips; "
              "the file counts cover the whole raw folder.", ""]
    L.append("Contact sheets and this report show/describe real faces. They stay in `reports/` (git-ignored); never upload them.")
    L += ["", "## 1. Totals", ""]
    by_src: dict[str, list[dict]] = {}
    for r in rows:
        by_src.setdefault(r["source_type"], []).append(r)
    L.append(_md_table(["source_type", "files", "inspected ok", "failed", "pending", "size (MB)"],
                       [[s, len(g), sum(r["status"] == "ok" for r in g), sum(r["status"] == "failed" for r in g),
                         sum(r["status"] == "pending" for r in g), round(sum(r["size_bytes"] for r in g) / 2**20, 1)]
                        for s, g in sorted(by_src.items())] +
                       [["**all**", len(rows), len(ok), sum(r["status"] == "failed" for r in rows),
                         sum(r["status"] == "pending" for r in rows), round(sum(r["size_bytes"] for r in rows) / 2**20, 1)]]))
    unmatched = [r["filename"] for r in rows if not r.get("name_matched")]
    dups = [(r.get("rel_path") or r["filename"], r["duplicate_of"]) for r in rows if r.get("duplicate_of")]
    L += ["", f"- Filenames fitting no known pattern: {len(unmatched)}" + (": " + ", ".join(unmatched) if unmatched else ""),
          f"- Non-video files in the raw folder: {len(others)}" + (": " + ", ".join(others) if others else ""),
          f"- Duplicate files (same sha256): {len(dups)}" + ("".join(f"\n  - {a} = {b}" for a, b in dups) if dups else ""),
          f"- Capture dates: {_uniq(r.get('capture_date') for r in rows)}"]

    L += ["", "## 2. Formats by source (inspected clips)", "",
          "Ranges are min / median / max."]
    fmt_rows = []
    for s, g in sorted(by_src.items()):
        g = [r for r in g if r["status"] == "ok"]
        if not g:
            continue
        fmt_rows.append([s, len(g), _uniq(r.get("container") for r in g), _uniq(r.get("video_codec") for r in g),
                         _uniq(f"{r.get('width')}x{r.get('height')}" for r in g),
                         _uniq(f"{r.get('display_width')}x{r.get('display_height')}" for r in g),
                         _uniq(r.get("rotation") for r in g), _uniq(r.get("sar") for r in g),
                         _uniq(None if r.get("fps_nominal") is None else round(r["fps_nominal"], 3) for r in g),
                         _rng([r.get("fps_avg") for r in g], "{:.2f}"),
                         f"{sum(bool(r.get('is_vfr')) for r in g)}/{len(g)}",
                         _rng([r.get("duration_s") for r in g]), _rng([r.get("frame_count") for r in g], "{:.0f}"),
                         _uniq(r.get("pix_fmt") for r in g), _uniq(r.get("color_transfer") for r in g),
                         _uniq(r.get("field_order") for r in g),
                         _rng([r.get("video_bitrate_kbps") for r in g], "{:.0f}"),
                         _uniq(f"{r.get('audio_codec')} {r.get('audio_sample_rate')}Hz x{r.get('audio_channels')}"
                               if r.get("has_audio") else "none" for r in g)])
    L.append(_md_table(["source", "n", "container", "codec", "stored WxH", "display WxH", "rotation", "SAR",
                        "fps nominal", "fps avg", "VFR", "duration s", "frames", "pix_fmt", "transfer",
                        "field order", "video kbps", "audio"], fmt_rows))

    L += ["", "## 3. Sessions and speakers", "",
          "Sessions are PROVISIONAL groups by capture time (gap > "
          f"{cfg['sessions']['session_gap_s']} s starts a new one, per source). A session is not a speaker: "
          "speaker IDs are assigned in Stage 3 from the recording sheet and Mahnoor's confirmation.", ""]
    sess: dict[str, list[dict]] = {}
    for r in rows:
        sess.setdefault(r["session_id"], []).append(r)
    srows = []
    for sid, g in sess.items():
        gok = [r for r in g if r["status"] == "ok"]
        times = [r["capture_time"] for r in g if r.get("capture_time")]
        srows.append([sid, g[0]["source_type"], len(g), len(gok), (times[0][11:19] if times else ""),
                      (times[-1][11:19] if times else ""), "not assigned",
                      _rng([r.get("mouth_width_px") for r in gok], "{:.0f}"),
                      _rng([r.get("yaw_abs_max") for r in gok], "{:.0f}"),
                      _rng([r.get("brightness_face") for r in gok], "{:.0f}"),
                      sum(bool(flags.get(row_key(r))) for r in gok)])
    L.append(_md_table(["session", "source", "clips", "inspected", "first", "last", "speaker",
                        "mouth px", "|yaw| max", "face brightness", "clips with flags"], srows))

    L += ["", "## 4. Problem clips", "",
          "Every reason is measured on the sample frames; thresholds are placeholders until Stage 6. "
          "Format notes (VFR, WhatsApp) are informational, not defects.", ""]
    prows = [[r["clip_id"], r["filename"], r["session_id"], "; ".join(flags[row_key(r)])]
             for r in rows if flags.get(row_key(r))]
    L.append(_md_table(["clip_id", "filename", "session", "reasons"], prows) if prows else "_No flagged clips._")

    L += ["", "## 5. The pilot clips (2026-11-08)", ""]
    miss = missing_pilot_clips(cfg, {r["sha256"] for r in rows})
    if miss:
        L.append(f"{len(miss)} clip(s) from the 2026-11-08 pilot (`data/metadata/legacy/manifest.csv`) are not in any raw folder "
                 "(their sha256 matches no current file).")
        L += [""] + [f"- {m['file']} (pilot label {m['label']}, sha256 {m['sha256'][:12]})" for m in miss]
    else:
        where: dict[str, list[str]] = {}
        for r in rows:
            where.setdefault(r["sha256"], []).append(r.get("rel_path") or r["filename"])
        L.append("Every pilot clip in `data/metadata/legacy/manifest.csv` is present (matched by sha256):")
        L += [""] + [f"- {m['file']} (pilot label {m['label']}): {', '.join(f'`{p}`' for p in sorted(where.get(m['sha256'], [])))}"
                     for m in pilot_clips(cfg)]

    L += ["", "## 6. Contact sheets", ""] + [f"- `{p.relative_to(out).as_posix()}`" for p in sheets]

    notes = out / "notes.md"
    L += ["", "## 7. Visual inspection notes and recommendations", ""]
    L.append(notes.read_text(encoding="utf-8").strip() if notes.is_file()
             else "_To be written after every contact sheet has been viewed (reports/inspection/notes.md)._")
    path = out / "REPORT.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path
