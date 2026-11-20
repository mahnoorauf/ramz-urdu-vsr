"""Stage 5 outputs for people: contact sheets (mouth 8 frames per clip inside the trim; mouth_pretrained exactly as the
model sees it: gray, centre 88, normalised then shown back in 0-255; face 4 frames), trim plots (lip opening over the
whole clip, speech regions, lip episodes and the chosen window), the jitter comparison of the two smoothers, the CTC
re-check with the new trims, and reports/views/REPORT.md (+ a committed copy without images)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import resolve_path
from .inspection_report import _md_table as _md


def _tbl(rows: list[dict]) -> str:
    return _md(list(rows[0]), [list(r.values()) for r in rows]) if rows else "(none)"


def pick_clips(df, ran: list[str], n: int = 12) -> list[tuple[str, str]]:
    """Pilot: the clips that ran. Full run: the hard cases (as Stage 4) plus S07 P12 (least lip motion)."""
    if len(df) <= n:
        return [(c, "") for c in df["clip_id"]]
    picks: list[tuple[str, str]] = []

    def add(sub, why, k=1):
        for c in sub[~sub["clip_id"].isin([p[0] for p in picks])].sort_values("clip_id")["clip_id"].head(k):
            picks.append((c, why))
    add(df[df.source_type == "whatsapp"], "WhatsApp", 2)
    for s in ("S11", "S12", "S13"):
        add(df[(df.speaker_id == s) & df.session_id.str.startswith("pixel_20261110")], "11-10 room")
    add(df[df.source_type == "pilot"], "pilot clip", 1)
    for s in ("S01", "S02"):
        add(df[df.speaker_id == s], "reads from a sheet (segment)")
    for s in ("S04", "S09"):
        add(df[df.speaker_id == s], "beard")
    add(df.sort_values("lip_motion").head(1), "least lip motion")
    add(df[df.speaker_id == "S10"], "other phone, portrait")
    return picks[:n]


def _label(lines: list[str], h: int, w: int = 250) -> np.ndarray:
    import cv2
    img = np.full((h, w, 3), 255, np.uint8)
    for k, line in enumerate(lines):
        cv2.putText(img, line, (5, 18 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def _frames_in(r, n: int) -> np.ndarray:
    return np.linspace(r.start_frame, max(r.start_frame, r.end_frame - 1), n).round().astype(int)


def sheet(cfg: dict, df, picks, view: str, n: int, out: Path, display=None) -> Path:
    import cv2
    base = resolve_path(cfg, "processed_dir") / cfg["views"]["dataset_version"] / "views"
    rows = []
    for cid, why in picks:
        r = df[df.clip_id == cid].iloc[0]
        v = np.load(base / view / f"{cid}.npy", mmap_mode="r")
        idx = _frames_in(r, n)
        tiles = display(np.asarray(v[idx])) if display else np.asarray(v[idx])
        strip = np.concatenate(list(tiles), axis=1)
        if strip.ndim == 2 or strip.shape[-1] == 1:
            strip = np.repeat(strip.reshape(strip.shape[0], strip.shape[1], 1), 3, axis=2)
        lab = _label([f"{cid} {r.speaker_id} {r.phrase_id}", f"{r.source_type} {why}"[:34],
                      f"trim {r.start_frame}-{r.end_frame} of {r.frames} ({r.trim_source})", f"mouth {r.effective_mouth_px:.0f}px lip {r.lip_motion}"],
                     strip.shape[0])
        rows.append(np.concatenate([lab, cv2.cvtColor(strip.astype(np.uint8), cv2.COLOR_RGB2BGR)], axis=1))
    width = max(x.shape[1] for x in rows)
    img = np.concatenate([np.pad(x, ((0, 4), (0, width - x.shape[1]), (0, 0)), constant_values=255) for x in rows], axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


def pretrained_display(cfg: dict):
    """What the pretrained model sees, back in 0-255 for the eye."""
    from .align import avsr_load_transform
    lc = cfg["views"]["mouth_pretrained"]["load"]

    def f(v):
        x = avsr_load_transform(v, lc)[:, 0] * lc["std"] + lc["mean"]
        return np.clip(x * 255, 0, 255).astype(np.uint8)[..., None].repeat(3, axis=-1)
    return f


def trim_sheet(cfg: dict, df, picks, out: Path, per_page: int = 6) -> list[Path]:
    """Per clip: lip opening over the whole clip (black), speech regions (blue band), lip episodes (green band),
    chosen trim (red lines), and the mouth at trim start / middle / end."""
    import cv2
    from .preprocess import inner_aperture
    base = resolve_path(cfg, "processed_dir") / cfg["views"]["dataset_version"] / "views"
    lm_dir = resolve_path(cfg, "landmarks_dir")
    fps = cfg["decode"]["target_fps"]
    pages, rows = [], []
    W, H = 700, 150
    for cid, why in picks:
        r = df[df.clip_id == cid].iloc[0]
        meta = json.loads((base / "_meta" / f"{cid}.json").read_text(encoding="utf-8"))
        ap = inner_aperture(np.load(lm_dir / f"{cid}.npz")["landmarks"].astype(float))
        T = len(ap)
        plot = np.full((H, W, 3), 255, np.uint8)
        x = lambda f: int(10 + (W - 20) * f / max(1, T))
        for s, e in meta.get("speech_regions_used", []):
            cv2.rectangle(plot, (x(s * fps), 6), (x(e * fps), 16), (230, 160, 60), -1)
        for s, e in meta["trim"]["lip_episodes"]:
            cv2.rectangle(plot, (x(s * fps), 20), (x(e * fps), 30), (60, 180, 60), -1)
        a = np.nan_to_num(ap, nan=0.0)
        top = max(0.05, float(a.max()))
        pts = np.array([[x(i), int(H - 10 - (H - 50) * a[i] / top)] for i in range(T)], np.int32)
        cv2.polylines(plot, [pts], False, (0, 0, 0), 1, cv2.LINE_AA)
        for f in (r.start_frame, r.end_frame):
            cv2.line(plot, (x(f), 34), (x(f), H - 4), (0, 0, 220), 2)
        cv2.putText(plot, f"{T} frames = {T / fps:.2f} s   blue: speech  green: lip episodes  red: trim", (10, H - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        mouth = np.load(base / "mouth" / f"{cid}.npy", mmap_mode="r")
        th = [cv2.resize(np.asarray(mouth[i]), (H, H)) for i in (r.start_frame, (r.start_frame + r.end_frame) // 2, max(r.start_frame, r.end_frame - 1))]
        strip = cv2.cvtColor(np.concatenate(th, axis=1), cv2.COLOR_RGB2BGR)
        lab = _label([f"{cid} {r.speaker_id} {r.phrase_id}", f"{r.source_type} {why}"[:34], f"{r.trim_source}, speech {r.speech_fraction}",
                      f"kept {r.trim_frames} of {r.frames} frames"], H)
        rows.append(np.concatenate([lab, plot, strip], axis=1))
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in out.parent.glob(out.stem + "_p*.png"):
        old.unlink()
    for k in range(0, len(rows), per_page):
        page = rows[k:k + per_page]
        p = out.with_name(f"{out.stem}_p{k // per_page + 1}.png")
        cv2.imwrite(str(p), np.concatenate([np.pad(x, ((0, 4), (0, 0), (0, 0)), constant_values=255) for x in page], axis=0))
        pages.append(p)
    return pages


def ctc_recheck(cfg: dict, df) -> list[dict]:
    """Stage 3's CTC table (frames in the old lip window) vs the Stage 5 trims."""
    import pandas as pd
    p = resolve_path(cfg, "ctc_check")
    if not p.is_file():
        return []
    old = pd.read_csv(p).set_index("clip_id")
    out = []
    for f in cfg["ctc"]["check_factors"]:
        row = {"stride": f}
        for mode in ("chars", "phonemes", "words"):
            ok = [(r.trim_frames // f) >= int(old.loc[r.clip_id, f"need_{mode}"]) for r in df.itertuples() if r.clip_id in old.index]
            row[f"{mode} too short (new trim)"] = int(len(ok) - sum(ok))
            row[f"{mode} too short (Stage 3)"] = int((~old.loc[old.index.isin(df.clip_id), f"ok_{mode}_x{f}"].astype(bool)).sum())
        out.append(row)
    return out


def trim_rows(d) -> list[dict]:
    return [{"clip_id": r.clip_id, "speaker": r.speaker_id, "phrase": r.phrase_id, "source": r.source_type,
             "trim_source": r.trim_source, "trim s": f"{r.trim_start_s:.2f}-{r.trim_end_s:.2f}",
             "lips s": "" if r.lip_start_s is None or r.lip_start_s != r.lip_start_s else f"{r.lip_start_s:.2f}-{r.lip_end_s:.2f}",
             "pad before/after": "" if r.pad_before_s is None or r.pad_before_s != r.pad_before_s else f"{r.pad_before_s:.2f}/{r.pad_after_s:.2f}",
             "speech regions": r.speech_regions, "of s": round(r.frames / 25, 2),
             "stage 2 flag": ("start" if r.stage2_start_cut else "") + (" end" if r.stage2_end_cut else ""),
             "check": r.boundary_check} for r in d.sort_values(["speaker_id", "clip_id"]).itertuples()]


def check_summary(df) -> list[dict]:
    s2 = df[df.stage2_start_cut]
    e2 = df[df.stage2_end_cut]
    return [{"what": "clips", "n": len(df)},
            {"what": "trim_source both / visual / full_fallback",
             "n": " / ".join(str(int((df.trim_source == k).sum())) for k in ("both", "visual", "full_fallback"))},
            {"what": "boundary check ok", "n": int((df.boundary_check == "ok").sum())},
            {"what": "lips already open or moving at the clip start", "n": int(df.lips_at_clip_start.sum())},
            {"what": "lips still open or moving at the clip end", "n": int(df.lips_at_clip_end.sum())},
            {"what": "left-out lip cluster overlapping speech", "n": int((df.dropped_speech_clusters > 0).sum())},
            {"what": "Stage 2 'beginning may be cut off' (whole files)", "n": len(s2)},
            {"what": "... of these: lips already open or moving at the clip start", "n": int(s2.lips_at_clip_start.sum())},
            {"what": "Stage 2 'end may be cut off' (whole files)", "n": len(e2)},
            {"what": "... of these: lips still open or moving at the clip end", "n": int(e2.lips_at_clip_end.sum())}]


def write_outputs(cfg: dict, df, ran: list[str], failures: int) -> Path:
    import pandas as pd
    rep = resolve_path(cfg, "views_reports")
    rep.mkdir(parents=True, exist_ok=True)
    picks = pick_clips(df, ran)
    sheets = [sheet(cfg, df, picks, "mouth", 8, rep / "sheet_mouth.png"),
              sheet(cfg, df, picks, "mouth_pretrained", 8, rep / "sheet_mouth_pretrained.png", pretrained_display(cfg)),
              sheet(cfg, df, picks, "face", 4, rep / "sheet_face.png")]
    sheets += trim_sheet(cfg, df, picks, rep / "trims.png")
    noted = df[df.boundary_check != "ok"].sort_values(["kind", "speaker_id", "clip_id"])
    if len(noted):   # every clip with a boundary note, for a look
        sheets += trim_sheet(cfg, df, [(c, "boundary note") for c in noted.clip_id], rep / "trims_noted.png")
    fps = cfg["decode"]["target_fps"]
    jit = []
    for name, g in [("all", df)] + list(df.groupby("source_type")):
        jit.append({"clips": f"{name} ({len(g)})", "raw": round(g.jitter_raw.median(), 3), "savgol": round(g.jitter_savgol.median(), 3),
                    "one_euro": round(g.jitter_one_euro.median(), 3), "noise raw": round(g.noise_raw.median(), 3),
                    "noise savgol": round(g.noise_savgol.median(), 3), "noise one_euro": round(g.noise_one_euro.median(), 3),
                    "savgol drift": round(g.dev_savgol.median(), 3),
                    "one_euro drift": round(g.dev_one_euro.median(), 3)})
    reasons = pd.Series([x for s in df.quality_reasons for x in s.split(";") if x]).value_counts().to_dict()
    lines = [f"# Stage 5: views and trims ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})", "",
             "Generated by `ramz views`. Images are in the git-ignored `reports/views/`; this text has no media.", "",
             "## 1. Totals", "",
             f"- clips: {len(df)} ({(df.kind == 'file').sum()} whole files, {(df.kind == 'segment').sum()} segments); failures: {failures}",
             f"- frames: {int(df.frames.sum())}; kept by the trims: {int(df.trim_frames.sum())} ({df.trim_frames.sum() / df.frames.sum():.0%})",
             f"- trim source: " + ", ".join(f"{k} {v}" for k, v in df.trim_source.value_counts().items()),
             f"- trim length: median {df.trim_frames.median() / fps:.2f} s, min {df.trim_frames.min() / fps:.2f} s, max {df.trim_frames.max() / fps:.2f} s",
             f"- effective mouth width (median per clip, original px): {df.effective_mouth_px.min():.0f} to {df.effective_mouth_px.max():.0f}",
             f"- lip motion (p90-p10 of the inner opening inside the trim): {df.lip_motion.min()} to {df.lip_motion.max()} (median {df.lip_motion.median():.3f})",
             f"- quality reasons: " + (", ".join(f"{k} {v}" for k, v in reasons.items()) or "none"),
             f"- auto-AVSR crop notes (clipped / off-centre frames): {int(df.avsr_notes_count.sum())}",
             f"- smoothing used: {cfg['smoothing']['method']}; mouth_pretrained alignment: {cfg['views']['mouth_pretrained']['align']}",
             f"- runtime per clip: median {df.runtime_s.median():.1f} s (CPU)", "",
             "## 2. Jitter of the mouth-crop centre (mouth-view px per frame, median over clips)", "",
             "`jitter` = median frame-to-frame movement; `noise` = median second difference (high-frequency noise only); "
             "`drift` = mean distance between the smoothed and the raw crop centre. One-Euro is causal and lags real head "
             "motion by about 1 frame; Savitzky-Golay is centred (no lag). Window chosen in D031.", "", _tbl(jit), "",
             "## 3. Trims and the mid-phrase check", "",
             f"How the trim is chosen: D032. Padding `trim.pad_s` = {cfg['trim']['pad_s']} s on both sides (less only where the clip "
             "ends). The kept lip movement is always fully inside the trim, so a trim can only cut the speaker mid-phrase when "
             "(a) the recording itself starts or ends while the lips move, or (b) a left-out lip cluster overlaps speech "
             "(possibly part of the phrase). Times in seconds from the clip start (segments: from the segment start).", "",
             "### 3.1 Summary", "", _tbl(check_summary(df)), "",
             "### 3.2 Clips Stage 2 flagged (speech from the very start / to the very end of the file)", "",
             _tbl(trim_rows(df[df.stage2_start_cut | df.stage2_end_cut])), "",
             "### 3.3 Every clip with a boundary note", "", _tbl(trim_rows(df[df.boundary_check != "ok"])), "",
             "### 3.4 All clips", "", _tbl(trim_rows(df)), "",
             "## 4. CTC length check with the new trims (clips too short; D027)", "", _tbl(ctc_recheck(cfg, df)), "",
             "## 5. Lip motion per speaker (Mahnoor: track whether low-movement speakers do worse)", "",
             _tbl([{"speaker": s, "clips": len(g), "lip motion median": round(g.lip_motion.median(), 3), "min": g.lip_motion.min(),
                    "max": g.lip_motion.max()} for s, g in df.groupby("speaker_id")]), "",
             "## 6. Images", ""] + [f"- `{p.relative_to(rep.parent.parent).as_posix()}`" for p in sheets] + [""]
    notes = rep / "notes.md"
    if notes.is_file():
        lines += ["## 7. What the images show (notes)", "", notes.read_text(encoding="utf-8").strip(), ""]
    text = chr(10).join(lines) + chr(10)
    (rep / "REPORT.md").write_text(text, encoding="utf-8")
    tracked = resolve_path(cfg, "views_report_tracked")
    tracked.write_text(text, encoding="utf-8")
    return rep / "REPORT.md"
