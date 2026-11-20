"""Stage 4 outputs for people: per-clip flags (never failures; they feed Stage 6 QC), per-speaker table, the contact sheet
(12 clips x 4 frames with landmarks drawn) and reports/landmarks/REPORT.md (+ a committed copy without images).

Pitch sign (checked on S02's pilot segments against the nose-below-eye-line ratio, r = 0.87 / 0.92): POSITIVE pitch = head
tipped DOWN. Pitch and yaw are measured relative to the camera, so a phone held below eye level also reads as "down".
Eye gaze (`eyeLookDown*` blendshapes, 0..1) is reported next to it: reading from a sheet shows up there even when the head
stays level."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import resolve_path
from .inspection_report import _md_table as _md


def _md_table(rows: list[dict]) -> str:
    return _md(list(rows[0]), [list(r.values()) for r in rows]) if rows else "(none)"

# MediaPipe Face Landmarker blendshape order (52; read from the installed model, tests/test_landmarks.py checks it)
BLEND = {"_neutral": 0, "eyeLookDownLeft": 11, "eyeLookDownRight": 12, "jawOpen": 25}
FLAG_TEXT = {
    "no_face": "frames without landmarks after interpolation",
    "long_gap": "a gap longer than landmarks.max_gap_frames (not interpolated)",
    "interpolated": "short gaps filled by interpolation",
    "jumps": "isolated landmark jumps rejected",
    "from_downscaled": "frames where only the downscaled pass found the face (coarser points)",
    "yaw": "frames with abs(yaw) over quality.max_yaw_deg",
    "pitch_down": "head tipped down, absolute (pitch p90 over landmarks_report.flags.pitch_down_deg; depends on camera height)",
    "pitch_down_vs_speaker": "head tipped down vs the speaker's own median (pitch p90 - speaker median over pitch_down_rel_deg)",
    "eyes_down_vs_speaker": "eyes looking down vs the speaker's own median (eyeLookDown median - speaker median over eye_down_rel)",
    "small_mouth": "mouth narrower than quality.min_mouth_px in some frame (original pixels)",
    "little_lip_motion": "lip-opening range p90-p10 under landmarks_report.flags.min_aperture_range",
    "second_face": "a second face was seen in some keyframe",
}


def extra_stats(npz: Path) -> dict[str, Any]:
    """Pitch spread and eye gaze from the cached arrays (not in the sidecar stats)."""
    from .inventory import head_pose_deg
    d = np.load(npz)
    pose, bl = d["head_pose"], d["blendshapes"]
    ypr = np.array([head_pose_deg(p) for p in pose if np.isfinite(p).all()]).reshape(-1, 3)
    eye = np.nanmean(bl[:, [BLEND["eyeLookDownLeft"], BLEND["eyeLookDownRight"]]], axis=1) if len(bl) else np.zeros(0)
    eye = eye[np.isfinite(eye)]
    p = ypr[:, 1]

    def r(x, n=1):
        return round(float(x), n)
    return {"pitch_p10": r(np.percentile(p, 10)) if p.size else None, "pitch_p90": r(np.percentile(p, 90)) if p.size else None,
            "pitch_max": r(p.max()) if p.size else None, "eye_down_median": r(np.median(eye), 3) if eye.size else None}


def clip_flags(row: dict, cfg: dict) -> list[str]:
    """Reasons for a closer look in Stage 6. Never a failure, never a reason to drop a clip."""
    fc, q, lc = cfg["landmarks_report"]["flags"], cfg["quality"], cfg["landmarks"]
    out = []

    def v(k):
        x = row.get(k)
        return None if x is None or (isinstance(x, float) and np.isnan(x)) else x
    if (v("missing") or 0) > 0:
        out.append("no_face")
    if (v("longest_gap") or 0) > lc["max_gap_frames"]:
        out.append("long_gap")
    if (v("interpolated") or 0) > 0:
        out.append("interpolated")
    if (v("jumps_rejected") or 0) > 0:
        out.append("jumps")
    if (v("from_downscaled") or 0) > 0:
        out.append("from_downscaled")
    if (v("frames_yaw_over") or 0) > 0:
        out.append("yaw")
    if v("pitch_p90") is not None and v("pitch_p90") > fc["pitch_down_deg"]:
        out.append("pitch_down")
    if v("pitch_rel_p90") is not None and v("pitch_rel_p90") > fc["pitch_down_rel_deg"]:
        out.append("pitch_down_vs_speaker")
    if v("eye_down_rel") is not None and v("eye_down_rel") > fc["eye_down_rel"]:
        out.append("eyes_down_vs_speaker")
    if v("mouth_px_min") is not None and v("mouth_px_min") < q["min_mouth_px"]:
        out.append("small_mouth")
    if v("aperture_p10") is not None and v("aperture_p90") is not None and v("aperture_p90") - v("aperture_p10") < fc["min_aperture_range"]:
        out.append("little_lip_motion")
    if (v("max_faces") or 0) > 1:
        out.append("second_face")
    return out


def add_report_columns(df, cfg: dict):
    """extra_stats + flags + speaker attributes + source, one row per clip (the manifest table)."""
    import csv
    import pandas as pd
    from .labels import clip_rows
    lm_dir = resolve_path(cfg, "landmarks_dir")
    extra = pd.DataFrame([{"clip_id": c, **extra_stats(lm_dir / f"{c}.npz")} for c in df["clip_id"]])
    df = df.drop(columns=[c for c in extra.columns if c != "clip_id" and c in df.columns]).merge(extra, on="clip_id", how="left")
    clips, _ = clip_rows(cfg)
    src = {c["clip_id"]: (c.get("source_type") or "", c.get("session_id") or "") for c in clips}
    df["source_type"] = [src.get(c, ("", ""))[0] for c in df["clip_id"]]
    df["session_id"] = [src.get(c, ("", ""))[1] for c in df["clip_id"]]
    sp = resolve_path(cfg, "speakers_csv")
    beard = {}
    if sp.is_file():
        for r in csv.DictReader(sp.open(encoding="utf-8")):
            beard[r["clip_id"]] = r.get("beard", "")
    df["beard"] = [beard.get(c, "") for c in df["clip_id"]]
    # camera height moves every pitch and eye-gaze value of a session: compare each clip with its speaker's own median
    df["pitch_rel_p90"] = (df["pitch_p90"] - df.groupby("speaker_id")["pitch_median"].transform("median")).round(1)
    df["eye_down_rel"] = (df["eye_down_median"] - df.groupby("speaker_id")["eye_down_median"].transform("median")).round(3)
    df["flags"] = [";".join(clip_flags(r, cfg)) for r in df.to_dict("records")]
    return df


def pick_sheet_clips(df, n: int) -> list[tuple[str, str]]:
    """(clip_id, why) for the contact sheet: the hard cases first (WhatsApp, the 11-10 room, pilot clips, beards, the two
    readers S01/S02 at their most tipped-down clip, the other-phone portrait speaker), then the most-flagged clips."""
    picks: list[tuple[str, str]] = []

    def add(sub, why, k=1, by="pitch_p90"):
        sub = sub[~sub["clip_id"].isin([p[0] for p in picks])].sort_values([by, "clip_id"], ascending=[False, True])
        for c in sub["clip_id"].head(k):
            picks.append((c, why))
    add(df[df.source_type == "whatsapp"], "WhatsApp", 2, by="mouth_px_median")
    for s in ("S11", "S12", "S13"):
        add(df[(df.speaker_id == s) & df.session_id.str.startswith("pixel_20261110")], "11-10 room")
    add(df[df.source_type == "pilot"], "pilot clip", 2)
    for s in ("S01", "S02"):
        add(df[df.speaker_id == s], "reads from a sheet (eyes most down)", by="eye_down_rel")
    for s in ("S04", "S09"):
        add(df[(df.speaker_id == s) & (df.beard == "yes")], "beard")
    add(df[df.speaker_id == "S10"], "other phone, portrait")
    rest = df.assign(nf=df["flags"].str.count(";") + (df["flags"] != "")).sort_values(["nf", "pitch_p90"], ascending=False)
    add(rest[rest.nf > 0], "most flags", n, by="nf")
    return picks[:n]


def contact_sheet(cfg: dict, picks: list[tuple[str, str]], out: Path) -> list[Path]:
    """Stack the per-clip overlay rows (already drawn by Stage 4), every row scaled to the same height, `rows_per_page` rows
    per image: out_p1.png, out_p2.png, ..."""
    import cv2
    rc = cfg["landmarks_report"]
    ov = resolve_path(cfg, "landmarks_reports") / "overlays"
    rows = []
    for cid, why in picks:
        img = cv2.imread(str(ov / f"{cid}.png"))
        if img is None:
            continue
        img = cv2.resize(img, (int(img.shape[1] * rc["row_height"] / img.shape[0]), rc["row_height"]), interpolation=cv2.INTER_AREA)
        lab = np.full((26, img.shape[1], 3), 235, np.uint8)
        cv2.putText(lab, why, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 160), 1, cv2.LINE_AA)
        rows.append(np.concatenate([lab, img], axis=0))
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in out.parent.glob(out.stem + "_p*.png"):
        old.unlink()
    pages, per = [], rc["rows_per_page"]
    for k in range(0, len(rows), per):
        page = rows[k:k + per]
        width = max(r.shape[1] for r in page)
        img = np.concatenate([np.pad(r, ((0, 6), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in page], axis=0)
        path = out.with_name(f"{out.stem}_p{k // per + 1}.png")
        cv2.imwrite(str(path), img)
        pages.append(path)
    return pages


def speaker_table(df) -> list[dict]:
    out = []
    for s, g in df.groupby("speaker_id"):
        fr = g["frames"].sum()
        out.append({"speaker": s, "clips": len(g), "frames": int(fr), "beard": g["beard"].iloc[0],
                    "sources": ", ".join(sorted(set(g["source_type"]))),
                    "face found": f"{(g['face_found'] * g['frames']).sum() / fr:.1%}",
                    "interp.": int(g["interpolated"].sum()), "missing": int(g["missing"].sum()), "jumps": int(g["jumps_rejected"].sum()),
                    "abs yaw max": g["yaw_abs_max"].max(), "pitch med": round(float(g["pitch_median"].median()), 1),
                    "pitch p90 max": g["pitch_p90"].max(), "eyes down med": round(float(g["eye_down_median"].median()), 2),
                    "mouth px med": round(float(g["mouth_px_median"].median())), "mouth px min": g["mouth_px_min"].min(),
                    "lip range med": round(float((g["aperture_p90"] - g["aperture_p10"]).median()), 3),
                    "flagged clips": int((g["flags"] != "").sum())})
    return out


def write_report(cfg: dict, df, sheets: list[Path], failures: int) -> Path:
    fc, q, lc = cfg["landmarks_report"]["flags"], cfg["quality"], cfg["landmarks"]
    rep = resolve_path(cfg, "landmarks_reports")
    T = int(df["frames"].sum())
    found = float((df["face_found"] * df["frames"]).sum() / T) if T else 0.0
    lines = [f"# Stage 4: landmarks ({datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})", "",
             "Generated by `ramz landmarks`. Images (overlays, contact sheet) are in the git-ignored `reports/landmarks/`; this text "
             "has no media.", "",
             "## 1. Totals", "",
             f"- clips: {len(df)} ({(df.kind == 'file').sum()} whole files, {(df.kind == 'segment').sum()} segments); failures: {failures}",
             f"- frames at {cfg['decode']['target_fps']} fps: {T}; face found by a detector in {found:.2%} of them; "
             f"interpolated {int(df['interpolated'].sum())}; still missing {int(df['missing'].sum())}; rejected jumps {int(df['jumps_rejected'].sum())}; "
             f"frames from the downscaled pass only {int(df['from_downscaled'].sum())}",
             f"- clips with every frame from the full-resolution crop (pass 2): {(df['from_crop'] == df['frames']).sum()} / {len(df)}",
             f"- clips where a second face was seen: {(df['max_faces'] > 1).sum()}",
             f"- abs(yaw) max over all frames: {df['yaw_abs_max'].max()} deg (threshold {q['max_yaw_deg']}); frames over: {int(df['frames_yaw_over'].sum())}",
             f"- pitch (positive = head down): clip medians {df['pitch_median'].min()} to {df['pitch_median'].max()} deg; "
             f"largest p90 {df['pitch_p90'].max()} deg (flag above {fc['pitch_down_deg']}); above the speaker's own median: "
             f"largest {df['pitch_rel_p90'].max()} deg (flag above {fc['pitch_down_rel_deg']})",
             f"- mouth width (original px): clip medians {df['mouth_px_median'].min()} to {df['mouth_px_median'].max()}; "
             f"smallest single frame {df['mouth_px_min'].min()} (flag below {q['min_mouth_px']})",
             f"- lip opening (inner gap / mouth width) range p90-p10: {(df['aperture_p90'] - df['aperture_p10']).min():.3f} to "
             f"{(df['aperture_p90'] - df['aperture_p10']).max():.3f} (flag below {fc['min_aperture_range']})",
             f"- runtime per clip: median {df['runtime_s'].median():.1f} s, max {df['runtime_s'].max():.1f} s "
             f"(Machine 2, CPU only; total {df['runtime_s'].sum() / 60:.0f} CPU-min)", ""]
    lines += ["## 2. Per speaker", "", _md_table(speaker_table(df)), "",
              "`face found` = frames with landmarks from a detector (crop or downscaled pass), before interpolation. "
              "`lip range` = p90 - p10 of the inner lip gap divided by the mouth width (0 = never opens).", ""]
    counts = {f: int(df["flags"].str.split(";").apply(lambda xs: f in xs).sum()) for f in FLAG_TEXT}
    lines += ["## 3. Flags (for Stage 6 QC; a flag never fails or drops a clip)", "",
              _md_table([{"flag": f, "clips": counts[f], "meaning": FLAG_TEXT[f]} for f in FLAG_TEXT]), ""]
    bad = df[df["flags"] != ""].sort_values(["speaker_id", "clip_id"])
    lines += [f"## 4. Every clip with a flag ({len(bad)})", ""]
    if len(bad):
        lines += [_md_table([{"clip_id": r.clip_id, "speaker": r.speaker_id, "phrase": r.phrase_id, "source": r.source_type,
                              "flags": r.flags.replace(";", ", "), "face": f"{r.face_found:.0%}", "gap": r.longest_gap,
                              "abs yaw max": r.yaw_abs_max, "pitch p90": r.pitch_p90, "pitch vs spk": r.pitch_rel_p90,
                              "eyes down": r.eye_down_median, "eyes vs spk": r.eye_down_rel,
                              "mouth px min": r.mouth_px_min, "lip range": round(r.aperture_p90 - r.aperture_p10, 3)}
                             for r in bad.itertuples()]), ""]
    else:
        lines += ["None.", ""]
    lines += ["## 5. Images", ""] + [f"- `{p.relative_to(rep.parent.parent).as_posix()}`" for p in sheets] + \
             [f"- per clip: `reports/landmarks/overlays/<clip_id>.png` ({len(list((rep / 'overlays').glob('*.png')))} files)", ""]
    notes = rep / "notes.md"
    if notes.is_file():
        lines += ["## 6. What the images show (notes)", "", notes.read_text(encoding="utf-8").strip(), ""]
    text = chr(10).join(lines) + chr(10)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "REPORT.md").write_text(text, encoding="utf-8")
    tracked = resolve_path(cfg, "landmarks_report_tracked")
    tracked.parent.mkdir(parents=True, exist_ok=True)
    tracked.write_text(text, encoding="utf-8")
    return rep / "REPORT.md"
