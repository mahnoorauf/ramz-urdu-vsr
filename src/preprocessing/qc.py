"""Stage 6: quality control. Flag, never delete (CLAUDE.md Stage 6).

`ramz qc` computes per-clip metrics INSIDE each clip's trim (the speaker's own lip window) from the Stage 5 views, the
Stage 4 landmarks and the Stage 2 audio table, writes data/manifests/qc_metrics.parquet|csv, and a PROPOSAL
(reports/qc/PROPOSAL.md + plots + galleries of the worst clips; committed copy docs/STAGE6_QC_PROPOSAL.md).

Nothing is applied until Mahnoor approves the thresholds: only then (`qc.approved` in the config) does `ramz qc` write
pass / warn / fail into data/manifests/qc.parquet. Even then a status never deletes a clip; `fail` only keeps it out of
training (CLAUDE.md Stage 7e)."""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from .config import resolve_path


def mouth_frame_stats(mouth: np.ndarray) -> dict[str, float]:
    """Sharpness (median variance of the Laplacian of the gray aligned mouth crop), brightness and exposure clipping,
    over the frames given (the trim)."""
    import cv2
    if len(mouth) == 0:
        return {"sharpness": float("nan"), "brightness": float("nan"), "dark_frac": float("nan"), "bright_frac": float("nan")}
    gray = np.array([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in mouth])
    lap = [float(cv2.Laplacian(g, cv2.CV_64F).var()) for g in gray]
    return {"sharpness": float(np.median(lap)), "brightness": float(gray.mean()),
            "dark_frac": float((gray <= 5).mean()), "bright_frac": float((gray >= 250).mean())}


def compute_metrics(cfg: dict):
    """One row per clip in manifest_views (the clips in use)."""
    import pandas as pd
    fps = cfg["decode"]["target_fps"]
    v = pd.read_parquet(resolve_path(cfg, "manifest_views"))
    lmk = pd.read_parquet(resolve_path(cfg, "manifest_landmarks")).set_index("clip_id")
    audio = pd.read_parquet(resolve_path(cfg, "manifest_audio")).drop_duplicates("clip_id").set_index("clip_id")   # pilot copies share a clip_id
    clips = pd.read_parquet(resolve_path(cfg, "clips_table")).set_index("clip_id")
    base = resolve_path(cfg, "processed_dir") / cfg["views"]["dataset_version"] / "views"
    rows, pose = [], {}
    for r in v.itertuples():
        s0, s1 = int(r.start_frame), int(r.end_frame)
        mouth = np.load(base / "mouth" / f"{r.clip_id}.npy", mmap_mode="r")[s0:s1]
        feat = np.load(base / "landmarks" / f"{r.clip_id}.npy", mmap_mode="r")[s0:s1]
        meta = json.loads((base / "_meta" / f"{r.clip_id}.json").read_text(encoding="utf-8"))
        names = meta["landmark_features"]
        yaw, pitch = np.asarray(feat[:, names.index("yaw")], float), np.asarray(feat[:, names.index("pitch")], float)
        width = np.asarray(feat[:, names.index("mouth_width")], float)
        width_range = float((np.percentile(width, 90) - np.percentile(width, 10)) / np.median(width)) if len(width) else float("nan")
        pose[r.clip_id] = (yaw, pitch)
        occ = [f for f in meta.get("occluded_frames", []) if s0 <= f < s1]
        src = clips.loc[r.clip_id, "parent_clip_id"] if r.kind == "segment" else r.clip_id
        a = audio.loc[src] if src in audio.index else None
        lk = lmk.loc[r.clip_id] if r.clip_id in lmk.index else None
        rows.append({"clip_id": r.clip_id, "kind": r.kind, "speaker_id": r.speaker_id, "phrase_id": r.phrase_id,
                     "source_type": r.source_type, "session_id": r.session_id,
                     "face_found": float(lk.face_found) if lk is not None else float("nan"),
                     "longest_gap": int(lk.longest_gap) if lk is not None else 0,
                     "effective_mouth_px": float(r.effective_mouth_px),
                     "yaw_abs_max": float(np.nanmax(np.abs(yaw))) if len(yaw) else float("nan"),
                     "lip_motion": float(r.lip_motion) if r.lip_motion == r.lip_motion else float("nan"),
                     "width_range": width_range,
                     "occluded_frames": len(occ), "occluded_frac": len(occ) / max(1, s1 - s0),
                     "trim_s": (s1 - s0) / fps, "trim_source": r.trim_source,
                     "snr_db": float(a.snr_db) if a is not None and a.snr_db == a.snr_db else float("nan"),
                     "audio_clipped_frac": float(a.clipped_fraction) if a is not None and a.clipped_fraction == a.clipped_fraction else float("nan"),
                     **mouth_frame_stats(np.asarray(mouth))})
    df = pd.DataFrame(rows)
    # head pose relative to each speaker's own median (camera height shifts whole sessions, Stage 4)
    for s, g in df.groupby("speaker_id"):
        ys = np.concatenate([pose[c][0] for c in g.clip_id])
        ps = np.concatenate([pose[c][1] for c in g.clip_id])
        my, mp = float(np.nanmedian(ys)), float(np.nanmedian(ps))
        for c in g.clip_id:
            y, p = pose[c]
            i = df.index[df.clip_id == c][0]
            df.loc[i, "yaw_rel_p90"] = float(np.nanpercentile(np.abs(y - my), 90)) if len(y) else np.nan
            df.loc[i, "pitch_down_rel_p90"] = float(np.nanpercentile(p - mp, 90)) if len(p) else np.nan
    # per-speaker normalisation: blur (texture differs by face: beards are "sharp", smooth skin is not; D011, D016)
    # and lip motion (some people move their lips less)
    df["sharpness_rel"] = df.sharpness / df.groupby("speaker_id").sharpness.transform("median")
    df["lip_motion_rel"] = df.lip_motion / df.groupby("speaker_id").lip_motion.transform("median")
    # lip motion depends on the PHRASE (rounded vowels move the lips forward and narrow them instead of opening them), so
    # the score compares each clip with other speakers saying the same phrase, in both directions: vertical opening
    # (lip_motion) and width change (rounding / spreading). 1 = typical for this phrase.
    df["lip_phrase_rel"] = df.lip_motion / df.groupby("phrase_id").lip_motion.transform("median")
    df["width_phrase_rel"] = df.width_range / df.groupby("phrase_id").width_range.transform("median")
    df["lip_motion_score"] = (df.lip_phrase_rel + df.width_phrase_rel) / 2
    df["exposure_clip_frac"] = df.dark_frac + df.bright_frac
    df["trim_rel"] = df.trim_s / df.groupby("phrase_id").trim_s.transform("median")
    return df


METRICS = [   # column, title, unit/explanation, direction of "bad" ('low' / 'high')
    ("effective_mouth_px", "Mouth size", "median mouth width in ORIGINAL pixels", "low"),
    ("yaw_rel_p90", "Head turn vs own median", "p90 of |yaw - speaker median| (deg)", "high"),
    ("pitch_down_rel_p90", "Head down vs own median", "p90 of pitch - speaker median (deg, + = down)", "high"),
    ("lip_motion", "Lip motion", "p90-p10 of inner lip opening / mouth width, in the trim", "low"),
    ("lip_motion_score", "Lip motion vs the same phrase", "mean of (opening, width change) / phrase median; 1 = typical", "low"),
    ("sharpness_rel", "Blur vs own median", "mouth-crop sharpness / speaker median (1 = typical for this face)", "low"),
    ("occluded_frac", "Occlusion", "share of trim frames flagged occluded", "high"),
    ("trim_s", "Trim length", "seconds", "low"),
    ("trim_rel", "Trim length vs phrase median", "trim / median trim of the same phrase", "low"),
    ("brightness", "Brightness", "mean gray of the mouth crop (0-255)", "low"),
    ("exposure_clip_frac", "Exposure clipping", "share of mouth-crop pixels <= 5 or >= 250", "high"),
]


def plot_metric(df, col: str, title: str, unit: str, lines: dict, out) -> None:
    """Histogram (left) and per-speaker strip plot (right), with the proposed warn / fail lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = df[col].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    ax[0].hist(x.dropna(), bins=30, color="#4a7ab5")
    ax[0].set_title(f"{title} (n={x.notna().sum()})", fontsize=10)
    ax[0].set_xlabel(unit, fontsize=8)
    spk = sorted(df.speaker_id.unique())
    for i, s in enumerate(spk):
        y = df.loc[df.speaker_id == s, col].astype(float)
        ax[1].scatter(np.full(len(y), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(y)), y, s=10, alpha=0.7)
    ax[1].set_xticks(range(len(spk)))
    ax[1].set_xticklabels(spk, fontsize=8)
    ax[1].set_title("per speaker", fontsize=10)
    for name, val in lines.items():
        if val is None:
            continue
        for a in ax:
            (a.axvline if a is ax[0] else a.axhline)(val, color="#d08000" if name == "warn" else "#c00000", ls="--", lw=1)
    ax[1].legend(handles=[plt.Line2D([], [], color="#d08000", ls="--", label="warn"), plt.Line2D([], [], color="#c00000", ls="--", label="fail")],
                 fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def gallery(cfg: dict, df, col: str, worst: str, n: int, out, label: str) -> None:
    """The n worst clips for a metric: the mouth crop at the middle of the trim, with the value."""
    import cv2
    base = resolve_path(cfg, "processed_dir") / cfg["views"]["dataset_version"] / "views"
    v = __import__("pandas").read_parquet(resolve_path(cfg, "manifest_views")).set_index("clip_id")
    d = df.dropna(subset=[col]).sort_values(col, ascending=(worst == "low")).head(n)
    tiles = []
    for r in d.itertuples():
        w = v.loc[r.clip_id]
        m = np.load(base / "mouth" / f"{r.clip_id}.npy", mmap_mode="r")
        f = cv2.cvtColor(np.asarray(m[(int(w.start_frame) + int(w.end_frame)) // 2]), cv2.COLOR_RGB2BGR)
        f = cv2.resize(f, (160, 160))
        lab = np.full((36, 160, 3), 255, np.uint8)
        cv2.putText(lab, f"{r.speaker_id} {r.phrase_id} {r.clip_id[:6]}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(lab, f"{label} {getattr(r, col):.3g}", (3, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 160), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([lab, f], axis=0))
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.concatenate(tiles[i:i + cols], axis=1) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out), np.concatenate(rows, axis=0))


def run(cfg: dict, args) -> int:
    from .qc_report import write_proposal
    df = compute_metrics(cfg)
    out = resolve_path(cfg, "qc_metrics")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8")
    print(f"[qc] metrics for {len(df)} clips -> {out}")
    rep = write_proposal(cfg, df)
    if not cfg["qc"].get("approved"):
        print(f"[qc] proposal -> {rep} (nothing applied: qc.approved = false)")
        return 0
    from .qc_report import evaluate_row, status_of
    rows = []
    for r in df.to_dict("records"):
        reasons = evaluate_row(r, cfg["qc"]["thresholds"])
        status, score = status_of(reasons, cfg["qc"]["warn_penalty"])
        rows.append({"clip_id": r["clip_id"], "speaker_id": r["speaker_id"], "phrase_id": r["phrase_id"], "status": status,
                     "quality_score": score, "quality_reasons": ";".join(f"{lv}:{m}" for lv, m in reasons),
                     "approved_by": cfg["qc"].get("approved_by", ""), "approved_on": cfg["qc"].get("approved_on", "")})
    import pandas as pd
    st = pd.DataFrame(rows)
    p = resolve_path(cfg, "qc_status")
    st.to_parquet(p, index=False)
    st.to_csv(p.with_suffix(".csv"), index=False, encoding="utf-8")
    print(f"[qc] APPLIED (approved by {cfg['qc'].get('approved_by')}): " + ", ".join(f"{k} {v}" for k, v in st.status.value_counts().items()) + f" -> {p}")
    return 0
