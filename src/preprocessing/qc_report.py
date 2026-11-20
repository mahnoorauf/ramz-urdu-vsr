"""Stage 6 proposal for Mahnoor: distributions, proposed pass / warn / fail thresholds with reasons, galleries of the worst
clips, and the clips that WOULD warn or fail. Nothing is applied here (qc.run writes statuses only after approval)."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .config import resolve_path
from .inspection_report import _md_table as _md

REASONS = {
    "face_found": "Below 90% of frames with landmarks the crop cannot follow the mouth. Today every clip has 100%.",
    "longest_gap": "A gap longer than landmarks.max_gap_frames (5) was not interpolated, so the crop holds still frames there.",
    "effective_mouth_px": ("The 112 px mouth crop spans 1.2 IOD and the mouth is ~0.57 IOD, about 53 px in the crop. A mouth "
                           "narrower than 53 px in the ORIGINAL video is upsampled, so the crop shows less detail than it seems "
                           "(warn). Below ~25 px the lip shape itself is lost (fail). The data has 103-219 px."),
    "yaw_abs_max": "30 deg = quality.max_yaw_deg: the far side of the mouth is hidden (fail). 20 deg: noticeably turned (warn).",
    "yaw_rel_p90": "Turned more than 10 deg away from this speaker's own usual pose for a tenth of the trim.",
    "pitch_down_rel_p90": ("Looking down more than 15 deg against the speaker's own pose (camera height shifts whole sessions, "
                           "Stage 4). The upper lip is foreshortened. Stage 4's 8 deg note-level flags stay notes."),
    "lip_motion_score": ("Lips move less than 65% of what other speakers do ON THE SAME PHRASE (mean of vertical opening and "
                         "width change). This is a warn only, never a fail: low movement is a real property of the speaker or "
                         "the take, and part of the research question (Mahnoor: keep and track)."),
    "sharpness_rel": ("Blur on the ALIGNED mouth crop relative to the speaker's own clips: raw sharpness depends on the face "
                      "(beard and stubble are sharp, smooth skin is not; D011, D016). Below 0.75x the speaker's median: warn; "
                      "below 0.5x: fail (the lips are smeared)."),
    "occluded_frac": "Any occluded frame inside the trim is a warn; more than 20% is a fail (the lips are not visible).",
    "trim_rel": ("A trim under 0.6x or over 1.8x the median of the same phrase may have cut or included the wrong movement. "
                 "This is a guard: today's range is 0.63-1.67."),
    "brightness": "A mean gray below 40 is too dark to see the lips; above 220 is washed out.",
    "exposure_clip_frac": "More than 5% of the mouth-crop pixels are pure black or white (clipped).",
}


def evaluate_row(row: dict, thresholds: dict) -> list[tuple[str, str]]:
    """[(level, metric)] for one clip; level 'warn' or 'fail'. A fail on a metric replaces its warn."""
    out = []
    for m, t in thresholds.items():
        x = row.get(m)
        if x is None or (isinstance(x, float) and np.isnan(x)):
            continue
        fail = ("fail_below" in t and x < t["fail_below"]) or ("fail_above" in t and x > t["fail_above"])
        warn = ("warn_below" in t and x < t["warn_below"]) or ("warn_above" in t and x > t["warn_above"])
        if fail:
            out.append(("fail", m))
        elif warn:
            out.append(("warn", m))
    return out


def status_of(reasons: list[tuple[str, str]], penalty: float) -> tuple[str, float]:
    if any(lv == "fail" for lv, _ in reasons):
        return "fail", 0.0
    n = sum(1 for lv, _ in reasons if lv == "warn")
    return ("warn" if n else "pass"), max(0.25, 1.0 - penalty * n)


def _tbl(rows: list[dict]) -> str:
    return _md(list(rows[0]), [list(r.values()) for r in rows]) if rows else "(none)"


def _fmt(t: dict) -> str:
    parts = [f"{k.replace('_', ' ')} {v}" for k, v in t.items()]
    return ", ".join(parts)


def write_proposal(cfg: dict, df) -> object:
    from .qc import METRICS, gallery, plot_metric
    qc = cfg["qc"]
    thr = qc["thresholds"]
    rep = resolve_path(cfg, "qc_reports")
    (rep / "plots").mkdir(parents=True, exist_ok=True)
    (rep / "galleries").mkdir(parents=True, exist_ok=True)
    images = []
    for col, title, unit, worst in METRICS:
        t = thr.get(col, {})
        lines = {"warn": t.get("warn_below", t.get("warn_above")), "fail": t.get("fail_below", t.get("fail_above"))}
        p = rep / "plots" / f"{col}.png"
        plot_metric(df, col, title, unit, lines, p)
        images.append(p)
        if df[col].nunique() > 1:
            g = rep / "galleries" / f"worst_{col}.png"
            gallery(cfg, df, col, worst, qc["gallery_n"], g, col.replace("_", " ")[:14])
            images.append(g)
    ev = {r["clip_id"]: evaluate_row(r, thr) for r in df.to_dict("records")}
    st = {c: status_of(v, qc["warn_penalty"]) for c, v in ev.items()}
    counts = {k: sum(1 for s, _ in st.values() if s == k) for k in ("pass", "warn", "fail")}
    dist = []
    for col in list(thr):
        x = df[col].astype(float)
        nwarn = sum(1 for v in ev.values() if ("warn", col) in v)
        nfail = sum(1 for v in ev.values() if ("fail", col) in v)
        dist.append({"metric": col, "min": round(x.min(), 3), "p1": round(x.quantile(.01), 3), "p5": round(x.quantile(.05), 3),
                     "median": round(x.median(), 3), "p95": round(x.quantile(.95), 3), "max": round(x.max(), 3),
                     "proposed": _fmt(thr[col]), "would warn": nwarn, "would fail": nfail})
    flagged = [{"clip_id": c, "speaker": df.loc[df.clip_id == c, "speaker_id"].iloc[0], "phrase": df.loc[df.clip_id == c, "phrase_id"].iloc[0],
                "source": df.loc[df.clip_id == c, "source_type"].iloc[0], "would be": st[c][0], "score": st[c][1],
                "reasons": ", ".join(f"{lv}: {m} {float(df.loc[df.clip_id == c, m].iloc[0]):.3g}" for lv, m in v)}
               for c, v in sorted(ev.items(), key=lambda kv: (df.loc[df.clip_id == kv[0], 'speaker_id'].iloc[0], kv[0])) if v]
    spk = [{"speaker": s, "clips": len(g), "lip motion score median": round(g.lip_motion_score.median(), 2),
            "min": round(g.lip_motion_score.min(), 2), "opening (raw) median": round(g.lip_motion.median(), 3),
            "sharpness (raw) median": round(g.sharpness.median(), 1), "beard": ""} for s, g in df.groupby("speaker_id")]
    import csv
    sp = resolve_path(cfg, "speakers_csv")
    if sp.is_file():
        beard = {}
        for r in csv.DictReader(sp.open(encoding="utf-8")):
            beard[r["speaker_id"]] = r.get("beard", "")
        for r in spk:
            r["beard"] = beard.get(r["speaker"], "")
    ph = df.groupby("phrase_id")[["lip_motion", "width_range"]].median().round(3)
    lowp = ph.sort_values("lip_motion").head(5)

    def clip_line(cid: str) -> str:
        r = df[df.clip_id == cid].iloc[0]
        return (f"`{cid}` {r.speaker_id} {r.phrase_id}: opening {r.lip_motion:.3f} ({r.lip_phrase_rel:.2f}x the phrase median, "
                f"{r.lip_motion_rel:.2f}x the speaker's), width change {r.width_range:.3f} ({r.width_phrase_rel:.2f}x the phrase), "
                f"score {r.lip_motion_score:.2f}; sharpness {r.sharpness_rel:.2f}x the speaker's; trim {r.trim_s:.2f} s "
                f"({r.trim_rel:.2f}x the phrase median); would be **{st[cid][0]}**")
    head = (f"**Applied.** Thresholds approved by {qc.get('approved_by')} on {qc.get('approved_on')}; `ramz qc` writes pass / "
            "warn / fail to `data/manifests/qc.parquet`." if qc.get("approved") else
            "**Nothing is applied.** These are proposals; after approval `ramz qc` writes pass / warn / fail to "
            "`data/manifests/qc.parquet`.")
    lines = [f"# Stage 6: QC ({'approved' if qc.get('approved') else 'proposal'}; {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')})", "",
             head + " A status never deletes a clip: `fail` only keeps it out of training (Stage 7); `warn` keeps it in "
             "training (blur and low lip motion included, Mahnoor 2026-11-16) and is tracked in the evaluation.", "",
             "All metrics are measured INSIDE each clip's trim (the speaker's own lip window, Stage 5), on the aligned crops. "
             "Images: `reports/qc/plots/` (histogram + per speaker, with the proposed lines) and `reports/qc/galleries/` "
             f"(the {qc['gallery_n']} worst clips per metric).", "",
             "## 1. Distributions and proposed thresholds", "", _tbl(dist), "",
             "## 2. Why these thresholds", ""] + [f"- **{m}** ({_fmt(thr[m])}): {REASONS.get(m, '')}" for m in thr] + ["",
             (f"## 3. Statuses (applied): pass {counts['pass']}, warn {counts['warn']}, fail {counts['fail']}" if qc.get("approved") else
              f"## 3. What would happen (proposal, NOT applied): pass {counts['pass']}, warn {counts['warn']}, fail {counts['fail']}"), "",
             f"quality_score = 1 - {qc['warn_penalty']} per warn reason (at least 0.25); fail = 0.", "", _tbl(flagged), "",
             "## 4. Low lip motion: S07 P12, S09 P29 and the phrase effect", "",
             "- Lip motion depends on the PHRASE, not only on the speaker. The phrases with the smallest vertical opening are "
             + ", ".join(f"{p} ({ph.loc[p, 'lip_motion']:.3f} opening, {ph.loc[p, 'width_range']:.3f} width change)" for p in lowp.index)
             + ". Rounded vowels move the lips forward and narrow them instead of opening them, so the score combines opening "
             "AND width change, each relative to the same phrase spoken by the other speakers.",
             "- " + clip_line("181e520b672b") + ". Stage 4 reported 0.048 because it measured over the whole clip: he opens his "
             "mouth for only 6 frames (0.24 s) of 61, so the 90th percentile of the whole clip is still 'closed'. Inside the trim "
             "his opening is normal for him; what is low is the WIDTH change on this phrase.",
             "- " + clip_line("2a67baeea1e5") + ".",
             "- Per speaker (to track whether low-movement speakers do worse, as Mahnoor asked):", "", _tbl(spk), "",
             "## 5. Already clean in this data (guards for new recordings and the demo)", "",
             f"- face found 100% in every clip; no landmark gap; no occluded frame inside any trim; abs(yaw) <= {df.yaw_abs_max.max():.1f} deg; "
             f"mouth width {df.effective_mouth_px.min():.0f}-{df.effective_mouth_px.max():.0f} px; brightness {df.brightness.min():.0f}-{df.brightness.max():.0f}; "
             f"exposure clipping <= {df.exposure_clip_frac.max():.3f}.",
             f"- Audio (information only, never a model input): SNR {df.snr_db.min():.1f}-{df.snr_db.max():.1f} dB; no clipping.", "",
             "## 6. Images", ""] + [f"- `{p.relative_to(rep.parent.parent).as_posix()}`" for p in images] + [""]
    notes = rep / "notes.md"
    if notes.is_file():
        lines += ["## 7. What the images show (notes)", "", notes.read_text(encoding="utf-8").strip(), ""]
    text = chr(10).join(lines) + chr(10)
    (rep / "PROPOSAL.md").write_text(text, encoding="utf-8")
    resolve_path(cfg, "qc_proposal_tracked").write_text(text, encoding="utf-8")
    return rep / "PROPOSAL.md"
