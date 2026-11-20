"""Stage 5 runner: `ramz views` = preprocess_video() for every clip in use, from the cached Stage 4 landmarks.

Per clip: data/processed/<dataset_version>/views/<view>/<clip_id>.npy for view in (mouth, face, mouth_pretrained,
landmarks) + views/_meta/<clip_id>.json (trim, jitter, quality, versions, config hash). Then
data/manifests/manifest_views.parquet|.csv and the report (views_report.py)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from .config import REPO_ROOT, config_hash, resolve_path
from .preprocess import VIEW_NAMES, preprocess_video
from .runinfo import is_current, run_metadata, write_sidecar

STAGE = "views"
HASH_SECTIONS = ("decode", "landmarks", "face_model", "alignment", "smoothing", "views", "trim", "_lips")


# Settings that apply to SPECIFIC clips only are not part of the global hash (changing them must not re-run every clip):
# each clip's value is stored in its sidecar and compared per clip in `done()` (see `clip_settings`).
PER_CLIP_SETTINGS = {"trim": ("preroll_max_frames",)}


def hash_cfg(cfg: dict) -> dict:
    """The config as hashed for the views cache: the trim uses segments.lips only (so only that part of `segments` is
    hashed), and per-clip settings (PER_CLIP_SETTINGS) are left out."""
    out = {**cfg, "_lips": cfg["segments"]["lips"]}
    for sec, keys in PER_CLIP_SETTINGS.items():
        out[sec] = {k: v for k, v in cfg[sec].items() if k not in keys}
    return out


def clip_settings(item: dict) -> dict:
    """The per-clip settings that change this clip's output (compared with its sidecar to decide a re-run)."""
    return {"preroll_max": int(item.get("preroll_max") or 0)}


def views_dir(cfg: dict) -> Path:
    return resolve_path(cfg, "processed_dir") / cfg["views"]["dataset_version"] / "views"


def segment_speech(regions: list, start: float, end: float) -> list[list[float]]:
    """A parent's speech regions inside [start, end), shifted to segment time."""
    out = []
    for s, e in regions:
        s2, e2 = max(s, start), min(e, end)
        if e2 > s2:
            out.append([round(s2 - start, 3), round(e2 - start, 3)])
    return out


LM_KEYS = ("landmarks", "detected", "detector", "head_pose", "blendshapes")


def preroll_onset(aperture: np.ndarray, i0: int, smooth: int) -> int:
    """Frames of lip onset before index i0 (the segment's first frame): walk back from i0 while the (smoothed) lip
    opening keeps falling, i.e. to the closure the phrase's first movement starts from. 0 when the opening at i0 is
    already a local minimum (the movement starts inside the segment)."""
    a = np.where(np.isfinite(aperture), aperture, np.nanmedian(aperture))
    k = max(1, int(smooth))
    a = np.convolve(np.pad(a, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    eps = 0.02 * (np.percentile(a[i0:], 90) - np.percentile(a[i0:], 20)) if len(a) > i0 else 0.0
    i = i0
    while i > 0 and a[i - 1] < a[i] - eps:
        i -= 1
    return i0 - i


def measure_preroll(item: dict, lm: dict) -> tuple[int, dict]:
    """For an approved segment: landmarks of up to trim.preroll_max_frames frames before its start (the segment is a
    range in the original video, so they exist), and how many of them belong to the speaker's own lip onset."""
    from .inventory import ensure_face_model
    from .landmarks import compute_landmarks
    from .preprocess import inner_aperture
    cfg = item["cfg"]
    fps, kmax = cfg["decode"]["target_fps"], int(item["preroll_max"])
    start = float(item["start_s"])
    pre = compute_landmarks(REPO_ROOT / item["rel_path"], max(0.0, start - kmax / fps), start, int(item["probe"]["display_width"]),
                            int(item["probe"]["display_height"]), bool(item["probe"].get("is_interlaced")), cfg, str(ensure_face_model(cfg)))
    n = min(kmax, len(pre["landmarks"]), int(round(start * fps)))          # decoding [start - k/fps, start) can give k+1 frames
    pre = {k: np.asarray(pre[k])[:n] for k in LM_KEYS}
    ap = inner_aperture(np.concatenate([pre["landmarks"], lm["landmarks"]]).astype(float))
    k = min(n, preroll_onset(ap, n, cfg["segments"]["lips"]["smooth"]))
    return k, {key: v[n - k:] for key, v in pre.items()}


def view_clip(item: dict) -> dict:
    """Top level for worker processes."""
    cfg = item["cfg"]
    fps = cfg["decode"]["target_fps"]
    t0 = time.time()
    lm = dict(np.load(resolve_path(cfg, "landmarks_dir") / f"{item['clip_id']}.npz"))
    k, start, speech = 0, item.get("start_s"), item["speech"]
    if item.get("preroll_max") and item["kind"] == "segment":
        k, pre = measure_preroll(item, lm)
        if k:   # prepend the onset frames; the segment's clip_id, label and range stay as approved
            lm = {key: np.concatenate([pre[key].astype(np.asarray(lm[key]).dtype), lm[key]]) for key in LM_KEYS}
            start = float(item["start_s"]) - k / fps
            speech = [[round(a + k / fps, 3), round(b + k / fps, 3)] for a, b in speech]
    views, meta, quality = preprocess_video(REPO_ROOT / item["rel_path"], cfg, start, item.get("end_s"),
                                            landmarks=lm, speech_regions=speech, probe_info=item["probe"])
    meta.update(preroll_approved=bool(item.get("preroll_max")), preroll_frames=k, view_start_s=start, clip_settings=clip_settings(item))
    base = views_dir(cfg)
    for v in VIEW_NAMES:
        (base / v).mkdir(parents=True, exist_ok=True)
        np.save(base / v / f"{item['clip_id']}.npy", views[v])
    (base / "_meta").mkdir(parents=True, exist_ok=True)
    row = {"clip_id": item["clip_id"], "kind": item["kind"], "runtime_s": round(time.time() - t0, 2), **quality,
           "trim": meta["trim"], "jitter_mouth_px": meta["jitter_mouth_px"]}
    write_sidecar(base / "_meta" / f"{item['clip_id']}.json",
                  {**item["meta"], **meta, "quality": quality, "clip_id": item["clip_id"], "rel_path": item["rel_path"],
                   "speech_regions_used": speech,
                   "runtime_s": row["runtime_s"]})
    return row


def boundary_check(trim: dict, fps: float, tcfg: dict) -> dict[str, Any]:
    """Can the trim cut this speaker mid-phrase? The kept lip movement is always fully inside (it is padded), so only
    (a) a recording that starts / ends while the lips move, or (b) a left-out lip cluster that overlaps speech and moves
    about as much as the kept one (possibly part of the phrase) can. Returns the evidence and a verdict."""
    dur = trim.get("duration_s") or 0.0
    s, e = trim["start_frame"] / fps, trim["end_frame"] / fps
    out: dict[str, Any] = {"trim_start_s": round(s, 3), "trim_end_s": round(e, 3)}
    if trim["trim_source"] == "full_fallback":
        return {**out, "lip_start_s": None, "lip_end_s": None, "pad_before_s": None, "pad_after_s": None,
                "lips_at_clip_start": False, "lips_at_clip_end": False, "dropped_speech_clusters": 0,
                "boundary_check": "no lip movement found: whole clip kept"}
    ls, le = trim["lip_start_s"], trim["lip_end_s"]
    chosen = [c for c in trim.get("clusters", []) if c["chosen"]]
    act = chosen[0]["activity"] if chosen else 0.0
    dropped = [c for c in trim.get("clusters", []) if not c["chosen"] and c["speech_overlap_s"] > 0
               and c["activity"] >= tcfg["check_dropped_activity"] * act]
    at_start, at_end = ls <= tcfg["check_edge_s"], le >= dur - tcfg["check_edge_s"]
    notes = []
    if at_start:
        notes.append("lips already open or moving at the clip start (the recording or segment may start mid-movement)")
    if at_end:
        notes.append("lips still open or moving at the clip end (the recording or segment may end mid-movement)")
    if dropped:
        notes.append(f"{len(dropped)} left-out lip cluster(s) overlap speech: " + ", ".join(f"{c['start_s']:.2f}-{c['end_s']:.2f} s" for c in dropped))
    return {**out, "lip_start_s": ls, "lip_end_s": le, "pad_before_s": round(ls - s, 3), "pad_after_s": round(e - le, 3),
            "lips_at_clip_start": at_start, "lips_at_clip_end": at_end, "dropped_speech_clusters": len(dropped),
            "boundary_check": "; ".join(notes) or "ok"}


def manifest_row(j: dict, info: dict, cfg: dict) -> dict[str, Any]:
    t, q, jit = j["trim"], j["quality"], j["jitter_mouth_px"]
    sp = j.get("speech_regions_used") or []
    return {**info, **boundary_check(t, j["fps"], cfg["trim"]), "speech_regions": " ".join(f"{a:.2f}-{b:.2f}" for a, b in sp),
            "preroll_frames": j.get("preroll_frames", 0), "view_start_s": j.get("view_start_s"),
            "frames": j["frames"], "start_frame": t["start_frame"], "end_frame": t["end_frame"],
            "trim_frames": t["end_frame"] - t["start_frame"], "trim_source": t["trim_source"], "n_lip_clusters": t.get("n_clusters", 0),
            "speech_fraction": t.get("speech_fraction"), "effective_mouth_px": q["effective_mouth_px"], "lip_motion": q["lip_motion"],
            "yaw_abs_max": q["yaw_abs_max"], "pitch_median": q["pitch_median"], "frames_occluded": q["frames_occluded"],
            "avsr_notes_count": q["avsr_notes_count"], "quality_reasons": ";".join(q["quality_reasons"]),
            "jitter_raw": jit["raw"], "jitter_savgol": jit["savgol"], "jitter_one_euro": jit["one_euro"],
            "dev_savgol": jit["savgol_dev"], "dev_one_euro": jit["one_euro_dev"],
            "noise_raw": jit.get("raw_noise"), "noise_savgol": jit.get("savgol_noise"), "noise_one_euro": jit.get("one_euro_noise"), "smoothing": j["smoothing"],
            "mouth_pretrained_align": j["mouth_pretrained_align"], "runtime_s": j.get("runtime_s")}


def run(cfg: dict, args) -> int:
    import csv
    import pandas as pd
    from .labels import _nan_to_none, clip_rows
    from .landmarks import work_order
    from .preprocess import avsr_reference
    from .runner import run_stage, select
    avsr_reference(cfg)                         # fails early (missing file / wrong sha256)
    clips, _ = clip_rows(cfg)
    inv = {r["clip_id"]: r for r in _nan_to_none(pd.read_parquet(resolve_path(cfg, "inventory_parquet")).to_dict("records"))}
    arows = pd.read_parquet(resolve_path(cfg, "manifest_audio")).to_dict("records")
    audio = {r["clip_id"]: json.loads(r["speech_regions"] or "[]") for r in arows}
    aflags = {r["clip_id"]: str(r.get("audio_flags") or "") for r in arows}
    labels = {}
    lp = resolve_path(cfg, "labels_csv")
    if lp.is_file():
        labels = {r["clip_id"]: r for r in csv.DictReader(lp.open(encoding="utf-8"))}
    lm_dir = resolve_path(cfg, "landmarks_dir")
    pre_csv = resolve_path(cfg, "view_preroll_csv")
    pre_rows = list(csv.DictReader(pre_csv.open(encoding="utf-8"))) if pre_csv.is_file() else []
    approved = {r["clip_id"] for r in pre_rows if r.get("approved_by")}
    expected = config_hash(hash_cfg(cfg), HASH_SECTIONS)
    meta = run_metadata(hash_cfg(cfg), STAGE, HASH_SECTIONS)
    work, info = [], {}
    for c in work_order(clips):
        src_id = c.get("parent_clip_id") or c["clip_id"]
        src = inv.get(src_id, {})
        probe = {k: src.get(k) for k in ("display_width", "display_height", "is_interlaced", "is_vfr")}
        speech = audio.get(src_id, [])
        if c["kind"] == "segment":
            speech = segment_speech(speech, float(c["start_s"]), float(c["end_s"]))
        if not (lm_dir / f"{c['clip_id']}.npz").is_file():
            print(f"  {c['clip_id']}: no Stage 4 landmarks; run `ramz landmarks` first")
            continue
        work.append({"clip_id": c["clip_id"], "kind": c["kind"], "rel_path": c["rel_path"], "start_s": c.get("start_s"),
                     "end_s": c.get("end_s"), "probe": probe, "speech": speech, "cfg": cfg, "meta": meta,
                     "preroll_max": cfg["trim"]["preroll_max_frames"] if c["clip_id"] in approved else 0})
        lab = labels.get(c["clip_id"], {})
        info[c["clip_id"]] = {"clip_id": c["clip_id"], "kind": c["kind"], "speaker_id": lab.get("speaker_id", ""),
                              "phrase_id": lab.get("phrase_id", ""), "source_type": c.get("source_type") or "",
                              "session_id": c.get("session_id") or "", "rel_path": c["rel_path"],
                              "start_s": c.get("start_s"), "end_s": c.get("end_s"),
                              # Stage 2 flags of the WHOLE file (not meaningful for segments of a long recording)
                              "stage2_start_cut": c["kind"] == "file" and "beginning may be cut off" in aflags.get(c["clip_id"], ""),
                              "stage2_end_cut": c["kind"] == "file" and "end may be cut off" in aflags.get(c["clip_id"], "")}
    base = views_dir(cfg)

    def done(it: dict) -> bool:
        side = base / "_meta" / f"{it['clip_id']}.json"
        if not is_current(side, expected, [base / v / f"{it['clip_id']}.npy" for v in VIEW_NAMES]):
            return False
        return json.loads(side.read_text(encoding="utf-8")).get("clip_settings") == clip_settings(it)

    workers = args.workers or cfg["runtime"]["workers"]
    print(f"[views] {len(work)} clips; dataset_version {cfg['views']['dataset_version']}; config hash {expected}; workers {workers}")
    summary = run_stage(STAGE, work, view_clip, is_done=done, clip_ids=args.clip_id, limit=args.limit, force=args.force,
                        workers=workers, dry_run=args.dry_run, failures_csv=resolve_path(cfg, "failures_csv"), config_hash=expected,
                        git_commit=meta["git_commit"], progress=lambda cid, ok: print(f"  {cid} {'ok' if ok else 'FAILED'}", flush=True))
    print(summary.line())
    if args.dry_run:
        return 0
    rows = []
    for it in work:
        side = base / "_meta" / f"{it['clip_id']}.json"
        if side.is_file() and done(it):
            rows.append(manifest_row(json.loads(side.read_text(encoding="utf-8")), info[it["clip_id"]], cfg))
    if not rows:
        print("no clips with views yet")
        return 0 if summary.failed == 0 else 3
    df = pd.DataFrame(rows)
    if pre_rows:   # record the measured pre-roll per approved clip in the committed file
        measured = dict(zip(df.clip_id, df.preroll_frames))
        for r in pre_rows:
            if r["clip_id"] in measured:
                r["measured_preroll_frames"] = str(int(measured[r["clip_id"]]))
        with pre_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pre_rows[0]), lineterminator=chr(10))
            w.writeheader()
            w.writerows(pre_rows)
        print("pre-roll (approved segments): " + ", ".join(f"{r['clip_id']} {r['phrase_id']} {r['measured_preroll_frames']} frames" for r in pre_rows))
    mp_ = resolve_path(cfg, "manifest_views")
    mp_.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(mp_, index=False)
    df.to_csv(mp_.with_suffix(".csv"), index=False, encoding="utf-8")
    from .views_report import write_outputs
    ran = [it["clip_id"] for it in select(work, args.clip_id, args.limit)]
    rep = write_outputs(cfg, df, ran, summary.failed)
    print(f"manifest: {mp_} ({len(df)} clips); report: {rep}")
    return 0 if summary.failed == 0 else 3
