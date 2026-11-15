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


def hash_cfg(cfg: dict) -> dict:
    """The trim uses segments.lips only, so only that part of `segments` is hashed."""
    return {**cfg, "_lips": cfg["segments"]["lips"]}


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


def view_clip(item: dict) -> dict:
    """Top level for worker processes."""
    cfg = item["cfg"]
    t0 = time.time()
    lm = dict(np.load(resolve_path(cfg, "landmarks_dir") / f"{item['clip_id']}.npz"))
    views, meta, quality = preprocess_video(REPO_ROOT / item["rel_path"], cfg, item.get("start_s"), item.get("end_s"),
                                            landmarks=lm, speech_regions=item["speech"], probe_info=item["probe"])
    base = views_dir(cfg)
    for v in VIEW_NAMES:
        (base / v).mkdir(parents=True, exist_ok=True)
        np.save(base / v / f"{item['clip_id']}.npy", views[v])
    (base / "_meta").mkdir(parents=True, exist_ok=True)
    row = {"clip_id": item["clip_id"], "kind": item["kind"], "runtime_s": round(time.time() - t0, 2), **quality,
           "trim": meta["trim"], "jitter_mouth_px": meta["jitter_mouth_px"]}
    write_sidecar(base / "_meta" / f"{item['clip_id']}.json",
                  {**item["meta"], **meta, "quality": quality, "clip_id": item["clip_id"], "rel_path": item["rel_path"],
                   "speech_regions_used": item["speech"],
                   "runtime_s": row["runtime_s"]})
    return row


def manifest_row(j: dict, info: dict) -> dict[str, Any]:
    t, q, jit = j["trim"], j["quality"], j["jitter_mouth_px"]
    return {**info, "frames": j["frames"], "start_frame": t["start_frame"], "end_frame": t["end_frame"],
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
    audio = {r["clip_id"]: json.loads(r["speech_regions"] or "[]")
             for r in pd.read_parquet(resolve_path(cfg, "manifest_audio")).to_dict("records")}
    labels = {}
    lp = resolve_path(cfg, "labels_csv")
    if lp.is_file():
        labels = {r["clip_id"]: r for r in csv.DictReader(lp.open(encoding="utf-8"))}
    lm_dir = resolve_path(cfg, "landmarks_dir")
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
                     "end_s": c.get("end_s"), "probe": probe, "speech": speech, "cfg": cfg, "meta": meta})
        lab = labels.get(c["clip_id"], {})
        info[c["clip_id"]] = {"clip_id": c["clip_id"], "kind": c["kind"], "speaker_id": lab.get("speaker_id", ""),
                              "phrase_id": lab.get("phrase_id", ""), "source_type": c.get("source_type") or "",
                              "session_id": c.get("session_id") or "", "rel_path": c["rel_path"],
                              "start_s": c.get("start_s"), "end_s": c.get("end_s")}
    base = views_dir(cfg)

    def done(it: dict) -> bool:
        return is_current(base / "_meta" / f"{it['clip_id']}.json", expected,
                          [base / v / f"{it['clip_id']}.npy" for v in VIEW_NAMES])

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
            rows.append(manifest_row(json.loads(side.read_text(encoding="utf-8")), info[it["clip_id"]]))
    if not rows:
        print("no clips with views yet")
        return 0 if summary.failed == 0 else 3
    df = pd.DataFrame(rows)
    mp_ = resolve_path(cfg, "manifest_views")
    mp_.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(mp_, index=False)
    df.to_csv(mp_.with_suffix(".csv"), index=False, encoding="utf-8")
    from .views_report import write_outputs
    ran = [it["clip_id"] for it in select(work, args.clip_id, args.limit)]
    rep = write_outputs(cfg, df, ran, summary.failed)
    print(f"manifest: {mp_} ({len(df)} clips); report: {rep}")
    return 0 if summary.failed == 0 else 3
