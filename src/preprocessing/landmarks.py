"""Stage 4: face landmarks for every clip in use, cached per clip_id (CLAUDE.md Section 4 and Stage 4).

Per clip (whole file, or a segment's time range inside its parent):
  - decode: ffmpeg pipe, rotation applied, constant 25 fps by timestamp (`fps` filter), deinterlace when Stage 1 saw
    interlacing, 8-bit RGB; no intermediate video is written
  - pass 1 (keyframes, or when tracking is lost): Face Landmarker on a DOWNSCALED copy (longest side decode.detect_max_side_px)
    finds the face box; with several faces the one nearest the tracked face (else the largest) is kept
  - pass 2 (every frame): a square crop around the face (landmarks.crop_scale x the box) from the FULL-resolution frame,
    resized to landmarks.crop_px, goes through the Face Landmarker (478 points, head pose matrix, 52 blendshapes); the points
    are mapped back to full-resolution pixels. The next frame's box comes from these points (tracking).
  - clean-up: one-frame jumps of the mean landmark > landmarks.jump_max_iod x inter-ocular distance are rejected; gaps up to
    landmarks.max_gap_frames are linearly interpolated; both are marked in `detector`
Cache: paths.landmarks_dir/<clip_id>.npz (landmarks [T,478,3] px, detected [T], detector [T] 0 none / 1 crop / 2 downscaled
frame / 3 interpolated, head_pose [T,4,4], blendshapes [T,52]) + <clip_id>.json (metadata, versions, model sha256, config hash,
git commit, stats). No fallback detector yet (RetinaFace / FAN need torch, D028).
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import REPO_ROOT, config_hash, resolve_path
from .runinfo import is_current, run_metadata, write_sidecar
from .tools import find_tool

STAGE = "landmarks"
HASH_SECTIONS = ("landmarks", "decode", "face_model")
IDX = {"mouth_left": 61, "mouth_right": 291, "inner_upper": 13, "inner_lower": 14, "outer_upper": 0, "outer_lower": 17,
       "eye_outer_right": 33, "eye_outer_left": 263, "nose_tip": 1}
DET_NONE, DET_CROP, DET_FULL, DET_INTERP = 0, 1, 2, 3


def verify_indices() -> list[str]:
    """The landmark indices used here, checked against the installed MediaPipe mesh map."""
    from mediapipe.python.solutions import face_mesh_connections as fm
    lips = {i for e in fm.FACEMESH_LIPS for i in e}
    reye, leye = {i for e in fm.FACEMESH_RIGHT_EYE for i in e}, {i for e in fm.FACEMESH_LEFT_EYE for i in e}
    nose = {i for e in fm.FACEMESH_NOSE for i in e}
    out = [f"{k} {v} not a lip point" for k, v in IDX.items() if k.startswith(("mouth", "inner", "outer")) and v not in lips]
    if IDX["eye_outer_right"] not in reye:
        out.append("33 not in the right-eye contour")
    if IDX["eye_outer_left"] not in leye:
        out.append("263 not in the left-eye contour")
    if IDX["nose_tip"] not in nose:
        out.append("1 not a nose point")
    return out


# ----------------------------------------------------------------------------- geometry helpers
def box_of(points: np.ndarray) -> tuple[float, float, float, float]:
    x0, y0 = points[:, 0].min(), points[:, 1].min()
    return float(x0), float(y0), float(points[:, 0].max() - x0), float(points[:, 1].max() - y0)


def crop_square(frame: np.ndarray, box: tuple[float, float, float, float], scale: float) -> tuple[np.ndarray, float, float, float]:
    """Square crop centred on the box, side = scale x the larger box side, padded with black outside the frame.
    Returns (crop, x0, y0, side) in full-resolution pixels."""
    x, y, w, h = box
    side = max(w, h) * scale
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = cx - side / 2, cy - side / 2
    H, W = frame.shape[:2]
    xa, ya, xb, yb = int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))
    out = np.zeros((yb - ya, xb - xa, 3), dtype=frame.dtype)
    sx0, sy0, sx1, sy1 = max(0, xa), max(0, ya), min(W, xb), min(H, yb)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - ya:sy1 - ya, sx0 - xa:sx1 - xa] = frame[sy0:sy1, sx0:sx1]
    return out, float(xa), float(ya), float(xb - xa)


def reject_jumps(lm: np.ndarray, ok: np.ndarray, max_iod: float) -> np.ndarray:
    """Frames whose mean landmark position jumps away AND back (an isolated spike) by > max_iod x inter-ocular distance."""
    bad = np.zeros(len(ok), bool)
    idx = np.where(ok)[0]
    for k in range(1, len(idx) - 1):
        a, b, c = idx[k - 1], idx[k], idx[k + 1]
        iod = np.linalg.norm(lm[b, IDX["eye_outer_right"], :2] - lm[b, IDX["eye_outer_left"], :2]) or 1.0
        d1 = np.linalg.norm(lm[b, :, :2].mean(0) - lm[a, :, :2].mean(0)) / iod
        d2 = np.linalg.norm(lm[c, :, :2].mean(0) - lm[b, :, :2].mean(0)) / iod
        d0 = np.linalg.norm(lm[c, :, :2].mean(0) - lm[a, :, :2].mean(0)) / iod
        if d1 > max_iod and d2 > max_iod and d0 < max_iod:
            bad[b] = True
    return bad


def fill_gaps(lm: np.ndarray, ok: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Linear interpolation over gaps of at most max_gap frames that have a valid frame on both sides.
    Returns (landmarks, filled mask)."""
    lm = lm.copy()
    filled = np.zeros(len(ok), bool)
    t = 0
    while t < len(ok):
        if ok[t]:
            t += 1
            continue
        s = t
        while t < len(ok) and not ok[t]:
            t += 1
        if s > 0 and t < len(ok) and t - s <= max_gap:
            for k in range(s, t):
                a = (k - (s - 1)) / (t - (s - 1))
                lm[k] = (1 - a) * lm[s - 1] + a * lm[t]
                filled[k] = True
    return lm, filled


def longest_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


# ----------------------------------------------------------------------------- per clip
_LM: dict[str, Any] = {}


def _landmarkers(model: str, lcfg: dict):
    if model not in _LM:   # one pair per worker process
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        base = mpp.BaseOptions(model_asset_path=model)
        p1 = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=base, running_mode=vision.RunningMode.IMAGE, num_faces=lcfg["num_faces"],
            min_face_detection_confidence=lcfg["min_detection_confidence"]))
        p2 = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=base, running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=lcfg["min_detection_confidence"],
            output_face_blendshapes=lcfg["output_blendshapes"], output_facial_transformation_matrixes=lcfg["output_head_pose"]))
        _LM[model] = (mp, p1, p2)
    return _LM[model]


def decode(path: Path, start: Optional[float], end: Optional[float], fps: float, w: int, h: int, deinterlace: bool):
    """Frames (H, W, 3) uint8 RGB at constant fps, rotation applied, streamed from ffmpeg (nothing written to disk)."""
    cmd = [find_tool("ffmpeg"), "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if end is not None:
        cmd += ["-t", f"{end - (start or 0):.3f}"]
    vf = (["yadif"] if deinterlace else []) + [f"fps={fps}"]
    cmd += ["-an", "-vf", ",".join(vf), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


def compute_landmarks(path: Path, start_s: Optional[float], end_s: Optional[float], w: int, h: int, interlaced: bool,
                      cfg: dict, model: str) -> dict[str, Any]:
    """The two-pass landmarker over one clip (or a time range): arrays landmarks [T,478,3] px, detected [T], detector [T],
    head_pose [T,4,4], blendshapes [T,52], plus jumps_rejected and max_faces. Used by Stage 4 (cached) and by
    preprocess_video when no cached landmarks are given (the demo)."""
    import cv2
    lc = cfg["landmarks"]
    fps, max_side = cfg["decode"]["target_fps"], cfg["decode"]["detect_max_side_px"]
    mp, p1, p2 = _landmarkers(model, lc)
    W, H = int(w), int(h)
    scale = min(1.0, max_side / max(W, H))
    lms, det, pose, blend = [], [], [], []
    box, n_faces_max = None, 0
    for i, frame in enumerate(decode(path, start_s, end_s, fps, W, H, interlaced)):
        full = None
        if box is None or i % lc["keyframe_interval"] == 0:
            small = cv2.resize(frame, (max(1, int(W * scale)), max(1, int(H * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else frame
            r1 = p1.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small)))
            n_faces_max = max(n_faces_max, len(r1.face_landmarks))
            if r1.face_landmarks:
                faces = [np.array([[q.x * small.shape[1] / scale, q.y * small.shape[0] / scale, q.z * small.shape[1] / scale]
                                   for q in f]) for f in r1.face_landmarks]
                if box is not None:   # keep following the same person
                    c = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
                    full = min(faces, key=lambda f: np.linalg.norm(f[:, :2].mean(0) - c))
                else:
                    full = max(faces, key=lambda f: box_of(f)[2] * box_of(f)[3])
                box = box_of(full)
        got = None
        if box is not None:
            crop, x0, y0, side = crop_square(frame, box, lc["crop_scale"])
            crop = cv2.resize(crop, (lc["crop_px"], lc["crop_px"]), interpolation=cv2.INTER_AREA if side > lc["crop_px"] else cv2.INTER_CUBIC)
            r2 = p2.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(crop)))
            if r2.face_landmarks:
                got = np.array([[x0 + q.x * side, y0 + q.y * side, q.z * side] for q in r2.face_landmarks[0]])
                lms.append(got)
                det.append(DET_CROP)
                pose.append(np.asarray(r2.facial_transformation_matrixes[0]) if r2.facial_transformation_matrixes else np.full((4, 4), np.nan))
                blend.append(np.array([b.score for b in r2.face_blendshapes[0]]) if r2.face_blendshapes else np.full(52, np.nan))
                box = box_of(got)
        if got is None:
            if full is not None:   # the crop failed but the downscaled frame had a face
                lms.append(full)
                det.append(DET_FULL)
            else:
                lms.append(np.full((478, 3), np.nan))
                det.append(DET_NONE)
                box = None         # lost: search again on the next frame
            pose.append(np.full((4, 4), np.nan))
            blend.append(np.full(52, np.nan))
    T = len(lms)
    lm = np.array(lms, dtype=np.float32).reshape(T, 478, 3)
    detector = np.array(det, dtype=np.int8)
    ok = detector > 0
    jumps = reject_jumps(lm, ok, lc["jump_max_iod"]) if T else np.zeros(0, bool)
    ok2 = ok & ~jumps
    lm[jumps] = np.nan
    lm, filled = fill_gaps(lm, ok2, lc["max_gap_frames"])
    detector[jumps] = DET_NONE
    detector[filled] = DET_INTERP
    return {"landmarks": lm, "detected": ok2, "detector": detector, "head_pose": np.array(pose, dtype=np.float32).reshape(T, 4, 4),
            "blendshapes": np.array(blend, dtype=np.float32).reshape(T, 52), "jumps_rejected": int(jumps.sum()), "max_faces": n_faces_max}


def landmark_clip(item: dict) -> dict:
    """Two-pass landmarks for one clip; writes <clip_id>.npz + .json. Top level for worker processes."""
    cfg = item["cfg"]
    fps = cfg["decode"]["target_fps"]
    W, H = int(item["w"]), int(item["h"])
    t0 = time.time()
    r = compute_landmarks(REPO_ROOT / item["rel_path"], item.get("start_s"), item.get("end_s"), W, H, item.get("interlaced", False),
                          cfg, item["model"])
    out_dir = resolve_path(cfg, "landmarks_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    npz, side = out_dir / f"{item['clip_id']}.npz", out_dir / f"{item['clip_id']}.json"
    np.savez_compressed(npz, landmarks=r["landmarks"], detected=r["detected"], detector=r["detector"], head_pose=r["head_pose"],
                        blendshapes=r["blendshapes"])
    stats = clip_stats(r["landmarks"], r["detector"], r["head_pose"], cfg)
    stats.update(jumps_rejected=r["jumps_rejected"], max_faces=r["max_faces"], runtime_s=round(time.time() - t0, 2))
    write_sidecar(side, {**item["meta"], "clip_id": item["clip_id"], "kind": item["kind"], "rel_path": item["rel_path"],
                         "start_s": item.get("start_s"), "end_s": item.get("end_s"), "fps": fps, "size": [W, H],
                         "face_model_sha256": item["model_sha256"], "stats": stats})
    return stats


def clip_stats(lm: np.ndarray, detector: np.ndarray, pose: np.ndarray, cfg: dict) -> dict[str, Any]:
    from .inventory import head_pose_deg
    T = len(detector)
    have = detector > 0
    det = np.isin(detector, (DET_CROP, DET_FULL))
    ypr = np.array([head_pose_deg(p) if np.isfinite(p).all() else (np.nan,) * 3 for p in pose]) if T else np.zeros((0, 3))
    mw = np.linalg.norm(lm[:, IDX["mouth_left"], :2] - lm[:, IDX["mouth_right"], :2], axis=1) if T else np.zeros(0)
    iod = np.linalg.norm(lm[:, IDX["eye_outer_right"], :2] - lm[:, IDX["eye_outer_left"], :2], axis=1) if T else np.zeros(0)
    gap = np.linalg.norm(lm[:, IDX["inner_upper"], :2] - lm[:, IDX["inner_lower"], :2], axis=1) if T else np.zeros(0)
    ap = gap / np.where(mw > 0, mw, np.nan)

    def med(a):
        a = a[np.isfinite(a)]
        return round(float(np.median(a)), 2) if a.size else None
    yaw = np.abs(ypr[:, 0]) if T else np.zeros(0)
    fy = yaw[np.isfinite(yaw)]
    return {"frames": int(T), "face_found": round(float(det.mean()), 3) if T else 0.0, "with_landmarks": round(float(have.mean()), 3) if T else 0.0,
            "from_crop": int((detector == DET_CROP).sum()), "from_downscaled": int((detector == DET_FULL).sum()),
            "interpolated": int((detector == DET_INTERP).sum()), "missing": int((detector == DET_NONE).sum()),
            "longest_gap": longest_run(detector == DET_NONE), "yaw_median": med(ypr[:, 0]) if T else None,
            "pitch_median": med(ypr[:, 1]) if T else None, "roll_median": med(ypr[:, 2]) if T else None,
            "yaw_abs_max": round(float(fy.max()), 1) if fy.size else None,
            "frames_yaw_over": int((fy > cfg["quality"]["max_yaw_deg"]).sum()),
            "mouth_px_median": med(mw), "mouth_px_min": round(float(np.nanmin(mw)), 1) if np.isfinite(mw).any() else None,
            "interocular_px_median": med(iod), "aperture_p10": round(float(np.nanpercentile(ap, 10)), 3) if np.isfinite(ap).any() else None,
            "aperture_p90": round(float(np.nanpercentile(ap, 90)), 3) if np.isfinite(ap).any() else None}


# ----------------------------------------------------------------------------- overlays
def overlay(cfg: dict, row: dict, out: Path) -> Path:
    """`frames` evenly spaced frames with the landmarks drawn (lips red, eyes and nose blue, mesh green) and a zoomed mouth
    under each. For looking at the result only (faces: git-ignored)."""
    import cv2
    from mediapipe.python.solutions import face_mesh_connections as fm
    oc = cfg["landmarks"]["overlay"]
    d = np.load(resolve_path(cfg, "landmarks_dir") / f"{row['clip_id']}.npz")
    lm, detector = d["landmarks"], d["detector"]
    T = len(detector)
    picks = np.linspace(0, T - 1, oc["frames"]).round().astype(int) if T else []
    fps = cfg["decode"]["target_fps"]
    lips = sorted({i for e in fm.FACEMESH_LIPS for i in e})
    tiles = []
    for k in picks:
        frame = None
        for back in range(3):   # the last frame's 1-frame window can fall past the end of the stream: step back a frame
            t0 = (row.get("start_s") or 0) + max(0, k - back) / fps
            frame = next(decode(REPO_ROOT / row["rel_path"], t0, t0 + 1 / fps, fps, int(row["w"]), int(row["h"]), False), None)
            if frame is not None:
                break
        if frame is None:
            continue
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).copy()
        p = lm[k]
        r = max(2, int(round(img.shape[0] / oc["height"])))   # marks stay visible after shrinking to the overlay height
        if np.isfinite(p).all():
            for q in p[:, :2]:
                cv2.circle(img, (int(q[0]), int(q[1])), r, (0, 200, 0), -1)
            for a, b in fm.FACEMESH_LIPS:
                cv2.line(img, tuple(p[a, :2].astype(int)), tuple(p[b, :2].astype(int)), (0, 0, 255), max(1, r))
            for i in (IDX["eye_outer_right"], IDX["eye_outer_left"], IDX["nose_tip"]):
                cv2.circle(img, tuple(p[i, :2].astype(int)), 3 * r, (255, 80, 0), -1)
        s = oc["height"] / img.shape[0]
        top = cv2.resize(img, (int(img.shape[1] * s), oc["height"]), interpolation=cv2.INTER_AREA)
        mz = np.full((oc["mouth_px"], top.shape[1], 3), 30, np.uint8)
        if np.isfinite(p[lips]).all():
            x, y, w, h = box_of(p[lips])
            c, half = (x + w / 2, y + h / 2), max(w, h) * 0.9
            x0, y0 = int(max(0, c[0] - half)), int(max(0, c[1] - half * 0.7))
            x1, y1 = int(min(img.shape[1], c[0] + half)), int(min(img.shape[0], c[1] + half * 0.7))
            m = img[y0:y1, x0:x1]
            if m.size:
                ms = min(top.shape[1] / m.shape[1], oc["mouth_px"] / m.shape[0])
                m = cv2.resize(m, (int(m.shape[1] * ms), int(m.shape[0] * ms)), interpolation=cv2.INTER_CUBIC)
                ox = (top.shape[1] - m.shape[1]) // 2
                mz[:m.shape[0], ox:ox + m.shape[1]] = m
        lab = np.full((22, top.shape[1], 3), 255, np.uint8)
        names = {0: "none", 1: "crop", 2: "downscaled", 3: "interpolated"}
        cv2.putText(lab, f"f{k} {names[int(detector[k])]}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([lab, top, mz], axis=0))
    hh = max(t.shape[0] for t in tiles)
    row_img = np.concatenate([np.pad(t, ((0, hh - t.shape[0]), (0, 4), (0, 0)), constant_values=255) for t in tiles], axis=1)
    head = np.full((30, row_img.shape[1], 3), 255, np.uint8)
    st = row["stats"]
    cv2.putText(head, f"{row['clip_id']} {row['speaker_id']} {row['phrase_id']} | face {st['face_found']:.0%} gap {st['longest_gap']} "
                f"|yaw| {st['yaw_abs_max']} mouth {st['mouth_px_median']}px", (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    img = np.concatenate([head, row_img], axis=0)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    return out


# ----------------------------------------------------------------------------- run
def work_order(clips: list[dict]) -> list[dict]:
    """Round-robin over sessions (sorted), so `--limit N` covers N different sessions/sources, not N clips of one speaker."""
    by: dict[str, list[dict]] = {}
    for c in clips:
        by.setdefault(c["session_id"], []).append(c)
    out, k = [], 0
    while any(by.values()):
        for s in sorted(by):
            if k < len(by[s]):
                out.append(by[s][k])
        k += 1
        if all(k >= len(v) for v in by.values()):
            break
    return out


def run(cfg: dict, args) -> int:
    import pandas as pd
    from .inventory import ensure_face_model, sha256_file
    from .labels import _nan_to_none, clip_rows
    from .runner import run_stage
    problems = verify_indices()
    if problems:
        print("landmarks: landmark indices do not match the installed mesh map:", problems)
        return 1
    clips, _ = clip_rows(cfg)
    inv = {r["clip_id"]: r for r in _nan_to_none(pd.read_parquet(resolve_path(cfg, "inventory_parquet")).to_dict("records"))}
    labels = {}
    lp = resolve_path(cfg, "labels_csv")
    if lp.is_file():
        import csv
        labels = {r["clip_id"]: r for r in csv.DictReader(lp.open(encoding="utf-8"))}
    model = ensure_face_model(cfg)
    model_sha = sha256_file(model)
    expected = config_hash(cfg, HASH_SECTIONS)
    meta = run_metadata(cfg, STAGE, HASH_SECTIONS)
    work = []
    for c in work_order(clips):
        src = inv.get(c.get("parent_clip_id") or c["clip_id"], {})
        work.append({"clip_id": c["clip_id"], "kind": c["kind"], "rel_path": c["rel_path"], "start_s": c.get("start_s"),
                     "end_s": c.get("end_s"), "w": src.get("display_width"), "h": src.get("display_height"),
                     "interlaced": bool(src.get("is_interlaced")), "cfg": cfg, "meta": meta, "model": str(model), "model_sha256": model_sha})
    out_dir = resolve_path(cfg, "landmarks_dir")

    def done(it: dict) -> bool:
        return is_current(out_dir / f"{it['clip_id']}.json", expected, [out_dir / f"{it['clip_id']}.npz"])

    workers = args.workers or cfg["runtime"]["workers"]
    print(f"[landmarks] {len(work)} clips in use; config hash {expected}; workers {workers}")
    summary = run_stage(STAGE, work, landmark_clip, is_done=done, clip_ids=args.clip_id, limit=args.limit, force=args.force,
                        workers=workers, dry_run=args.dry_run, failures_csv=resolve_path(cfg, "failures_csv"), config_hash=expected,
                        git_commit=meta["git_commit"], progress=lambda cid, ok: print(f"  {cid} {'ok' if ok else 'FAILED'}", flush=True))
    print(summary.line())
    if args.dry_run:
        return 0
    rows = []
    for it in work:
        side = out_dir / f"{it['clip_id']}.json"
        if side.is_file():
            j = json.loads(side.read_text(encoding="utf-8"))
            lab = labels.get(it["clip_id"], {})
            rows.append({"clip_id": it["clip_id"], "kind": it["kind"], "speaker_id": lab.get("speaker_id", ""), "phrase_id": lab.get("phrase_id", ""),
                         "rel_path": it["rel_path"], "start_s": it.get("start_s"), "end_s": it.get("end_s"), "w": it["w"], "h": it["h"],
                         "stats": j["stats"], **j["stats"]})
    if not rows:
        print("no clips with landmarks yet")
        return 0 if summary.failed == 0 else 3
    from .landmarks_report import add_report_columns, contact_sheet, pick_sheet_clips, write_report
    df = add_report_columns(pd.DataFrame([{k: v for k, v in r.items() if k != "stats"} for r in rows]), cfg)
    mp_ = resolve_path(cfg, "manifest_landmarks")
    mp_.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(mp_, index=False)
    df.to_csv(mp_.with_suffix(".csv"), index=False, encoding="utf-8")
    rep = resolve_path(cfg, "landmarks_reports")
    from .runner import select
    ran = {it["clip_id"] for it in select(work, args.clip_id, args.limit)}   # the selected clips, also when cached
    shots = []
    for r in rows:   # draw an overlay when it is missing or older than the landmarks (a re-run does not redraw 188 images)
        png = rep / "overlays" / f"{r['clip_id']}.png"
        if r["clip_id"] in ran and (args.force or not png.is_file() or png.stat().st_mtime < (out_dir / f"{r['clip_id']}.npz").stat().st_mtime):
            shots.append(overlay(cfg, r, png))
    print(f"manifest: {mp_} ({len(rows)} clips with landmarks); overlays drawn: {len(shots)} in {rep / 'overlays'}")
    picks = pick_sheet_clips(df, cfg["landmarks_report"]["sheet_clips"])
    sheets = contact_sheet(cfg, picks, rep / "contact_sheet.png") if picks else []
    report = write_report(cfg, df, sheets, summary.failed)
    print(f"contact sheet: {len(sheets)} page(s) in {rep}; report: {report}; flagged clips: {(df['flags'] != '').sum()} (flags never fail a clip)")
    return 0 if summary.failed == 0 else 3
