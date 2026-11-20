"""Stage 1: inspect and ingest every raw video (no labels needed).

For each file in paths.raw_dir and paths.raw_extra_dirs (READ-ONLY, never modified):
  - the tracked raw manifest (data/metadata/raw_manifest.csv, see raw_manifest.py) is rewritten first
  - sha256, clip_id, duplicate detection
  - source_type + capture time from the filename (pixel / whatsapp / other_phone / other)
  - ffprobe: container, codecs, sizes, rotation, SAR, fps (nominal, average, measured), VFR,
    frame count, duration, interlacing, bit depth / HDR, bitrate, audio
  - a few evenly spaced frames (rotation applied) with quick measures: faces found, face and mouth
    size in original pixels, rough head pose, brightness, exposure, mouth sharpness
  - a provisional capture SESSION (gap in capture time, per source); speaker_id stays EMPTY until
    Stage 3 (never guessed)

Per-clip records and thumbnails are cached in paths.inspection_cache and reused while the config
hash of the `ingest` and `face_model` sections is unchanged. Thumbnails are for contact sheets only.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import REPO_ROOT, config_hash, resolve_path
from .runinfo import is_current, run_metadata, write_sidecar
from .tools import find_tool

STAGE = "ingest"
HASH_SECTIONS = ("ingest", "face_model")
# MediaPipe 478-point mesh indices (verified against FACEMESH_LIPS of the installed mediapipe 0.10.21)
EYE_OUTER = (33, 263)
MOUTH_CORNERS = (61, 291)
NOSE_TIP = 1


class ProbeError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- filenames
def parse_filename(name: str, patterns: dict[str, str]) -> dict[str, Any]:
    """source_type and capture time from the filename. WhatsApp names carry a date only."""
    for kind, pat in patterns.items():
        m = re.search(pat, name)
        if not m:
            continue
        g = m.groupdict()
        try:
            if g.get("date") and g.get("time"):
                dt = datetime.strptime(g["date"] + g["time"], "%Y%m%d%H%M%S")
                if g.get("ms"):
                    dt = dt.replace(microsecond=int(g["ms"]) * 1000)
                return {"source_type": kind, "name_matched": True, "capture_time": dt,
                        "capture_date": dt.date().isoformat()}
            if g.get("date"):
                d = datetime.strptime(g["date"], "%Y%m%d").date()
                return {"source_type": kind, "name_matched": True, "capture_time": None,
                        "capture_date": d.isoformat()}
        except ValueError:  # e.g. month 13: the pattern matched but the date is impossible
            return {"source_type": kind, "name_matched": True, "capture_time": None, "capture_date": None,
                    "name_note": "date in filename is not a valid date"}
        return {"source_type": kind, "name_matched": True, "capture_time": None, "capture_date": None}
    return {"source_type": "other", "name_matched": False, "capture_time": None, "capture_date": None}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ----------------------------------------------------------------------------- sessions
def assign_sessions(items: list[dict], gap_s: float) -> None:
    """Provisional capture sessions, per recording DEVICE (`name_type`, i.e. what the filename says; falls
    back to source_type): a gap > gap_s starts a new session. So pilot clips filmed by the Pixel join the
    Pixel session they were recorded in. Files without a time of day (WhatsApp) are grouped per date.
    Adds session_id, gap_to_prev_s."""
    by_source: dict[str, list[dict]] = {}
    for it in items:
        by_source.setdefault(it.get("name_type") or it["source_type"], []).append(it)
    for source, group in by_source.items():
        timed = sorted((it for it in group if it.get("capture_time")), key=lambda it: (it["capture_time"], it["filename"]))
        prev, sid = None, None
        for it in timed:
            t = it["capture_time"]
            gap = (t - prev).total_seconds() if prev else None
            if prev is None or gap > gap_s:
                sid = f"{source}_{t:%Y%m%d_%H%M}"
            it["session_id"], it["gap_to_prev_s"] = sid, (round(gap, 3) if gap is not None else None)
            prev = t
        for it in group:
            if not it.get("capture_time"):
                day = (it.get("capture_date") or "undated").replace("-", "")
                it["session_id"], it["gap_to_prev_s"] = f"{source}_{day}_day", None


def mark_duplicates(items: list[dict]) -> None:
    """duplicate_of = clip_id of the first file (in list order) with the same sha256. Never drops."""
    first: dict[str, str] = {}
    for it in items:
        it["duplicate_of"] = first.get(it["sha256"])
        first.setdefault(it["sha256"], it["clip_id"])


# ----------------------------------------------------------------------------- ffprobe
def _ratio(s: Optional[str]) -> Optional[float]:
    if not s or s in ("0/0", "N/A"):
        return None
    num, _, den = str(s).partition("/")
    try:
        n, d = float(num), float(den or 1)
    except ValueError:
        return None
    return n / d if d else None


def _int(x) -> Optional[int]:
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def _float(x) -> Optional[float]:
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def probe(path: Path) -> dict[str, Any]:
    """Container/stream facts from ffprobe. Raises ProbeError for unreadable files or no video stream."""
    r = subprocess.run([find_tool("ffprobe"), "-v", "error", "-print_format", "json", "-show_format",
                        "-show_streams", str(path)], capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise ProbeError(f"ffprobe failed: {(r.stderr or '').strip()[:300] or 'no output'}")
    try:
        j = json.loads(r.stdout or "{}")
    except json.JSONDecodeError as e:
        raise ProbeError(f"ffprobe returned invalid JSON: {e}") from e
    streams = j.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        raise ProbeError("no video stream")
    fmt = j.get("format", {})

    rot = None
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = _float(sd["rotation"])
    if rot is None:
        rot = _float((v.get("tags") or {}).get("rotate")) or 0.0
    rot_norm = int(round(rot)) % 360

    w, h = _int(v.get("width")), _int(v.get("height"))
    sar = _ratio((v.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or 1.0
    disp_w = int(round(w * sar)) if w else None
    disp_h = h
    if rot_norm in (90, 270):
        disp_w, disp_h = disp_h, disp_w

    pix_fmt = v.get("pix_fmt") or ""
    bits = _int(v.get("bits_per_raw_sample"))
    if bits is None:
        m = re.search(r"p(\d{2})(le|be)$", pix_fmt)
        bits = int(m.group(1)) if m else 8
    transfer = v.get("color_transfer")
    field_order = v.get("field_order") or "unknown"
    return {
        "container": fmt.get("format_name"),
        "duration_s": _float(fmt.get("duration")) or _float(v.get("duration")),
        "file_bitrate_kbps": round(_int(fmt.get("bit_rate")) / 1000, 1) if _int(fmt.get("bit_rate")) else None,
        "video_codec": v.get("codec_name"),
        "video_profile": v.get("profile"),
        "video_bitrate_kbps": round(_int(v.get("bit_rate")) / 1000, 1) if _int(v.get("bit_rate")) else None,
        "width": w, "height": h,
        "rotation_tag": rot, "rotation": rot_norm,
        "sar": round(sar, 4),
        "display_width": disp_w, "display_height": disp_h,
        "orientation": (None if not disp_w else "portrait" if disp_h > disp_w else
                        "landscape" if disp_w > disp_h else "square"),
        "fps_nominal": _ratio(v.get("r_frame_rate")),
        "fps_avg": _ratio(v.get("avg_frame_rate")),
        "nb_frames_header": _int(v.get("nb_frames")),
        "pix_fmt": pix_fmt, "bit_depth": bits,
        "color_transfer": transfer, "color_primaries": v.get("color_primaries"),
        "is_hdr": transfer in ("smpte2084", "arib-std-b67"),
        "field_order": field_order,
        "is_interlaced": field_order not in ("progressive", "unknown"),
        "has_audio": a is not None,
        "audio_codec": a.get("codec_name") if a else None,
        "audio_sample_rate": _int(a.get("sample_rate")) if a else None,
        "audio_channels": _int(a.get("channels")) if a else None,
    }


def frame_timing(path: Path, vfr_cfg: dict, fps_nominal: Optional[float], fps_avg: Optional[float]) -> dict[str, Any]:
    """Frame count and VFR measures from video packet timestamps (no decoding)."""
    r = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "packet=pts_time", "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=300)
    ts = np.array(sorted(t for t in (_float(x.strip().rstrip(",")) for x in r.stdout.splitlines()) if t is not None))
    out: dict[str, Any] = {"frame_count": int(ts.size), "fps_measured": None, "interval_median_ms": None,
                           "interval_max_ms": None, "irregular_fraction": None, "is_vfr": None}
    if ts.size >= 3:
        d = np.diff(ts)
        d = d[d > 0]
        if d.size:
            med = float(np.median(d))
            irregular = float(np.mean(np.abs(d - med) > vfr_cfg["irregular_interval_rel"] * med))
            span = float(ts[-1] - ts[0])
            out.update(fps_measured=round((ts.size - 1) / span, 3) if span > 0 else None,
                       interval_median_ms=round(med * 1000, 2), interval_max_ms=round(float(d.max()) * 1000, 2),
                       irregular_fraction=round(irregular, 4))
            fps_diff = (abs(fps_avg - fps_nominal) / fps_nominal) if (fps_avg and fps_nominal) else 0.0
            out["is_vfr"] = bool(irregular > vfr_cfg["max_irregular_fraction"] or fps_diff > vfr_cfg["max_fps_rel_diff"])
    return out


# ----------------------------------------------------------------------------- frames
def grab_frame(path: Path, t: float, sar: float = 1.0):
    """One frame at time t as an 8-bit BGR array, rotation applied (ffmpeg autorotate), square pixels.
    Lossless PNG through a pipe: no intermediate video is written."""
    import cv2
    cmd = [find_tool("ffmpeg"), "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", str(path), "-frames:v", "1"]
    if abs(sar - 1.0) > 1e-3:
        cmd += ["-vf", "scale=trunc(iw*sar/2)*2:ih,setsar=1"]
    cmd += ["-pix_fmt", "rgb24", "-f", "image2pipe", "-c:v", "png", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        return None
    return cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR)


_LANDMARKER: dict[str, Any] = {}


def ensure_face_model(cfg: dict) -> Path:
    """Download the MediaPipe Face Landmarker model once (a few MB; not user data)."""
    p = resolve_path(cfg, "face_model")
    if not p.is_file():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        urllib.request.urlretrieve(cfg["face_model"]["url"], tmp)
        tmp.replace(p)
    return p


def _landmarker(model_path: Path, ing: dict):
    key = str(model_path)
    if key not in _LANDMARKER:  # one per worker process
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=key), running_mode=vision.RunningMode.IMAGE,
            num_faces=ing["max_faces_checked"], min_face_detection_confidence=ing["face_detection_confidence"],
            output_facial_transformation_matrixes=True)
        _LANDMARKER[key] = (mp, vision.FaceLandmarker.create_from_options(opts))
    return _LANDMARKER[key]


def _lip_indices() -> list[int]:
    from mediapipe.python.solutions import face_mesh_connections as fmc
    return sorted({i for edge in fmc.FACEMESH_LIPS for i in edge})


def head_pose_deg(matrix) -> tuple[float, float, float]:
    """Rough (yaw, pitch, roll) in degrees from MediaPipe's facial transformation matrix."""
    R = np.asarray(matrix, dtype=float)[:3, :3]
    yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[1, 2]))))
    roll = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    return round(yaw, 1), round(pitch, 1), round(roll, 1)


def measure_frame(frame_bgr, model_path: Path, ing: dict) -> dict[str, Any]:
    """Quick look at one full-resolution frame: faces, face/mouth size in original pixels, pose, light, sharpness."""
    import cv2
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    m: dict[str, Any] = {"faces": 0, "brightness_frame": round(float(gray.mean()), 1)}
    mp, lm = _landmarker(model_path, ing)
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)))
    m["faces"] = len(res.face_landmarks)
    if not res.face_landmarks:
        return m
    all_pts = [np.array([[p.x * w, p.y * h] for p in f]) for f in res.face_landmarks]
    areas = [np.ptp(p[:, 0]) * np.ptp(p[:, 1]) for p in all_pts]
    k = int(np.argmax(areas))  # largest face
    pts = all_pts[k]
    lips = pts[_lip_indices()]
    fx0, fy0 = np.clip(pts.min(0), 0, [w, h]).astype(int)
    fx1, fy1 = np.clip(pts.max(0), 0, [w, h]).astype(int)
    mx0, my0 = lips.min(0)
    mx1, my1 = lips.max(0)
    mouth_w = float(np.linalg.norm(pts[MOUTH_CORNERS[0]] - pts[MOUTH_CORNERS[1]]))
    face_gray = gray[fy0:fy1, fx0:fx1]
    m.update(
        face_box=[int(fx0), int(fy0), int(fx1), int(fy1)],
        mouth_box=[round(float(mx0), 1), round(float(my0), 1), round(float(mx1), 1), round(float(my1), 1)],
        face_height_px=round(float(np.ptp(pts[:, 1])), 1),
        interocular_px=round(float(np.linalg.norm(pts[EYE_OUTER[0]] - pts[EYE_OUTER[1]])), 1),
        mouth_width_px=round(mouth_w, 1),
        mouth_in_frame=bool(mx0 >= 0 and my0 >= 0 and mx1 <= w and my1 <= h),
        brightness_face=round(float(face_gray.mean()), 1) if face_gray.size else None,
        overexposed_face=round(float(np.mean(face_gray >= 250)), 4) if face_gray.size else None,
        underexposed_face=round(float(np.mean(face_gray <= 5)), 4) if face_gray.size else None,
    )
    if res.facial_transformation_matrixes:
        m["yaw"], m["pitch"], m["roll"] = head_pose_deg(res.facial_transformation_matrixes[k])
    pad = 0.25 * (mx1 - mx0)
    x0, y0 = int(max(0, mx0 - pad)), int(max(0, my0 - pad))
    x1, y1 = int(min(w, mx1 + pad)), int(min(h, my1 + pad))
    patch = gray[y0:y1, x0:x1]
    if patch.size and patch.shape[1] > 1:
        scale = ing["mouth_crop_width_px"] / patch.shape[1]
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        patch = cv2.resize(patch, (ing["mouth_crop_width_px"], max(1, int(round(patch.shape[0] * scale)))), interpolation=interp)
        m["sharpness_mouth"] = round(float(cv2.Laplacian(patch, cv2.CV_64F).var()), 1)
    return m


# ----------------------------------------------------------------------------- per-clip work
def record_paths(cfg: dict, clip_id: str, n_frames: int) -> tuple[Path, list[Path]]:
    base = resolve_path(cfg, "inspection_cache")
    return base / "records" / f"{clip_id}.json", [base / "frames" / f"{clip_id}_{i}.jpg" for i in range(n_frames)]


def inspect_clip(item: dict) -> dict:
    """Probe, time, sample and measure one clip; write its record + thumbnails. Top level for workers."""
    import cv2
    cfg, ing = item["cfg"], item["cfg"]["ingest"]
    path = Path(item["path"])
    rec_path, thumb_paths = record_paths(cfg, item["clip_id"], len(ing["inspection_frames"]))
    info = probe(path)
    info.update(frame_timing(path, ing["vfr"], info["fps_nominal"], info["fps_avg"]))
    dur = info["duration_s"] or 0.0
    frames = []
    for i, frac in enumerate(ing["inspection_frames"]):
        t = min(frac * dur, max(dur - 0.05, 0.0))
        img = grab_frame(path, t, info["sar"])
        fm: dict[str, Any] = {"index": i, "t_s": round(t, 3), "decoded": img is not None}
        if img is not None:
            fm["decoded_size"] = [int(img.shape[1]), int(img.shape[0])]
            fm.update(measure_frame(img, Path(item["face_model"]), ing))
            th = ing["thumb_height_px"]
            thumb = cv2.resize(img, (max(1, int(round(img.shape[1] * th / img.shape[0]))), th), interpolation=cv2.INTER_AREA)
            thumb_paths[i].parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(thumb_paths[i]), thumb, [cv2.IMWRITE_JPEG_QUALITY, 90])
            fm["thumb_scale"] = th / img.shape[0]
        frames.append(fm)
    rec = {**item["meta"], "clip_id": item["clip_id"], "filename": item["filename"], "probe": info, "frames": frames}
    write_sidecar(rec_path, rec)
    return {"clip_id": item["clip_id"], "frames_decoded": sum(f["decoded"] for f in frames)}


def summarise(rec: dict) -> dict[str, Any]:
    """Per-clip numbers from the per-frame measures (medians over frames with a face)."""
    fr = [f for f in rec["frames"] if f.get("decoded")]
    withface = [f for f in fr if f.get("faces", 0) > 0]

    def med(key):
        vals = [f[key] for f in withface if f.get(key) is not None]
        return round(float(np.median(vals)), 1) if vals else None

    yaws = [abs(f["yaw"]) for f in withface if f.get("yaw") is not None]
    dec = fr[0]["decoded_size"] if fr else None
    p = rec["probe"]
    return {
        "frames_checked": len(rec["frames"]), "frames_decoded": len(fr),
        "frames_with_face": len(withface), "max_faces": max((f.get("faces", 0) for f in fr), default=0),
        "face_height_px": med("face_height_px"), "interocular_px": med("interocular_px"),
        "mouth_width_px": med("mouth_width_px"),
        "mouth_in_frame_all": all(f.get("mouth_in_frame", False) for f in withface) if withface else None,
        "yaw_abs_max": round(max(yaws), 1) if yaws else None, "yaw_median": med("yaw"),
        "pitch_median": med("pitch"), "roll_median": med("roll"),
        "brightness_face": med("brightness_face"), "brightness_frame": round(float(np.median([f["brightness_frame"] for f in fr])), 1) if fr else None,
        "overexposed_face": med("overexposed_face"), "underexposed_face": med("underexposed_face"),
        "sharpness_mouth": med("sharpness_mouth"),
        "decoded_width": dec[0] if dec else None, "decoded_height": dec[1] if dec else None,
        "decode_matches_probe": (dec == [p["display_width"], p["display_height"]]) if dec else None,
    }


def build_rows(items: list[dict], cfg: dict) -> list[dict]:
    """One inventory row per raw video: the cached record if present, else a row marked failed/pending."""
    rows = []
    for it in items:
        rec_path, _ = record_paths(cfg, it["clip_id"], len(cfg["ingest"]["inspection_frames"]))
        base = {k: it.get(k) for k in ("clip_id", "filename", "rel_path", "sha256", "size_bytes", "source_type",
                                       "name_type", "name_matched", "capture_time", "capture_date", "session_id",
                                       "gap_to_prev_s", "duplicate_of")}
        base["speaker_id"] = None  # assigned in Stage 3 from the recording sheet, never guessed
        base["capture_time"] = it["capture_time"].isoformat(timespec="milliseconds") if it.get("capture_time") else None
        if rec_path.is_file():
            rec = json.loads(rec_path.read_text(encoding="utf-8"))
            rows.append({**base, "status": "ok", **rec["probe"], **summarise(rec),
                         "config_hash": rec.get("config_hash"), "git_commit": rec.get("git_commit")})
        else:
            rows.append({**base, "status": it.get("status", "pending")})
    return rows


def raw_sources(cfg: dict) -> list[tuple[Optional[str], Path]]:
    """(forced source_type or None, folder) for every READ-ONLY raw folder: paths.raw_dir first (source type
    from the filename), then each entry of paths.raw_extra_dirs, whose files all get that entry's source type
    (e.g. pilot)."""
    out: list[tuple[Optional[str], Path]] = [(None, resolve_path(cfg, "raw_dir"))]
    for source, folder in (cfg["paths"].get("raw_extra_dirs") or {}).items():
        p = Path(folder)
        out.append((source, p if p.is_absolute() else REPO_ROOT / p))
    return out


def _rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def discover(cfg: dict) -> tuple[list[dict], list[str]]:
    """All raw videos in every raw folder (sorted by capture time, then name, main folder first) and the
    relative paths of non-video files. A missing extra folder is reported, not fatal; a missing raw_dir is."""
    exts = {e.lower() for e in cfg["ingest"]["video_extensions"]}
    videos: list[tuple[int, Optional[str], Path]] = []
    others: list[str] = []
    for rank, (forced, folder) in enumerate(raw_sources(cfg)):
        if not folder.is_dir():
            if rank == 0:
                raise FileNotFoundError(f"raw folder not found: {folder}")
            print(f"[ingest] WARNING: raw folder for source '{forced}' not found: {folder}")
            continue
        for p in sorted(folder.iterdir()):
            if p.is_file():
                if p.suffix.lower() in exts:
                    videos.append((rank, forced, p))
                else:
                    others.append(_rel(p))
    cache_path = resolve_path(cfg, "inspection_cache") / "sha256_cache.json"
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        cache = {}
    n = cfg["ingest"]["clip_id_hex_chars"]
    items = []
    for rank, forced, p in videos:
        st = p.stat()
        rel = _rel(p)
        key = f"{rel}|{st.st_size}|{st.st_mtime_ns}"
        digest = cache.get(key) or sha256_file(p)
        cache[key] = digest
        parsed = parse_filename(p.name, cfg["ingest"]["source_patterns"])
        parsed["name_type"] = parsed["source_type"]          # what the filename looks like (pixel, whatsapp, ...)
        if forced:
            parsed["source_type"] = forced                   # where the file comes from (e.g. pilot)
        items.append({"path": str(p), "rel_path": rel, "filename": p.name, "size_bytes": st.st_size,
                      "sha256": digest, "clip_id": digest[:n], "_rank": rank, **parsed})
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=0), encoding="utf-8")
    items.sort(key=lambda it: (it["capture_time"] or datetime.max, it["capture_date"] or "9999", it["filename"],
                               it["_rank"], it["rel_path"]))
    mark_duplicates(items)   # so a copy in raw_dir is the original and the extra-folder copy the duplicate
    assign_sessions(items, cfg["sessions"]["session_gap_s"])
    for it in items:
        del it["_rank"]
    return items, others


def write_inventory(rows: list[dict], cfg: dict) -> tuple[Path, Path]:
    import pandas as pd
    df = pd.DataFrame(rows)
    pq, cv = resolve_path(cfg, "inventory_parquet"), resolve_path(cfg, "inventory_csv")
    pq.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(pq, index=False)
    df.to_csv(cv, index=False, encoding="utf-8")
    return pq, cv


def run(cfg: dict, args) -> int:
    """`ramz ingest`: inspect (cached per clip), then always rebuild inventory, sheets and REPORT.md."""
    from .failures import read_failures
    from .inspection_report import clip_flags, render_sheets, row_key, sharpness_cut, write_report
    from .raw_manifest import format_diff, is_identical, write_raw_manifest
    from .runner import run_stage

    items, others = discover(cfg)
    if not args.dry_run:
        # the tracked record of which raw files exist; any change to the raw folders shows up as a git diff
        mpath, mdiff = write_raw_manifest(items, cfg)
        if mdiff is None:
            print(f"raw manifest: {mpath} written ({len(items)} files, first time)")
        elif is_identical(mdiff):
            ch = mdiff.get("details_changed") or []
            print(f"raw manifest: {mpath} file set unchanged ({len(items)} files)"
                  + (f"; details changed for {len(ch)} file(s), e.g. {ch[0]} (session/time/duplicate columns)" if ch else ""))
        else:
            print(f"raw manifest: {mpath} CHANGED since the last run (raw data is add-only; explain this in the commit):")
            print(format_diff(mdiff, "now", "previous manifest"))
    expected = config_hash(cfg, HASH_SECTIONS)
    model = ensure_face_model(cfg)
    meta = run_metadata(cfg, STAGE, HASH_SECTIONS)
    meta["face_model_sha256"] = sha256_file(model)
    # duplicates share the clip_id (same content): inspect only the first copy; every file keeps its own row
    work = [{**it, "cfg": cfg, "meta": meta, "face_model": str(model)} for it in items if not it.get("duplicate_of")]
    n_frames = len(cfg["ingest"]["inspection_frames"])

    def done(it: dict) -> bool:
        rec, _ = record_paths(cfg, it["clip_id"], n_frames)
        return is_current(rec, expected, [rec])

    failures_csv = resolve_path(cfg, "failures_csv")
    workers = args.workers or cfg["runtime"]["workers"]
    from collections import Counter
    per_source = ", ".join(f"{k} {v}" for k, v in sorted(Counter(it["source_type"] for it in items).items()))
    print(f"[ingest] {len(items)} videos ({per_source}) in {', '.join(_rel(f) for _, f in raw_sources(cfg))}, "
          f"{len(others)} other files; config hash {expected}; workers {workers}")
    summary = run_stage(STAGE, work, inspect_clip, is_done=done, clip_ids=args.clip_id, limit=args.limit,
                        force=args.force, workers=workers, dry_run=args.dry_run, failures_csv=failures_csv,
                        config_hash=expected, git_commit=meta["git_commit"],
                        progress=lambda cid, ok: print(f"  {cid} {'ok' if ok else 'FAILED'}", flush=True))
    print(summary.line())
    if args.dry_run:
        print("dry run: would inspect", ", ".join(summary.planned) or "nothing")
        return 0

    fails = {}
    for f in read_failures(failures_csv):
        if f["stage"] == STAGE:
            fails[f["clip_id"]] = f"{f['error_type']}: {f['message']}"
    for it in items:
        if it["clip_id"] in summary.failed_ids or (it["clip_id"] in fails and not record_paths(cfg, it["clip_id"], n_frames)[0].is_file()):
            it["status"], it["error"] = "failed", fails.get(it["clip_id"])
    rows = build_rows(items, cfg)
    for r, it in zip(rows, items):
        if it.get("error"):
            r["error"] = it["error"]
    cut = sharpness_cut(rows, cfg)
    flags = {row_key(r): clip_flags(r, cfg, cut) for r in rows if r["status"] != "pending"}
    for r in rows:
        r["inspection_flags"] = "; ".join(flags.get(row_key(r), []))
    pq, cv = write_inventory(rows, cfg)
    sheets = render_sheets(rows, cfg, flags)
    limited = bool(args.limit is not None or args.clip_id) or any(r["status"] == "pending" for r in rows)
    report = write_report(rows, cfg, flags, others, sheets, meta, limited)
    print(f"inventory: {pq} (+ .csv), {len(rows)} rows ({sum(r['status'] == 'ok' for r in rows)} inspected)")
    print(f"sheets: {len(sheets)} in {sheets[0].parent if sheets else '-'}")
    print(f"report: {report}")
    return 0 if summary.failed == 0 else 3
