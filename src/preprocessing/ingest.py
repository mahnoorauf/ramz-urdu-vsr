#!/usr/bin/env python3
"""Ramz clip intake: raw phone clips -> labelled, standardised, mouth-cropped, quality-checked.

Per clip (report Algorithm 1 + Table 5.3):
  1. label       speaker / phrase / take, from recording order (or a labels.csv you fix by hand)
  2. standardise ffmpeg: apply the phone's rotation tag, constant 25 fps, NO audio  (model copy)
  3. audio QC    speech start/end from the ORIGINAL audio (used only for checking, never for the model)
  4. landmarks   MediaPipe Face Landmarker (Tasks API), 478 points per frame
  5. crop        align on the outer eye corners, crop the mouth, 96x96 grayscale, save as .npy
  6. quality     landmark coverage, mouth inside frame, brightness, sharpness, duration, one face
  7. manifest    one CSV row per clip with every measurement, status and reasons, SHA-256 of the original

Nothing is silently dropped: a clip that fails keeps its row and the reasons.

Usage
  python src/preprocessing/ingest.py --raw data/raw --out data/processed --manifest data/metadata/manifest.csv
  python src/preprocessing/ingest.py --raw data/raw --phrases data/metadata/phrases.csv --takes-per-phrase 2
  python src/preprocessing/ingest.py --raw data/raw --labels data/metadata/labels.csv   # hand-fixed labels

Needs: ffmpeg + ffprobe; pip install opencv-python-headless numpy mediapipe
The face model (face_landmarker.task) is downloaded once to ~/.cache/ramz/ if missing.
"""
import argparse, csv, glob, hashlib, json, math, os, re, shutil, subprocess, sys, urllib.request
from datetime import datetime
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- config
# Starting values from the report (Table 5.3). Freeze them on pilot data, then do not touch.
CONFIG = dict(
    fps=25,                    # constant frame rate of the model copy
    crop_size=96,              # output is crop_size x crop_size, grayscale
    crop_ratio=1.0,            # crop side = crop_ratio * distance between the outer eye corners
    smooth=5,                  # moving-average window (frames) on the crop parameters
    max_gap=3,                 # fill up to this many consecutive no-face frames by interpolation
    min_coverage=0.90,         # share of frames with a usable face
    brightness=(60, 200),      # mean gray level of the mouth crop
    min_sharpness=50.0,        # variance of the Laplacian of the mouth crop
    duration=(0.5, 10.0),      # seconds
    min_lead_in=0.5,           # warn if speech starts earlier than this (closed mouth wanted first)
    session_gap=120.0,         # seconds between clips that starts a new speaker session
)
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path.home() / ".cache" / "ramz" / "face_landmarker.task"

# MediaPipe 478-point mesh indices
EYE_OUTER = (33, 263)  # outer corners of the two eyes: the stable baseline for alignment
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]


def find_tool(name):
    """ffmpeg/ffprobe on PATH, or (Windows) in the winget install folder if PATH is stale."""
    p = shutil.which(name)
    if p:
        return p
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        hits = glob.glob(str(base / "Gyan.FFmpeg*" / "**" / "bin" / f"{name}.exe"), recursive=True)
        if hits:
            return hits[0]
    sys.exit(f"{name} not found. Install ffmpeg (Windows: winget install Gyan.FFmpeg) and reopen the terminal.")


FFMPEG, FFPROBE = None, None


def tools():
    global FFMPEG, FFPROBE
    if FFMPEG is None:
        FFMPEG, FFPROBE = find_tool("ffmpeg"), find_tool("ffprobe")
    return FFMPEG, FFPROBE


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- 1. labels
def recorded_at(p):
    """Recording time from a phone filename (PXL_YYYYMMDD_HHMMSSmmm...), else file mtime."""
    m = re.search(r"(\d{8})_(\d{6})(\d{3})?", p.name)
    if m:
        t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
        return t + (int(m.group(3)) / 1000 if m.group(3) else 0.0)
    return p.stat().st_mtime


def auto_labels(files, phrase_ids, takes_per_phrase=1, session_gap=120.0, first_speaker=1):
    """Label clips by recording order. A gap longer than session_gap starts a new speaker.
    Within a session the clips follow the phrase list; with takes_per_phrase=k, k consecutive
    clips are the same phrase (take 1..k), and a second pass through the list continues the takes.
    This is a GUESS about how you recorded: always confirm it by looking at a sample."""
    files = sorted(files, key=recorded_at)
    n, out, spk, idx, prev = len(phrase_ids), {}, first_speaker - 1, 0, None
    for f in files:
        t = recorded_at(f)
        if prev is None or t - prev > session_gap:
            spk += 1
            idx = 0
        block, pos = divmod(idx, takes_per_phrase)
        cycle, ph = divmod(block, n)
        out[f.name] = dict(speaker=f"S{spk:02d}", phrase_id=phrase_ids[ph],
                           take=cycle * takes_per_phrase + pos + 1, label_source="auto_order")
        idx, prev = idx + 1, t
    return out


def load_labels(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["file"]: dict(speaker=r["speaker"], phrase_id=r["phrase_id"], take=int(r.get("take") or 1),
                                label_source="labels_csv") for r in csv.DictReader(f)}


def load_phrase_ids(path, n_default, script_only=False):
    """Phrase IDs in recording order. Rows without an id (grammar-only phrases that were never
    recorded) are skipped. With script_only, keep only rows marked in_30_phrase_script == 1."""
    if path:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("id") or "").strip()]
        if script_only:
            rows = [r for r in rows if (r.get("in_30_phrase_script") or "").strip() == "1"]
        return [r["id"].strip() for r in rows]
    return [f"P{i:02d}" for i in range(1, n_default + 1)]


# ----------------------------------------------------------------------------- 2. standardise
def probe(path):
    r = run([tools()[1], "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,width,height,r_frame_rate:stream_side_data=rotation",
             "-of", "json", str(path)])
    j = json.loads(r.stdout or "{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    a = any(s.get("codec_type") == "audio" for s in j.get("streams", []))
    rot = next((sd.get("rotation") for sd in v.get("side_data_list", []) if "rotation" in sd), 0)
    num, _, den = (v.get("r_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    return dict(duration=float(j.get("format", {}).get("duration", 0) or 0), width=v.get("width"),
                height=v.get("height"), fps=round(fps, 3), rotation=rot, has_audio=a)


def standardise(src, dst, fps):
    """Apply the rotation tag (ffmpeg autorotate), constant fps, drop audio, re-encode."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = run([tools()[0], "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an",
             "-vf", f"fps={fps}", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
             "-pix_fmt", "yuv420p", str(dst)])
    return r.returncode == 0 and dst.exists(), r.stderr.strip()


# ----------------------------------------------------------------------------- 3. audio QC
def speech_window(path):
    """Speech start/end/bursts from the original audio. QC only. Returns None if no audio."""
    r = subprocess.run([tools()[0], "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000",
                        "-f", "s16le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float64)
    w = 800  # 50 ms
    if len(x) < 2 * w:
        return None
    n = len(x) // w
    rms = np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(axis=1)) + 1e-9
    db = 20 * np.log10(rms / 32768)
    floor = np.percentile(db, 10)
    act = db > floor + 12
    if not act.any() or db.max() - floor < 15:
        return dict(start=None, end=None, bursts=0, floor_db=round(float(floor), 1))
    segs, i = [], 0
    while i < n:
        if act[i]:
            j = i
            while j + 1 < n and (act[j + 1] or act[j + 1: j + 5].any()):  # bridge gaps up to 4 windows
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    segs = [(a, b) for a, b in segs if b - a >= 3]
    if not segs:
        return dict(start=None, end=None, bursts=0, floor_db=round(float(floor), 1))
    # words inside a phrase are separated by short pauses: count pauses longer than 0.25 s
    bursts, run_len = 1, 0
    for a in act[segs[0][0]: segs[-1][1] + 1]:
        if not a:
            run_len += 1
        else:
            if run_len >= 5:
                bursts += 1
            run_len = 0
    return dict(start=round(segs[0][0] * 0.05, 2), end=round((segs[-1][1] + 1) * 0.05, 2),
                bursts=bursts, floor_db=round(float(floor), 1))


# ----------------------------------------------------------------------------- 4. landmarks
def get_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mpp
    from mediapipe.tasks.python import vision
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading face model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_faces=2,
        min_face_detection_confidence=0.5, min_tracking_confidence=0.5)
    return mp, vision.FaceLandmarker.create_from_options(opts)


def read_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def detect(frames, fps):
    """Per frame: (lip_centre_xy, eye_a_xy, eye_b_xy) in pixels or None; plus the max face count."""
    import cv2
    mp, lm = get_landmarker()
    res, max_faces = [], 0
    for i, fr in enumerate(frames):
        h, w = fr.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        out = lm.detect_for_video(img, int(round(i * 1000 / fps)))
        max_faces = max(max_faces, len(out.face_landmarks))
        if not out.face_landmarks:
            res.append(None)
            continue
        pts = np.array([[p.x * w, p.y * h] for p in out.face_landmarks[0]])
        res.append((pts[LIPS].mean(axis=0), pts[EYE_OUTER[0]], pts[EYE_OUTER[1]]))
    lm.close()
    return res, max_faces


# ----------------------------------------------------------------------------- 5. crop
def crop_params(det, cfg):
    """Per frame (cx, cy, angle_deg, scale) with short gaps interpolated and parameters smoothed.
    Returns (params array T x 4, valid mask). Frames in longer gaps stay invalid."""
    T = len(det)
    P = np.full((T, 4), np.nan)
    for i, d in enumerate(det):
        if d is None:
            continue
        lips, ea, eb = d
        v = eb - ea
        iod = float(np.hypot(*v))
        P[i] = [lips[0], lips[1], math.degrees(math.atan2(v[1], v[0])), cfg["crop_size"] / (cfg["crop_ratio"] * iod)]
    ok = ~np.isnan(P[:, 0])
    valid = ok.copy()
    i = 0
    while i < T:  # fill short interior gaps linearly
        if not ok[i]:
            j = i
            while j < T and not ok[j]:
                j += 1
            if i > 0 and j < T and (j - i) <= cfg["max_gap"]:
                for k in range(4):
                    P[i:j, k] = np.linspace(P[i - 1, k], P[j, k], j - i + 2)[1:-1]
                valid[i:j] = True
            i = j
        else:
            i += 1
    k = cfg["smooth"]
    if k > 1 and valid.any():
        S = P.copy()
        for t in range(T):
            if not valid[t]:
                continue
            lo, hi = max(0, t - k // 2), min(T, t + k // 2 + 1)
            sel = valid[lo:hi]
            S[t] = P[lo:hi][sel].mean(axis=0)
        P = S
    return P, valid


def crop_frame(frame, p, size):
    import cv2
    cx, cy, ang, s = p
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), float(ang), float(s))  # levels the eye line
    M[0, 2] += size / 2 - cx
    M[1, 2] += size / 2 - cy
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    crop = cv2.warpAffine(g, M, (size, size), flags=cv2.INTER_AREA)
    Mi = cv2.invertAffineTransform(M)  # to check that the crop square lies inside the source frame
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=float)
    src = corners @ Mi[:, :2].T + Mi[:, 2]
    h, w = frame.shape[:2]
    inside = bool(((src[:, 0] >= 0) & (src[:, 0] <= w) & (src[:, 1] >= 0) & (src[:, 1] <= h)).all())
    return crop, inside


def preview_strip(crops, path, n=12):
    import cv2
    idx = np.linspace(0, len(crops) - 1, min(n, len(crops))).astype(int)
    strip = np.hstack([cv2.resize(crops[i], None, fx=1.5, fy=1.5) for i in idx])
    cv2.imwrite(str(path), strip)


# ----------------------------------------------------------------------------- 6. quality
def quality(crops, valid, inside, max_faces, dur, cfg):
    import cv2
    reasons = []
    T = len(valid)
    cov = float(valid.mean()) if T else 0.0
    if not (cfg["duration"][0] <= dur <= cfg["duration"][1]):
        reasons.append("DURATION")
    if cov < cfg["min_coverage"]:
        reasons.append("LOW_LANDMARK_COVERAGE")
    if max_faces > 1:
        reasons.append("MULTIPLE_FACES")
    if max_faces == 0:
        reasons.append("NO_FACE")
    in_frame = float(np.mean(inside)) if len(inside) else 0.0
    if in_frame < 1.0:
        reasons.append("MOUTH_OUTSIDE_FRAME")
    bright = float(np.mean([c.mean() for c in crops])) if len(crops) else 0.0
    sharp = float(np.mean([cv2.Laplacian(c, cv2.CV_64F).var() for c in crops])) if len(crops) else 0.0
    if len(crops) and not (cfg["brightness"][0] <= bright <= cfg["brightness"][1]):
        reasons.append("BRIGHTNESS")
    if len(crops) and sharp < cfg["min_sharpness"]:
        reasons.append("BLURRY")
    return dict(coverage=round(cov, 3), mouth_in_frame=round(in_frame, 3), brightness=round(bright, 1),
                sharpness=round(sharp, 1), max_faces=max_faces), reasons


# ----------------------------------------------------------------------------- main
COLS = ["file", "clip_id", "speaker", "phrase_id", "take", "label_source", "recorded_at", "duration_s",
        "src_fps", "rotation", "resolution", "has_audio", "speech_start_s", "speech_end_s", "speech_bursts",
        "n_frames", "coverage", "mouth_in_frame", "brightness", "sharpness", "max_faces",
        "status", "reasons", "warnings", "sha256", "crops", "std_video"]


def process(src, label, out, cfg):
    row = dict.fromkeys(COLS, "")
    row.update(file=src.name, speaker=label["speaker"], phrase_id=label["phrase_id"], take=label["take"],
               label_source=label["label_source"], sha256=sha256(src),
               recorded_at=datetime.fromtimestamp(recorded_at(src)).isoformat(timespec="seconds"))
    clip_id = f"{label['speaker']}_{label['phrase_id']}_T{label['take']}"
    row["clip_id"] = clip_id
    info = probe(src)
    row.update(duration_s=round(info["duration"], 3), src_fps=info["fps"], rotation=info["rotation"],
               resolution=f"{info['width']}x{info['height']}", has_audio=info["has_audio"])
    reasons, warns = [], []
    if not info["width"]:
        row.update(status="REJECTED", reasons="UNDECODABLE")
        return row
    sw = speech_window(src) if info["has_audio"] else None
    if sw and sw["start"] is not None:
        row.update(speech_start_s=sw["start"], speech_end_s=sw["end"], speech_bursts=sw["bursts"])
        if sw["start"] < cfg["min_lead_in"]:
            warns.append("SHORT_LEAD_IN")
    elif info["has_audio"]:
        warns.append("NO_SPEECH_DETECTED")
    std = out / "std" / f"{clip_id}.mp4"
    ok, err = standardise(src, std, cfg["fps"])
    if not ok:
        row.update(status="REJECTED", reasons="UNDECODABLE", warnings=err[:120])
        return row
    frames = read_frames(std)
    det, max_faces = detect(frames, cfg["fps"])
    P, valid = crop_params(det, cfg)
    crops, inside = [], []
    for fr, p, v in zip(frames, P, valid):
        if v:
            c, ins = crop_frame(fr, p, cfg["crop_size"])
            crops.append(c)
            inside.append(ins)
    q, reasons = quality(crops, valid, inside, max_faces, len(frames) / cfg["fps"], cfg)
    row.update(n_frames=len(frames), **q)
    if crops:
        cdir = out / label["speaker"] / clip_id
        cdir.mkdir(parents=True, exist_ok=True)
        arr = np.stack(crops).astype(np.uint8)
        np.save(cdir / "crops.npy", arr)
        preview_strip(arr, cdir / "preview.png")
        row["crops"] = str(cdir / "crops.npy")
    row.update(std_video=str(std), status="REJECTED" if reasons else "OK",
               reasons=";".join(reasons), warnings=";".join(warns))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True, help="folder of raw clips (or one file)")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--manifest", default="data/metadata/manifest.csv")
    ap.add_argument("--phrases", help="phrases.csv with an id column, in recording order")
    ap.add_argument("--script-only", action="store_true",
                    help="with --phrases: use only rows marked in_30_phrase_script=1 (P01-P30)")
    ap.add_argument("--n-phrases", type=int, default=30, help="list length if no phrases.csv is given")
    ap.add_argument("--takes-per-phrase", type=int, default=1, help="consecutive clips per phrase")
    ap.add_argument("--first-speaker", type=int, default=1, help="number of the first speaker found, e.g. 3 -> S03")
    ap.add_argument("--labels", help="labels.csv (file,speaker,phrase_id,take) overrides recording-order labels")
    a = ap.parse_args()

    src = Path(a.raw)
    files = [src] if src.is_file() else [p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXT]
    if not files:
        sys.exit("no video files found")
    ids = load_phrase_ids(a.phrases, a.n_phrases, a.script_only)
    labels = auto_labels(files, ids, a.takes_per_phrase, CONFIG["session_gap"], a.first_speaker)
    if a.labels:
        labels.update(load_labels(a.labels))
    ids_used = {}
    for f in files:
        lb = labels[f.name]
        ids_used.setdefault((lb["speaker"], lb["phrase_id"], lb["take"]), []).append(f.name)
    clash = {k: v for k, v in ids_used.items() if len(v) > 1}
    if clash:
        sys.exit("Two clips share the same speaker/phrase/take, one would overwrite the other:\n" +
                 "\n".join(f"  {k}: {v}" for k, v in clash.items()) + "\nFix labels.csv (use take 2 for a repeat).")
    out = Path(a.out)
    rows = []
    for f in sorted(files, key=recorded_at):
        print(f"{f.name} -> {labels[f.name]['speaker']} {labels[f.name]['phrase_id']} T{labels[f.name]['take']}", end="  ", flush=True)
        r = process(f, labels[f.name], out, CONFIG)
        print(r["status"], r["reasons"], r["warnings"])
        rows.append(r)
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(a.manifest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_used.json").write_text(json.dumps(CONFIG, indent=2))
    ok = sum(r["status"] == "OK" for r in rows)
    print(f"\n{ok}/{len(rows)} clips OK. Manifest: {a.manifest}")
    auto = [r["file"] for r in rows if r["label_source"] == "auto_order"]
    if auto:
        print(f"NOTE: {len(auto)} clip(s) were labelled by recording order. Verify a sample by eye and ear, "
              "or pass --labels with a corrected labels.csv.")


if __name__ == "__main__":
    main()
