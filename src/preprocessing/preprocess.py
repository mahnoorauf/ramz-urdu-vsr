"""THE preprocessing function (CLAUDE.md Section 4): one video (or a time range of it) -> model-ready views, metadata and
quality. Used by the dataset build (`ramz views`, with the cached Stage 4 landmarks) and, from Stage 9, by the demo
(without a cache: the Stage 4 landmarker runs inside). Nothing else reimplements preprocessing.

    views, metadata, quality = preprocess_video(path, cfg, start_s=None, end_s=None, landmarks=None,
                                                speech_regions=None, probe_info=None)

views (all cover the FULL clip; the trim is metadata):
  mouth            [T,112,112,3] uint8 RGB   our template, smoothed similarity
  face             [T,224,224,3] uint8 RGB   our template, smoothed similarity
  mouth_pretrained [T,96,96,3]   uint8 RGB   auto-AVSR crop (align.avsr_matrices); gray + normalised at load
  landmarks        [T,F]         float32     lip contour (template units around the mouth-crop centre), apertures,
                                             mouth width, mouth blendshapes, head yaw/pitch/roll (names: LANDMARK_FEATURES)
Trim: the speaker's OWN lip-movement window (lip episodes of the person on screen; audio counts only where it overlaps
them), so the off-camera prompter is never inside it (D032).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import align
from .config import REPO_ROOT

# MediaPipe Face Landmarker blendshapes, in model order (tests/test_views.py checks this against the model).
BLENDSHAPES = ["_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
               "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
               "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
               "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
               "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight", "mouthFunnel",
               "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
               "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft",
               "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
               "noseSneerLeft", "noseSneerRight"]
MOUTH_BLENDSHAPES = [n for n in BLENDSHAPES if n.startswith(("jaw", "mouth")) or n == "cheekPuff"]
VIEW_NAMES = ("mouth", "face", "mouth_pretrained", "landmarks")


def lip_ids() -> list[int]:
    from mediapipe.python.solutions import face_mesh_connections as fm
    return sorted({i for e in fm.FACEMESH_LIPS for i in e})


def landmark_feature_names() -> list[str]:
    names = []
    for i in lip_ids():
        names += [f"lip{i}_x", f"lip{i}_y"]
    names += ["aperture_inner", "aperture_outer", "mouth_width"]
    names += [f"bs_{n}" for n in MOUTH_BLENDSHAPES]
    names += ["yaw", "pitch", "roll"]
    return names


# ----------------------------------------------------------------------------- per-frame measures
def mouth_width_px(lm: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lm[:, 61, :2] - lm[:, 291, :2], axis=1)


def inner_aperture(lm: np.ndarray) -> np.ndarray:
    """Inner-lip gap / mouth width (the Stage 2b / 4 lip-opening measure)."""
    w = mouth_width_px(lm)
    return np.linalg.norm(lm[:, 13, :2] - lm[:, 14, :2], axis=1) / np.where(w > 0, w, np.nan)


def head_ypr(pose: np.ndarray) -> np.ndarray:
    from .inventory import head_pose_deg
    return np.array([head_pose_deg(p) if np.isfinite(p).all() else (np.nan,) * 3 for p in pose]).reshape(-1, 3)


def landmark_features(lm: np.ndarray, params: np.ndarray, blend: np.ndarray, ypr: np.ndarray, cfg: dict) -> np.ndarray:
    """[T,F] float32 (names: landmark_feature_names). Lip points in template units relative to the mouth-crop centre,
    using the SMOOTHED head transform (so lip motion stays, head jitter goes). Missing values are linearly filled."""
    T = len(lm)
    ids = lip_ids()
    cx, cy = cfg["alignment"]["mouth_crop"]["center"]
    rows = np.full((T, len(landmark_feature_names())), np.nan, np.float64)
    for t in range(T):
        if not np.isfinite(params[t]).all():
            continue
        tpl_from_img = np.linalg.inv(align.params_to_matrix(*params[t]))
        q = align.apply(tpl_from_img, lm[t][:, :2].astype(float))
        lips = q[ids] - [cx, cy]
        w = np.linalg.norm(q[61] - q[291])
        rows[t, :2 * len(ids)] = lips.reshape(-1)
        k = 2 * len(ids)
        rows[t, k] = np.linalg.norm(q[13] - q[14]) / w if w else np.nan
        rows[t, k + 1] = np.linalg.norm(q[0] - q[17]) / w if w else np.nan
        rows[t, k + 2] = w
    k = 2 * len(ids) + 3
    rows[:, k:k + len(MOUTH_BLENDSHAPES)] = blend[:, [BLENDSHAPES.index(n) for n in MOUTH_BLENDSHAPES]]
    rows[:, -3:] = ypr
    return align._fill_nan(rows).astype(np.float32) if T else rows.astype(np.float32)


def occluded_frames(feat: np.ndarray, ocfg: dict) -> np.ndarray:
    """Frames whose lip shape changes abruptly (robust z-score of the frame-to-frame change of the lip contour, in
    template units) - MediaPipe gives no per-point confidence, so this is the occlusion guard (D032)."""
    n = 2 * len(lip_ids())
    if len(feat) < 3:
        return np.zeros(len(feat), bool)
    d = np.linalg.norm(np.diff(feat[:, :n], axis=0), axis=1) / math.sqrt(n / 2)
    med = np.median(d)
    mad = 1.4826 * np.median(np.abs(d - med)) or 1e-9
    bad = ((d - med) / mad > ocfg["robust_z"]) & (d > ocfg["min_change_iod"])
    out = np.zeros(len(feat), bool)
    out[1:] |= bad
    return out


# ----------------------------------------------------------------------------- trim
def _overlap(a: tuple[float, float], regions: list) -> float:
    return sum(max(0.0, min(a[1], e) - max(a[0], s)) for s, e in regions)


def trim_window(aperture: np.ndarray, fps: float, speech_regions: Optional[list], cfg: dict) -> dict[str, Any]:
    """The speaker's own lip-movement window. Lip episodes (segments.lip_episodes on THIS speaker's inner-lip opening)
    closer than trim.cluster_gap_s form clusters; the chosen cluster is the one overlapping the speech most (audio only
    counts where it overlaps the lips, so the prompter, who speaks while these lips are still, never sets the window);
    when the audio is uninformative (speech nearly everywhere, e.g. background voices) or overlaps no cluster, the cluster
    with the most lip movement wins. Padded by trim.pad_s. Frames are [start_frame, end_frame)."""
    from .segments import lip_episodes, merge_intervals
    tc = cfg["trim"]
    T = len(aperture)
    dur = T / fps
    t = np.arange(T) / fps
    eps = lip_episodes(t, aperture, cfg["segments"]["lips"]) if T else []
    out: dict[str, Any] = {"lip_episodes": [[round(s, 3), round(e, 3)] for s, e in eps]}
    if not eps:
        return {**out, "start_frame": 0, "end_frame": T, "trim_source": "full_fallback", "speech_overlap_s": 0.0, "n_clusters": 0}
    clusters = merge_intervals(eps, tc["cluster_gap_s"])
    speech = [(float(s), float(e)) for s, e in (speech_regions or []) if e > 0 and s < dur]
    speech_frac = _overlap((0.0, dur), speech) / dur if dur else 0.0
    informative = bool(speech) and speech_frac <= tc["audio_uninformative_frac"]
    a = np.where(np.isfinite(aperture), aperture, np.nanmedian(aperture))
    base = np.percentile(a, 20)

    def activity(c):
        i0, i1 = int(c[0] * fps), max(int(c[0] * fps) + 1, int(math.ceil(c[1] * fps)))
        return float(np.clip(a[i0:i1] - base, 0, None).sum())
    ov = [_overlap(c, speech) for c in clusters]
    if informative and max(ov) > 0:
        best, src = clusters[int(np.argmax(ov))], "both"
    else:
        best, src = max(clusters, key=activity), "visual"
    s, e = max(0.0, best[0] - tc["pad_s"]), min(dur, best[1] + tc["pad_s"])
    out["clusters"] = [{"start_s": round(c[0], 3), "end_s": round(c[1], 3), "speech_overlap_s": round(o, 3),
                        "activity": round(activity(c), 3), "chosen": c == best} for c, o in zip(clusters, ov)]
    out["lip_start_s"], out["lip_end_s"], out["duration_s"] = round(best[0], 3), round(best[1], 3), round(dur, 3)
    return {**out, "start_frame": int(math.floor(s * fps)), "end_frame": min(T, int(math.ceil(e * fps))), "trim_source": src,
            "speech_overlap_s": round(_overlap(best, speech), 3), "n_clusters": len(clusters),
            "audio_informative": informative, "speech_fraction": round(speech_frac, 3)}


# ----------------------------------------------------------------------------- BlazeFace key points (auto-AVSR's MediaPipe path)
_FD: dict[str, Any] = {}


def blazeface_points(frames: list[np.ndarray], min_conf: float) -> np.ndarray:
    """auto-AVSR's MediaPipe detector: face DETECTION (full-range model; short-range only if the full-range finds nothing
    in any frame), 4 key points (right eye, left eye, nose tip, mouth centre) as int pixels, largest face by their own
    size formula. [T,4,2] with NaN where no face."""
    import mediapipe as mp
    out = []
    for sel in (1, 0):
        key = f"fd{sel}"
        if key not in _FD:
            _FD[key] = mp.solutions.face_detection.FaceDetection(model_selection=sel, min_detection_confidence=min_conf)
        out = []
        for f in frames:
            r = _FD[key].process(f)
            if not r.detections:
                out.append(np.full((4, 2), np.nan))
                continue
            ih, iw = f.shape[:2]
            best, best_size = None, -1
            for d in r.detections:
                b = d.location_data.relative_bounding_box
                bb = int(b.xmin * iw), int(b.ymin * ih), int(b.width * iw), int(b.height * ih)
                size = (bb[2] - bb[0]) + (bb[3] - bb[1])          # their formula, kept as is
                if size > best_size:
                    best, best_size = d, size
            out.append(np.array([[int(k.x * iw), int(k.y * ih)] for k in best.location_data.relative_keypoints[:4]], float))
        if any(np.isfinite(o).all() for o in out):
            break
    return np.array(out).reshape(len(frames), 4, 2)


# ----------------------------------------------------------------------------- the function
_REF: dict[str, np.ndarray] = {}


def avsr_reference(cfg: dict) -> np.ndarray:
    """The auto-AVSR mean face (68 x 2, 256 px frame), checked against its recorded sha256."""
    import hashlib
    pc = cfg["views"]["mouth_pretrained"]
    p = Path(pc["reference"])
    p = p if p.is_absolute() else REPO_ROOT / p
    if str(p) not in _REF:
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing: download it from {pc['reference_url']} (Apache 2.0)")
        if hashlib.sha256(p.read_bytes()).hexdigest() != pc["reference_sha256"]:
            raise ValueError(f"{p}: sha256 does not match views.mouth_pretrained.reference_sha256")
        _REF[str(p)] = np.load(p, allow_pickle=False)
    return _REF[str(p)]


def preprocess_video(path, cfg: dict, start_s: Optional[float] = None, end_s: Optional[float] = None,
                     landmarks: Optional[dict] = None, speech_regions: Optional[list] = None,
                     probe_info: Optional[dict] = None) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
    from .landmarks import compute_landmarks, decode
    path = Path(path)
    fps = cfg["decode"]["target_fps"]
    if probe_info is None:
        from .inventory import probe
        probe_info = probe(path)
    W, H = int(probe_info["display_width"]), int(probe_info["display_height"])
    interlaced = bool(probe_info.get("is_interlaced"))
    if landmarks is None:
        from .inventory import ensure_face_model
        landmarks = compute_landmarks(path, start_s, end_s, W, H, interlaced, cfg, str(ensure_face_model(cfg)))
    lm = np.asarray(landmarks["landmarks"], np.float64)
    T = len(lm)
    if T == 0:
        raise ValueError("no frames decoded")
    blend = np.asarray(landmarks["blendshapes"], np.float64)
    ypr = head_ypr(np.asarray(landmarks["head_pose"]))
    have = np.isfinite(lm[:, :, :2]).all(axis=(1, 2))
    if not have.any():
        raise ValueError("no face in any frame")

    # our transform (template -> image), raw and smoothed
    tpl = {int(k): v for k, v in cfg["alignment"]["template"].items()}
    raw = align.image_params(lm, tpl)
    sm = align.smooth_params(raw, cfg["smoothing"], fps)
    mc, fc = cfg["alignment"]["mouth_crop"], cfg["alignment"]["face_crop"]
    vc = cfg["views"]
    m_mouth = [align.crop_matrix(sm[t], mc["center"], mc["side"], vc["mouth"]["size"]) for t in range(T)]
    m_face = [align.crop_matrix(sm[t], fc["center"], fc["side"], vc["face"]["size"]) for t in range(T)]

    # jitter of the mouth-crop centre in mouth-view pixels: raw vs both smoothers (D031)
    def centres(p):
        f = align._fill_nan(p)
        return np.array([align.apply(align.params_to_matrix(*f[t]), np.array(mc["center"], float)) * vc["mouth"]["size"]
                         / (mc["side"] * f[t, 0]) for t in range(T)])
    c_raw = centres(raw)
    jit = {"raw": align.jitter(c_raw), "raw_noise": align.noise(c_raw)}
    for meth in ("savgol", "one_euro"):
        c = centres(align.smooth_params(raw, cfg["smoothing"], fps, meth))
        jit[meth] = align.jitter(c)
        jit[f"{meth}_noise"] = align.noise(c)
        jit[f"{meth}_dev"] = float(np.nanmean(np.linalg.norm(c - c_raw, axis=1)))

    # auto-AVSR crop
    pc = vc["mouth_pretrained"]
    ref = avsr_reference(cfg)
    frames = None
    if pc["align"] == "blazeface4":
        frames = list(decode(path, start_s, end_s, fps, W, H, interlaced))[:T]
        pts = blazeface_points(frames, pc["blazeface_min_confidence"])
    else:
        pts = align.to68(lm)
        pts[~have] = np.nan
    m_avsr, boxes, avsr_notes = align.avsr_matrices(pts, ref, pc)
    avsr_steps = list(align.avsr_matrices.steps)

    out = {"mouth": np.zeros((T, vc["mouth"]["size"], vc["mouth"]["size"], 3), np.uint8),
           "face": np.zeros((T, vc["face"]["size"], vc["face"]["size"], 3), np.uint8),
           "mouth_pretrained": np.zeros((T, pc["size"], pc["size"], 3), np.uint8)}
    n = 0
    for t, frame in enumerate(frames if frames is not None else decode(path, start_s, end_s, fps, W, H, interlaced)):
        if t >= T:
            break
        out["mouth"][t] = align.warp_crop(frame, m_mouth[t], vc["mouth"]["size"])
        out["face"][t] = align.warp_crop(frame, m_face[t], vc["face"]["size"])
        out["mouth_pretrained"][t] = (align.warp_crop(frame, m_avsr[t], pc["size"]) if pc["antialias"]
                                      else align.avsr_exact_crop(frame, avsr_steps[t], pc["size"], pc["reference_size"]))
        n = t + 1
    if n != T:
        raise ValueError(f"decoded {n} frames but the landmarks have {T}")
    feat = landmark_features(lm, sm, blend, ypr, cfg)
    out["landmarks"] = feat

    ap = inner_aperture(lm)
    trim = trim_window(ap, fps, speech_regions, cfg)
    occ = occluded_frames(feat, vc["occlusion"])
    mw = mouth_width_px(lm)
    q = cfg["quality"]
    s0, s1 = trim["start_frame"], trim["end_frame"]
    apt = ap[s0:s1][np.isfinite(ap[s0:s1])]
    quality = {"effective_mouth_px": round(float(np.nanmedian(mw)), 1), "frames": T, "frames_missing": int((~have).sum()),
               "frames_occluded": int(occ.sum()), "yaw_abs_max": round(float(np.nanmax(np.abs(ypr[:, 0]))), 1) if np.isfinite(ypr[:, 0]).any() else None,
               "pitch_median": round(float(np.nanmedian(ypr[:, 1])), 1) if np.isfinite(ypr[:, 1]).any() else None,
               "lip_motion": round(float(np.percentile(apt, 90) - np.percentile(apt, 10)), 3) if apt.size else None,
               "avsr_notes": avsr_notes[:5], "avsr_notes_count": len(avsr_notes)}
    reasons = []
    if quality["effective_mouth_px"] < q["min_mouth_px"]:
        reasons.append("low_res")
    if quality["yaw_abs_max"] is not None and quality["yaw_abs_max"] > q["max_yaw_deg"]:
        reasons.append("side_view")
    if quality["frames_missing"]:
        reasons.append("no_face" if quality["frames_missing"] == T else "face_gaps")
    if quality["frames_occluded"]:
        reasons.append("occluded")
    if probe_info.get("is_vfr"):
        reasons.append("vfr_resampled")
    if trim["trim_source"] == "full_fallback":
        reasons.append("no_lip_movement")
    if avsr_notes:
        reasons.append("pretrained_crop_clipped")
    quality["quality_reasons"] = reasons
    metadata = {"fps": fps, "frames": T, "display_size": [W, H], "start_s": start_s, "end_s": end_s, "trim": trim,
                "jitter_mouth_px": {k: round(v, 3) for k, v in jit.items()}, "smoothing": cfg["smoothing"]["method"],
                "mouth_pretrained_align": pc["align"], "landmark_features": landmark_feature_names(),
                "occluded_frames": np.where(occ)[0].tolist()}
    return out, metadata, quality
