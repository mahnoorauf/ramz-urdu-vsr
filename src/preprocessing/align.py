"""Stage 5 geometry: similarity transforms, temporal smoothing, anti-aliased crops, and an exact re-implementation of the
auto-AVSR mouth crop (Ma et al., ICASSP 2023; github.com/mpc001/auto_avsr, Apache 2.0, preparation/detectors/*/video_process.py).

Pure functions on numpy arrays (no video I/O), so every step is unit-tested.

Two alignments:
- OUR views (mouth, face, landmarks): least-squares similarity from rigid points (eye corners, nose root, nose tip) to the
  template in configs/pipeline.yaml `alignment.template`; the transform parameters are smoothed over time (Savitzky-Golay
  or One-Euro); the crop is a fixed window in template coordinates, so lip and jaw motion are kept.
- auto-AVSR (`mouth_pretrained`): their steps exactly (interpolation, +/-6 frame landmark average re-centred on the current
  frame, LMEDS similarity of the stable points to the 68-point mean face in a 256 x 256 frame, 96 x 96 patch around the
  mouth centre with their rounding). Our only change: an area-averaged shrink before the warp (no aliasing; D030).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

# MediaPipe 478-point mesh -> the 68-point (iBUG / FAN) layout used by auto-AVSR's RetinaFace path. Semantic matches
# (same anatomical point), checked on the 2026-11 data: after alignment to the mean face the stable points lie 0.4-4.4 px
# from the reference in its 256 px frame (D030). 27-29 lie on the nose bridge from the root (mesh 6) to the tip (mesh 1),
# evenly spaced as in the 68-point scheme.
MP_TO_68 = {30: 1, 33: 2, 36: 33, 39: 133, 42: 362, 45: 263,
            48: 61, 49: 40, 50: 37, 51: 0, 52: 267, 53: 270, 54: 291, 55: 321, 56: 314, 57: 17, 58: 84, 59: 91,
            60: 78, 61: 82, 62: 13, 63: 312, 64: 308, 65: 317, 66: 14, 67: 87}
NOSE_ROOT, NOSE_TIP = 6, 1
# The other 68-point positions (jaw line, eyebrows, eyelids, nostrils) are samples ALONG a contour, not anatomical points:
# each is the nearest vertex of the same MediaPipe contour after semantic alignment to the mean face (median of 2,391
# frames, 0.8-8.1 px in the 256 px frame), frozen here. They only enter auto-AVSR's re-centring (the mean of all 68
# points), never the alignment or the crop. Neighbouring eyebrow / nostril points can share a vertex (MediaPipe samples
# those contours more sparsely).
MP_TO_68_CONTOUR = {0: 127, 1: 234, 2: 93, 3: 132, 4: 172, 5: 136, 6: 149, 7: 176, 8: 152, 9: 400, 10: 378, 11: 365, 12: 397,
                    13: 361, 14: 323, 15: 454, 16: 356, 17: 53, 18: 105, 19: 66, 20: 66, 21: 107, 22: 336, 23: 296, 24: 296,
                    25: 334, 26: 293, 31: 97, 32: 97, 34: 326, 35: 326, 37: 159, 38: 158, 40: 153, 41: 145, 43: 385, 44: 386,
                    46: 374, 47: 380}


def to68(lm: np.ndarray) -> np.ndarray:
    """[T,478,>=2] MediaPipe points -> [T,68,2] in the 68-point layout (semantic points + contour samples)."""
    lm = np.asarray(lm, dtype=np.float64)[..., :2]
    out = np.full(lm.shape[:-2] + (68, 2), np.nan)
    for k, v in {**MP_TO_68_CONTOUR, **MP_TO_68}.items():
        out[..., k, :] = lm[..., v, :]
    root, tip = lm[..., NOSE_ROOT, :], lm[..., NOSE_TIP, :]
    for i, k in enumerate((27, 28, 29)):
        out[..., k, :] = root + (tip - root) * i / 3
    return out


# ----------------------------------------------------------------------------- similarity transforms
def fit_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares similarity (Umeyama, no reflection) mapping src -> dst. Returns (scale, angle_rad, tx, ty) with
    dst ~= scale * R(angle) @ src + t."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    cov = b.T @ a / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[1, 1] = -1
    r = u @ s @ vt
    scale = float(np.trace(np.diag(d) @ s) / (a ** 2).sum(1).mean())
    t = md - scale * r @ ms
    return scale, float(math.atan2(r[1, 0], r[0, 0])), float(t[0]), float(t[1])


def params_to_matrix(scale: float, angle: float, tx: float, ty: float) -> np.ndarray:
    """3x3 homogeneous matrix of a similarity."""
    c, s = math.cos(angle) * scale, math.sin(angle) * scale
    return np.array([[c, -s, tx], [s, c, ty], [0.0, 0.0, 1.0]])


def apply(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 2x3 or 3x3 affine matrix to [..., 2] points."""
    m = np.asarray(m, float)
    return pts @ m[:2, :2].T + m[:2, 2]


def image_params(lm: np.ndarray, template: dict) -> np.ndarray:
    """Per frame (scale px per template unit, angle, tx, ty) of the similarity template -> image, from the template's
    rigid points. [T,4]; NaN rows where landmarks are missing."""
    ids = list(template)
    tpl = np.array([template[i] for i in ids], float)
    out = np.full((len(lm), 4), np.nan)
    for t, p in enumerate(lm):
        q = p[ids, :2]
        if np.isfinite(q).all():
            out[t] = fit_similarity(tpl, q)
    return out


# ----------------------------------------------------------------------------- smoothing
def _fill_nan(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    idx = np.arange(len(x))
    for j in range(x.shape[1]):
        ok = np.isfinite(x[:, j])
        if ok.any() and not ok.all():
            x[~ok, j] = np.interp(idx[~ok], idx[ok], x[ok, j])
    return x


def one_euro(x: np.ndarray, fps: float, min_cutoff: float, beta: float, d_cutoff: float) -> np.ndarray:
    """One-Euro filter (Casiez et al., CHI 2012) along axis 0, each column separately."""
    x = np.asarray(x, float)
    out = np.empty_like(x)
    te = 1.0 / fps

    def alpha(cutoff):
        r = 2 * math.pi * cutoff * te
        return r / (r + 1)
    prev, dprev = x[0].copy(), np.zeros(x.shape[1])
    out[0] = prev
    for t in range(1, len(x)):
        dx = (x[t] - prev) / te
        ad = alpha(d_cutoff)
        dhat = ad * dx + (1 - ad) * dprev
        cutoff = min_cutoff + beta * np.abs(dhat)
        a = np.array([alpha(c) for c in cutoff])
        prev = a * x[t] + (1 - a) * prev
        dprev = dhat
        out[t] = prev
    return out


def smooth_params(params: np.ndarray, scfg: dict, fps: float, method: Optional[str] = None) -> np.ndarray:
    """Smooth (scale, angle, tx, ty) over time: log scale and unwrapped angle, so the filter is linear in what it smooths.
    Missing frames are interpolated first."""
    method = method or scfg["method"]
    p = _fill_nan(np.asarray(params, float))
    if len(p) == 0 or not np.isfinite(p).all() or method == "none":
        return p
    z = np.column_stack([np.log(p[:, 0]), np.unwrap(p[:, 1]), p[:, 2], p[:, 3]])
    if method == "savgol":
        from scipy.signal import savgol_filter
        w = min(int(scfg["savgol_window"]), len(z) if len(z) % 2 else len(z) - 1)
        if w > scfg["savgol_poly"]:
            z = savgol_filter(z, w, int(scfg["savgol_poly"]), axis=0, mode="interp")
    elif method == "one_euro":
        oe = scfg["one_euro"]
        z = one_euro(z, fps, oe["min_cutoff"], oe["beta"], oe["d_cutoff"])
    else:
        raise ValueError(f"unknown smoothing method {method!r}")
    return np.column_stack([np.exp(z[:, 0]), z[:, 1], z[:, 2], z[:, 3]])


def crop_matrix(params: np.ndarray, center: tuple[float, float], side: float, size: int) -> np.ndarray:
    """2x3 matrix image -> output crop of `size` px covering a square of `side` template units at `center`."""
    img_from_tpl = params_to_matrix(*params)
    k = size / side
    out_from_tpl = np.array([[k, 0, size / 2 - k * center[0]], [0, k, size / 2 - k * center[1]], [0, 0, 1.0]])
    return (out_from_tpl @ np.linalg.inv(img_from_tpl))[:2]


def jitter(centers: np.ndarray) -> float:
    """Median frame-to-frame movement of a crop centre (same units as the input)."""
    c = np.asarray(centers, float)
    if len(c) < 2:
        return 0.0
    d = np.linalg.norm(np.diff(c, axis=0), axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if d.size else 0.0


def noise(centers: np.ndarray) -> float:
    """Median size of the second difference of a crop-centre track: high-frequency noise, insensitive to smooth real
    head motion (D031)."""
    c = np.asarray(centers, float)
    if len(c) < 3:
        return 0.0
    d = np.linalg.norm(np.diff(c, 2, axis=0), axis=1)
    d = d[np.isfinite(d)]
    return float(np.median(d)) if d.size else 0.0


# ----------------------------------------------------------------------------- warping
def warp_crop(frame: np.ndarray, m: np.ndarray, size: int, antialias: bool = True) -> np.ndarray:
    """Crop `size` x `size` from `frame` with the 2x3 matrix m (image -> output). antialias=True: when the crop shrinks
    the image, the needed region is first shrunk with area averaging (no aliasing), then warped bilinearly; when it
    enlarges, bicubic. antialias=False: one bilinear warpAffine straight from the frame, exactly as auto-AVSR samples
    its 256 x 256 frame (same sampling positions). Outside the frame: black (auto-AVSR's BORDER_CONSTANT 0)."""
    import cv2
    m = np.asarray(m, float)[:2]
    if not antialias:
        return cv2.warpAffine(frame, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    k = math.sqrt(abs(np.linalg.det(m[:, :2])))          # output px per image px
    if k >= 1:
        return cv2.warpAffine(frame, m, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inv = cv2.invertAffineTransform(m)
    corners = apply(inv, np.array([[0, 0], [size, 0], [0, size], [size, size]], float))
    pad = 2.0 / k
    H, W = frame.shape[:2]
    x0, y0 = int(max(0, math.floor(corners[:, 0].min() - pad))), int(max(0, math.floor(corners[:, 1].min() - pad)))
    x1, y1 = int(min(W, math.ceil(corners[:, 0].max() + pad))), int(min(H, math.ceil(corners[:, 1].max() + pad)))
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size, size) + frame.shape[2:], frame.dtype)
    region = frame[y0:y1, x0:x1]
    nw, nh = max(1, int(round(region.shape[1] * k))), max(1, int(round(region.shape[0] * k)))
    small = cv2.resize(region, (nw, nh), interpolation=cv2.INTER_AREA)
    sx, sy = region.shape[1] / nw, region.shape[0] / nh   # image px per small px
    img_from_small = np.array([[sx, 0, x0 + 0.5 * sx - 0.5], [0, sy, y0 + 0.5 * sy - 0.5], [0, 0, 1.0]])
    m2 = (np.vstack([m, [0, 0, 1]]) @ img_from_small)[:2]
    return cv2.warpAffine(small, m2, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ----------------------------------------------------------------------------- auto-AVSR replica
def avsr_interpolate(lm: np.ndarray) -> Optional[np.ndarray]:
    """Their `interpolate_landmarks`: linear interpolation between valid frames; leading / trailing gaps copy the
    nearest valid frame. None when no frame is valid. lm: [T,K,2] with NaN rows for missing frames."""
    lm = np.asarray(lm, float).copy()
    valid = [i for i in range(len(lm)) if np.isfinite(lm[i]).all()]
    if not valid:
        return None
    for a, b in zip(valid[:-1], valid[1:]):
        for i in range(a + 1, b):
            lm[i] = lm[a] + (lm[b] - lm[a]) * (i - a) / (b - a)
    lm[:valid[0]] = lm[valid[0]]
    lm[valid[-1] + 1:] = lm[valid[-1]]
    return lm


def avsr_smooth(lm: np.ndarray, window_margin: int) -> np.ndarray:
    """Their per-frame smoothing in `crop_patch`: mean over +/- window_margin // 2 frames (shrinking at the ends),
    shifted so its centroid equals the current frame's centroid."""
    T = len(lm)
    out = np.empty_like(lm, dtype=float)
    for i in range(T):
        w = min(window_margin // 2, i, T - 1 - i)
        s = np.mean([lm[x] for x in range(i - w, i + w + 1)], axis=0)
        s = s + (lm[i].mean(axis=0) - s.mean(axis=0))
        out[i] = s
    return out


def avsr_reference_points(reference: np.ndarray, align: str) -> np.ndarray:
    """Reference points for each alignment: the 68-point mean face, or (blazeface4) its means of right eye, left eye,
    nose and mouth, as in their MediaPipe video_process."""
    if align == "fan68":
        return reference
    if align == "blazeface4":
        return np.stack([reference[36:42].mean(0), reference[42:48].mean(0), reference[31:36].mean(0), reference[48:68].mean(0)])
    raise ValueError(f"unknown alignment {align!r}")


def avsr_matrices(lm: np.ndarray, reference: np.ndarray, pcfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per frame 2x3 matrix image -> 96 x 96 output, as auto-AVSR builds it: smoothed landmarks, LMEDS partial affine of
    the stable points to the reference (256 frame), patch box around the transformed mouth centre with their rounding.
    lm: [T,K,2] already in their layout (68 points, or the 4 BlazeFace key points). Returns (matrices [T,2,3], box
    sizes [T,2], notes)."""
    import cv2
    align = pcfg["align"]
    ref = avsr_reference_points(reference, align)
    if align == "fan68":
        stable, lo, hi = list(pcfg["stable_points"]), pcfg["mouth_points"][0], pcfg["mouth_points"][1]
    else:
        stable, lo, hi = [0, 1, 2, 3], 3, 4
    full = avsr_interpolate(lm)
    if full is None:
        raise ValueError("no frame with landmarks")
    sm = avsr_smooth(full, int(pcfg["window_margin"]))
    half = pcfg["size"] // 2
    S, thr = pcfg["reference_size"], pcfg["cut_threshold"]
    mats, boxes, notes, steps = [], [], [], []
    for i, p in enumerate(sm):
        m, _ = cv2.estimateAffinePartial2D(np.vstack([p[x] for x in stable]).astype(np.float64),
                                          np.vstack([ref[x] for x in stable]).astype(np.float64), method=cv2.LMEDS)
        if m is None:
            raise ValueError(f"frame {i}: no similarity transform")
        tl = p @ m[:, :2].T + m[:, 2]
        cx, cy = np.mean(tl[lo:hi], axis=0)
        if abs(cy - S / 2) > half + thr or abs(cx - S / 2) > half + thr:
            notes.append(f"frame {i}: mouth centre too far from the frame centre (auto-AVSR would refuse)")
        y0 = int(round(np.clip(cy - half, 0, S)))
        y1 = int(round(np.clip(cy + half, 0, S)))
        x0 = int(round(np.clip(cx - half, 0, S)))
        x1 = int(round(np.clip(cx + half, 0, S)))
        if (y1 - y0, x1 - x0) != (2 * half, 2 * half):
            notes.append(f"frame {i}: patch clipped to {x1 - x0} x {y1 - y0} at the 256 frame border")
        mats.append(np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ np.vstack([m, [0, 0, 1]]))
        boxes.append((y1 - y0, x1 - x0))
        steps.append((m, x0, y0, x1, y1))
    avsr_matrices.steps = steps          # their two steps per frame (matrix into the 256 frame, patch box), for avsr_exact_crop
    return np.array(mats)[:, :2], np.array(boxes), notes


def avsr_exact_crop(frame: np.ndarray, step: tuple, size: int, ref_size: int) -> np.ndarray:
    """auto-AVSR literally: warpAffine the frame into ref_size x ref_size (bilinear, black border), slice the patch box;
    a patch clipped at the frame border is padded with black to size x size."""
    import cv2
    m, x0, y0, x1, y1 = step
    patch = cv2.warpAffine(frame, m, (ref_size, ref_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[y0:y1, x0:x1]
    out = np.zeros((size, size) + frame.shape[2:], frame.dtype)
    out[:patch.shape[0], :patch.shape[1]] = patch[:size, :size]
    return out


def avsr_load_transform(video: np.ndarray, lcfg: dict) -> np.ndarray:
    """Their test-time video transform on our stored uint8 RGB crops [T,H,W,3]: /255, centre crop, grayscale
    (torchvision weights 0.2989, 0.587, 0.114), normalise. Returns float32 [T,1,crop,crop]. For checks; the
    dataset (Stage 8) applies it with torch."""
    v = np.asarray(video, np.float32) / 255.0
    c = int(lcfg["crop"])
    H, W = v.shape[1:3]
    top, left = int(round((H - c) / 2.0)), int(round((W - c) / 2.0))
    v = v[:, top:top + c, left:left + c]
    if lcfg.get("gray", True):
        v = (v[..., 0] * 0.2989 + v[..., 1] * 0.587 + v[..., 2] * 0.114)[..., None]
    v = (v - lcfg["mean"]) / lcfg["std"]
    return np.transpose(v, (0, 3, 1, 2)).astype(np.float32)
