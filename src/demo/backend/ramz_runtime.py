"""The real Ramz model for the demo: raw clip -> preprocessing -> the architecture the user picks -> phrase.

Two steps, matching the pipeline the team asked for:

    prepare(clip, work_dir)   preprocess the raw clip (the team's own preprocessing code), keep the result in memory
                              under a token, return a short mouth preview and the quality verdict
    read(token, arch)         read that clip with A, B or C and return the top-3 phrases

The clip itself is never kept: only the mouth crop and the lip features (arrays in memory) live for a few
minutes (TTL) so that the person can try A, then B, then C on the same clip. Nothing is written to disk
except the preview video, which sits in the request's temporary folder and is deleted with it.

Setup (environment variables, see run_demo.bat):
    RAMZ_CODE_DIR   folder with ramz_infer.py, preprocess_adapter.py, ... (the "code" folder)
    RAMZ_MODELS     folder written by train_final.py (A.joblib, B.pt, C_tcn.pt, labels.json, meta.json)
    RAMZ_AUTOAVSR   auto_avsr folder        RAMZ_CKPT   vsr_*.pth checkpoint
    RAMZ_REPO_ROOT  ramz-urdu-vsr folder (default: this repository)
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from phrases import Phrase, PhraseTable
from predictors import RejectedClip

ARCH_IDS = ("A", "B", "C")

# preprocess_adapter reasons -> (API error code, message the page shows)
_PROBLEMS = {
    "no_face": ("NO_FACE", "No face was found in the clip."),
    "side_view": ("LOW_QUALITY", "The face is turned away. Ramz needs a front-facing speaker."),
    "low_res": ("LOW_QUALITY", "The mouth is too small in the picture. Move closer to the camera."),
    "no_lip_movement": ("LOW_QUALITY", "No lip movement was found. Say one phrase clearly while facing the camera."),
}


class SessionExpired(Exception):
    """Unknown or expired token: the page must send the clip again."""


@dataclass
class Prepared:
    token: str
    n_frames: int                 # mouth frames kept after trimming
    n_frames_in: int              # frames of the raw clip
    quality: str                  # "pass" or "warning: ..."
    warnings: list
    preview_path: Optional[Path]  # mp4 of the mouth crop the models see
    seconds: float


@dataclass
class Ranked:
    rank: int
    phrase: Phrase
    score: float
    score_kind: str               # "confidence" (B, C: 0..1) or "margin" (A: SVM distance, not a probability)


@dataclass
class Reading:
    arch: str
    arch_name: str
    ranked: list
    seconds: float


@dataclass
class _Session:
    roi: object
    lmk: object
    feats: object = None
    t: float = field(default_factory=time.time)


def _preview_mp4(roi, out: Path) -> Optional[Path]:
    """roi (T,96,96) uint8 gray -> small H.264 mp4 the browser can play. None if ffmpeg is unavailable."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or len(roi) == 0:
        return None
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{roi.shape[2]}x{roi.shape[1]}",
           "-r", "25", "-i", "-", "-vf", "scale=288:288:flags=lanczos", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    try:
        subprocess.run(cmd, input=roi.tobytes(), capture_output=True, timeout=60, check=True)
    except (subprocess.SubprocessError, OSError):
        return None
    return out if out.is_file() else None


class RamzPipeline:
    mode = "model"
    architectures = [("A", "Frozen Auto-AVSR encoder + pooled SVM"),
                     ("B", "Frozen Auto-AVSR encoder + BiGRU head"),
                     ("C", "Lip landmarks + temporal conv net")]

    def __init__(self, table: PhraseTable, *, predictor, preprocess_fn: Callable, ttl_s: float = 300,
                 max_sessions: int = 6, default_arch: str = "B"):
        self.table = table
        self.p = predictor                      # ramz_infer.Predictor
        self.preprocess = preprocess_fn         # path -> PreprocessResult
        self.ttl_s, self.max_sessions, self.default_arch = ttl_s, max_sessions, default_arch
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()           # one clip at a time: mediapipe and the GPU model are not shared safely
        self._check_labels()

    @property
    def label_ids(self) -> set:
        """Ids of the phrases the trained models can output (P01..P30)."""
        return {lab["id"] for lab in self.p.labels.values()}

    # ---------------------------------------------------------------- start-up helpers
    def _check_labels(self):
        """The model's own label list is the truth. Warn if the demo's phrase table disagrees with it."""
        bad = []
        for cid, lab in sorted(self.p.labels.items()):
            row = self.table.by_id(lab["id"])
            if row is None or row.roman.lower() != lab["roman"].lower():
                bad.append(f"{lab['id']}: model '{lab['roman']}' vs table '{row.roman if row else 'missing'}'")
        if bad:
            print("WARNING: the demo phrase table does not match the trained model for:", "; ".join(bad),
                  "(answers use the model's own labels)", file=sys.stderr)

    def warm_up(self):
        """Load the encoder now so the first real clip is not slow."""
        import numpy as np
        try:
            self.p.features(np.zeros((30, 96, 96), np.uint8))
        except Exception as e:                  # noqa: BLE001
            print(f"WARNING: encoder warm-up failed ({type(e).__name__}: {e}); it will load on first use", file=sys.stderr)

    # ---------------------------------------------------------------- sessions
    def _purge(self):
        now = time.time()
        for k in [k for k, s in self._sessions.items() if now - s.t > self.ttl_s]:
            del self._sessions[k]
        while len(self._sessions) > self.max_sessions:
            del self._sessions[min(self._sessions, key=lambda k: self._sessions[k].t)]

    def discard(self, token: str):
        with self._lock:
            self._sessions.pop(token, None)

    # ---------------------------------------------------------------- step 1: preprocess
    def prepare(self, clip: Path, work_dir: Path) -> Prepared:
        t0 = time.perf_counter()
        with self._lock:
            r = self.preprocess(str(clip))
            if r.quality.startswith("fail"):
                raise _rejection(r.quality)
            warns = [w.strip() for w in r.quality.split(":", 1)[1].split(",")] if r.quality.startswith("warning") else []
            token = secrets.token_urlsafe(16)
            self._purge()
            self._sessions[token] = _Session(roi=r.roi, lmk=r.lmk)
            preview = _preview_mp4(r.roi, work_dir / "mouth.mp4")
        return Prepared(token=token, n_frames=len(r.roi), n_frames_in=r.n_frames_in, quality="warning" if warns else "pass",
                        warnings=warns, preview_path=preview, seconds=time.perf_counter() - t0)

    # ---------------------------------------------------------------- step 2: read with A, B or C
    def read(self, token: str, arch: str) -> Reading:
        if arch not in ARCH_IDS:
            raise ValueError(f"arch must be one of {ARCH_IDS}")
        t0 = time.perf_counter()
        with self._lock:
            self._purge()
            s = self._sessions.get(token)
            if s is None:
                raise SessionExpired()
            s.t = time.time()
            if arch in ("A", "B") and s.feats is None:
                s.feats = self.p.features(s.roi)
            res = self.p.predict(arch, feats=s.feats, lmk=s.lmk, topk=3)
        ranked = [Ranked(rank=r["rank"], phrase=Phrase(r["id"], r["urdu"], r["roman"], r["english"],
                                                        len(r["roman"].split())),
                         score=r["score"], score_kind=r["score_kind"]) for r in res]
        return Reading(arch=arch, arch_name=dict(self.architectures)[arch], ranked=ranked,
                       seconds=time.perf_counter() - t0)


def _rejection(quality: str) -> RejectedClip:
    reasons = [x.strip() for x in quality.split(":", 1)[1].split(",")]
    for key, (code, msg) in _PROBLEMS.items():
        if key in reasons:
            return RejectedClip(code, msg)
    for x in reasons:
        if x.startswith("too_short"):
            return RejectedClip("TOO_SHORT", "The speech in the clip is too short. Say the whole phrase once.")
        if x.startswith("too_long"):
            return RejectedClip("TOO_LONG", "The clip holds more than one phrase. Say one phrase and trim the clip.")
    return RejectedClip("LOW_QUALITY", "The clip did not pass the quality checks.")


def from_env(table: PhraseTable) -> RamzPipeline:
    """Build the real pipeline from environment variables (see the module docstring)."""
    need = {k: os.environ.get(k) for k in ("RAMZ_CODE_DIR", "RAMZ_MODELS", "RAMZ_AUTOAVSR", "RAMZ_CKPT")}
    missing = [k for k, v in need.items() if not v]
    if missing:
        raise RuntimeError("RAMZ_PREDICTOR=model needs these environment variables: " + ", ".join(missing)
                           + ". Start the server with run_demo.bat.")
    code = need["RAMZ_CODE_DIR"]
    if code not in sys.path:
        sys.path.insert(0, code)
    repo_root = os.environ.get("RAMZ_REPO_ROOT") or str(Path(__file__).resolve().parents[3])
    from preprocess_adapter import preprocess_raw_clip      # noqa: E402  (lives in RAMZ_CODE_DIR)
    from ramz_infer import Predictor                        # noqa: E402
    pred = Predictor(need["RAMZ_MODELS"], repo=need["RAMZ_AUTOAVSR"], ckpt=need["RAMZ_CKPT"])
    pipe = RamzPipeline(table, predictor=pred,
                        preprocess_fn=lambda path: preprocess_raw_clip(path, repo_root=repo_root),
                        default_arch=os.environ.get("RAMZ_DEFAULT_ARCH", "B").upper())
    pipe.warm_up()
    return pipe
