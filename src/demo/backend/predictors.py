"""Predictors: the one place where "a clip goes in, a phrase comes out".

The web server only knows the Predictor interface below. Today the demo runs with MockPredictor so
the whole front end can be built and rehearsed before the model exists. When the model is ready,
fill in ModelPredictor.predict (see the steps in its docstring) and start the server with
RAMZ_PREDICTOR=model. Nothing in the server or the front end has to change.

MockPredictor does NOT read lips. It picks a phrase from the clip's file contents so that the same
file always gives the same sample. Every response it produces says mode="mock", and the front end
shows a banner and a "Sample result" tag. Never present a mock result as a recognition result.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

from phrases import Phrase, PhraseTable


class RejectedClip(Exception):
    """The clip was read but cannot be used (no face, too dark, ...). Maps to HTTP 422."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class ModelNotConnected(Exception):
    """The real model is selected but not wired in yet. Maps to HTTP 501."""


@dataclass
class Prediction:
    phrase: Phrase
    confidence: Optional[float] = None       # 0..1, or None when the predictor has no score
    mouth_preview_path: Optional[Path] = None  # optional short mp4 of the mouth crop the model saw


class Predictor(Protocol):
    mode: str  # "mock" or "model"

    def predict(self, clip: Path, work_dir: Path) -> Prediction:
        """clip: the uploaded video. work_dir: a scratch folder that is deleted after the request."""
        ...


# ----------------------------------------------------------------------------- preprocessing rejections
# ingest.process() returns reasons such as "NO_FACE;BLURRY". They map to the API error codes below.
# Highest priority first: the user sees the one most useful thing to fix.
_REJECTIONS = [
    ("UNDECODABLE", "UNREADABLE", "This file can't be read as a video. Try exporting it again as mp4."),
    ("NO_FACE", "NO_FACE", "No face was found in the clip."),
    ("LOW_LANDMARK_COVERAGE", "NO_FACE", "The face was lost in too many frames."),
    ("MULTIPLE_FACES", "MULTIPLE_FACES", "More than one face was found. Ramz reads one speaker at a time."),
    ("MOUTH_OUTSIDE_FRAME", "MOUTH_OUT_OF_FRAME", "The mouth leaves the frame during the clip."),
    ("BRIGHTNESS", "LOW_QUALITY", "The mouth area is too dark or too bright."),
    ("BLURRY", "LOW_QUALITY", "The mouth area is too blurry."),
    ("DURATION", "UNREADABLE", "The clip length is outside the range Ramz can read."),
]


def rejection_from_reasons(reasons: str) -> Optional[RejectedClip]:
    """Turn ingest.py's semicolon-separated reasons into a RejectedClip (None when there are none)."""
    found = {r.strip() for r in (reasons or "").split(";") if r.strip()}
    for reason, code, message in _REJECTIONS:
        if reason in found:
            return RejectedClip(code, message)
    if found:
        return RejectedClip("LOW_QUALITY", "The clip did not pass the quality checks.")
    return None


# ----------------------------------------------------------------------------- predictors
class MockPredictor:
    """Sample answers for building and rehearsing the interface. Not a recognition result."""

    mode = "mock"

    def __init__(self, table: PhraseTable):
        if not table.phrases:
            raise ValueError("The phrase table has no recorded phrases to sample from.")
        self._phrases = table.phrases

    def predict(self, clip: Path, work_dir: Path) -> Prediction:
        digest = hashlib.sha256(clip.read_bytes()).digest()
        phrase = self._phrases[int.from_bytes(digest[:4], "big") % len(self._phrases)]
        confidence = round(0.55 + 0.40 * int.from_bytes(digest[4:6], "big") / 65535, 2)
        return Prediction(phrase=phrase, confidence=confidence)


class ModelPredictor:
    """The real model (ramz_runtime.RamzPipeline): raw clip -> preprocessing -> A, B or C -> phrase.

    /api/predict reads the clip in one call with the default architecture (RAMZ_DEFAULT_ARCH, B unless set).
    The page's two-step flow (/api/prepare, then /api/read with the chosen architecture) uses the same object.
    """

    mode = "model"

    def __init__(self, table: PhraseTable, pipeline=None):
        # Without a pipeline and without RAMZ_CODE_DIR the model is simply "not connected": every request then
        # answers MODEL_NOT_CONNECTED (501). With RAMZ_CODE_DIR set, the real pipeline is built from the environment.
        if pipeline is None and os.environ.get("RAMZ_CODE_DIR"):
            import ramz_runtime
            pipeline = ramz_runtime.from_env(table)
        self.pipeline = pipeline

    def predict(self, clip: Path, work_dir: Path) -> Prediction:
        if self.pipeline is None:
            raise ModelNotConnected(
                "The Ramz model is not connected to the demo yet. "
                "Start the server without RAMZ_PREDICTOR=model to use sample results, "
                "or start it with experiments/end_to_end/run_demo.bat to use the real model."
            )
        prep = self.pipeline.prepare(clip, work_dir)
        try:
            reading = self.pipeline.read(prep.token, self.pipeline.default_arch)
        finally:
            self.pipeline.discard(prep.token)
        top = reading.ranked[0]
        conf = top.score if top.score_kind == "confidence" else None   # an SVM margin is not a probability
        return Prediction(phrase=top.phrase, confidence=conf, mouth_preview_path=prep.preview_path)
