"""Ramz demo API.

    GET  /api/health    mode (mock or model), limits the page should show
    GET  /api/phrases   the phrase list, read from data/metadata/phrases.csv
    POST /api/predict   multipart form field "video" -> the most probable Urdu phrase

Run from the repo root:
    uvicorn --app-dir src/demo/backend server:app --port 8000
If src/demo/frontend/dist exists (npm run build) the same server also serves the web page at "/".

Privacy: an uploaded clip lives in a temporary folder for the length of one request and is deleted
afterwards. Nothing is written to data/ and nothing is logged about the clip.
"""
from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from phrases import PhraseTable, load_phrase_table
from predictors import MockPredictor, ModelNotConnected, ModelPredictor, Predictor, RejectedClip

# Keep these equal to ingest.py (tests/test_demo_api.py checks it), so the demo accepts exactly the
# clips the dataset pipeline accepts.
MIN_DURATION_S = 0.5
MAX_DURATION_S = 10.0
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

DEFAULT_MAX_UPLOAD_MB = 100.0
MAX_PREVIEW_BYTES = 2 << 20
CHUNK = 1 << 20
FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


class ApiError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code, self.code, self.message = status_code, code, message


class PhraseOut(BaseModel):
    id: str
    urdu: str
    roman: str
    english: str
    word_count: int


class Counts(BaseModel):
    recorded_phrases: int
    grammar_phrases: int
    words_recorded: int
    words_grammar: int


class PhrasesOut(BaseModel):
    phrases: list[PhraseOut]
    counts: Counts


class Limits(BaseModel):
    min_duration_s: float
    max_duration_s: float
    max_upload_mb: float
    extensions: list[str]


class HealthOut(BaseModel):
    status: Literal["ok"]
    mode: str
    duration_check: bool
    limits: Limits


class PredictOut(BaseModel):
    status: Literal["ok"]
    mode: str
    phrase_id: str
    phrase_urdu: str
    phrase_roman: str
    phrase_english: str
    confidence: Optional[float]
    mouth_preview_url: Optional[str]  # data: URL of a short mp4 (what the model saw), or null
    processing_ms: int
    duration_s: Optional[float]


def parse_duration(value) -> Optional[float]:
    """ffprobe reports 'N/A' for browser-recorded webm, so unknown must stay unknown."""
    try:
        d = float(value)
    except (TypeError, ValueError):
        return None
    return d if d == d and d >= 0 else None  # drop NaN and negatives


def probe_video(path: Path) -> tuple[bool, Optional[float]]:
    """(is a readable video, duration in seconds or None). Without ffprobe, assume readable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return True, None
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_type:format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False, None
    if proc.returncode != 0:
        return False, None
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return False, None
    if not data.get("streams"):
        return False, None
    return True, parse_duration((data.get("format") or {}).get("duration"))


def _predictor_from_env(table: PhraseTable) -> Predictor:
    kind = os.environ.get("RAMZ_PREDICTOR", "mock").strip().lower()
    if kind == "model":
        return ModelPredictor(table)
    if kind == "mock":
        return MockPredictor(table)
    raise RuntimeError(f"RAMZ_PREDICTOR must be 'mock' or 'model', not {kind!r}")


def _preview_data_url(path: Optional[Path]) -> Optional[str]:
    if not path or not path.is_file() or path.stat().st_size > MAX_PREVIEW_BYTES:
        return None
    return "data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def create_app(
    predictor: Optional[Predictor] = None,
    phrases_csv: Optional[os.PathLike] = None,
    max_upload_mb: Optional[float] = None,
    frontend_dist: Optional[Path] = FRONTEND_DIST,
) -> FastAPI:
    table = load_phrase_table(phrases_csv)
    predictor = predictor or _predictor_from_env(table)
    max_mb = float(max_upload_mb if max_upload_mb is not None
                   else os.environ.get("RAMZ_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
    max_bytes = int(max_mb * 1024 * 1024)
    ext_list = ", ".join(e.lstrip(".") for e in sorted(VIDEO_EXT))

    app = FastAPI(title="Ramz demo API", version="0.1.0")

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status_code,
                            content={"status": "error", "code": exc.code, "message": exc.message})

    @app.exception_handler(RequestValidationError)
    async def _no_file(_: Request, exc: RequestValidationError):
        return JSONResponse(status_code=400, content={
            "status": "error", "code": "NO_FILE", "message": "Add a video file to read."})

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception):
        return JSONResponse(status_code=500, content={
            "status": "error", "code": "INTERNAL", "message": "Something went wrong on the server."})

    @app.get("/api/health", response_model=HealthOut)
    def health():
        return HealthOut(
            status="ok", mode=predictor.mode, duration_check=shutil.which("ffprobe") is not None,
            limits=Limits(min_duration_s=MIN_DURATION_S, max_duration_s=MAX_DURATION_S,
                          max_upload_mb=max_mb, extensions=sorted(VIDEO_EXT)))

    @app.get("/api/phrases", response_model=PhrasesOut)
    def phrases():
        return PhrasesOut(
            phrases=[PhraseOut(id=p.id, urdu=p.urdu, roman=p.roman, english=p.english,
                               word_count=p.word_count) for p in table.phrases],
            counts=Counts(recorded_phrases=len(table.phrases), grammar_phrases=table.grammar_phrases,
                          words_recorded=table.words_recorded, words_grammar=table.words_grammar))

    @app.post("/api/predict", response_model=PredictOut)
    def predict(video: UploadFile = File(...)):
        suffix = Path(video.filename or "").suffix.lower()
        if suffix not in VIDEO_EXT:
            raise ApiError(415, "UNSUPPORTED_TYPE",
                           f"This file type isn't supported. Use one of: {ext_list}.")

        with tempfile.TemporaryDirectory(prefix="ramz_") as tmp:
            work = Path(tmp)
            clip = work / f"clip{suffix}"  # never reuse the client's file name
            size = 0
            with clip.open("wb") as out:
                while chunk := video.file.read(CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ApiError(413, "TOO_LARGE",
                                       f"This file is larger than {max_mb:g} MB. "
                                       "Trim the clip to the phrase and try again.")
                    out.write(chunk)
            if size == 0:
                raise ApiError(422, "UNREADABLE", "The file is empty.")

            readable, duration = probe_video(clip)
            if not readable:
                raise ApiError(422, "UNREADABLE",
                               "This file can't be read as a video. Try exporting it again as mp4.")
            if duration is not None and duration < MIN_DURATION_S:
                raise ApiError(422, "TOO_SHORT",
                               f"The clip is {duration:.1f} seconds long. "
                               f"Ramz needs at least {MIN_DURATION_S:g} seconds.")
            if duration is not None and duration > MAX_DURATION_S:
                raise ApiError(422, "TOO_LONG",
                               f"The clip is {duration:.1f} seconds long. Ramz reads clips up to "
                               f"{MAX_DURATION_S:g} seconds. Trim it to the phrase.")

            started = time.perf_counter()
            try:
                result = predictor.predict(clip, work)
            except RejectedClip as e:
                raise ApiError(422, e.code, e.message)
            except ModelNotConnected as e:
                raise ApiError(501, "MODEL_NOT_CONNECTED", str(e))
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            preview = _preview_data_url(result.mouth_preview_path)  # read before the folder is deleted

        p = result.phrase
        return PredictOut(
            status="ok", mode=predictor.mode, phrase_id=p.id, phrase_urdu=p.urdu, phrase_roman=p.roman,
            phrase_english=p.english, confidence=result.confidence, mouth_preview_url=preview,
            processing_ms=elapsed_ms, duration_s=round(duration, 2) if duration is not None else None)

    # Registered last so it never shadows /api. html=True serves index.html at "/".
    if frontend_dist and Path(frontend_dist).is_dir():
        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="web")
    return app


app = create_app()
