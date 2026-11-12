import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "demo" / "backend"))
sys.path.insert(0, str(ROOT / "src" / "decoding"))

from fastapi.testclient import TestClient  # noqa: E402

import grammar  # noqa: E402
import server  # noqa: E402
from phrases import load_phrase_table  # noqa: E402
from predictors import (MockPredictor, ModelPredictor, Prediction,  # noqa: E402
                        rejection_from_reasons)

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg/ffprobe not installed")


def make_clip(path, seconds, fps=25):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    f"testsrc=duration={seconds}:size=160x120:rate={fps}", "-pix_fmt", "yuv420p",
                    str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def table():
    return load_phrase_table()


@pytest.fixture()
def client(table):
    return TestClient(server.create_app(predictor=MockPredictor(table), frontend_dist=None))


def post(client, path, name=None):
    path = Path(path)
    with path.open("rb") as f:
        return client.post("/api/predict", files={"video": (name or path.name, f, "video/mp4")})


# ----------------------------------------------------------------------------- phrases and health
def test_phrase_counts_come_from_the_grammar_and_the_csv(client):
    body = client.get("/api/phrases").json()
    counts = body["counts"]
    assert counts["grammar_phrases"] == len(grammar.all_phrases())
    assert counts["words_grammar"] == len(grammar.vocabulary())
    assert counts["recorded_phrases"] == len(body["phrases"]) > 0
    assert all(p["urdu"] and p["roman"] and p["id"] for p in body["phrases"])


def test_every_recorded_phrase_is_allowed_by_the_grammar(table):
    permitted = {p for _, p in grammar.all_phrases()}
    assert {p.roman for p in table.phrases} <= permitted


def test_health_reports_mode_and_limits(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["mode"] == "mock"
    assert body["limits"]["min_duration_s"] == server.MIN_DURATION_S
    assert ".mp4" in body["limits"]["extensions"]


def test_limits_match_the_preprocessing_pipeline():
    pytest.importorskip("numpy")
    sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
    import ingest
    assert (server.MIN_DURATION_S, server.MAX_DURATION_S) == tuple(ingest.CONFIG["duration"])
    assert server.VIDEO_EXT == ingest.VIDEO_EXT


# ----------------------------------------------------------------------------- predict: happy path
@needs_ffmpeg
def test_predict_returns_a_phrase_from_the_list_and_says_it_is_a_mock(client, tmp_path):
    clip = make_clip(tmp_path / "a.mp4", 2)
    r = post(client, clip)
    assert r.status_code == 200
    body = r.json()
    ids = {p["id"] for p in client.get("/api/phrases").json()["phrases"]}
    assert body["status"] == "ok" and body["mode"] == "mock"
    assert body["phrase_id"] in ids and body["phrase_urdu"] and body["phrase_roman"]
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["duration_s"] == pytest.approx(2.0, abs=0.2)
    assert body["mouth_preview_url"] is None


@needs_ffmpeg
def test_mock_gives_the_same_sample_for_the_same_file(client, tmp_path):
    clip = make_clip(tmp_path / "a.mp4", 1)
    assert post(client, clip).json()["phrase_id"] == post(client, clip).json()["phrase_id"]


@needs_ffmpeg
def test_mouth_preview_is_returned_as_a_data_url(table, tmp_path):
    preview = tmp_path / "mouth.mp4"
    make_clip(preview, 1)

    class WithPreview:
        mode = "model"

        def predict(self, clip, work_dir):
            return Prediction(phrase=table.phrases[0], confidence=0.9, mouth_preview_path=preview)

    c = TestClient(server.create_app(predictor=WithPreview(), frontend_dist=None))
    body = post(c, make_clip(tmp_path / "in.mp4", 1)).json()
    assert body["mouth_preview_url"].startswith("data:video/mp4;base64,")


# ----------------------------------------------------------------------------- predict: rejections
def test_missing_file_is_a_plain_error(client):
    r = client.post("/api/predict")
    assert r.status_code == 400
    assert r.json() == {"status": "error", "code": "NO_FILE", "message": "Add a video file to read."}


def test_unsupported_type(client, tmp_path):
    f = tmp_path / "notes.txt"
    f.write_text("hello")
    r = post(client, f)
    assert r.status_code == 415 and r.json()["code"] == "UNSUPPORTED_TYPE"


def test_empty_file(client, tmp_path):
    f = tmp_path / "empty.mp4"
    f.write_bytes(b"")
    r = post(client, f)
    assert r.status_code == 422 and r.json()["code"] == "UNREADABLE"


@needs_ffmpeg
def test_text_renamed_to_mp4_is_unreadable(client, tmp_path):
    f = tmp_path / "fake.mp4"
    f.write_text("this is not a video")
    r = post(client, f)
    assert r.status_code == 422 and r.json()["code"] == "UNREADABLE"


@needs_ffmpeg
def test_too_long_and_too_short(client, tmp_path):
    long_r = post(client, make_clip(tmp_path / "long.mp4", 12))
    assert long_r.status_code == 422 and long_r.json()["code"] == "TOO_LONG"
    short_r = post(client, make_clip(tmp_path / "short.mp4", 0.2))
    assert short_r.status_code == 422 and short_r.json()["code"] == "TOO_SHORT"


@needs_ffmpeg
def test_too_large(table, tmp_path):
    c = TestClient(server.create_app(predictor=MockPredictor(table), max_upload_mb=0.001,
                                     frontend_dist=None))
    r = post(c, make_clip(tmp_path / "a.mp4", 2))
    assert r.status_code == 413 and r.json()["code"] == "TOO_LARGE"


def test_model_not_connected_is_a_501(table, tmp_path):
    c = TestClient(server.create_app(predictor=ModelPredictor(table), frontend_dist=None))
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 100)
    r = c.post("/api/predict", files={"video": ("a.mp4", f.read_bytes(), "video/mp4")})
    # Without ffprobe the bytes pass the readable check; with it they fail earlier. Both are fine.
    assert r.status_code in (422, 501)
    if r.status_code == 501:
        assert r.json()["code"] == "MODEL_NOT_CONNECTED"


@needs_ffmpeg
def test_model_not_connected_with_a_real_clip(table, tmp_path):
    c = TestClient(server.create_app(predictor=ModelPredictor(table), frontend_dist=None))
    r = post(c, make_clip(tmp_path / "a.mp4", 1))
    assert r.status_code == 501 and r.json()["code"] == "MODEL_NOT_CONNECTED"


def test_unexpected_errors_are_json_not_a_stack_trace(table, tmp_path):
    class Broken:
        mode = "model"

        def predict(self, clip, work_dir):
            raise RuntimeError("boom")

    c = TestClient(server.create_app(predictor=Broken(), frontend_dist=None), raise_server_exceptions=False)
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 100)
    r = c.post("/api/predict", files={"video": ("a.mp4", f.read_bytes(), "video/mp4")})
    assert r.status_code in (422, 500)
    if r.status_code == 500:
        assert r.json()["code"] == "INTERNAL" and "boom" not in r.text


# ----------------------------------------------------------------------------- helpers and privacy
def test_unknown_duration_stays_unknown():
    assert server.parse_duration("N/A") is None
    assert server.parse_duration(None) is None
    assert server.parse_duration("nan") is None
    assert server.parse_duration("2.5") == 2.5


def test_ingest_reasons_map_to_the_most_useful_error():
    assert rejection_from_reasons("") is None
    assert rejection_from_reasons("BLURRY;NO_FACE").code == "NO_FACE"
    assert rejection_from_reasons("BRIGHTNESS").code == "LOW_QUALITY"
    assert rejection_from_reasons("MOUTH_OUTSIDE_FRAME").code == "MOUTH_OUT_OF_FRAME"
    assert rejection_from_reasons("SOMETHING_NEW").code == "LOW_QUALITY"


@needs_ffmpeg
def test_uploaded_clips_are_deleted_after_the_request(table, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    c = TestClient(server.create_app(predictor=MockPredictor(table), frontend_dist=None))
    ok_clip = make_clip(tmp_path / "ok.mp4", 1)
    long_clip = make_clip(tmp_path / "long.mp4", 12)  # rejected after it was already written to disk
    assert post(c, ok_clip).status_code == 200
    assert post(c, long_clip).status_code == 422
    assert list(scratch.iterdir()) == []
