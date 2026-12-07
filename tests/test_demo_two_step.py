"""Two-step flow of the real model (/api/prepare, then /api/read with A, B or C), with a stand-in pipeline.

No model, GPU or torch is needed: the stand-in has the same interface as ramz_runtime.RamzPipeline. These tests check the
API contract (scores, errors, the 30-phrase list), not recognition quality.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "demo" / "backend"))

import server  # noqa: E402
from phrases import Phrase, PhraseTable  # noqa: E402
from predictors import ModelPredictor  # noqa: E402
from ramz_runtime import Prepared, Ranked, Reading, SessionExpired  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")
PHR = [Phrase(f"P{i:02d}", f"urdu {i}", f"phrase {i}", f"english {i}", 2) for i in range(1, 6)]
TABLE = PhraseTable(phrases=tuple(PHR), grammar_phrases=9, words_recorded=6, words_grammar=9)


class FakePipeline:
    mode = "model"
    architectures = [("A", "model A"), ("B", "model B"), ("C", "model C")]
    default_arch = "B"
    label_ids = {"P01", "P02", "P03"}              # the model knows 3 of the 5 phrases in the table

    def __init__(self):
        self.tokens = set()

    def prepare(self, clip, work_dir):
        self.tokens.add("tok1")
        return Prepared(token="tok1", n_frames=40, n_frames_in=60, quality="warning", warnings=["length 70 frames"],
                        preview_path=None, seconds=0.1)

    def read(self, token, arch):
        if token not in self.tokens:
            raise SessionExpired()
        kind = "margin" if arch == "A" else "confidence"
        return Reading(arch=arch, arch_name=dict(self.architectures)[arch], seconds=0.01,
                       ranked=[Ranked(i + 1, PHR[i], 2.0 - i if kind == "margin" else 0.6 - 0.2 * i, kind) for i in range(3)])

    def discard(self, token):
        self.tokens.discard(token)


def make_clip(path: Path) -> bytes:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=25",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path.read_bytes()


@pytest.fixture
def phrases_csv(tmp_path):
    path = tmp_path / "phrases.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "roman", "english", "urdu"])
        w.writeheader()
        w.writerows({"id": p.id, "roman": p.roman, "english": p.english, "urdu": p.urdu} for p in PHR)
    return path


@pytest.fixture
def client(phrases_csv):
    pipe = FakePipeline()
    return TestClient(server.create_app(predictor=ModelPredictor(TABLE, pipeline=pipe), phrases_csv=phrases_csv,
                                         frontend_dist=None))


def test_health_offers_the_architecture_choice(client):
    h = client.get("/api/health").json()
    assert h["mode"] == "model" and h["arch_choice"] is True
    assert [a["id"] for a in h["architectures"]] == ["A", "B", "C"]


def test_phrase_list_is_limited_to_the_phrases_the_model_knows(client):
    p = client.get("/api/phrases").json()
    assert [x["id"] for x in p["phrases"]] == ["P01", "P02", "P03"]
    assert p["counts"]["recorded_phrases"] == 3


@needs_ffmpeg
def test_prepare_then_read_with_each_architecture(client, tmp_path):
    clip = make_clip(tmp_path / "a.mp4")
    prep = client.post("/api/prepare", files={"video": ("a.mp4", clip, "video/mp4")}).json()
    assert prep["status"] == "ok" and prep["token"] == "tok1" and prep["quality"] == "warning"
    a = client.post("/api/read", json={"token": "tok1", "arch": "A"}).json()
    assert a["confidence"] is None and a["top3"][0]["score_kind"] == "margin" and len(a["top3"]) == 3
    b = client.post("/api/read", json={"token": "tok1", "arch": "B"}).json()
    assert b["confidence"] == pytest.approx(0.6) and b["top3"][0]["score_kind"] == "confidence"
    assert b["phrase_id"] == "P01"


@needs_ffmpeg
def test_read_errors(client, tmp_path):
    assert client.post("/api/read", json={"token": "nope", "arch": "A"}).status_code == 410
    bad = client.post("/api/read", json={"token": "x", "arch": "Z"})
    assert bad.status_code == 400 and bad.json()["code"] == "BAD_REQUEST"
    clip = make_clip(tmp_path / "a.mp4")
    client.post("/api/prepare", files={"video": ("a.mp4", clip, "video/mp4")})
    assert client.delete("/api/session/tok1").json()["status"] == "ok"
    assert client.post("/api/read", json={"token": "tok1", "arch": "A"}).json()["code"] == "SESSION_EXPIRED"


@needs_ffmpeg
def test_two_step_calls_need_the_real_model_in_mock_mode(tmp_path, phrases_csv):
    c = TestClient(server.create_app(predictor=server.MockPredictor(TABLE), phrases_csv=phrases_csv, frontend_dist=None))
    assert c.get("/api/health").json()["arch_choice"] is False
    assert len(c.get("/api/phrases").json()["phrases"]) == 5      # mock mode lists every recorded phrase
    r = c.post("/api/prepare", files={"video": ("a.mp4", make_clip(tmp_path / "a.mp4"), "video/mp4")})
    assert r.status_code == 501 and r.json()["code"] == "MODEL_NOT_CONNECTED"
