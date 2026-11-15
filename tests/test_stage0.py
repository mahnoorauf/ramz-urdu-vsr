"""Stage 0: config, run metadata, failure log, stage runner and command line."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import cli  # noqa: E402
from preprocessing.config import ConfigError, config_hash, load_config, resolve_path  # noqa: E402
from preprocessing.failures import log_failure, read_failures  # noqa: E402
from preprocessing.runinfo import is_current, run_metadata, write_sidecar  # noqa: E402
from preprocessing.runner import run_stage, select  # noqa: E402
from preprocessing.tools import ToolNotFound, find_tool  # noqa: E402


# ----------------------------------------------------------------------------- config
@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_default_config_loads_with_required_sections(cfg):
    for key in ("seed", "paths", "ingest", "decode", "audio", "sessions", "quality", "runtime"):
        assert key in cfg
    assert cfg["decode"]["target_fps"] == 25
    assert resolve_path(cfg, "raw_dir") == ROOT / "data" / "raw" / "Ramz-videos"


def test_missing_section_or_file_is_a_clear_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="missing section"):
        load_config(bad)


def test_config_hash_ignores_key_order_and_bookkeeping_keys():
    a = {"seed": 1, "views": {"mouth": 112, "face": 224}, "_source": "a.yaml"}
    b = {"views": {"face": 224, "mouth": 112}, "seed": 1, "_source": "elsewhere/b.yaml"}
    assert config_hash(a) == config_hash(b)
    assert len(config_hash(a)) == 12


def test_config_hash_changes_only_with_its_own_sections():
    a = {"landmarks": {"max_gap_frames": 5}, "quality": {"min_mouth_px": 40}}
    b = {"landmarks": {"max_gap_frames": 5}, "quality": {"min_mouth_px": 50}}
    assert config_hash(a, ["landmarks"]) == config_hash(b, ["landmarks"])  # QC change keeps landmark cache
    assert config_hash(a) != config_hash(b)
    with pytest.raises(ConfigError):
        config_hash(a, ["views"])


def test_pipeline_yaml_matches_the_legacy_ingest_limits(cfg):
    # The demo accepts what ingest.py accepts (tests/test_demo_api.py); keep the YAML in step until
    # Stage 9 moves the demo onto configs/pipeline.yaml.
    pytest.importorskip("cv2")
    sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
    import ingest
    assert tuple(cfg["quality"]["duration_s"]) == tuple(ingest.CONFIG["duration"])
    assert cfg["decode"]["target_fps"] == ingest.CONFIG["fps"]


def test_source_patterns_classify_the_three_known_filename_kinds(cfg):
    import re
    pats = {k: re.compile(v) for k, v in cfg["ingest"]["source_patterns"].items()}

    def kind(name):
        return next((k for k, p in pats.items() if p.search(name)), "other")

    assert kind("PXL_20261106_132131629.TS.mp4") == "pixel"
    assert kind("VID-20261109-WA0012.mp4") == "whatsapp"
    assert kind("20261104_184637.mp4") == "other_phone"
    assert kind("my_video.mov") == "other"


# ----------------------------------------------------------------------------- run metadata
def test_run_metadata_records_hash_versions_and_commit(cfg):
    meta = run_metadata(cfg, "landmarks", ["landmarks", "decode"])
    assert meta["config_hash"] == config_hash(cfg, ["landmarks", "decode"])
    assert meta["seed"] == cfg["seed"]
    assert meta["packages"]["numpy"]
    assert meta["git_commit"]


def test_sidecar_decides_whether_an_output_is_current(tmp_path):
    out = tmp_path / "abc.npz"
    side = tmp_path / "abc.json"
    assert not is_current(side, "h1", [out])
    out.write_bytes(b"x")
    write_sidecar(side, {"config_hash": "h1"})
    assert is_current(side, "h1", [out])
    assert not is_current(side, "h2", [out])                  # config changed -> redo
    assert not is_current(side, "h1", [out, tmp_path / "missing.npy"])
    side.write_text("{not json", encoding="utf-8")
    assert not is_current(side, "h1", [out])                  # corrupt sidecar -> redo


# ----------------------------------------------------------------------------- failures
def test_failure_log_appends_rows_under_one_header(tmp_path):
    p = tmp_path / "m" / "failures.csv"
    log_failure(p, "ingest", "aaa", "ValueError", "bad", "tb1", "h", "c")
    log_failure(p, "ingest", "bbb", "OSError", "worse", "tb2")
    rows = read_failures(p)
    assert [r["clip_id"] for r in rows] == ["aaa", "bbb"]
    assert rows[0]["config_hash"] == "h" and rows[1]["error_type"] == "OSError"
    assert p.read_text(encoding="utf-8").count("timestamp,stage") == 1


# ----------------------------------------------------------------------------- runner
ITEMS = [{"clip_id": f"c{i}", "x": i} for i in range(6)]


def square_or_fail(item):  # top level: picklable for the process pool
    if item["x"] == 3:
        raise ValueError("clip 3 is broken")
    return item["x"] ** 2


def test_select_filters_clip_ids_then_limits():
    assert [i["clip_id"] for i in select(ITEMS, limit=2)] == ["c0", "c1"]
    assert [i["clip_id"] for i in select(ITEMS, clip_ids=["c4", "c1"])] == ["c1", "c4"]
    assert [i["clip_id"] for i in select(ITEMS, clip_ids=["c4", "c1", "c5"], limit=2)] == ["c1", "c4"]
    with pytest.raises(ValueError):
        select(ITEMS, limit=-1)


def test_one_failure_is_logged_and_the_batch_continues(tmp_path):
    fails = tmp_path / "failures.csv"
    s = run_stage("demo", ITEMS, square_or_fail, failures_csv=fails, config_hash="h")
    assert (s.selected, s.done, s.failed) == (6, 5, 1)
    assert s.results["c5"] == 25 and s.failed_ids == ["c3"]
    row = read_failures(fails)[0]
    assert row["clip_id"] == "c3" and row["error_type"] == "ValueError" and "clip 3" in row["message"]


def test_done_clips_are_skipped_unless_forced():
    done = {"c0", "c1"}
    s = run_stage("demo", ITEMS[:3], square_or_fail, is_done=lambda it: it["clip_id"] in done)
    assert (s.skipped, s.done) == (2, 1)
    s = run_stage("demo", ITEMS[:3], square_or_fail, is_done=lambda it: it["clip_id"] in done, force=True)
    assert (s.skipped, s.done) == (0, 3)


def test_dry_run_plans_but_runs_nothing():
    calls = []
    s = run_stage("demo", ITEMS, lambda it: calls.append(it), limit=4, dry_run=True,
                  is_done=lambda it: it["clip_id"] == "c0")
    assert calls == [] and s.planned == ["c1", "c2", "c3"] and s.skipped == 1


def test_worker_pool_gives_the_same_results_as_serial(tmp_path):
    serial = run_stage("demo", ITEMS, square_or_fail)
    pooled = run_stage("demo", ITEMS, square_or_fail, workers=2, failures_csv=tmp_path / "f.csv")
    assert pooled.results == serial.results and pooled.failed_ids == ["c3"]


# ----------------------------------------------------------------------------- tools
def test_ffmpeg_and_ffprobe_are_found():
    try:
        assert Path(find_tool("ffmpeg")).name.lower().startswith("ffmpeg")
        assert Path(find_tool("ffprobe")).name.lower().startswith("ffprobe")
    except ToolNotFound:
        pytest.skip("ffmpeg not installed on this machine")


# ----------------------------------------------------------------------------- command line
def test_every_stage_parses_with_the_common_flags():
    p = cli.build_parser()
    for name in cli.STAGES:
        extra = ["draft"] if name == "label" else (["clip.mp4"] if name == "prepare" else [])
        a = p.parse_args([name, *extra, "--limit", "5", "--clip-id", "abc", "--clip-id", "def",
                          "--force", "--workers", "3", "--dry-run"])
        assert (a.stage, a.limit, a.clip_id, a.force, a.workers, a.dry_run) == \
            (name, 5, ["abc", "def"], True, 3, True)


def test_label_needs_a_known_step():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["label", "guess"])


def test_unimplemented_stage_says_so_and_returns_2(capsys):
    assert cli.main(["splits", "--dry-run"]) == cli.EXIT_NOT_IMPLEMENTED
    assert "not implemented yet" in capsys.readouterr().err


def test_bad_workers_and_bad_config_are_errors(tmp_path):
    assert cli.main(["ingest", "--workers", "0"]) == 1
    assert cli.main(["env", "--config", str(tmp_path / "nope.yaml")]) == 1


def test_env_report_json(capsys):
    assert cli.main(["env", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["python"].startswith("3.12")
    assert rep["config_hash"] == config_hash(load_config())
    assert rep["packages"]["mediapipe"] == "0.10.21"
