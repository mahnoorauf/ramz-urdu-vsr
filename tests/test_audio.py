"""Stage 2: loudness, speech regions, flags (never failures), take matching, session gaps, end-to-end `ramz audio`."""
import copy
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.audio import (audio_flags, best_matches, gap_table, integrated_loudness, measure,  # noqa: E402
                                 ncc_valid, speech_regions, window_db)
from preprocessing.config import load_config  # noqa: E402
from preprocessing.tools import ToolNotFound, find_tool  # noqa: E402

CFG = load_config()
FS = 16000


def tone(sec, amp, f=440.0):
    t = np.arange(int(sec * FS)) / FS
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


# ----------------------------------------------------------------------------- loudness
def test_bs1770_reference_sine_is_minus_3_lufs():
    # ITU-R BS.1770: a 997 Hz sine at full scale in one channel reads -3.01 LUFS
    assert integrated_loudness(tone(5, 1.0, 997), FS) == pytest.approx(-3.01, abs=0.1)


def test_loudness_ignores_silence_and_needs_one_block():
    loud = tone(2, 0.1, 997)
    padded = np.concatenate([np.zeros(FS * 4, np.float32), loud, np.zeros(FS * 4, np.float32)])
    # gating removes the silence; only the half-filled blocks at the tone's edges still count (BS.1770 behaviour)
    assert integrated_loudness(padded, FS) == pytest.approx(integrated_loudness(loud, FS), abs=1.0)
    assert integrated_loudness(loud, FS) == pytest.approx(-23.0, abs=0.2)     # 0.1 x full scale = -20 dB - 3 dB
    assert integrated_loudness(tone(0.2, 0.5), FS) is None
    assert integrated_loudness(np.zeros(FS, np.float32), FS) is None


# ----------------------------------------------------------------------------- speech regions
def test_energy_vad_finds_the_burst_and_ignores_a_flat_track():
    rng = np.random.default_rng(0)
    x = np.concatenate([tone(1, 0.001), tone(0.8, 0.3), tone(1, 0.001)]) + rng.normal(0, 1e-4, int(2.8 * FS)).astype(np.float32)
    regions, floor, rng_db = speech_regions(window_db(x, FS, 0.05), CFG["audio"])
    assert len(regions) == 1 and regions[0][0] == pytest.approx(1.0, abs=0.1) and regions[0][1] == pytest.approx(1.8, abs=0.1)
    flat, _, r = speech_regions(window_db(tone(2, 0.1), FS, 0.05), CFG["audio"])
    assert flat == [] and r < CFG["audio"]["min_dynamic_range_db"]


def test_measure_never_raises_on_silence_and_reports_numbers():
    m = measure(np.zeros(FS * 2, np.float32), FS, CFG["audio"])
    assert m["speech_present"] is False and m["loudness_lufs"] is None and m["speech_start_s"] is None
    m = measure(np.concatenate([np.zeros(FS, np.float32), tone(1, 0.5)]), FS, {**CFG["audio"], "vad": "energy"})
    assert m["vad_method"] == "energy" and m["speech_present"] and m["clipped_fraction"] == 0.0
    assert m["lead_in_s"] == pytest.approx(1.0, abs=0.1) and m["snr_db"] > 30


# ----------------------------------------------------------------------------- flags
OK = dict(status="ok", has_audio_track=True, speech_present=True, loudness_lufs=-22.0, snr_db=30.0, clipped_fraction=0.0,
          lead_in_s=0.4, tail_s=0.5, audio_duration_s=3.0, energy_regions="[[0.45, 2.4]]", dynamic_range_db=40)


def test_clean_audio_has_no_flags():
    assert audio_flags(dict(OK), CFG) == []


@pytest.mark.parametrize("change, expected", [
    ({"has_audio_track": False}, "no audio track"),
    ({"speech_present": False}, "no speech detected"),
    ({"loudness_lufs": -55.0}, "quiet audio"),
    ({"snr_db": 6.0}, "low SNR"),
    ({"clipped_fraction": 0.02}, "clipping"),
    ({"lead_in_s": 0.0, "energy_regions": "[[0.02, 2.4]]"}, "beginning may be cut off"),
    ({"tail_s": 0.0, "energy_regions": "[[0.45, 2.97]]"}, "end may be cut off"),
])
def test_each_audio_problem_is_a_flag_not_a_failure(change, expected):
    assert any(expected in f for f in audio_flags({**OK, **change}, CFG))


def test_cut_off_needs_both_detectors():
    # Silero says speech to the very end, the energy VAD stops early: trailing noise, not a cut-off phrase
    assert audio_flags({**OK, "tail_s": 0.0, "energy_regions": "[[0.45, 2.0]]"}, CFG) == []


# ----------------------------------------------------------------------------- takes and sessions
def test_ncc_finds_a_copy_and_its_offset():
    rng = np.random.default_rng(1)
    long = rng.normal(size=400)
    short = long[120:220] * 3 + 5            # same shape, different level and gain (like a recompressed copy)
    c = ncc_valid(short, long)
    assert int(np.argmax(c)) == 120 and c.max() == pytest.approx(1.0, abs=1e-6)
    m = best_matches(short, {"copy": long, "other": rng.normal(size=300)})
    assert m[0][0] == "copy" and m[0][1] > 0.99 and m[1][1] < 0.6
    assert ncc_valid(np.ones(50), long) is None          # flat signal: no correlation


def test_gap_table_counts_sessions_per_threshold():
    rows = [{"capture_time": f"2026-11-10T06:{m:02d}:00", "source_type": "pixel", "name_type": "pixel", "duplicate_of": None}
            for m in (0, 1, 2, 6, 7)] + [{"capture_time": "2026-11-10T06:01:00", "source_type": "pilot", "name_type": "pixel",
                                          "duplicate_of": "abc"}]   # a duplicate never counts
    g = gap_table(rows, [30, 120, 300])
    assert list(g["gaps_s"]) == [60, 60, 60, 240]
    assert g["sessions_per_threshold"] == {30: 5, 120: 2, 300: 1}


# ----------------------------------------------------------------------------- end to end
@pytest.fixture
def audio_project(tmp_path):
    try:
        ffmpeg = find_tool("ffmpeg")
    except ToolNotFound:
        pytest.skip("ffmpeg not installed")
    import pandas as pd
    raw = tmp_path / "raw"
    raw.mkdir()
    clips = {"speech.mp4": ["-f", "lavfi", "-i", "sine=frequency=300:sample_rate=16000:duration=2", "-af", "volume=0.5"],
             "quiet.mp4": ["-f", "lavfi", "-i", "sine=frequency=300:sample_rate=16000:duration=2", "-af", "volume=0.0005"],
             "silent_video.mp4": []}
    rows = []
    for i, (name, a) in enumerate(clips.items()):
        cmd = [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=2", *a, "-shortest", "-c:v", "mpeg4"]
        cmd += (["-c:a", "aac"] if a else ["-an"]) + [str(raw / name)]
        subprocess.run(cmd, check=True)
        rows.append({"clip_id": f"c{i:011d}", "filename": name, "rel_path": str(raw / name), "sha256": f"{i}" * 64, "source_type": "pixel",
                     "name_type": "pixel", "session_id": "pixel_20261110_0600", "capture_time": f"2026-11-10T06:00:0{i}.000",
                     "capture_date": "2026-11-10", "duplicate_of": None, "duration_s": 2.0, "orientation": "landscape"})
    cfg = copy.deepcopy(CFG)
    for key, sub in [("inventory_parquet", "interim/inventory.parquet"), ("audio_dir", "interim/audio"), ("manifest_audio", "manifests/a.parquet"),
                     ("failures_csv", "manifests/failures.csv"), ("sessions_reports", "reports/sessions"), ("inspection_cache", "interim/inspection")]:
        cfg["paths"][key] = str(tmp_path / sub)
    (tmp_path / "interim").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "interim" / "inventory.parquet", index=False)
    return tmp_path, cfg


def test_audio_stage_end_to_end_flags_instead_of_failing(audio_project):
    import pandas as pd
    from preprocessing.audio import run
    tmp, cfg = audio_project
    args = Namespace(limit=None, clip_id=None, force=False, workers=None, dry_run=False)
    assert run(cfg, args) == 0                                  # no failures, even without an audio track
    df = pd.read_parquet(tmp / "manifests" / "a.parquet").set_index("filename")
    assert (df.status == "ok").all()
    assert df.loc["speech.mp4", "has_audio_track"] and df.loc["speech.mp4", "loudness_lufs"] > -30
    assert "quiet audio" in df.loc["quiet.mp4", "audio_flags"]
    assert not df.loc["silent_video.mp4", "has_audio_track"] and "no audio track" in df.loc["silent_video.mp4", "audio_flags"]
    assert (tmp / "interim" / "audio" / f"{df.loc['speech.mp4', 'clip_id']}.wav").is_file()
    assert (tmp / "reports" / "sessions" / "REPORT.md").is_file()
    assert run(cfg, args) == 0                                  # second run: everything cached
