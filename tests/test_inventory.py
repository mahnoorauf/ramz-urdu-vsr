"""Stage 1: filename parsing, sessions, duplicates, probing (rotation, VFR, audio) on tiny synthetic clips."""
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config  # noqa: E402
from preprocessing.inventory import (ProbeError, assign_sessions, frame_timing, grab_frame,  # noqa: E402
                                     head_pose_deg, mark_duplicates, parse_filename, probe)
from preprocessing.tools import ToolNotFound, find_tool  # noqa: E402

CFG = load_config()
PATTERNS = CFG["ingest"]["source_patterns"]
VFR = CFG["ingest"]["vfr"]


# ----------------------------------------------------------------------------- filenames
def test_pixel_name_gives_time_to_the_millisecond():
    r = parse_filename("PXL_20261106_132131629.TS.mp4", PATTERNS)
    assert r["source_type"] == "pixel" and r["name_matched"]
    assert r["capture_time"] == datetime(2026, 11, 6, 13, 21, 31, 629000)


def test_whatsapp_name_gives_a_date_only():
    r = parse_filename("VID-20261110-WA0007.mp4", PATTERNS)
    assert r["source_type"] == "whatsapp" and r["capture_time"] is None and r["capture_date"] == "2026-11-10"


def test_other_phone_name():
    r = parse_filename("20261104_184637.mp4", PATTERNS)
    assert r["source_type"] == "other_phone" and r["capture_time"] == datetime(2026, 11, 4, 18, 46, 37)


def test_unknown_name_is_other_and_flagged():
    r = parse_filename("my clip (1).mov", PATTERNS)
    assert r == {"source_type": "other", "name_matched": False, "capture_time": None, "capture_date": None}


def test_impossible_date_is_noted_not_crashed():
    r = parse_filename("PXL_20261341_999999000.TS.mp4", PATTERNS)
    assert r["source_type"] == "pixel" and r["capture_time"] is None and "not a valid date" in r["name_note"]


# ----------------------------------------------------------------------------- sessions and duplicates
def _it(name, **kw):
    return {"filename": name, **parse_filename(name, PATTERNS), **kw}


def test_sessions_split_on_gap_per_source_and_whatsapp_per_day():
    items = [_it("PXL_20261106_132131000.TS.mp4"), _it("PXL_20261106_132137000.TS.mp4"),
             _it("PXL_20261106_133000000.TS.mp4"),          # 8 min later: new session
             _it("20261106_132140.mp4"),                    # other phone at the same time: its own session
             _it("VID-20261106-WA0001.mp4"), _it("VID-20261106-WA0002.mp4")]
    assign_sessions(items, gap_s=120)
    s = [it["session_id"] for it in items]
    assert s[0] == s[1] == "pixel_20261106_1321" and s[2] == "pixel_20261106_1330"
    assert s[3] == "other_phone_20261106_1321"
    assert s[4] == s[5] == "whatsapp_20261106_day"
    assert items[1]["gap_to_prev_s"] == 6.0 and items[0]["gap_to_prev_s"] is None


def test_pilot_clips_join_the_session_of_the_device_that_filmed_them():
    pixel = _it("PXL_20261106_131846619.TS.mp4")
    pilot = {**_it("PXL_20261106_132137491.TS.mp4"), "name_type": "pixel", "source_type": "pilot"}
    assign_sessions([pixel, pilot], gap_s=300)
    assert pilot["session_id"] == pixel["session_id"] == "pixel_20261106_1318"


def test_duplicates_point_to_the_first_copy_and_are_kept():
    items = [{"sha256": "a" * 64, "clip_id": "aaa"}, {"sha256": "b" * 64, "clip_id": "bbb"},
             {"sha256": "a" * 64, "clip_id": "aaa"}]
    mark_duplicates(items)
    assert [it["duplicate_of"] for it in items] == [None, None, "aaa"] and len(items) == 3


def test_head_pose_of_identity_is_zero():
    import numpy as np
    assert head_pose_deg(np.eye(4)) == (0.0, 0.0, 0.0)


# ----------------------------------------------------------------------------- synthetic clips
@pytest.fixture(scope="module")
def ffmpeg():
    try:
        return find_tool("ffmpeg")
    except ToolNotFound:
        pytest.skip("ffmpeg not installed")


def _make(ffmpeg, out: Path, extra_in=(), extra_out=(), audio=True, rate=25, seconds=2, size="64x48"):
    cmd = [ffmpeg, "-v", "error", "-y", *extra_in, "-f", "lavfi", "-i", f"testsrc=size={size}:rate={rate}:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=16000:duration={seconds}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", *extra_out, str(out)]
    subprocess.run(cmd, check=True)
    return out


def test_probe_constant_frame_rate_clip_with_audio(ffmpeg, tmp_path):
    p = _make(ffmpeg, tmp_path / "cfr.mp4")
    info = probe(p)
    assert (info["width"], info["height"], info["display_width"], info["display_height"]) == (64, 48, 64, 48)
    assert info["rotation"] == 0 and info["orientation"] == "landscape" and info["sar"] == 1.0
    assert info["has_audio"] and info["audio_sample_rate"] == 16000
    assert abs(info["fps_nominal"] - 25) < 1e-6 and abs(info["duration_s"] - 2) < 0.15
    t = frame_timing(p, VFR, info["fps_nominal"], info["fps_avg"])
    assert t["frame_count"] == 50 and t["is_vfr"] is False and abs(t["fps_measured"] - 25) < 0.1


def test_variable_frame_rate_is_detected(ffmpeg, tmp_path):
    # first 20 frames at 25 fps, the rest at 10 fps
    vf = "setpts='if(lt(N,20),N/25,20/25+(N-20)/10)/TB'"
    p = _make(ffmpeg, tmp_path / "vfr.mp4", extra_out=["-vf", vf, "-fps_mode", "vfr"], audio=False)
    info = probe(p)
    t = frame_timing(p, VFR, info["fps_nominal"], info["fps_avg"])
    assert t["is_vfr"] is True and t["irregular_fraction"] > 0.1


def test_rotation_tag_swaps_display_size_and_frames_come_out_upright(ffmpeg, tmp_path):
    src = _make(ffmpeg, tmp_path / "landscape.mp4", audio=False, size="64x48")
    rot = tmp_path / "rotated.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-y", "-display_rotation", "90", "-i", str(src), "-c", "copy", str(rot)], check=True)
    info = probe(rot)
    assert info["rotation"] in (90, 270)
    assert (info["display_width"], info["display_height"]) == (48, 64) and info["orientation"] == "portrait"
    frame = grab_frame(rot, 0.5, info["sar"])
    assert frame is not None and frame.shape[:2] == (64, 48)  # ffmpeg applied the rotation


def test_not_a_video_raises_a_clear_probe_error(tmp_path):
    try:
        find_tool("ffprobe")
    except ToolNotFound:
        pytest.skip("ffprobe not installed")
    bad = tmp_path / "notes.mp4"
    bad.write_text("this is not a video", encoding="utf-8")
    with pytest.raises(ProbeError):
        probe(bad)
