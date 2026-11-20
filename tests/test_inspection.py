"""Stage 1 reporting and an end-to-end `ramz ingest` on a temporary raw folder (synthetic clips, no faces)."""
import copy
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing.config import load_config  # noqa: E402
from preprocessing.failures import read_failures  # noqa: E402
from preprocessing.inspection_report import clip_flags, missing_pilot_clips, sharpness_cut  # noqa: E402
from preprocessing.tools import ToolNotFound, find_tool  # noqa: E402

CFG = load_config()

GOOD = dict(status="ok", name_matched=True, duplicate_of=None, frames_checked=5, frames_decoded=5,
            frames_with_face=5, max_faces=1, mouth_width_px=140.0, mouth_in_frame_all=True, yaw_abs_max=3.0,
            brightness_face=110.0, overexposed_face=0.0, sharpness_mouth=300.0, duration_s=2.7, rotation=270,
            decode_matches_probe=True, is_vfr=False, is_interlaced=False, is_hdr=False, bit_depth=8,
            has_audio=True, source_type="pixel")


# ----------------------------------------------------------------------------- flags
def test_a_clean_clip_has_no_flags():
    assert clip_flags(dict(GOOD), CFG, sharp_cut=50.0) == []


@pytest.mark.parametrize("change, expected", [
    ({"frames_with_face": 0}, "no face found in any sample frame"),
    ({"frames_with_face": 3}, "face missing in 2/5 sample frames"),
    ({"max_faces": 2}, "2 faces in a frame"),
    ({"mouth_width_px": 25.0}, "small mouth"),
    ({"mouth_in_frame_all": False}, "mouth partly outside the frame"),
    ({"yaw_abs_max": 45.0}, "head turned"),
    ({"brightness_face": 30.0}, "dark face"),
    ({"brightness_face": 240.0}, "very bright face"),
    ({"overexposed_face": 0.2}, "blown-out highlights"),
    ({"sharpness_mouth": 10.0}, "blurriest"),
    ({"duration_s": 48.7}, "duration 48.7 s outside"),
    ({"rotation": 180}, "upside-down"),
    ({"decode_matches_probe": False}, "decoded frame size differs"),
    ({"is_vfr": True}, "variable frame rate"),
    ({"is_interlaced": True, "field_order": "tt"}, "interlaced"),
    ({"bit_depth": 10, "color_transfer": "smpte2084"}, "HDR / 10-bit"),
    ({"has_audio": False}, "no audio track"),
    ({"source_type": "whatsapp"}, "WhatsApp-recompressed"),
    ({"name_matched": False}, "fits no known pattern"),
    ({"duplicate_of": "abc123"}, "duplicate of abc123"),
])
def test_each_problem_gives_a_concrete_reason(change, expected):
    row = {**GOOD, **change}
    assert any(expected in f for f in clip_flags(row, CFG, sharp_cut=50.0))


def test_failed_clip_reports_its_error():
    assert clip_flags({"status": "failed", "error": "ProbeError: no video stream"}, CFG, None) == \
        ["not inspected (failed): ProbeError: no video stream"]


def test_sharpness_cut_needs_enough_clips():
    assert sharpness_cut([{"sharpness_mouth": float(i)} for i in range(5)], CFG) is None
    cut = sharpness_cut([{"sharpness_mouth": float(i)} for i in range(100)], CFG)
    assert 9 <= cut <= 10


def test_missing_pilot_clips_are_found_by_hash(tmp_path):
    cfg = copy.deepcopy(CFG)
    cfg["paths"]["metadata_dir"] = str(tmp_path)
    (tmp_path / "manifest.csv").write_text("file,clip_id,sha256\na.mp4,S01_P01_T1,aaa\nb.mp4,S01_P02_T1,bbb\n",
                                           encoding="utf-8")
    assert [m["file"] for m in missing_pilot_clips(cfg, {"aaa"})] == ["b.mp4"]


# ----------------------------------------------------------------------------- end to end
@pytest.fixture
def tmp_project(tmp_path):
    try:
        ffmpeg = find_tool("ffmpeg")
        find_tool("ffprobe")
    except ToolNotFound:
        pytest.skip("ffmpeg not installed")
    model = ROOT / CFG["paths"]["face_model"]
    if not model.is_file():
        pytest.skip("MediaPipe face model not downloaded yet (run `ramz ingest --dry-run` once)")
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, freq in [("PXL_20261106_132131000.TS.mp4", 300), ("PXL_20261106_132137000.TS.mp4", 500),
                       ("VID-20261110-WA0001.mp4", 700)]:   # different tones -> different files
        subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=96x64:rate=25:duration=1.5",
                        "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=16000:duration=1.5", "-shortest",
                        "-c:v", "mpeg4", "-c:a", "aac", str(raw / name)], check=True)
    (raw / "PXL_20261106_132140000.TS.mp4").write_bytes((raw / "PXL_20261106_132131000.TS.mp4").read_bytes())  # duplicate
    (raw / "broken_clip.mp4").write_bytes(b"not a video at all")
    (raw / "readme.txt").write_text("not a video", encoding="utf-8")
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    for key, sub in [("raw_dir", "raw"), ("metadata_dir", "meta"), ("manifests_dir", "manifests"),
                     ("failures_csv", "manifests/failures.csv"), ("inventory_parquet", "interim/inventory.parquet"),
                     ("inventory_csv", "interim/inventory.csv"), ("inspection_cache", "interim/inspection"),
                     ("inspection_reports", "reports/inspection"), ("raw_manifest", "meta/raw_manifest.csv")]:
        cfg["paths"][key] = str(tmp_path / sub)
    cfg["paths"]["raw_extra_dirs"] = {}          # never pick up the real pilot folder
    cfg["paths"]["face_model"] = str(model)
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return tmp_path, load_config(path)


def _args(**kw):
    base = dict(limit=None, clip_id=None, force=False, workers=None, dry_run=False)
    return Namespace(**{**base, **kw})


def test_ingest_end_to_end_logs_bad_files_and_never_crashes(tmp_project):
    import pandas as pd
    from preprocessing.inventory import run
    tmp, cfg = tmp_project
    raw_before = {p.name: p.read_bytes() for p in (tmp / "raw").iterdir()}

    assert run(cfg, _args()) == 3                       # 3 = finished, with at least one failed clip
    df = pd.read_parquet(tmp / "interim" / "inventory.parquet")
    assert len(df) == 5                                 # every video file has a row, incl. the broken one and the copy
    dup = df[df.filename == "PXL_20261106_132140000.TS.mp4"].iloc[0]
    orig = df[df.filename == "PXL_20261106_132131000.TS.mp4"].iloc[0]
    assert dup.duplicate_of == orig.clip_id == dup.clip_id
    assert "duplicate of" in dup.inspection_flags and "duplicate of" not in orig.inspection_flags  # flags per file
    assert (tmp / "interim" / "inventory.csv").is_file()
    broken = df[df.filename == "broken_clip.mp4"].iloc[0]
    assert broken.status == "failed" and broken.source_type == "other" and "ProbeError" in broken.error
    ok = df[df.status == "ok"]
    assert len(ok) == 4 and set(ok.frames_with_face) == {0}        # test pattern: no face, but no crash
    assert all("no face found" in f for f in ok.inspection_flags)
    wa = df[df.filename.str.startswith("VID")].iloc[0]
    assert wa.source_type == "whatsapp" and wa.session_id == "whatsapp_20261110_day"
    assert df.speaker_id.isna().all()                   # never guessed
    fails = read_failures(tmp / "manifests" / "failures.csv")
    assert [f["clip_id"] for f in fails] == [broken.clip_id]

    report = (tmp / "reports" / "inspection" / "REPORT.md").read_text(encoding="utf-8")
    assert "readme.txt" in report and "broken_clip.mp4" in report
    manifest = pd.read_csv(tmp / "meta" / "raw_manifest.csv")
    assert len(manifest) == 5 and set(manifest.sha256) == set(df.sha256)   # every video, broken ones too
    assert len(list((tmp / "reports" / "inspection" / "sheets").glob("*.png"))) >= 2

    assert run(cfg, _args()) == 3                       # second run: cached clips skipped, broken one retried
    assert len(read_failures(tmp / "manifests" / "failures.csv")) == 2
    assert {p.name: p.read_bytes() for p in (tmp / "raw").iterdir()} == raw_before   # raw folder untouched


def test_ingest_limit_and_dry_run(tmp_project, capsys):
    import pandas as pd
    from preprocessing.inventory import run
    tmp, cfg = tmp_project
    assert run(cfg, _args(limit=1, dry_run=True)) == 0
    assert not (tmp / "interim" / "inventory.parquet").exists()     # dry run writes nothing
    assert run(cfg, _args(limit=1)) == 0
    df = pd.read_parquet(tmp / "interim" / "inventory.parquet")
    uniq = df[df.duplicate_of.isna()]                   # a duplicate shares its original's record
    assert (uniq.status == "ok").sum() == 1 and (uniq.status == "pending").sum() == 3
    assert "PILOT RUN" in (tmp / "reports" / "inspection" / "REPORT.md").read_text(encoding="utf-8")
