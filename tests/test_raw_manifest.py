"""Tracked raw manifest: extra raw folders (pilot), manifest content, compare by hash, `ramz compare-manifest`."""
import copy
import csv
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import cli  # noqa: E402
from preprocessing.config import load_config  # noqa: E402
from preprocessing.inventory import discover  # noqa: E402
from preprocessing.raw_manifest import (COLUMNS, ManifestError, compare, is_identical, read_manifest,  # noqa: E402
                                        write_raw_manifest)

CFG = load_config()


def test_default_config_tracks_the_manifest_and_the_pilot_folder():
    assert CFG["paths"]["raw_manifest"] == "data/metadata/raw_manifest.csv"
    assert CFG["paths"]["raw_extra_dirs"] == {"pilot": "data/raw/pilot"}


# ----------------------------------------------------------------------------- discover + write
@pytest.fixture
def two_folders(tmp_path):
    """raw/ with 2 clips, pilot/ with 2 clips, one of them a byte copy of a raw/ clip."""
    raw, pilot = tmp_path / "raw", tmp_path / "pilot"
    raw.mkdir()
    pilot.mkdir()
    (raw / "PXL_20261106_132131629.TS.mp4").write_bytes(b"clip A")
    (raw / "VID-20261110-WA0054.mp4").write_bytes(b"clip B")
    (raw / "notes.txt").write_text("not a video", encoding="utf-8")
    (pilot / "PXL_20261106_132131629.TS.mp4").write_bytes(b"clip A")      # same content as raw/
    (pilot / "PXL_20261106_132659590.TS.mp4").write_bytes(b"clip P")
    cfg = copy.deepcopy(CFG)
    cfg["paths"].update(raw_dir=str(raw), raw_extra_dirs={"pilot": str(pilot)},
                        inspection_cache=str(tmp_path / "cache"), raw_manifest=str(tmp_path / "meta" / "raw_manifest.csv"))
    return tmp_path, cfg


def test_extra_folder_files_get_their_source_and_the_main_copy_stays_the_original(two_folders):
    tmp, cfg = two_folders
    items, others = discover(cfg)
    assert len(items) == 4 and len(others) == 1 and others[0].endswith("raw/notes.txt")
    by = {(Path(it["path"]).parent.name, it["filename"]): it for it in items}
    a_raw, a_pilot = by[("raw", "PXL_20261106_132131629.TS.mp4")], by[("pilot", "PXL_20261106_132131629.TS.mp4")]
    assert a_raw["source_type"] == "pixel" and a_pilot["source_type"] == "pilot"
    assert a_pilot["name_type"] == "pixel"                       # the filename still says what the phone was
    assert a_raw["duplicate_of"] is None and a_pilot["duplicate_of"] == a_raw["clip_id"]
    p = by[("pilot", "PXL_20261106_132659590.TS.mp4")]
    assert p["session_id"].startswith("pixel_20261106") and p["capture_time"] is not None   # joins the device that filmed it
    assert all(it["rel_path"].endswith(f"{Path(it['path']).parent.name}/{it['filename']}") for it in items)


def test_manifest_has_one_row_per_file_and_no_media_or_measurements(two_folders):
    tmp, cfg = two_folders
    items, _ = discover(cfg)
    path, prev = write_raw_manifest(items, cfg)
    assert prev is None                                          # first write: nothing to compare with
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == COLUMNS and len(rows) == 4
    assert [r["rel_path"] for r in rows] == sorted(r["rel_path"] for r in rows)   # stable order for git diffs
    assert {r["source_type"] for r in rows} == {"pixel", "whatsapp", "pilot"}
    assert next(r for r in rows if "WA0054" in r["rel_path"])["capture_time"] == ""  # WhatsApp: date only
    _, again = write_raw_manifest(items, cfg)
    assert is_identical(again) and again["details_changed"] == []   # unchanged folders -> identical manifest
    items[0]["session_id"] = "pixel_20990101_0000"
    _, moved = write_raw_manifest(items, cfg)
    assert is_identical(moved) and moved["details_changed"] == [items[0]["rel_path"]]   # same files, new details


def test_deleting_or_renaming_a_raw_file_shows_up_against_the_previous_manifest(two_folders):
    tmp, cfg = two_folders
    write_raw_manifest(discover(cfg)[0], cfg)
    (tmp / "raw" / "VID-20261110-WA0054.mp4").unlink()
    (tmp / "pilot" / "PXL_20261106_132659590.TS.mp4").rename(tmp / "pilot" / "renamed.mp4")
    _, diff = write_raw_manifest(discover(cfg)[0], cfg)
    assert [r["name"] for r in diff["missing"]] == ["VID-20261110-WA0054.mp4"]
    assert diff["renamed"][0]["theirs"] == ["PXL_20261106_132659590.TS.mp4"] and diff["renamed"][0]["ours"] == ["renamed.mp4"]
    assert diff["extra"] == []


def test_missing_extra_folder_is_a_warning_not_a_crash(two_folders, capsys):
    tmp, cfg = two_folders
    cfg["paths"]["raw_extra_dirs"] = {"pilot": str(tmp / "nowhere")}
    items, _ = discover(cfg)
    assert len(items) == 2 and "not found" in capsys.readouterr().out


# ----------------------------------------------------------------------------- compare
def _r(name, h, **kw):
    return {"name": name, "sha256": h, **kw}


def test_compare_lists_missing_extra_renamed_and_same():
    ours = [_r("a.mp4", "1"), _r("b.mp4", "2"), _r("new.mp4", "3"), _r("x.mp4", "5"), _r("x_copy.mp4", "5")]
    theirs = [_r("a.mp4", "1"), _r("b_old.mp4", "2"), _r("gone.mp4", "4"), _r("x.mp4", "5"), _r("x_copy.mp4", "5")]
    d = compare(ours, theirs)
    assert [r["name"] for r in d["missing"]] == ["gone.mp4"]
    assert [r["name"] for r in d["extra"]] == ["new.mp4"]
    assert d["renamed"] == [{"sha256": "2", "ours": ["b.mp4"], "theirs": ["b_old.mp4"]}]
    assert d["same"] == 2 and not is_identical(d)
    assert is_identical(compare(ours, list(ours)))


def test_read_manifest_accepts_an_inventory_csv_and_rejects_files_without_hashes(tmp_path):
    inv = tmp_path / "inventory.csv"
    inv.write_text("clip_id,filename,sha256,status\nabc,PXL_1.mp4,ABCDEF,ok\nxyz,bad.mp4,,failed\n", encoding="utf-8")
    rows = read_manifest(inv)
    assert len(rows) == 1 and rows[0]["name"] == "PXL_1.mp4" and rows[0]["sha256"] == "abcdef"
    legacy = tmp_path / "manifest.csv"           # the 2026-11-08 pilot manifest names it `file`
    legacy.write_text("file,clip_id,sha256\nPXL_2.mp4,S01_P28_T1,abc\n", encoding="utf-8")
    assert read_manifest(legacy)[0]["name"] == "PXL_2.mp4"
    bad = tmp_path / "list.csv"
    bad.write_text("name,size\na.mp4,1\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="sha256"):
        read_manifest(bad)
    with pytest.raises(ManifestError, match="not found"):
        read_manifest(tmp_path / "nope.csv")


def test_compare_manifest_command(two_folders, capsys):
    tmp, cfg = two_folders
    write_raw_manifest(discover(cfg)[0], cfg)
    cfg_path = tmp / "pipeline.yaml"
    plain = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg_path.write_text(yaml.safe_dump(plain), encoding="utf-8")
    lab = tmp / "lab_inventory.csv"            # the lab had clip A, clip P under an old name, and a clip we lack
    lab.write_text("filename,sha256\n"
                   f"PXL_20261106_132131629.TS.mp4,{_sha(b'clip A')}\n"
                   f"old_name.mp4,{_sha(b'clip P')}\n"
                   f"PXL_20261109_000000000.TS.mp4,{'f' * 64}\n", encoding="utf-8")
    assert cli.main(["compare-manifest", str(lab), "--config", str(cfg_path)]) == 4
    out = capsys.readouterr().out
    assert "missing (in theirs, not in ours): 1" in out and "PXL_20261109_000000000" in out
    assert "extra (in ours, not in theirs): 1" in out and "VID-20261110-WA0054" in out
    assert "renamed (same content, different name): 1" in out and "old_name.mp4 -> PXL_20261106_132659590" in out
    assert cli.main(["compare-manifest", str(cfg["paths"]["raw_manifest"]), "--config", str(cfg_path)]) == 0
    assert "IDENTICAL" in capsys.readouterr().out
    assert cli.main(["compare-manifest", str(tmp / "missing.csv"), "--config", str(cfg_path)]) == 1


def _sha(b: bytes) -> str:
    import hashlib
    return hashlib.sha256(b).hexdigest()
