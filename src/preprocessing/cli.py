"""Ramz pipeline command line.

    ramz <stage> [--config PATH] [--limit N] [--clip-id ID ...] [--force] [--workers N] [--dry-run]
    python -m preprocessing.cli <stage> ...      (same thing without the console script)

Stages (CLAUDE.md section 7):
    env          0  environment and versions report
    ingest       1  hash, probe, inspection contact sheets, REPORT.md
    audio        2  16 kHz audio, loudness, speech regions (VAD), sessions
    segments    2b  long recordings -> one segment per phrase (table of time/frame ranges)
    label        3  speakers | draft | finalize | encode
    landmarks    4  cached face landmarks
    views        5  aligned crops (mouth, face, mouth_pretrained, landmarks) and trims
    qc           6  quality control (flags, never deletes)
    splits       7  speaker-disjoint splits
    stats        8  train-only normalisation statistics
    prepare      9  any-video path for one input video
    all         10  run every stage in order (idempotent)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from . import __version__
from .config import REPO_ROOT, ConfigError, config_hash, load_config, resolve_path
from .runinfo import git_commit, package_versions
from .tools import tool_version

# name -> (stage number, one-line help). Order = run order for `ramz all`.
STAGES = {
    "env": (0, "environment and versions report"),
    "ingest": (1, "hash, probe and inspect every raw video"),
    "audio": (2, "extract audio, detect speech, group sessions"),
    "segments": ("2b", "split long recordings into one segment per phrase (time ranges, no cutting)"),
    "label": (3, "speakers, Whisper draft labels, finalize, encodings"),
    "landmarks": (4, "cache face landmarks per clip"),
    "views": (5, "align, crop, build views and trims"),
    "qc": (6, "quality metrics and pass/warn/fail flags"),
    "splits": (7, "speaker-disjoint splits"),
    "stats": (8, "train-only normalisation statistics"),
    "prepare": (9, "any-video path for one video"),
    "all": (10, "run every stage in order"),
}
LABEL_STEPS = ("speakers", "draft", "finalize", "encode")
EXIT_NOT_IMPLEMENTED = 2


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="pipeline config (default: configs/pipeline.yaml)")
    p.add_argument("--limit", type=int, default=None, help="process only the first N clips (pilot runs)")
    p.add_argument("--clip-id", action="append", default=None, metavar="ID",
                   help="process only this clip (repeat for several)")
    p.add_argument("--force", action="store_true", help="redo clips whose outputs are already current")
    p.add_argument("--workers", type=int, default=None, help="parallel worker processes (default: config)")
    p.add_argument("--dry-run", action="store_true", help="show what would run, change nothing")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ramz", description="Ramz preprocessing pipeline",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--version", action="version", version=f"ramz {__version__}")
    sub = ap.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (num, text) in STAGES.items():
        p = sub.add_parser(name, help=f"stage {num}: {text}", description=f"Stage {num}: {text}")
        _common(p)
        if name == "env":
            p.add_argument("--json", action="store_true", help="print the report as JSON")
        elif name == "label":
            p.add_argument("step", choices=LABEL_STEPS, help="labelling step (run in this order)")
            p.add_argument("--approve-phonemes", action="store_true",
                           help="encode: mark lexicon.csv approved and lock it (only after Mahnoor approves the phoneme table)")
            p.add_argument("--by", default="", help="encode --approve-phonemes: who approved")
        elif name == "splits":
            p.add_argument("--freeze", action="store_true", help="copy the generated splits to data/metadata/splits/ as a new version (after approval)")
            p.add_argument("--by", default="", help="--freeze: who approved")
            p.add_argument("--rebalance", action="store_true", help="full re-balance instead of sticky folds (a deliberate, recorded decision)")
        elif name == "prepare":
            p.add_argument("video", help="path of the video to prepare")
    # tools (not pipeline stages)
    q = sub.add_parser("phrases", help="tool: check the official Urdu text in phrases.csv and its approval lock",
                       description="Print every phrase with standard-form problems and spelling suspicions, and whether the "
                                   "Urdu text still matches the approved lock. --approve records the hash (only after "
                                   "Mahnoor approves the spellings). Exit 0 = OK, 1 = problems.")
    q.add_argument("--approve", action="store_true", help="record the hash of the current Urdu text as approved")
    q.add_argument("--by", default="", help="who approved (with --approve)")
    q.add_argument("--config", default=None, help="pipeline config (default: configs/pipeline.yaml)")
    e = sub.add_parser("export", help="tool: model-ready package (mouth ROI, lip features, index, splits) in data/exports/",
                       description="Build data/exports/ramz_export_<version>_<commit>.zip (git-ignored): grayscale mouth ROI and "
                                   "lip features per clip (trimmed), index.csv with fold roles, phrases, frozen splits, README. "
                                   "No faces, audio or raw video. The package is loaded back and checked.")
    e.add_argument("--config", default=None, help="pipeline config (default: configs/pipeline.yaml)")
    e.add_argument("--mp4", action="store_true", help="lossless mp4 package (mouth_pretrained gray 96 + mouth 112 RGB), verified byte-identical")
    p = sub.add_parser("compare-manifest", help="tool: compare the raw manifest with another file list by sha256",
                       description="Compare data/metadata/raw_manifest.csv (or --ours) with another machine's "
                                   "inventory.csv or raw_manifest.csv by content hash; lists missing, extra and "
                                   "renamed files. Exit 0 = identical, 4 = different, 1 = unreadable input.")
    p.add_argument("other", help="the other file list (inventory.csv or raw_manifest.csv)")
    p.add_argument("--ours", default=None, help="our file list (default: paths.raw_manifest)")
    p.add_argument("--config", default=None, help="pipeline config (default: configs/pipeline.yaml)")
    return ap


# ----------------------------------------------------------------------------- env (stage 0)
def _ram_gb() -> Optional[float]:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MemoryStatus()
        m.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return round(m.ullTotalPhys / 2**30, 1)
        return None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _gpus() -> list[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        r = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.strip() for line in r.stdout.splitlines() if line.strip()] if r.returncode == 0 else []


def env_report(cfg: dict) -> dict:
    raw = resolve_path(cfg, "raw_dir")
    exts = {e.lower() for e in cfg["ingest"]["video_extensions"]}
    n_videos = sum(1 for p in raw.iterdir() if p.suffix.lower() in exts) if raw.is_dir() else None
    extra = {}
    for source, folder in (cfg["paths"].get("raw_extra_dirs") or {}).items():
        f = Path(folder) if Path(folder).is_absolute() else REPO_ROOT / folder
        extra[source] = sum(1 for p in f.iterdir() if p.suffix.lower() in exts) if f.is_dir() else None
    disk = shutil.disk_usage(REPO_ROOT)
    g = git_commit()
    return {
        "ramz": __version__,
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_threads": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpus": _gpus(),
        "disk_free_gb": round(disk.free / 2**30, 1),
        "python": f"{platform.python_version()} ({sys.executable})",
        "ffmpeg": tool_version("ffmpeg"),
        "ffprobe": tool_version("ffprobe"),
        "packages": package_versions(),
        "git_commit": g["commit"],
        "git_dirty": g["dirty"],
        "config": cfg.get("_source"),
        "config_hash": config_hash(cfg),
        "raw_dir": str(raw),
        "raw_videos": n_videos,
        "raw_extra_videos": ", ".join(f"{k}={v if v is not None else 'MISSING'}" for k, v in extra.items()) or "none",
    }


def _print_env(rep: dict) -> None:
    width = max(len(k) for k in rep)
    for k, v in rep.items():
        if k == "packages":
            print(f"{k:<{width}}  " + ", ".join(f"{n}={ver or 'MISSING'}" for n, ver in v.items()))
        elif k == "gpus":
            print(f"{k:<{width}}  " + ("; ".join(v) if v else "none found"))
        else:
            print(f"{k:<{width}}  {v if v is not None else 'MISSING'}")


# ----------------------------------------------------------------------------- main
def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 1
    if getattr(args, "workers", None) is not None and args.workers < 1:
        print("--workers must be >= 1", file=sys.stderr)
        return 1

    if args.stage == "phrases":
        from .urdu import run_cli
        return run_cli(cfg, approve=args.approve, approved_by=args.by)

    if args.stage == "export":
        from .export import run as run_export
        try:
            return run_export(cfg, args)
        except (FileNotFoundError, ValueError) as e:
            print(f"export: {e}", file=sys.stderr)
            return 1

    if args.stage == "compare-manifest":
        from .raw_manifest import run_compare
        return run_compare(cfg, args.other, args.ours)

    if args.stage == "env":
        rep = env_report(cfg)
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            _print_env(rep)
        return 0

    if args.stage == "ingest":
        from .inventory import run as run_ingest
        return run_ingest(cfg, args)

    if args.stage == "audio":
        from .audio import run as run_audio
        try:
            return run_audio(cfg, args)
        except FileNotFoundError as e:
            print(f"audio: {e}", file=sys.stderr)
            return 1

    if args.stage == "landmarks":
        from .landmarks import run as run_landmarks
        try:
            return run_landmarks(cfg, args)
        except FileNotFoundError as e:
            print(f"landmarks: {e}", file=sys.stderr)
            return 1

    if args.stage == "views":
        from .views import run as run_views
        try:
            return run_views(cfg, args)
        except FileNotFoundError as e:
            print(f"views: {e}", file=sys.stderr)
            return 1

    if args.stage == "splits":
        from .splits import run as run_splits
        try:
            return run_splits(cfg, args)
        except FileNotFoundError as e:
            print(f"splits: {e}", file=sys.stderr)
            return 1

    if args.stage == "qc":
        from .qc import run as run_qc
        try:
            return run_qc(cfg, args)
        except FileNotFoundError as e:
            print(f"qc: {e}", file=sys.stderr)
            return 1

    if args.stage == "label":
        from .labels_pages import run as run_label
        try:
            return run_label(cfg, args)
        except FileNotFoundError as e:
            print(f"label: {e}", file=sys.stderr)
            return 1

    if args.stage == "segments":
        from .segments import run as run_segments
        try:
            return run_segments(cfg, args)
        except FileNotFoundError as e:
            print(f"segments: {e}", file=sys.stderr)
            return 1

    num, text = STAGES[args.stage]
    what =f"{args.stage} {args.step}" if args.stage == "label" else args.stage
    print(f"Stage {num} ({what}: {text}) is not implemented yet.", file=sys.stderr)
    return EXIT_NOT_IMPLEMENTED


if __name__ == "__main__":
    sys.exit(main())
