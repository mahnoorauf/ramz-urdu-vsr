"""Failures are data: one bad clip is logged and the batch continues (CLAUDE.md, hard rule 7)."""
from __future__ import annotations

import csv
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

COLUMNS = ["timestamp", "stage", "clip_id", "error_type", "message", "traceback", "config_hash", "git_commit"]
_LOCK = threading.Lock()


def format_traceback(exc: BaseException, max_lines: int = 6) -> str:
    """Last few traceback lines on one line, enough to find the failing call."""
    lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
    tail = "".join(lines).strip().splitlines()[-max_lines:]
    return " | ".join(s.strip() for s in tail)


def log_failure(path: Path, stage: str, clip_id: str, error_type: str, message: str, tb: str = "",
                config_hash: Optional[str] = None, git_commit: Optional[str] = None) -> None:
    """Append one row to failures.csv (header written on first use)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": stage,
           "clip_id": clip_id, "error_type": error_type, "message": message[:500], "traceback": tb[:2000],
           "config_hash": config_hash or "", "git_commit": git_commit or ""}
    with _LOCK:
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerow(row)


def read_failures(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
