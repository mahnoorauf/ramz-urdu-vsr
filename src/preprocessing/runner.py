"""Run one stage over many clips: selection (--clip-id, --limit), skip-if-done (unless --force),
--dry-run, a process pool (--workers), and failure logging. Every stage uses this, so the
behaviour of the common flags is identical everywhere.

Selection order: filter by --clip-id, then take the first --limit items (input order), then skip the
ones already done. So `--limit 5` always means "the same first five clips", and re-running it after
a pilot just skips them.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from .failures import format_traceback, log_failure


@dataclass
class StageSummary:
    stage: str
    selected: int = 0
    skipped: int = 0
    done: int = 0
    failed: int = 0
    planned: list[str] = field(default_factory=list)   # clip_ids that would run (dry run) / did run
    failed_ids: list[str] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return (f"[{self.stage}] selected {self.selected}, skipped {self.skipped} (already done), "
                f"ran {self.done}, failed {self.failed}")


def select(items: Sequence[dict], clip_ids: Optional[Iterable[str]] = None, limit: Optional[int] = None) -> list[dict]:
    chosen = list(items)
    if clip_ids:
        wanted = set(clip_ids)
        chosen = [it for it in chosen if it["clip_id"] in wanted]
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be >= 0")
        chosen = chosen[:limit]
    return chosen


def _call(process: Callable[[dict], Any], item: dict):
    """Runs in the worker. Never raises: returns (ok, result) or (False, (type, message, traceback))."""
    try:
        return True, process(item)
    except Exception as e:  # noqa: BLE001  (failures are data)
        return False, (type(e).__name__, str(e), format_traceback(e))


def run_stage(stage: str, items: Sequence[dict], process: Callable[[dict], Any], *,
              is_done: Optional[Callable[[dict], bool]] = None, clip_ids: Optional[Iterable[str]] = None,
              limit: Optional[int] = None, force: bool = False, workers: int = 1, dry_run: bool = False,
              failures_csv: Optional[Path] = None, config_hash: Optional[str] = None,
              git_commit: Optional[str] = None, progress: Optional[Callable[[str, bool], None]] = None) -> StageSummary:
    """Apply `process(item)` to each selected item. Items are dicts with at least 'clip_id'.

    With workers > 1, `process` must be a top-level (picklable) function: Windows starts workers
    with 'spawn'. One failing item is logged to failures_csv and never stops the batch.
    """
    summary = StageSummary(stage)
    chosen = select(items, clip_ids, limit)
    summary.selected = len(chosen)
    todo = []
    for it in chosen:
        if not force and is_done is not None and is_done(it):
            summary.skipped += 1
        else:
            todo.append(it)
    summary.planned = [it["clip_id"] for it in todo]
    if dry_run or not todo:
        return summary

    def record(item: dict, outcome) -> None:
        ok, value = outcome
        cid = item["clip_id"]
        if ok:
            summary.done += 1
            summary.results[cid] = value
        else:
            etype, msg, tb = value
            summary.failed += 1
            summary.failed_ids.append(cid)
            if failures_csv is not None:
                log_failure(failures_csv, stage, cid, etype, msg, tb, config_hash, git_commit)
        if progress:
            progress(cid, ok)

    if workers <= 1:
        for it in todo:
            record(it, _call(process, it))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_call, process, it): it for it in todo}
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    outcome = fut.result()
                except Exception as e:  # noqa: BLE001  worker crashed hard (e.g. killed)
                    outcome = (False, (type(e).__name__, str(e), format_traceback(e)))
                record(it, outcome)
    return summary
