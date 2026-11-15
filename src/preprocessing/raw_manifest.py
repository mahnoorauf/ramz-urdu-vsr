"""The tracked raw manifest: the official, committed record of which raw video files exist.

`data/metadata/raw_manifest.csv` (paths.raw_manifest) has one row per raw file: path relative to the repo,
sha256, clip_id, size, source type, provisional session and capture time from the filename. It holds NO
frames, faces, audio or measurements, so it is safe to commit. `ramz ingest` rewrites it from the files on
disk, so any change to the raw folders (a file added, deleted, renamed or edited) appears as a git diff.

`ramz compare-manifest OTHER.csv` compares this manifest with another file list by sha256: another
machine's `data/interim/inventory.csv` (columns filename, sha256, ...) or another raw_manifest.csv.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import REPO_ROOT, resolve_path

COLUMNS = ["rel_path", "sha256", "clip_id", "size_bytes", "source_type", "session_id", "capture_time",
           "capture_date", "duplicate_of"]


class ManifestError(ValueError):
    """A file list cannot be read as a manifest (missing file or columns)."""


# ----------------------------------------------------------------------------- write
def rows_from_items(items: Iterable[dict]) -> list[dict[str, Any]]:
    """Manifest rows from `inventory.discover()` items, sorted by path (stable, diff-friendly)."""
    rows = []
    for it in items:
        ct = it.get("capture_time")
        rows.append({
            "rel_path": it["rel_path"], "sha256": it["sha256"], "clip_id": it["clip_id"],
            "size_bytes": it["size_bytes"], "source_type": it["source_type"], "session_id": it.get("session_id") or "",
            "capture_time": ct.isoformat(timespec="milliseconds") if ct else "",
            "capture_date": it.get("capture_date") or "", "duplicate_of": it.get("duplicate_of") or "",
        })
    return sorted(rows, key=lambda r: r["rel_path"])


def write_raw_manifest(items: Iterable[dict], cfg: dict) -> tuple[Path, Optional[dict]]:
    """Rewrite the manifest. Returns (path, comparison with the previous manifest or None if there was none)."""
    path = resolve_path(cfg, "raw_manifest")
    rows = rows_from_items(items)
    previous = read_manifest(path) if path.is_file() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    if previous is None:
        return path, None
    diff = compare(rows, previous)
    old = {r.get("rel_path"): r for r in previous}
    diff["details_changed"] = sorted(
        r["rel_path"] for r in rows if r["rel_path"] in old and r["sha256"] == old[r["rel_path"]]["sha256"]
        and any(str(r[c]) != str(old[r["rel_path"]].get(c, "")) for c in COLUMNS))
    return path, diff


# ----------------------------------------------------------------------------- read
def read_manifest(path: str | Path) -> list[dict[str, str]]:
    """Rows of a raw manifest, an inventory CSV or the legacy pilot manifest. Needs a sha256 column and a
    rel_path, filename or file column.
    Adds `name` (the file's basename) to every row."""
    p = Path(path)
    if not p.is_file():
        raise ManifestError(f"file not found: {p}")
    with p.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = set(reader.fieldnames or [])
        if "sha256" not in cols or not ({"filename", "rel_path", "file"} & cols):
            raise ManifestError(f"{p}: needs a 'sha256' column and a 'rel_path', 'filename' or 'file' column "
                                f"(found: {', '.join(sorted(cols)) or 'none'})")
        rows = []
        for r in reader:
            if not (r.get("sha256") or "").strip():
                continue
            r["sha256"] = r["sha256"].strip().lower()
            r["name"] = Path((r.get("rel_path") or r.get("filename") or r.get("file") or "").replace("\\", "/")).name
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- compare
def compare(ours: list[dict], theirs: list[dict]) -> dict[str, Any]:
    """Compare two file lists by content (sha256).

    missing : content in THEIRS that is not in OURS (a file we do not have)
    extra   : content in OURS that is not in THEIRS
    renamed : same content in both, but under different file names
    same    : number of distinct contents present in both under the same name(s)
    """
    def by_hash(rows):
        d: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            d[r["sha256"]].append(r)
        return d

    def name(r):
        return r.get("name") or Path(str(r.get("rel_path") or r.get("filename") or "")).name

    o, t = by_hash(ours), by_hash(theirs)
    missing = [rs[0] for h, rs in t.items() if h not in o]
    extra = [rs[0] for h, rs in o.items() if h not in t]
    renamed, same = [], 0
    for h in o.keys() & t.keys():
        on, tn = sorted({name(r) for r in o[h]}), sorted({name(r) for r in t[h]})
        if on == tn:
            same += 1
        else:
            renamed.append({"sha256": h, "ours": on, "theirs": tn})
    key = lambda r: name(r)  # noqa: E731
    return {"missing": sorted(missing, key=key), "extra": sorted(extra, key=key),
            "renamed": sorted(renamed, key=lambda r: r["theirs"]), "same": same,
            "n_ours": len(ours), "n_theirs": len(theirs)}


def is_identical(diff: dict) -> bool:
    return not (diff["missing"] or diff["extra"] or diff["renamed"])


def format_diff(diff: dict, ours_label: str, theirs_label: str) -> str:
    def where(r):
        return r.get("rel_path") or r.get("filename") or r.get("name")

    def src(r):
        return f"  [{r['source_type']}]" if r.get("source_type") else ""

    L = [f"ours:   {ours_label} ({diff['n_ours']} rows)", f"theirs: {theirs_label} ({diff['n_theirs']} rows)",
         f"same content and name: {diff['same']}",
         f"missing (in theirs, not in ours): {len(diff['missing'])}"]
    L += [f"  - {where(r)}  sha256 {r['sha256'][:12]}{src(r)}" for r in diff["missing"]]
    L.append(f"extra (in ours, not in theirs): {len(diff['extra'])}")
    L += [f"  + {where(r)}  sha256 {r['sha256'][:12]}{src(r)}" for r in diff["extra"]]
    L.append(f"renamed (same content, different name): {len(diff['renamed'])}")
    L += [f"  ~ {', '.join(r['theirs'])} -> {', '.join(r['ours'])}  sha256 {r['sha256'][:12]}" for r in diff["renamed"]]
    L.append("IDENTICAL" if is_identical(diff) else "DIFFERENT")
    return "\n".join(L)


def run_compare(cfg: dict, other: str, ours: Optional[str] = None) -> int:
    """`ramz compare-manifest OTHER [--ours PATH]`. Exit 0 = identical, 4 = differences, 1 = unreadable input."""
    ours_path = Path(ours) if ours else resolve_path(cfg, "raw_manifest")
    try:
        a, b = read_manifest(ours_path), read_manifest(other)
    except ManifestError as e:
        print(f"compare-manifest: {e}")
        return 1

    def label(p: Path) -> str:
        p = p.resolve()
        try:
            return p.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return str(p)

    diff = compare(a, b)
    print(format_diff(diff, label(ours_path), label(Path(other))))
    return 0 if is_identical(diff) else 4
