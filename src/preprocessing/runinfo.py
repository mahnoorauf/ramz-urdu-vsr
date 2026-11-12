"""Reproducibility metadata recorded with every output: git commit, package and tool versions, config hash."""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Optional

from .config import REPO_ROOT, config_hash
from .tools import tool_version

KEY_PACKAGES = ("numpy", "scipy", "opencv-contrib-python", "mediapipe", "pandas", "pyarrow", "PyYAML",
                "faster-whisper", "torch")


def git_commit() -> dict[str, Any]:
    """Short commit hash and whether the working tree has uncommitted changes."""
    def git(*args):
        r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    commit = git("rev-parse", "--short=12", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def package_versions(names: Iterable[str] = KEY_PACKAGES) -> dict[str, Optional[str]]:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def run_metadata(cfg: dict[str, Any], stage: str, sections: Optional[Iterable[str]] = None) -> dict[str, Any]:
    """Everything needed to reproduce an output of `stage`."""
    g = git_commit()
    return {
        "stage": stage,
        "config_hash": config_hash(cfg, sections),
        "config_sections": sorted(sections) if sections is not None else "all",
        "seed": cfg.get("seed"),
        "git_commit": g["commit"],
        "git_dirty": g["dirty"],
        "python": platform.python_version(),
        "packages": {k: v for k, v in package_versions().items() if v},
        "ffmpeg": tool_version("ffmpeg"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_sidecar(path: Path, meta: dict[str, Any]) -> None:
    """Write output metadata next to an output file (e.g. <clip_id>.json beside <clip_id>.npz)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # atomic: a crash never leaves a half-written sidecar that looks "done"


def is_current(sidecar: Path, expected_hash: str, outputs: Iterable[Path] = ()) -> bool:
    """True when the sidecar exists, records `expected_hash`, and every listed output exists."""
    if not sidecar.is_file() or not all(Path(o).exists() for o in outputs):
        return False
    try:
        return json.loads(sidecar.read_text(encoding="utf-8")).get("config_hash") == expected_hash
    except (OSError, json.JSONDecodeError):
        return False
