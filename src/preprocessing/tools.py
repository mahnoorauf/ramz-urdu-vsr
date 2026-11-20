"""Find external tools (ffmpeg, ffprobe) and report their versions."""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Optional


class ToolNotFound(RuntimeError):
    pass


@lru_cache(maxsize=None)
def find_tool(name: str) -> str:
    """Path of `name` on PATH, or (Windows) in the winget Gyan.FFmpeg folder when PATH is stale
    (right after `winget install`, until the terminal/editor is restarted)."""
    p = shutil.which(name)
    if p:
        return p
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        hits = sorted(glob.glob(str(base / "Gyan.FFmpeg*" / "**" / "bin" / f"{name}.exe"), recursive=True))
        if hits:
            return hits[-1]
    raise ToolNotFound(f"{name} not found. Install ffmpeg (Windows: winget install Gyan.FFmpeg) and restart the terminal.")


def tool_version(name: str) -> Optional[str]:
    """First line of `<tool> -version`, or None when the tool is missing or fails."""
    try:
        out = subprocess.run([find_tool(name), "-version"], capture_output=True, text=True, timeout=30)
    except (ToolNotFound, OSError, subprocess.TimeoutExpired):
        return None
    line = (out.stdout or "").splitlines()[:1]
    return line[0].strip() if line else None
