"""Load configs/pipeline.yaml and hash it.

Every stage records the hash of the config sections it depends on. A cached output is reused only
when its stored hash matches, so changing a parameter re-runs exactly the stages it affects.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "pipeline.yaml"


class ConfigError(ValueError):
    """The config file is missing, unreadable or lacks a required section."""


REQUIRED_SECTIONS = ("seed", "paths", "ingest", "decode", "audio", "sessions", "quality", "runtime")


def load_config(path: Optional[str | Path] = None) -> dict[str, Any]:
    """Read the YAML config. Relative paths in `paths:` stay relative; use `resolve_path` to anchor them."""
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    with p.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ConfigError(f"{p}: top level must be a mapping")
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"{p}: missing section(s): {', '.join(missing)}")
    cfg = copy.deepcopy(cfg)
    cfg["_source"] = str(p)
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Absolute path for cfg['paths'][key], relative paths anchored at the repo root."""
    try:
        value = cfg["paths"][key]
    except KeyError as e:
        raise ConfigError(f"paths.{key} is not set in the config") from e
    p = Path(value)
    return p if p.is_absolute() else REPO_ROOT / p


def config_hash(cfg: dict[str, Any], sections: Optional[Iterable[str]] = None, length: int = 12) -> str:
    """Short sha256 of the canonical JSON of the given sections (all sections if None).

    Keys starting with '_' (e.g. '_source') are bookkeeping and never part of the hash, so the
    same parameters give the same hash wherever the file lives. Key order does not matter.
    """
    keys = sorted(k for k in cfg if not k.startswith("_")) if sections is None else list(sections)
    missing = [k for k in keys if k not in cfg]
    if missing:
        raise ConfigError(f"cannot hash missing section(s): {', '.join(missing)}")
    payload = {k: cfg[k] for k in keys}
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:length]
