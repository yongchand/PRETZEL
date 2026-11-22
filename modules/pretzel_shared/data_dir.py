#!/usr/bin/env python3
"""Shared defaults for the external Pretzel data store."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "configured_data_dir",
    "data_path",
    "input_path",
]


def configured_data_dir(explicit: Path | None = None) -> Path | None:
    """The central data dir, from an explicit path or environment."""
    if explicit is not None:
        return explicit.expanduser()
    raw = os.environ.get("PRETZEL_DATA_DIR") or os.environ.get("PRETZEL_EXTERNAL_ROOT")
    return Path(raw).expanduser() if raw else None


def data_path(relative: str, *, data_dir: Path | None = None,
              legacy: Path | None = None) -> Path:
    """A default output path under the central store, else a legacy fallback."""
    root = configured_data_dir(data_dir)
    if root is not None:
        return root / relative
    if legacy is None:
        raise ValueError(f"no legacy fallback for {relative}")
    return legacy


def input_path(relative: str, *, data_dir: Path | None = None,
               legacy: Path | None = None) -> Path:
    """A default input path under the central store, else a legacy fallback."""
    return data_path(relative, data_dir=data_dir, legacy=legacy)
