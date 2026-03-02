"""
utils.py
========
Shared logging setup and path helpers for the dataset preparation pipeline.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path


def setup_logging(verbose: bool = False) -> None:
    """Configure root logger with timestamp + level prefix."""
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt, stream=sys.stdout)


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it doesn't exist; return path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
