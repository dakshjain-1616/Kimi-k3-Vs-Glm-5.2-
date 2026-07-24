"""Structured logging setup for MLForge."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"

_configured = False


def setup_logging(level: int = logging.INFO, log_file: Optional[str | Path] = None) -> None:
    """Configure root 'mlforge' logger with console + optional file handler."""
    global _configured
    logger = logging.getLogger("mlforge")
    logger.setLevel(level)
    if _configured:
        return

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    logger.addHandler(console)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path)
        fh.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
        logger.addHandler(fh)

    logger.propagate = False
    _configured = True


def get_logger(name: str = "mlforge") -> logging.Logger:
    """Return a namespaced child logger (auto-configures on first use)."""
    if not _configured:
        setup_logging()
    if name == "mlforge" or name.startswith("mlforge."):
        return logging.getLogger(name)
    return logging.getLogger(f"mlforge.{name}")
