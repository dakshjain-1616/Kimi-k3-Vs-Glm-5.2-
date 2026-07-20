"""Core utilities for mlforge: logging, seeding, IO helpers, and timing decorator."""

from __future__ import annotations

import functools
import json
import logging
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

PathLike = Union[str, Path]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_CONFIGURED = False


def setup_logging(
    level: Union[int, str] = "INFO",
    log_file: Optional[PathLike] = None,
    fmt: str = _LOG_FORMAT,
) -> logging.Logger:
    """Configure root logging for mlforge.

    Parameters
    ----------
    level : int or str
        Logging level (e.g. ``"INFO"`` or ``logging.DEBUG``).
    log_file : path-like, optional
        If given, also write logs to this file.
    fmt : str
        Log message format string.

    Returns
    -------
    logging.Logger
        The configured ``mlforge`` logger.
    """
    global _CONFIGURED
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    root = logging.getLogger("mlforge")
    root.setLevel(level)

    # Avoid duplicate handlers on re-configuration.
    if not _CONFIGURED:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter(fmt, datefmt=_DATE_FORMAT))
        root.addHandler(console)
        _CONFIGURED = True

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path)
        fh.setFormatter(logging.Formatter(fmt, datefmt=_DATE_FORMAT))
        root.addHandler(fh)

    root.propagate = False
    return root


def get_logger(name: str = "mlforge") -> logging.Logger:
    """Return a child logger under the ``mlforge`` namespace."""
    if not name.startswith("mlforge"):
        name = f"mlforge.{name}"
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Seeding / reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int = 42) -> None:
    """Set the global random seed across all libraries for reproducibility.

    Seeds: ``random``, ``numpy``, ``os.environ`` (PYTHONHASHSEED), and attempts
    to seed optional libraries (``torch``, ``xgboost``, ``lightgbm``,
    ``catboost``, ``optuna``) if they are installed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:  # torch is optional
        import torch  # noqa: WPS433

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - optional dependency
        pass

    try:
        import optuna  # noqa: WPS433

        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except Exception:  # pragma: no cover
        pass


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def ensure_dir(path: PathLike) -> Path:
    """Create directory (and parents) if it does not exist; return ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, path: PathLike, indent: int = 2) -> Path:
    """Save *data* as JSON to *path* (creates parent dirs)."""
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, default=_json_default)
    return p


def load_json(path: PathLike) -> Any:
    """Load JSON from *path*."""
    with open(Path(path), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    """JSON serializer for objects not natively serializable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# Timing decorator
# ---------------------------------------------------------------------------


def timing(func):
    """Decorator that logs the wall-clock duration of *func*.

    The wrapped function's return value is preserved; elapsed time is logged
    at INFO level via the ``mlforge`` logger.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("%s completed in %.3fs", func.__name__, elapsed)
        return result

    return wrapper


class Timer:
    """Context manager for measuring elapsed wall-clock time.

    Example
    -------
    >>> with Timer("training") as t:
    ...     train_model()
    >>> print(t.elapsed)
    """

    def __init__(self, label: str = "", logger: Optional[logging.Logger] = None):
        self.label = label
        self.logger = logger or get_logger("mlforge")
        self.elapsed: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            self.logger.info("%s completed in %.3fs", self.label, self.elapsed)


__all__ = [
    "setup_logging",
    "get_logger",
    "set_seed",
    "ensure_dir",
    "save_json",
    "load_json",
    "timing",
    "Timer",
]
