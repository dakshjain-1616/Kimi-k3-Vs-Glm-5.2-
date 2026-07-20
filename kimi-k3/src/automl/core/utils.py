"""Utility helpers: global seeding, timing, directory management."""

from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from automl.core.constants import DEFAULT_RANDOM_SEED


def set_global_seed(seed: int = DEFAULT_RANDOM_SEED) -> int:
    """Seed python's random and numpy for deterministic results."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@contextmanager
def timer(label: str, logger=None):
    start = time.time()
    yield
    elapsed = time.time() - start
    msg = f"{label} completed in {elapsed:.2f}s"
    (logger.info if logger else print)(msg)
