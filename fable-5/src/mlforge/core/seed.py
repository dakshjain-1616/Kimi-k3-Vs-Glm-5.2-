"""Global deterministic seeding for full reproducibility."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int = 42) -> int:
    """Seed python, numpy and hash seed. Returns the seed for chaining.

    Model-level seeds (sklearn/xgboost/lightgbm/catboost random_state) and the
    Optuna sampler seed are set separately from config, all deriving from the
    same global seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return seed
