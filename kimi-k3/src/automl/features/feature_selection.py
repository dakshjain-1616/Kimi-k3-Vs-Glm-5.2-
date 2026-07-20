"""Optional feature selection: variance threshold + correlation filter."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold


def apply_variance_threshold(X: np.ndarray, threshold: float = 0.0):
    """Returns (X_filtered, support_mask). Fit on training data only."""
    sel = VarianceThreshold(threshold=threshold)
    X_new = sel.fit_transform(X)
    return X_new, sel.get_support()
