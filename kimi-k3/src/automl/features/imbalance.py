"""Class-imbalance handling.

Two strategies:
- class_weight: models are constructed with class_weight='balanced' where
  supported (handled inside model wrappers — nothing to resample).
- smote: synthetic oversampling applied ONLY to the training folds, never
  to validation/test, to prevent leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def apply_smote(X_train: np.ndarray, y_train: pd.Series, seed: int = 42):
    from imblearn.over_sampling import SMOTE
    sm = SMOTE(random_state=seed)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    return X_res, pd.Series(y_res, name=y_train.name)
