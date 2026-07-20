"""Train / validation / test splitting with stratification and seeding."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from automl.core.constants import TASK_CLASSIFICATION


def split_data(X: pd.DataFrame, y: pd.Series, task: str, test_size: float = 0.15,
               val_size: float = 0.15, stratify: bool = True,
               seed: int = 42) -> dict[str, pd.DataFrame | pd.Series]:
    """Three-way split. Stratified for classification when possible."""
    use_strat = stratify and task == TASK_CLASSIFICATION and y.value_counts().min() >= 2

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed,
        stratify=y if use_strat else None)

    rel_val = val_size / (1.0 - test_size)
    use_strat_val = use_strat and y_temp.value_counts().min() >= 2
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=rel_val, random_state=seed,
        stratify=y_temp if use_strat_val else None)

    return {"X_train": X_train, "X_val": X_val, "X_test": X_test,
            "y_train": y_train, "y_val": y_val, "y_test": y_test}
