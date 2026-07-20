"""Data splitter for mlforge — train/val/test split with stratification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils import get_logger

logger = get_logger("data.splitter")


@dataclass
class SplitResult:
    """Container for the four split arrays + metadata."""

    X_train: pd.DataFrame
    X_val: Optional[pd.DataFrame]
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: Optional[pd.Series]
    y_test: pd.Series
    stratified: bool
    train_size: int
    val_size: int
    test_size: int

    def __iter__(self):
        """Unpack as (X_train, X_val, X_test, y_train, y_val, y_test)."""
        return iter((self.X_train, self.X_val, self.X_test,
                     self.y_train, self.y_val, self.y_test))


class DataSplitter:
    """Split a DataFrame into train/val/test sets.

    Parameters
    ----------
    test_size : float
        Fraction of the full dataset reserved for the test set.
    val_size : float
        Fraction of the **full dataset** reserved for validation. If 0, no
        validation split is produced (``X_val``/``y_val`` will be ``None``).
    random_state : int
        Seed for reproducibility.
    stratify : bool or None
        If ``None`` (auto), stratify when the task is classification and the
        target has a small number of classes. If ``True``/``False``, force.
    """

    def __init__(
        self,
        test_size: float = 0.2,
        val_size: float = 0.0,
        random_state: int = 42,
        stratify: Optional[bool] = None,
    ):
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.stratify = stratify

    def split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        task: str = "classification",
    ) -> SplitResult:
        """Split *X* / *y* into train/val/test.

        Returns
        -------
        SplitResult
        """
        stratify_target = self._decide_stratify(y, task)
        n = len(X)
        test_n = int(n * self.test_size)

        # First split: train+val vs test.
        strat1 = y if stratify_target else None
        X_trv, X_test, y_trv, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=strat1,
        )

        X_val = y_val = None
        if self.val_size and self.val_size > 0:
            # val_size is relative to the full dataset; convert to relative of trv.
            remaining = len(X_trv)
            val_n = int(n * self.val_size)
            val_frac = val_n / remaining if remaining else 0.0
            val_frac = min(max(val_frac, 1e-6), 0.999)
            strat2 = y_trv if stratify_target else None
            X_train, X_val, y_train, y_val = train_test_split(
                X_trv, y_trv, test_size=val_frac,
                random_state=self.random_state, stratify=strat2,
            )
        else:
            X_train, y_train = X_trv, y_trv

        result = SplitResult(
            X_train=X_train, X_val=X_val, X_test=X_test,
            y_train=y_train, y_val=y_val, y_test=y_test,
            stratified=stratify_target,
            train_size=len(X_train), val_size=len(X_val) if X_val is not None else 0,
            test_size=len(X_test),
        )
        logger.info(
            "Split: train=%d, val=%s, test=%d (stratified=%s)",
            result.train_size, result.val_size, result.test_size, result.stratified,
        )
        return result

    def _decide_stratify(self, y: pd.Series, task: str) -> bool:
        """Decide whether to stratify."""
        if self.stratify is not None:
            return bool(self.stratify)
        # Auto: stratify for classification with reasonable class count.
        if task != "classification":
            return False
        n_unique = int(y.nunique())
        # Need at least 2 classes and enough samples per class.
        counts = y.value_counts()
        min_count = int(counts.min()) if len(counts) else 0
        return n_unique >= 2 and min_count >= 2


__all__ = ["SplitResult", "DataSplitter"]
