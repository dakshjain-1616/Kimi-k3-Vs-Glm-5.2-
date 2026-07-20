"""Feature scaling for mlforge — Standard, MinMax, Robust, None (passthrough)."""

from __future__ import annotations

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from ..utils import get_logger

logger = get_logger("features.scaling")


class PassthroughScaler(BaseEstimator, TransformerMixin):
    """No-op scaler that returns the input unchanged."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


def select_scaler(strategy: str = "auto", task: str = "classification") -> str:
    """Return the scaler name to use.

    Parameters
    ----------
    strategy : str
        ``auto|standard|minmax|robust|none``.
    task : str
        ``classification`` or ``regression`` (affects auto choice).

    Returns
    -------
    str
        One of ``standard|minmax|robust|none``.
    """
    if strategy != "auto":
        return strategy
    # Auto: robust is a safe default that resists outliers.
    return "robust"


def build_scaler(name: str, **kwargs) -> BaseEstimator:
    """Instantiate a scaler by name."""
    if name == "standard":
        return StandardScaler(**kwargs)
    if name == "minmax":
        return MinMaxScaler(**kwargs)
    if name == "robust":
        return RobustScaler(**kwargs)
    if name in ("none", "passthrough"):
        return PassthroughScaler()
    raise ValueError(f"Unknown scaler '{name}'")


__all__ = ["PassthroughScaler", "select_scaler", "build_scaler"]
