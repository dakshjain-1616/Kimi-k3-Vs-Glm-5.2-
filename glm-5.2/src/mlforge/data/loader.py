"""Data loader for mlforge — load CSV/parquet/json with auto dtype inference."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import pandas as pd

from ..utils import get_logger

logger = get_logger("data.loader")

PathLike = Union[str, Path]

_FORMAT_READERS = {
    "csv": pd.read_csv,
    "parquet": pd.read_parquet,
    "json": pd.read_json,
}


def _detect_format(path: Path) -> str:
    """Infer the file format from its extension."""
    suffix = path.suffix.lower().lstrip(".")
    if suffix in ("csv", "tsv"):
        return "csv"
    if suffix in ("parquet", "pq"):
        return "parquet"
    if suffix in ("json", "jsonl"):
        return "json"
    raise ValueError(f"Cannot infer format from extension '{path.suffix}' for {path}")


def load_data(
    path: PathLike,
    format: str = "auto",
    target: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """Load a dataset from *path* into a :class:`pandas.DataFrame`.

    Parameters
    ----------
    path : path-like
        Path to the data file (CSV, parquet, or JSON).
    format : str
        ``"auto"`` to infer from extension, or one of ``csv|parquet|json``.
    target : str, optional
        If given, the target column is moved to the last position for
        convenience (it is not dropped).
    **kwargs
        Extra keyword arguments forwarded to the underlying pandas reader.

    Returns
    -------
    pandas.DataFrame
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")

    fmt = format if format != "auto" else _detect_format(p)
    reader = _FORMAT_READERS.get(fmt)
    if reader is None:
        raise ValueError(f"Unsupported format '{fmt}'. Use csv, parquet, or json.")

    logger.info("Loading dataset from %s (format=%s)", p, fmt)

    # CSV-specific defaults that improve type inference.
    if fmt == "csv":
        kwargs.setdefault("na_values", ["", "NA", "N/A", "null", "NaN", "None", "?"])
        kwargs.setdefault("keep_default_na", True)

    df = reader(p, **kwargs)

    # Reorder so target is last (convention used throughout mlforge).
    if target is not None and target in df.columns:
        cols = [c for c in df.columns if c != target] + [target]
        df = df[cols]

    logger.info("Loaded %s with shape %s", p.name, df.shape)
    return df


def load_or_synthesize(path: Optional[PathLike], n_samples: int = 200) -> pd.DataFrame:
    """Load *path* if it exists, otherwise synthesize a small demo dataset.

    The synthetic dataset mimics Titanic structure for quick smoke tests.
    """
    if path is not None and Path(path).exists():
        return load_data(path)

    logger.warning("No dataset at %s — synthesizing %d demo rows.", path, n_samples)
    import numpy as np

    rng = np.random.RandomState(42)
    n = n_samples
    df = pd.DataFrame(
        {
            "pclass": rng.choice([1, 2, 3], size=n, p=[0.2, 0.25, 0.55]),
            "sex": rng.choice(["male", "female"], size=n, p=[0.6, 0.4]),
            "age": rng.normal(35, 12, size=n).clip(0.5, 80),
            "sibsp": rng.poisson(0.5, size=n),
            "parch": rng.poisson(0.3, size=n),
            "fare": rng.lognormal(3.0, 0.8, size=n).clip(0, 500),
            "embarked": rng.choice(["S", "C", "Q"], size=n, p=[0.7, 0.2, 0.1]),
            "survived": rng.choice([0, 1], size=n, p=[0.6, 0.4]),
        }
    )
    # Inject some missing values for realism.
    for col in ["age", "embarked"]:
        mask = rng.rand(n) < 0.05
        df.loc[mask, col] = None
    return df


__all__ = ["load_data", "load_or_synthesize"]
