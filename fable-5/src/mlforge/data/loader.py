"""Dataset loading: CSV/parquet files + built-in demo fetchers.

Built-in fetchers cache to ``datasets/`` so repeated runs are offline-safe.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mlforge.core.logging import get_logger

logger = get_logger("data.loader")

BUILTIN_PREFIX = "builtin:"


def _fetch_titanic(cache_dir: Path) -> pd.DataFrame:
    """Titanic dataset via seaborn (bundled/GitHub) with OpenML fallback."""
    cache = cache_dir / "titanic.csv"
    if cache.exists():
        return pd.read_csv(cache)
    try:
        import seaborn as sns

        df = sns.load_dataset("titanic")
    except Exception as exc:  # network fallback
        logger.warning("seaborn titanic fetch failed (%s); trying OpenML", exc)
        from sklearn.datasets import fetch_openml

        bunch = fetch_openml("titanic", version=1, as_frame=True, parser="auto")
        df = bunch.frame.rename(columns=str.lower)
        df["survived"] = df["survived"].astype(int)
    # Drop leakage/duplicate columns from the seaborn variant if present.
    for col in ("alive",):  # 'alive' is a string mirror of 'survived'
        if col in df.columns:
            df = df.drop(columns=[col])
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    logger.info("Cached titanic to %s (%d rows)", cache, len(df))
    return df


def _fetch_california_housing(cache_dir: Path) -> pd.DataFrame:
    cache = cache_dir / "california_housing.csv"
    if cache.exists():
        return pd.read_csv(cache)
    from sklearn.datasets import fetch_california_housing

    bunch = fetch_california_housing(as_frame=True)
    df = bunch.frame  # includes MedHouseVal target
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    logger.info("Cached california_housing to %s (%d rows)", cache, len(df))
    return df


_BUILTINS = {
    "titanic": _fetch_titanic,
    "california_housing": _fetch_california_housing,
}


def load_dataset(
    source: str,
    cache_dir: str | Path = "datasets",
    datetime_columns: list[str] | None = None,
    drop_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load a dataset from a file path or a ``builtin:<name>`` fetcher."""
    cache_dir = Path(cache_dir)
    if source.startswith(BUILTIN_PREFIX):
        name = source[len(BUILTIN_PREFIX):]
        if name not in _BUILTINS:
            raise ValueError(f"Unknown builtin dataset '{name}'. Available: {sorted(_BUILTINS)}")
        df = _BUILTINS[name](cache_dir)
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        if path.suffix.lower() in {".parquet", ".pq"}:
            df = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported dataset format: {path.suffix} (use CSV or parquet)")

    if drop_columns:
        existing = [c for c in drop_columns if c in df.columns]
        df = df.drop(columns=existing)
    if datetime_columns:
        for col in datetime_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    logger.info("Loaded dataset from %s: shape=%s", source, df.shape)
    return df
