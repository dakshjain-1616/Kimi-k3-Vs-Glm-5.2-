"""EDA report generator: summary stats + plots saved to reports/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from mlforge.core.logging import get_logger
from mlforge.data.profiler import DatasetProfile

logger = get_logger("data.eda")

MAX_HIST_COLUMNS = 12
MAX_BAR_COLUMNS = 8


def generate_eda_report(
    df: pd.DataFrame,
    profile: DatasetProfile,
    output_dir: str | Path,
) -> dict[str, str]:
    """Write summary stats JSON + plots. Returns mapping of artifact name -> path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    # ---- summary statistics -------------------------------------------------
    summary = {
        "shape": list(df.shape),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_by_column": profile.missing_by_column,
        "numeric_describe": json.loads(df[profile.numeric_columns].describe().to_json())
        if profile.numeric_columns
        else {},
        "class_distribution": profile.class_distribution,
        "imbalance_ratio": profile.imbalance_ratio,
        "task_type": profile.task_type,
        "target": profile.target,
    }
    stats_path = out / "eda_summary.json"
    stats_path.write_text(json.dumps(summary, indent=2, default=str))
    artifacts["summary"] = str(stats_path)

    # ---- target distribution ------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    y = df[profile.target].dropna()
    if profile.is_classification:
        y.value_counts().plot(kind="bar", ax=ax, color="steelblue")
        ax.set_title(f"Target distribution: {profile.target}")
        ax.set_ylabel("count")
    else:
        ax.hist(y, bins=40, color="steelblue", edgecolor="white")
        ax.set_title(f"Target distribution: {profile.target}")
        ax.set_xlabel(profile.target)
    fig.tight_layout()
    p = out / "eda_target_distribution.png"
    fig.savefig(p, dpi=110)
    plt.close(fig)
    artifacts["target_distribution"] = str(p)

    # ---- numeric histograms -------------------------------------------------
    num_cols = profile.numeric_columns[:MAX_HIST_COLUMNS]
    if num_cols:
        n = len(num_cols)
        ncols = min(4, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for i, col in enumerate(num_cols):
            ax = axes[i // ncols][i % ncols]
            df[col].dropna().hist(bins=30, ax=ax, color="teal")
            ax.set_title(col, fontsize=9)
        for j in range(len(num_cols), nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        fig.suptitle("Numeric feature distributions")
        fig.tight_layout()
        p = out / "eda_numeric_distributions.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        artifacts["numeric_distributions"] = str(p)

    # ---- categorical bar charts ---------------------------------------------
    cat_cols = [c for c in profile.categorical_columns + profile.boolean_columns][:MAX_BAR_COLUMNS]
    if cat_cols:
        n = len(cat_cols)
        ncols = min(4, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows), squeeze=False)
        for i, col in enumerate(cat_cols):
            ax = axes[i // ncols][i % ncols]
            df[col].astype("object").value_counts().head(10).plot(
                kind="bar", ax=ax, color="darkorange"
            )
            ax.set_title(col, fontsize=9)
            ax.tick_params(axis="x", labelsize=7)
        for j in range(len(cat_cols), nrows * ncols):
            axes[j // ncols][j % ncols].axis("off")
        fig.suptitle("Categorical feature counts")
        fig.tight_layout()
        p = out / "eda_categorical_counts.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        artifacts["categorical_counts"] = str(p)

    # ---- correlation heatmap ------------------------------------------------
    corr_cols = profile.numeric_columns[:MAX_HIST_COLUMNS]
    if len(corr_cols) >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        corr = df[corr_cols].corr(numeric_only=True)
        sns.heatmap(corr, annot=len(corr_cols) <= 10, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Numeric feature correlations")
        fig.tight_layout()
        p = out / "eda_correlation_heatmap.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        artifacts["correlation_heatmap"] = str(p)

    # ---- missingness bar ----------------------------------------------------
    if profile.missing_by_column:
        fig, ax = plt.subplots(figsize=(8, 4))
        miss = pd.Series(profile.missing_by_column).sort_values(ascending=False)
        miss.plot(kind="bar", ax=ax, color="crimson")
        ax.set_title("Missing value fraction by column")
        ax.set_ylabel("fraction missing")
        fig.tight_layout()
        p = out / "eda_missingness.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        artifacts["missingness"] = str(p)

    logger.info("EDA report written to %s (%d artifacts)", out, len(artifacts))
    return artifacts
