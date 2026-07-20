"""Automated exploratory data analysis.

Generates summary statistics and a standard set of plots into
reports/eda/: correlation heatmap, missing-value bar chart, numeric
distributions, and target analysis (class balance or target histogram).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from automl.core.utils import ensure_dir
from automl.detection.dataset_detector import FeatureMetadata


def generate_eda(df: pd.DataFrame, meta: FeatureMetadata,
                 output_dir: str | Path = "reports/eda") -> dict:
    out = ensure_dir(output_dir)
    artifacts: list[str] = []

    # --- summary statistics ---
    summary = df.describe(include="all").transpose()
    summary_path = out / "summary_statistics.csv"
    summary.to_csv(summary_path)
    artifacts.append(str(summary_path))

    # --- missing values ---
    if meta.missing_fraction:
        miss = pd.Series(meta.missing_fraction).sort_values(ascending=False)
        miss = miss[miss > 0]
        if not miss.empty:
            fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(miss))))
            miss.plot.barh(ax=ax, color="#d62728")
            ax.set_title("Missing-value fraction by column")
            ax.set_xlabel("Fraction missing")
            fig.tight_layout()
            p = out / "missing_values.png"
            fig.savefig(p, dpi=120)
            plt.close(fig)
            artifacts.append(str(p))

    # --- correlation heatmap (numeric only) ---
    if len(meta.numeric_columns) >= 2:
        corr = df[meta.numeric_columns].corr(numeric_only=True)
        fig, ax = plt.subplots(figsize=(min(12, 1 + len(corr)), min(10, 1 + len(corr))))
        sns.heatmap(corr, annot=len(corr) <= 12, fmt=".2f", cmap="coolwarm",
                    center=0, ax=ax, square=True)
        ax.set_title("Numeric feature correlation")
        fig.tight_layout()
        p = out / "correlation_heatmap.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        artifacts.append(str(p))

    # --- numeric distributions ---
    if meta.numeric_columns:
        cols = meta.numeric_columns[:12]
        n = len(cols)
        fig, axes = plt.subplots(int(np.ceil(n / 3)), 3,
                                 figsize=(12, 3 * int(np.ceil(n / 3))))
        axes = np.atleast_1d(axes).ravel()
        for ax, col in zip(axes, cols):
            df[col].dropna().hist(ax=ax, bins=30, color="#1f77b4")
            ax.set_title(col)
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle("Numeric feature distributions", y=1.0)
        fig.tight_layout()
        p = out / "numeric_distributions.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        artifacts.append(str(p))

    # --- target analysis ---
    y = df[meta.target_column]
    fig, ax = plt.subplots(figsize=(7, 4))
    if meta.task == "classification":
        y.value_counts().plot.bar(ax=ax, color="#2ca02c")
        ax.set_title(f"Target class balance: {meta.target_column}")
        ax.set_ylabel("count")
    else:
        y.dropna().hist(ax=ax, bins=40, color="#2ca02c")
        ax.set_title(f"Target distribution: {meta.target_column}")
    fig.tight_layout()
    p = out / "target_analysis.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    artifacts.append(str(p))

    return {
        "summary_statistics_path": str(summary_path),
        "artifacts": artifacts,
        "n_rows": len(df),
        "n_columns": int(df.shape[1]),
        "missing_fraction": meta.missing_fraction,
        "task": meta.task,
    }
