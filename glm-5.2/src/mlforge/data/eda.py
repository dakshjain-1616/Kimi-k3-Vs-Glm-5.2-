"""Exploratory Data Analysis (EDA) for mlforge — generate reports + plots."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..utils import ensure_dir, get_logger
from .detector import DetectionResult

logger = get_logger("data.eda")

PathLike = Union[str, Path]


@dataclass
class EDASummary:
    """Summary statistics produced by :class:`EDAReport`."""

    n_rows: int = 0
    n_cols: int = 0
    n_numeric: int = 0
    n_categorical: int = 0
    n_boolean: int = 0
    n_datetime: int = 0
    n_duplicates: int = 0
    total_missing: int = 0
    missing_by_column: Dict[str, float] = field(default_factory=dict)
    describe_numeric: Optional[pd.DataFrame] = None
    describe_categorical: Optional[pd.DataFrame] = None
    target_distribution: Optional[Dict] = None
    correlation_target: Optional[Dict[str, float]] = None


class EDAReport:
    """Generate an EDA report (markdown + PNG plots) for a DataFrame.

    Produces, in *report_dir*:
    - ``eda_report.md`` — textual summary.
    - ``distribution_<col>.png`` — per-column distribution plots.
    - ``correlation_heatmap.png`` — numeric correlation heatmap.
    - ``missing_heatmap.png`` — missing-value heatmap.
    - ``target_distribution.png`` — target distribution plot.
    """

    def __init__(self, report_dir: PathLike = "reports", max_dist_plots: int = 12):
        self.report_dir = Path(report_dir)
        self.max_dist_plots = max_dist_plots

    def generate(
        self,
        df: pd.DataFrame,
        detection: Optional[DetectionResult] = None,
        target: Optional[str] = None,
        task: Optional[str] = None,
    ) -> EDASummary:
        """Run EDA and write artifacts. Returns an :class:`EDASummary`."""
        ensure_dir(self.report_dir)
        summary = self._compute_summary(df, detection, target, task)
        self._plot_distributions(df, detection)
        self._plot_correlation(df, detection)
        self._plot_missing(df)
        if target is not None:
            self._plot_target(df, target, task)
        self._write_markdown(df, summary, detection, target, task)
        logger.info("EDA report written to %s", self.report_dir)
        return summary

    # ------------------------------------------------------------------
    def _compute_summary(
        self, df, detection, target, task
    ) -> EDASummary:
        summary = EDASummary()
        summary.n_rows = len(df)
        summary.n_cols = len(df.columns)
        if detection is not None:
            summary.n_numeric = len(detection.numerical)
            summary.n_categorical = len(detection.categorical)
            summary.n_boolean = len(detection.boolean)
            summary.n_datetime = len(detection.datetime)
        summary.n_duplicates = int(df.duplicated().sum())
        summary.total_missing = int(df.isna().sum().sum())
        summary.missing_by_column = {
            col: float(ratio) for col, ratio in (df.isna().mean()).items() if ratio > 0
        }
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            summary.describe_numeric = df[numeric_cols].describe()
        cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
        if cat_cols:
            summary.describe_categorical = df[cat_cols].describe(include="all")
        if target is not None and target in df.columns:
            vc = df[target].value_counts(dropna=False)
            summary.target_distribution = vc.to_dict()
            if target in numeric_cols and len(numeric_cols) > 1:
                corr = df[numeric_cols].corr()[target].drop(labels=[target], errors="ignore")
                summary.correlation_target = {k: float(v) for k, v in corr.items()}
        return summary

    # ------------------------------------------------------------------
    def _plot_distributions(self, df, detection):
        cols = list(df.columns)
        if detection is not None:
            # Prioritize numeric then categorical.
            cols = detection.numerical + detection.categorical + detection.boolean
        cols = cols[: self.max_dist_plots]
        for col in cols:
            try:
                fig, ax = plt.subplots(figsize=(6, 4))
                if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                    df[col].dropna().astype(float).hist(bins=30, ax=ax, color="steelblue", edgecolor="white")
                    ax.set_title(f"Distribution: {col}")
                    ax.set_xlabel(col)
                    ax.set_ylabel("count")
                else:
                    vc = df[col].value_counts(dropna=False).head(20)
                    vc.plot.bar(ax=ax, color="steelblue")
                    ax.set_title(f"Distribution: {col}")
                    ax.set_ylabel("count")
                    ax.tick_params(axis="x", rotation=45)
                fig.tight_layout()
                fig.savefig(self.report_dir / f"distribution_{col}.png", dpi=100)
                plt.close(fig)
            except Exception as exc:  # pragma: no cover - plotting robustness
                logger.warning("Could not plot distribution for '%s': %s", col, exc)

    def _plot_correlation(self, df, detection):
        numeric = df.select_dtypes(include=[np.number])
        if numeric.shape[1] < 2:
            return
        try:
            fig, ax = plt.subplots(figsize=(8, 6))
            corr = numeric.corr()
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                        ax=ax, square=True, cbar_kws={"shrink": 0.8})
            ax.set_title("Correlation Heatmap")
            fig.tight_layout()
            fig.savefig(self.report_dir / "correlation_heatmap.png", dpi=100)
            plt.close(fig)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot correlation heatmap: %s", exc)

    def _plot_missing(self, df):
        if df.isna().sum().sum() == 0:
            return
        try:
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.heatmap(df.isna(), cbar=False, yticklabels=False, cmap="viridis", ax=ax)
            ax.set_title("Missing Value Heatmap")
            fig.tight_layout()
            fig.savefig(self.report_dir / "missing_heatmap.png", dpi=100)
            plt.close(fig)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot missing heatmap: %s", exc)

    def _plot_target(self, df, target, task):
        try:
            fig, ax = plt.subplots(figsize=(6, 4))
            if task == "regression" or pd.api.types.is_numeric_dtype(df[target]):
                df[target].dropna().hist(bins=30, ax=ax, color="coral", edgecolor="white")
                ax.set_xlabel(target)
            else:
                df[target].value_counts(dropna=False).plot.bar(ax=ax, color="coral")
                ax.tick_params(axis="x", rotation=0)
            ax.set_title(f"Target Distribution: {target}")
            ax.set_ylabel("count")
            fig.tight_layout()
            fig.savefig(self.report_dir / "target_distribution.png", dpi=100)
            plt.close(fig)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not plot target distribution: %s", exc)

    # ------------------------------------------------------------------
    def _write_markdown(self, df, summary, detection, target, task):
        lines = [
            "# EDA Report",
            "",
            f"- **Rows:** {summary.n_rows}",
            f"- **Columns:** {summary.n_cols}",
            f"- **Numeric:** {summary.n_numeric}  "
            f"**Categorical:** {summary.n_categorical}  "
            f"**Boolean:** {summary.n_boolean}  "
            f"**Datetime:** {summary.n_datetime}",
            f"- **Duplicate rows:** {summary.n_duplicates}",
            f"- **Total missing cells:** {summary.total_missing}",
            "",
            "## Missing Values by Column",
            "",
        ]
        if summary.missing_by_column:
            lines.append("| Column | Missing Ratio |")
            lines.append("|--------|--------------|")
            for col, ratio in sorted(summary.missing_by_column.items(), key=lambda x: -x[1]):
                lines.append(f"| {col} | {ratio:.2%} |")
        else:
            lines.append("_No missing values._")

        if target is not None and summary.target_distribution is not None:
            lines += ["", "## Target Distribution", ""]
            lines.append(f"**Target:** `{target}`  **Task:** `{task}`")
            lines.append("")
            lines.append("| Value | Count |")
            lines.append("|-------|-------|")
            for val, cnt in summary.target_distribution.items():
                lines.append(f"| {val} | {cnt} |")

        if summary.correlation_target:
            lines += ["", "## Correlation with Target", "", "| Feature | Corr |", "|---------|------|"]
            for feat, corr in sorted(summary.correlation_target.items(), key=lambda x: -abs(x[1])):
                lines.append(f"| {feat} | {corr:.3f} |")

        lines += ["", "## Plots", ""]
        lines.append("- `correlation_heatmap.png`")
        lines.append("- `missing_heatmap.png`")
        if target:
            lines.append("- `target_distribution.png`")
        lines.append("- `distribution_<col>.png` (per column)")

        (self.report_dir / "eda_report.md").write_text("\n".join(lines), encoding="utf-8")


__all__ = ["EDASummary", "EDAReport"]
