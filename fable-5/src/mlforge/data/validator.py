"""DataValidator: schema / missing / duplicate / constant-column checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from mlforge.core.logging import get_logger

logger = get_logger("data.validator")


@dataclass
class ValidationReport:
    """Structured result of dataset validation."""

    n_rows: int = 0
    n_columns: int = 0
    missing_by_column: dict[str, float] = field(default_factory=dict)
    n_duplicate_rows: int = 0
    constant_columns: list[str] = field(default_factory=list)
    high_missing_columns: list[str] = field(default_factory=list)
    target_missing: int = 0
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_columns": self.n_columns,
            "missing_by_column": self.missing_by_column,
            "n_duplicate_rows": self.n_duplicate_rows,
            "constant_columns": self.constant_columns,
            "high_missing_columns": self.high_missing_columns,
            "target_missing": self.target_missing,
            "issues": self.issues,
            "warnings": self.warnings,
            "is_valid": self.is_valid,
        }


class DataValidator:
    """Run structural sanity checks on a raw dataframe before training."""

    def __init__(self, high_missing_threshold: float = 0.6, min_rows: int = 30) -> None:
        self.high_missing_threshold = high_missing_threshold
        self.min_rows = min_rows

    def validate(self, df: pd.DataFrame, target: Optional[str] = None) -> ValidationReport:
        report = ValidationReport(n_rows=len(df), n_columns=df.shape[1])

        if df.empty:
            report.issues.append("Dataset is empty")
            return report
        if len(df) < self.min_rows:
            report.issues.append(f"Too few rows ({len(df)} < {self.min_rows})")

        # Missing values
        miss = df.isna().mean()
        report.missing_by_column = {c: round(float(v), 4) for c, v in miss.items() if v > 0}
        report.high_missing_columns = [
            c for c, v in miss.items() if v >= self.high_missing_threshold
        ]
        for c in report.high_missing_columns:
            report.warnings.append(
                f"Column '{c}' has {miss[c]:.0%} missing values (>= {self.high_missing_threshold:.0%})"
            )

        # Duplicates
        report.n_duplicate_rows = int(df.duplicated().sum())
        if report.n_duplicate_rows:
            report.warnings.append(f"{report.n_duplicate_rows} duplicate rows found")

        # Constant columns
        nunique = df.nunique(dropna=True)
        report.constant_columns = [c for c in df.columns if nunique[c] <= 1]
        for c in report.constant_columns:
            report.warnings.append(f"Column '{c}' is constant (no predictive value)")

        # Target checks
        if target is not None:
            if target not in df.columns:
                report.issues.append(f"Target column '{target}' not found in dataset")
            else:
                report.target_missing = int(df[target].isna().sum())
                if report.target_missing:
                    report.warnings.append(
                        f"Target '{target}' has {report.target_missing} missing values "
                        "(rows will be dropped)"
                    )
                if nunique.get(target, 0) <= 1:
                    report.issues.append(f"Target '{target}' is constant — nothing to learn")

        for issue in report.issues:
            logger.error("VALIDATION ISSUE: %s", issue)
        for warn in report.warnings:
            logger.warning("validation: %s", warn)
        return report
