"""Data validator for mlforge — schema validation and data quality checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

from ..utils import get_logger
from .detector import DetectionResult

logger = get_logger("data.validator")


@dataclass
class ValidationIssue:
    """A single data quality issue found during validation."""

    level: str  # "error" | "warning" | "info"
    category: str  # e.g. "duplicate", "empty_column", "constant_column", "leakage"
    column: Optional[str]
    message: str
    detail: Optional[Dict] = None


@dataclass
class ValidationReport:
    """Result of validating a DataFrame."""

    issues: List[ValidationIssue] = field(default_factory=list)
    passed: bool = True

    @property
    def errors(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]

    def add(self, issue: ValidationIssue) -> None:
        self.issues.append(issue)
        if issue.level == "error":
            self.passed = False

    def summary(self) -> str:
        lines = [
            f"Validation: {'PASSED' if self.passed else 'FAILED'} "
            f"({len(self.errors)} errors, {len(self.warnings)} warnings)",
        ]
        for issue in self.issues:
            lines.append(f"  [{issue.level.upper()}] {issue.category}: {issue.message}")
        return "\n".join(lines)


class DataValidator:
    """Validate a DataFrame for common data-quality problems.

    Checks performed:
    - Duplicate rows.
    - Empty columns (all missing).
    - Constant columns (no variance).
    - High-missing-ratio columns.
    - Leakage-risk columns (columns that perfectly predict the target).
    - Schema sanity (no duplicate column names).
    """

    def __init__(
        self,
        max_missing_ratio: float = 0.95,
        min_unique_ratio: float = 0.0,
        leakage_threshold: float = 0.99,
    ):
        self.max_missing_ratio = max_missing_ratio
        self.min_unique_ratio = min_unique_ratio
        self.leakage_threshold = leakage_threshold

    def validate(
        self,
        df: pd.DataFrame,
        detection: Optional[DetectionResult] = None,
        target: Optional[str] = None,
    ) -> ValidationReport:
        """Run all validation checks and return a :class:`ValidationReport`."""
        report = ValidationReport()

        # Duplicate column names.
        dup_cols = df.columns[df.columns.duplicated()].tolist()
        if dup_cols:
            report.add(ValidationIssue("error", "duplicate_column_names", None,
                                        f"Duplicate column names: {dup_cols}"))

        # Duplicate rows.
        n_dup = int(df.duplicated().sum())
        if n_dup > 0:
            report.add(ValidationIssue("warning", "duplicate_rows", None,
                                        f"{n_dup} duplicate rows found",
                                        {"count": n_dup}))

        # Use detection result if available, else compute inline.
        if detection is not None:
            empty_cols = detection.empty
            constant_cols = detection.constant
            for col in detection.columns.values():
                if col.missing_ratio >= self.max_missing_ratio and col.name not in empty_cols:
                    report.add(ValidationIssue("warning", "high_missing", col.name,
                                               f"Column '{col.name}' has "
                                               f"{col.missing_ratio:.1%} missing values"))
        else:
            empty_cols = [c for c in df.columns if df[c].dropna().empty]
            constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]

        # Empty columns.
        for col in empty_cols:
            report.add(ValidationIssue("error", "empty_column", col,
                                        f"Column '{col}' is entirely empty"))

        # Constant columns.
        for col in constant_cols:
            report.add(ValidationIssue("warning", "constant_column", col,
                                        f"Column '{col}' has no variance (constant)"))

        # Leakage-risk columns.
        if target is not None and target in df.columns:
            self._check_leakage(df, target, report)

        logger.info("Validation complete: %s", "passed" if report.passed else "issues found")
        return report

    def _check_leakage(self, df: pd.DataFrame, target: str, report: ValidationReport) -> None:
        """Flag columns that perfectly or near-perfectly predict the target."""
        y = df[target]
        for col in df.columns:
            if col == target:
                continue
            try:
                # Group-by agreement: if every group maps to a single target
                # value, the column leaks the target.
                grouped = df.groupby(col, dropna=False)[target]
                n_groups = grouped.ngroups()
                if n_groups == 0:
                    continue
                # For each group, check if target is constant.
                nunique_per_group = grouped.nunique()
                leak_groups = int((nunique_per_group <= 1).sum())
                leak_ratio = leak_groups / n_groups if n_groups else 0.0
                if leak_ratio >= self.leakage_threshold:
                    report.add(ValidationIssue("warning", "leakage_risk", col,
                                               f"Column '{col}' may leak target "
                                               f"(leak_ratio={leak_ratio:.2f})",
                                               {"leak_ratio": leak_ratio}))
            except Exception:
                # Non-hashable column values etc. — skip.
                continue


__all__ = ["ValidationIssue", "ValidationReport", "DataValidator"]
