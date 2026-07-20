"""Data validation: quality checks run before any modelling.

Checks performed (each produces a structured finding with severity):
- empty dataset / single row
- target sanity: null targets, single-class target
- duplicate rows
- constant columns
- columns that are entirely missing
- high missingness (> 50%) warnings
- infinite values in numeric columns
- leakage heuristics: features perfectly correlated with the target,
  and ID-like columns (delegated from detection metadata)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from automl.detection.dataset_detector import FeatureMetadata


@dataclass
class Finding:
    severity: str  # "info" | "warning" | "error"
    check: str
    message: str


@dataclass
class ValidationReport:
    findings: list[Finding] = field(default_factory=list)

    def add(self, severity: str, check: str, message: str) -> None:
        self.findings.append(Finding(severity, check, message))

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "n_errors": len(self.errors),
            "n_warnings": len(self.warnings),
            "findings": [vars(f) for f in self.findings],
        }


def validate_dataset(df: pd.DataFrame, meta: FeatureMetadata) -> ValidationReport:
    report = ValidationReport()
    target = meta.target_column

    if df.empty:
        report.add("error", "empty_dataset", "Dataset contains no rows")
        return report
    if len(df) < 10:
        report.add("error", "too_few_rows", f"Only {len(df)} rows; need at least 10")

    # --- target sanity ---
    y = df[target]
    if y.isna().any():
        report.add("error", "null_target",
                   f"Target '{target}' has {int(y.isna().sum())} null values")
    if y.nunique(dropna=True) < 2:
        report.add("error", "single_class_target",
                   f"Target '{target}' has fewer than 2 distinct values")
    if meta.task == "classification" and meta.class_balance:
        minority = min(meta.class_balance.values())
        if minority < 0.05:
            report.add("warning", "class_imbalance",
                       f"Severe class imbalance: minority class is {minority:.1%} of data")

    # --- duplicates ---
    n_dup = int(df.duplicated().sum())
    if n_dup:
        report.add("warning", "duplicate_rows",
                   f"{n_dup} duplicate rows ({n_dup / len(df):.1%})")

    # --- per-column checks ---
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        if s.isna().all():
            report.add("warning", "empty_column", f"Column '{col}' is entirely missing")
            continue
        miss = meta.missing_fraction.get(col, 0.0)
        if miss > 0.5:
            report.add("warning", "high_missingness",
                       f"Column '{col}' is {miss:.0%} missing")
        if s.nunique(dropna=True) <= 1:
            report.add("warning", "constant_column",
                       f"Column '{col}' is constant and carries no signal")
        if pd.api.types.is_numeric_dtype(s) and np.isinf(s.dropna()).any():
            report.add("warning", "infinite_values",
                       f"Column '{col}' contains infinite values")

    # --- leakage heuristics ---
    if meta.id_columns:
        report.add("info", "id_columns",
                   f"ID-like columns detected and will be dropped: {meta.id_columns}")
    if meta.task == "classification" and meta.numeric_columns:
        y_codes = pd.Categorical(y).codes
        for col in meta.numeric_columns:
            s = df[col]
            if s.notna().sum() < 10 or s.nunique(dropna=True) < 3:
                continue
            corr = abs(np.corrcoef(s.fillna(s.median()), y_codes)[0, 1])
            if np.isfinite(corr) and corr > 0.98:
                report.add("warning", "leakage_candidate",
                           f"Column '{col}' is suspiciously correlated with target "
                           f"(|r|={corr:.3f}) — possible leakage")
    elif meta.task == "regression" and meta.numeric_columns:
        for col in meta.numeric_columns:
            s = df[col]
            if s.notna().sum() < 10 or s.nunique(dropna=True) < 3:
                continue
            corr = abs(np.corrcoef(s.fillna(s.median()), y)[0, 1])
            if np.isfinite(corr) and corr > 0.98:
                report.add("warning", "leakage_candidate",
                           f"Column '{col}' |r|={corr:.3f} with target — possible leakage")

    report.add("info", "summary",
               f"{len(df)} rows, {meta.n_features} features, task={meta.task}")
    return report
