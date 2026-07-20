"""Regressor evaluation report for mlforge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

from ..utils import get_logger, save_json
from .metrics import regression_metrics
from .visualizer import Visualizer

logger = get_logger("evaluation.regressor_eval")

PathLike = Union[str, Path]


@dataclass
class RegressorReport:
    """Full evaluation report for a regressor."""

    model_name: str
    metrics: Dict[str, float]
    y_pred: np.ndarray = field(repr=False)
    plots: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "metrics": self.metrics,
            "plots": self.plots,
        }


class RegressorEvaluator:
    """Evaluate a trained regressor and generate metrics + plots."""

    def __init__(self, report_dir: PathLike = "reports", plots: bool = True):
        self.report_dir = Path(report_dir)
        self.plots = plots
        self.viz = Visualizer(report_dir)

    def evaluate(
        self,
        model,
        X,
        y_true,
        model_name: str = "model",
    ) -> RegressorReport:
        """Evaluate *model* on *(X, y_true)* and return a :class:`RegressorReport`."""
        y_pred = model.predict(X)
        metrics = regression_metrics(y_true, y_pred)

        plots: Dict[str, str] = {}
        if self.plots:
            plots["residuals"] = str(self.viz.plot_residuals(y_true, y_pred, model_name))
            plots["pred_vs_actual"] = str(self.viz.plot_pred_vs_actual(y_true, y_pred, model_name))

        report = RegressorReport(
            model_name=model_name,
            metrics=metrics,
            y_pred=y_pred,
            plots=plots,
        )
        save_json(report.to_dict(), self.report_dir / f"eval_{model_name}.json")
        logger.info("Regressor '%s' evaluated: %s", model_name, metrics)
        return report


__all__ = ["RegressorReport", "RegressorEvaluator"]
