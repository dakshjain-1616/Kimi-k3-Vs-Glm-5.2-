"""Classifier evaluation report for mlforge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from ..utils import get_logger, save_json
from .metrics import classification_metrics
from .visualizer import Visualizer

logger = get_logger("evaluation.classifier_eval")

PathLike = Union[str, Path]


@dataclass
class ClassifierReport:
    """Full evaluation report for a classifier."""

    model_name: str
    metrics: Dict[str, float]
    y_pred: np.ndarray = field(repr=False)
    y_proba: Optional[np.ndarray] = field(default=None, repr=False)
    plots: Dict[str, str] = field(default_factory=dict)
    confusion_matrix: Optional[List[List[int]]] = None

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "metrics": self.metrics,
            "plots": self.plots,
            "confusion_matrix": self.confusion_matrix,
        }


class ClassifierEvaluator:
    """Evaluate a trained classifier and generate metrics + plots."""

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
        average: str = "binary",
    ) -> ClassifierReport:
        """Evaluate *model* on *(X, y_true)* and return a :class:`ClassifierReport`."""
        y_pred = model.predict(X)
        y_proba = None
        try:
            y_proba = model.predict_proba(X)
        except Exception:
            y_proba = None

        metrics = classification_metrics(y_true, y_pred, y_proba, average=average)

        # Confusion matrix values.
        from sklearn.metrics import confusion_matrix

        cm = confusion_matrix(y_true, y_pred).tolist()

        plots: Dict[str, str] = {}
        if self.plots:
            plots["confusion_matrix"] = str(self.viz.plot_confusion_matrix(y_true, y_pred, model_name))
            if y_proba is not None:
                plots["roc_curve"] = str(self.viz.plot_roc_curve(y_true, y_proba, model_name))
                plots["pr_curve"] = str(self.viz.plot_pr_curve(y_true, y_proba, model_name))

        report = ClassifierReport(
            model_name=model_name,
            metrics=metrics,
            y_pred=y_pred,
            y_proba=y_proba,
            plots=plots,
            confusion_matrix=cm,
        )
        # Persist report as JSON.
        save_json(report.to_dict(), self.report_dir / f"eval_{model_name}.json")
        logger.info("Classifier '%s' evaluated: %s", model_name, metrics)
        return report


__all__ = ["ClassifierReport", "ClassifierEvaluator"]
