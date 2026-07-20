"""Experiment management for mlforge — list experiments and compare runs."""

from __future__ import annotations

from typing import Dict, List, Optional

import mlflow

from ..utils import get_logger

logger = get_logger("tracking.experiment")


class ExperimentManager:
    """Manage MLflow experiments and compare runs."""

    def __init__(self, tracking_uri: Optional[str] = None):
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)

    # ------------------------------------------------------------------
    def list_experiments(self) -> List[Dict]:
        """Return a list of all experiments with metadata."""
        experiments = mlflow.search_experiments()
        result = []
        for exp in experiments:
            result.append({
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "artifact_location": exp.artifact_location,
                "tags": dict(exp.tags) if exp.tags else {},
            })
        logger.info("Found %d experiments", len(result))
        return result

    def get_experiment(self, name_or_id: str) -> Optional[Dict]:
        """Get a single experiment by name or ID."""
        try:
            exp = mlflow.get_experiment(name_or_id)
            if exp is None:
                return None
            return {
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "artifact_location": exp.artifact_location,
            }
        except Exception:
            return None

    # ------------------------------------------------------------------
    def list_runs(self, experiment_name: Optional[str] = None, max_results: int = 100) -> List[Dict]:
        """List runs in an experiment (or all experiments if None)."""
        if experiment_name:
            runs = mlflow.search_runs(experiment_names=[experiment_name], max_results=max_results)
        else:
            runs = mlflow.search_runs(max_results=max_results)
        if runs.empty:
            return []
        records = []
        for _, row in runs.iterrows():
            record = {"run_id": row.get("run_id")}
            # Split params/metrics columns.
            for col in runs.columns:
                if col.startswith("params."):
                    record[col[len("params."):]] = row[col]
                elif col.startswith("metrics."):
                    record[col[len("metrics."):]] = row[col]
            records.append(record)
        return records

    def compare_runs(self, experiment_name: str, metric: str, top_k: int = 5) -> List[Dict]:
        """Compare runs by a metric and return the top *k*.

        Returns runs sorted by *metric* descending.
        """
        runs = self.list_runs(experiment_name)
        if not runs:
            return []
        scored = [r for r in runs if metric in r]
        scored.sort(key=lambda r: float(r[metric]), reverse=True)
        return scored[:top_k]

    def best_run(self, experiment_name: str, metric: str) -> Optional[Dict]:
        """Return the best run by *metric* (highest value)."""
        top = self.compare_runs(experiment_name, metric, top_k=1)
        return top[0] if top else None


__all__ = ["ExperimentManager"]
