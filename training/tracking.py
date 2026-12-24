"""Experiment tracking that cannot take a training run down with it.

Metrics always go to <run_dir>/metrics.jsonl. They also go to MLflow when a URI is given.
An MLflow outage in the middle of a run is logged and training carries on.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class Tracker:
    """Logs parameters, metrics and artifacts for one run.

    Args:
        output_dir: Parent directory; the run directory is output_dir/run_<run_id>.
        mlflow_uri: MLflow tracking URI, or "none" to log locally only.
        experiment: MLflow experiment name.
        run_name: Human-readable run name.
        parent_run_id: Run this one continues from, recorded as a tag.
    """

    def __init__(
        self, output_dir: Path, mlflow_uri: str, experiment: str, run_name: str, parent_run_id: str | None = None
    ) -> None:
        self._mlflow: Any = None
        if mlflow_uri.lower() != "none":
            # Failing to connect at the start is an error: the user asked for MLflow, and
            # finding out hours later that nothing was recorded would be worse.
            import mlflow

            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment(experiment)
            tags = {"parent_run_id": parent_run_id} if parent_run_id else None
            self.run_id = mlflow.start_run(run_name=run_name, tags=tags).info.run_id
            self._mlflow = mlflow
        else:
            self.run_id = f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.run_dir = output_dir / f"run_{self.run_id}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _try(self, call: Callable[[Any], Any]) -> None:
        if self._mlflow is None:
            return
        try:
            call(self._mlflow)
        except Exception as e:
            logger.warning("MLflow logging failed, continuing: %s", e)

    def params(self, params: dict[str, Any]) -> None:
        """Log run parameters."""
        (self.run_dir / "params.json").write_text(json.dumps(params, indent=2, default=str))
        self._try(lambda m: m.log_params(params))

    def metrics(self, metrics: dict[str, Any], step: int) -> None:
        """Log scalar metrics; non-scalars such as the confusion matrix go to the JSONL file only."""
        with open(self.run_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"step": step, **metrics}) + "\n")
        scalars = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float)) and math.isfinite(v)}
        self._try(lambda m: m.log_metrics(scalars, step=step))

    def artifact(self, path: Path) -> None:
        """Upload a file to MLflow."""
        self._try(lambda m: m.log_artifact(str(path)))

    def close(self, failed: bool = False) -> None:
        """End the run."""
        self._try(lambda m: m.end_run(status="FAILED" if failed else "FINISHED"))
