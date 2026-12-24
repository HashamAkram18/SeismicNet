"""Utility functions: checkpoint save/load, config loaders.

Every checkpoint is saved together with the preprocessing_config.json it was trained
with (Invariant 2). load_checkpoint() refuses to load it under a different version.

Defined in docs/04_training_and_export.md § utils.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _atomic_save(obj: Any, path: Path) -> None:
    """Write to a temporary file, then rename, so a crash cannot leave a truncated checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    model: nn.Module,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    val_metrics: dict[str, Any],
    phase_id: int,
    mlflow_run_id: str,
    config_versions: dict[str, str],
    checkpoint_dir: Path,
    keep_top_k: int = 3,
    metric_key: str = "detection_f1",
    preprocessing_config: dict[str, Any] | None = None,
    model_config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    filename: str | None = None,
) -> Path:
    """Save a model checkpoint and the preprocessing config it was trained with.

    Args:
        model: Model with state_dict.
        optimizer: Optimizer with state_dict.
        scheduler: LR scheduler with state_dict (or None).
        scaler: GradScaler with state_dict (or None).
        epoch: Current epoch number.
        val_metrics: Validation metrics dict.
        phase_id: Current training phase ID.
        mlflow_run_id: MLflow run ID.
        config_versions: Dict with model/preprocessing/training config versions.
        checkpoint_dir: Directory to save the checkpoint in.
        keep_top_k: Number of epoch checkpoints to keep.
        metric_key: Metric used to rank checkpoints (higher is better).
        preprocessing_config: Config used in this run. Defaults to configs/preprocessing_config.json.
        model_config: Architecture of the model, stored so evaluate and export can rebuild it.
        extra: Additional state, e.g. what the trainer needs to resume.
        filename: Overrides epoch_NNN.pt, e.g. "last.pt". Such files are never pruned.

    Returns:
        Path to the saved checkpoint.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if preprocessing_config is None:
        preprocessing_config = load_config(Path(__file__).parent.parent / "configs" / "preprocessing_config.json")

    ckpt_path = checkpoint_dir / (filename or f"epoch_{epoch:03d}.pt")
    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "val_metrics": val_metrics,
        "model_config": model_config,
        "model_config_version": config_versions["model"],
        "preprocessing_config_version": config_versions["preprocessing"],
        "training_config_version": config_versions["training"],
        "mlflow_run_id": mlflow_run_id,
        "phase_id": phase_id,
        **(extra or {}),
    }
    (checkpoint_dir / "preprocessing_config.json").write_text(json.dumps(preprocessing_config, indent=2))
    _atomic_save(ckpt, ckpt_path)
    if filename is None:
        _prune_checkpoints(checkpoint_dir, ckpt_path.name, val_metrics.get(metric_key), keep_top_k)
    return ckpt_path


def _prune_checkpoints(checkpoint_dir: Path, name: str, score: float | None, keep_top_k: int) -> None:
    """Record this checkpoint's score and delete all but the top K.

    Scores live in a small JSON index, so ranking does not reload every checkpoint.
    """
    index_path = checkpoint_dir / "scores.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[name] = score if score is not None and math.isfinite(score) else None
    index = {n: s for n, s in index.items() if (checkpoint_dir / n).exists()}
    ranked = sorted(index, key=lambda n: (index[n] is not None, index[n] or 0.0, n), reverse=True)
    for stale in ranked[keep_top_k:]:
        (checkpoint_dir / stale).unlink(missing_ok=True)
        del index[stale]
    index_path.write_text(json.dumps(index, indent=2))


def best_checkpoint(checkpoint_dir: Path) -> Path:
    """Return the highest-scoring checkpoint recorded in a run directory."""
    index = json.loads((checkpoint_dir / "scores.json").read_text())
    return checkpoint_dir / max(index, key=lambda n: (index[n] is not None, index[n] or 0.0, n))


def carry_over_best(resume: Path, ckpt: dict[str, Any], run_dir: Path, metric_key: str, keep_top_k: int = 3) -> float:
    """Copy the best checkpoint of an interrupted run into the run that continues it.

    The checkpoint being resumed (usually last.pt) is often not the best one. If the best one is
    no longer next to it, the resumed checkpoint is copied and its own score becomes the bar.

    Args:
        resume: Path of the checkpoint being resumed.
        ckpt: Its contents.
        run_dir: Directory of the new run.
        metric_key: Metric used to rank checkpoints.
        keep_top_k: Number of epoch checkpoints to keep.

    Returns:
        Score of the copied checkpoint, which is the score new epochs have to beat.
    """
    source, score, epoch = resume, ckpt["val_metrics"].get(metric_key, -math.inf), ckpt["epoch"]
    index_path = resume.parent / "scores.json"
    if index_path.exists():
        # Epochs after the resumed one may score higher, but they belong to a discarded branch.
        for name, value in json.loads(index_path.read_text()).items():
            if value == ckpt["best_metric"] and (resume.parent / name).exists():
                source, score = resume.parent / name, value
                epoch = torch.load(source, map_location="cpu", weights_only=True)["epoch"]
                break
    target = run_dir / f"epoch_{epoch:03d}.pt"
    if source.resolve() != target.resolve():
        shutil.copyfile(source, target)
    _prune_checkpoints(run_dir, target.name, score, keep_top_k)
    return score


def load_checkpoint(
    checkpoint_path: Path,
    model: nn.Module | None,
    preprocessing_config: dict[str, Any],
) -> dict[str, Any]:
    """Load a checkpoint and validate its preprocessing config version.

    Only tensors and plain Python values are unpickled (weights_only), so a checkpoint from
    an untrusted source cannot run code.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        model: Unused, kept for compatibility. Load the weights from the returned dict.
        preprocessing_config: Current preprocessing config for version validation.

    Returns:
        The checkpoint dict.

    Raises:
        ValueError: If the checkpoint was trained with another preprocessing config version.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    ckpt_version = ckpt.get("preprocessing_config_version")
    current_version = preprocessing_config.get("schema_version")
    if ckpt_version != current_version:
        raise ValueError(
            f"Preprocessing config version mismatch: checkpoint has "
            f"'{ckpt_version}', current config has '{current_version}'"
        )
    return ckpt


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate a JSON config file.

    Args:
        config_path: Path to the JSON config file.

    Returns:
        Parsed config dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
        ValueError: If JSON is malformed or missing schema_version field.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = json.load(f)

    if "schema_version" not in config:
        raise ValueError(f"Config file {config_path.name} is missing required 'schema_version' field")

    return config


def validate_config_version(config: dict[str, Any], expected_version: str = "1.0.0") -> None:
    """Validate that config schema_version matches expected value.

    Args:
        config: Configuration dictionary.
        expected_version: Expected schema version string.

    Raises:
        ValueError: If schema_version does not match.
    """
    actual = config.get("schema_version")
    if actual != expected_version:
        raise ValueError(f"Config schema_version mismatch: expected '{expected_version}', got '{actual}'")
