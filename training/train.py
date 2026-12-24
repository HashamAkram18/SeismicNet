"""Training entry point for SeismicNet.

Multi-phase training with experiment tracking, mixed precision, early stopping and resume.
Defined in docs/04_training_and_export.md.

CLI:
    python training/train.py --data-dir data/ --phase all                 # phases 1, 2, 3 in a row
    python training/train.py --data-dir data/ --phase 2 --resume <phase 1 checkpoint>
    python training/train.py --data-dir data/ --phase 2 --resume <run dir>/last.pt

--resume with a checkpoint of the SAME phase continues it, restoring the optimizer, schedule
and early stopping. With a checkpoint of an EARLIER phase it loads only the weights and
starts the new phase at epoch 0 with a fresh optimizer.
"""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from seismic.dataset import get_dataloader
from seismic.loss import TASKS, SeismicLoss, resolve_class_weights
from seismic.metrics import SeismicMetrics
from seismic.model.seismic_net import SeismicNet
from seismic.utils import (
    best_checkpoint,
    carry_over_best,
    load_checkpoint,
    load_config,
    save_checkpoint,
    validate_config_version,
)
from training.tracking import Tracker

logger = logging.getLogger("training.train")

# Gates from docs/04 § Phase Transition Protocol: (metric, threshold, True if higher is better).
PHASE_GATES = {1: ("detection_f1", 0.90, True), 2: ("magnitude_rmse", 0.5, False)}
MAX_CONSECUTIVE_BAD_STEPS = 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for training."""
    parser = argparse.ArgumentParser(description="Train SeismicNet multi-task model")
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs/model_config.json")
    parser.add_argument("--training-config", type=Path, default=REPO_ROOT / "configs/training_config.json")
    parser.add_argument("--preprocessing-config", type=Path, default=REPO_ROOT / "configs/preprocessing_config.json")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--mlflow-uri", default="none", help='MLflow tracking URI, or "none" for local files only')
    parser.add_argument("--experiment-name", default="seismic_risk")
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--phase", required=True, choices=["1", "2", "3", "all"])
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override the phase's epoch count")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the configured batch size")
    parser.add_argument("--num-workers", type=int, default=None, help="Override the configured worker count")
    return parser.parse_args(argv)


def seed_everything(seed: int) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6
) -> LambdaLR:
    """Linear warmup then cosine decay to min_lr, stepped once per optimizer step.

    Warmup is capped at 10% of the run. Otherwise a small dataset could finish training
    before the learning rate ever reaches its target.
    """
    warmup_steps = min(warmup_steps, max(1, total_steps // 10))
    floor = min_lr / optimizer.defaults["lr"]

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW that applies weight decay to weight matrices only, not to biases, norms or embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "embedding" in name else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr)


def make_scaler(enabled: bool) -> Any:
    """Create a GradScaler on both older and newer PyTorch versions."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if isinstance(v, Tensor) else v for k, v in batch.items()}


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    loss_fn: SeismicLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
    active_tasks: list[str],
    gradient_clip_norm: float,
    tracker: Tracker | None,
    global_step: int,
    amp: bool = False,
) -> tuple[dict[str, float], int]:
    """Run one training epoch.

    Returns:
        Tuple of (mean train metrics, updated global step).

    Raises:
        RuntimeError: If the loss stays non-finite for many consecutive steps.
    """
    model.train()
    totals = dict.fromkeys((*TASKS, "total"), 0.0)
    n_batches = bad_streak = n_bad = 0
    grad_norm_sum = 0.0

    for batch in train_loader:
        batch = _to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(batch["waveform"], batch["pgv"], active_tasks=active_tasks)
        losses = loss_fn(outputs, batch)  # in float32: the loss is where float16 overflows first
        global_step += 1

        if not torch.isfinite(losses["total"]):
            # One corrupt trace should not poison the weights of a multi-day run.
            n_bad, bad_streak = n_bad + 1, bad_streak + 1
            logger.warning(
                "Non-finite loss at step %d, skipped. Traces: %s", global_step, batch.get("event_id", [])[:5]
            )
            if bad_streak >= MAX_CONSECUTIVE_BAD_STEPS:
                raise RuntimeError(f"Loss was non-finite for {bad_streak} consecutive steps; training has diverged")
            continue
        bad_streak = 0

        scaler.scale(losses["total"]).backward()
        scaler.unscale_(optimizer)
        grad_norm = nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm).item()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:  # the scaler skipped the step if it lowered its scale
            scheduler.step()

        if math.isfinite(grad_norm):
            grad_norm_sum += grad_norm
        for key in totals:
            totals[key] += losses[key].item()
        n_batches += 1
        if tracker is not None and global_step % 100 == 0:
            running = {f"train/loss_{k}": v / n_batches for k, v in totals.items()}
            tracker.metrics({**running, "train/lr": optimizer.param_groups[0]["lr"]}, step=global_step)

    if n_batches == 0:
        raise RuntimeError("No usable training batches: the training split is empty or every loss was non-finite")
    means = {f"loss_{k}": v / n_batches for k, v in totals.items()}
    means.update(grad_norm=grad_norm_sum / n_batches, skipped_steps=n_bad, lr=optimizer.param_groups[0]["lr"])
    if device.type == "cuda":
        means["gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return means, global_step


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    loss_fn: SeismicLoss,
    device: torch.device,
    active_tasks: list[str],
    amp: bool = False,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run validation. Returns (mean losses, metrics)."""
    model.eval()
    metrics = SeismicMetrics()
    totals = dict.fromkeys((*TASKS, "total"), 0.0)
    n_samples = 0
    for batch in val_loader:
        batch = _to_device(batch, device)
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(batch["waveform"], batch["pgv"], active_tasks=active_tasks)
        losses = loss_fn(outputs, batch)
        size = batch["waveform"].shape[0]
        n_samples += size
        for key in totals:
            totals[key] += losses[key].item() * size
        metrics.update(outputs, batch)
    return {k: v / max(n_samples, 1) for k, v in totals.items()}, metrics.compute()


def train_phase(args: argparse.Namespace, phase_id: int, resume: Path | None) -> Path:
    """Train one phase and return the path of its best checkpoint."""
    training_config = load_config(args.training_config)
    seed_everything(training_config["seed"])
    model_config = load_config(args.model_config)
    preprocess_config = load_config(args.preprocessing_config)
    for config in (model_config, preprocess_config, training_config):
        validate_config_version(config)

    phase = next((p for p in training_config["phases"] if p["phase_id"] == phase_id), None)
    if phase is None:
        raise ValueError(f"Phase {phase_id} not found in {args.training_config}")
    active_tasks = phase["active_tasks"]
    epochs = args.epochs or phase["epochs"]
    batch_size = args.batch_size or training_config["batch_size"]
    num_workers = training_config["num_workers"] if args.num_workers is None else args.num_workers

    # Everything that can fail on bad input runs before a tracking run is created.
    ckpt = load_checkpoint(resume, None, preprocess_config) if resume else None
    if ckpt and ckpt["phase_id"] > phase_id:
        raise ValueError(f"Cannot start phase {phase_id} from a phase {ckpt['phase_id']} checkpoint")
    same_phase = bool(ckpt) and ckpt["phase_id"] == phase_id
    if ckpt and ckpt.get("model_config"):
        model_config = ckpt["model_config"]

    raw = args.data_dir / "raw"
    loader_args: dict[str, Any] = {
        "hdf5_paths": sorted(str(p) for p in [*raw.glob("*.hdf5"), *raw.glob("*.h5")]),
        "metadata_csv": str(raw / "metadata.csv"),
        "preprocessing_config": preprocess_config,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": training_config["pin_memory"],
        "p_position_range": training_config.get("p_position_range"),
    }
    splits = args.data_dir / "splits"
    train_loader = get_dataloader(split_file=str(splits / "train.txt"), augment=True, **loader_args)
    val_loader = get_dataloader(split_file=str(splits / "val.txt"), augment=False, **loader_args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(training_config["mixed_precision"]) and device.type == "cuda"
    model = SeismicNet(model_config).to(device)
    if ckpt:
        model.load_state_dict(ckpt["model_state_dict"])

    optimizer = make_optimizer(model, phase["optimizer"]["lr"], phase["optimizer"]["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, phase["scheduler"]["warmup_steps"], len(train_loader) * epochs, phase["scheduler"]["min_lr"]
    )
    scaler = make_scaler(amp)
    loss_config = resolve_class_weights(training_config, *train_loader.dataset.class_counts())
    loss_config["window_length_samples"] = preprocess_config["window_length_samples"]
    loss_fn = SeismicLoss(loss_config, phase).to(device)

    metric_key = phase.get("early_stopping_metric", training_config["early_stopping_metric"])
    start_epoch, global_step, best_metric, patience = 0, 0, -math.inf, 0
    if same_phase:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch, global_step = ckpt["epoch"] + 1, ckpt["global_step"]
        best_metric, patience = ckpt["best_metric"], ckpt["patience"]
        if start_epoch >= epochs:
            raise ValueError(
                f"Checkpoint already finished epoch {ckpt['epoch']} of {epochs}; raise --epochs to continue"
            )

    tracker = Tracker(
        args.output_dir,
        args.mlflow_uri,
        args.experiment_name,
        f"{args.run_name}_phase{phase_id}",
        ckpt["mlflow_run_id"] if ckpt else None,
    )
    tracker.params(
        {
            "phase_id": phase_id,
            "active_tasks": ",".join(active_tasks),
            "seed": training_config["seed"],
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": phase["optimizer"]["lr"],
            "resumed_from": str(resume),
            "detection_pos_weight": loss_config["detection_pos_weight"],
            "risk_class_weights": loss_config.get("risk_class_weights"),
        }
    )
    for path in (args.model_config, args.training_config, args.preprocessing_config):
        tracker.artifact(path)
    logger.info(
        "Phase %d on %s: tasks=%s, epochs %d-%d, %d train / %d val traces, run dir %s",
        phase_id, device, active_tasks, start_epoch, epochs - 1,
        len(train_loader.dataset), len(val_loader.dataset), tracker.run_dir,
    )  # fmt: skip

    def save(epoch: int, metrics: dict[str, Any], filename: str | None = None) -> Path:
        return save_checkpoint(
            model, optimizer, scheduler, scaler, epoch, metrics, phase_id, tracker.run_id,
            {"model": model_config["schema_version"], "preprocessing": preprocess_config["schema_version"],
             "training": training_config["schema_version"]},
            tracker.run_dir,
            keep_top_k=training_config["keep_top_k_checkpoints"],
            metric_key=metric_key,
            preprocessing_config=preprocess_config,
            model_config=model_config,
            extra={"active_tasks": active_tasks, "global_step": global_step,
                   "best_metric": best_metric, "patience": patience},
            filename=filename,
        )  # fmt: skip

    failed = True
    try:
        if same_phase:
            best_metric = carry_over_best(
                resume, ckpt, tracker.run_dir, metric_key, training_config["keep_top_k_checkpoints"]
            )
        for epoch in range(start_epoch, epochs):
            t0 = time.perf_counter()
            train_metrics, global_step = train_one_epoch(
                model, train_loader, loss_fn, optimizer, scheduler, scaler, device, active_tasks,
                training_config["gradient_clip_norm"], tracker, global_step, amp,
            )  # fmt: skip
            val_losses, val_metrics = validate_epoch(model, val_loader, loss_fn, device, active_tasks, amp)
            tracker.metrics(
                {
                    "epoch": epoch,
                    **{f"train/{k}": v for k, v in train_metrics.items()},
                    **{f"val/loss_{k}": v for k, v in val_losses.items()},
                    **{f"val/{k}": v for k, v in val_metrics.items()},
                },
                step=global_step,
            )

            score = val_metrics[metric_key]
            improved = score > best_metric
            best_metric, patience = (score, 0) if improved else (best_metric, patience + 1)
            if improved:
                save(epoch, val_metrics)
            save(epoch, val_metrics, "last.pt")
            logger.info(
                "Epoch %d/%d: train_loss=%.4f val_loss=%.4f %s=%.4f%s (%.0fs)",
                epoch, epochs - 1, train_metrics["loss_total"], val_losses["total"], metric_key, score,
                " *" if improved else "", time.perf_counter() - t0,
            )  # fmt: skip
            if patience >= training_config["early_stopping_patience"]:
                logger.info("Early stopping: no improvement in %d epochs", patience)
                break
        failed = False
    finally:
        tracker.close(failed)

    best = best_checkpoint(tracker.run_dir)
    logger.info("Phase %d done. Best %s=%.4f: %s", phase_id, metric_key, best_metric, best)
    _check_gate(phase_id, load_checkpoint(best, None, preprocess_config)["val_metrics"])
    return best


def _check_gate(phase_id: int, metrics: dict[str, Any]) -> None:
    """Warn when a phase ended below the bar docs/04 sets for moving on."""
    if phase_id not in PHASE_GATES:
        return
    name, threshold, higher = PHASE_GATES[phase_id]
    value = metrics.get(name, float("nan"))
    if not (value > threshold if higher else value < threshold):
        logger.warning(
            "Phase %d gate not met: %s=%.3f, needs %s %.2f", phase_id, name, value, ">" if higher else "<", threshold
        )


def main(argv: list[str] | None = None) -> Path:
    """Main training entry point. Returns the best checkpoint of the last phase."""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    best = args.resume
    for phase_id in [1, 2, 3] if args.phase == "all" else [int(args.phase)]:
        best = train_phase(args, phase_id, best)
    return best


if __name__ == "__main__":
    main()
