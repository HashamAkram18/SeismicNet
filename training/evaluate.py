"""Standalone evaluation of a checkpoint on the validation or test split.

Writes per-trace predictions, all metrics and the risk confusion matrix.
Defined in docs/04_training_and_export.md.

CLI:
    python training/evaluate.py --checkpoint <run dir>/epoch_045.pt --data-dir data/ \
        --split val --output-dir eval_results/val      # input for export.py --val-predictions
    python training/evaluate.py --checkpoint <run dir>/epoch_045.pt --data-dir data/ \
        --split test --output-dir eval_results/test
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from seismic.dataset import get_dataloader
from seismic.labels import log_to_magnitude
from seismic.loss import TASKS
from seismic.metrics import SeismicMetrics
from seismic.model.seismic_net import SeismicNet
from seismic.utils import load_checkpoint, load_config

logger = logging.getLogger("training.evaluate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate SeismicNet on a data split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--preprocessing-config", type=Path, default=REPO_ROOT / "configs/preprocessing_config.json")
    parser.add_argument("--training-config", type=Path, default=REPO_ROOT / "configs/training_config.json")
    parser.add_argument("--model-config", type=Path, default=None, help="Only for checkpoints that do not store one")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--mlflow-uri", default="none", help='MLflow tracking URI, or "none"')
    return parser.parse_args(argv)


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, active_tasks: list[str]
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run the model over a split. Returns (metrics, one row of predictions per trace)."""
    model.eval()
    window = loader.dataset.preprocessing_config["window_length_samples"]
    metrics = SeismicMetrics(window_length=window)
    frames = []
    for batch in loader:
        outputs = model(batch["waveform"].to(device), batch["pgv"].to(device), active_tasks=active_tasks)
        outputs = {k: v.float().cpu() for k, v in outputs.items()}
        metrics.update(outputs, batch)

        columns: dict[str, Any] = {"event_id": batch["event_id"]}
        if "detection" in outputs:
            columns["pred_detection"] = torch.sigmoid(outputs["detection"][:, 0]).numpy()
            columns["label_detection"] = batch["label_detection"][:, 0].numpy()
        if "phase_pick" in outputs:
            labels = (batch["label_phase_pick"] * window).masked_fill(~batch["phase_pick_valid"], float("nan"))
            for i, phase in enumerate("ps"):
                columns[f"pred_{phase}_pick_sample"] = (outputs["phase_pick"][:, i] * window).numpy()
                columns[f"label_{phase}_pick_sample"] = labels[:, i].numpy()
        if "magnitude" in outputs:
            columns["pred_magnitude"] = log_to_magnitude(outputs["magnitude"][:, 0]).numpy()
            columns["label_magnitude"] = batch["label_magnitude"][:, 0].numpy()
        if "risk" in outputs:
            probs = torch.softmax(outputs["risk"], dim=-1)
            columns["pred_risk_class"] = probs.argmax(dim=-1).numpy()
            columns["label_risk"] = batch["label_risk"][:, 0].numpy()
            columns.update({f"pred_risk_prob_{c}": probs[:, c].numpy() for c in range(probs.shape[1])})
        frames.append(pd.DataFrame(columns))
    return metrics.compute(), pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Main evaluation entry point. Returns the metrics."""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    preprocess_config = load_config(args.preprocessing_config)
    training_config = load_config(args.training_config)
    ckpt = load_checkpoint(args.checkpoint, None, preprocess_config)
    model_config = (load_config(args.model_config) if args.model_config else None) or ckpt.get("model_config")
    if model_config is None:
        raise SystemExit("This checkpoint does not store its model config; pass --model-config")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SeismicNet(model_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    # Scoring heads that were never trained would only produce misleading numbers.
    active_tasks = list(ckpt.get("active_tasks", TASKS))

    raw = args.data_dir / "raw"
    loader = get_dataloader(
        hdf5_paths=sorted(str(p) for p in [*raw.glob("*.hdf5"), *raw.glob("*.h5")]),
        metadata_csv=str(raw / "metadata.csv"),
        split_file=str(args.data_dir / "splits" / f"{args.split}.txt"),
        preprocessing_config=preprocess_config,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        p_position_range=training_config.get("p_position_range"),
    )
    metrics, predictions = evaluate(model, loader, device, active_tasks)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    summary = {"split": args.split, "checkpoint": str(args.checkpoint), "n_traces": len(predictions), **metrics}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    if "risk_confusion_matrix" in metrics:
        (args.output_dir / "confusion_matrix.json").write_text(json.dumps(metrics["risk_confusion_matrix"], indent=2))

    scalars = {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v == v}
    if args.mlflow_uri.lower() != "none":
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.log_metrics({f"{args.split}/{k}": v for k, v in scalars.items()}, run_id=ckpt["mlflow_run_id"])
        for path in args.output_dir.glob("*.*"):
            mlflow.log_artifact(str(path), run_id=ckpt["mlflow_run_id"])

    print(f"\n=== {args.split} metrics ({len(predictions)} traces) ===")
    for key, value in sorted(scalars.items()):
        print(f"  {key}: {value:.4f}")
    print(f"\nSaved to {args.output_dir}")
    return metrics


if __name__ == "__main__":
    main()
