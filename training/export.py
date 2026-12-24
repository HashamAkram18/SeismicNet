"""Convert a training checkpoint into the artifact bundle that inference loads.

Steps are defined in docs/04_training_and_export.md § export.py.

The bundle's model is model_weights.pt, a plain state dict that any PyTorch version can load.
A TorchScript copy (model_scripted.pt) is added when the installed PyTorch still supports it;
PyTorch 2.16 has neither torch.jit.script nor torch.jit.load.

CLI:
    python training/export.py --checkpoint <run dir>/epoch_045.pt \
        --val-predictions eval_results/val/predictions.csv \
        --output-dir exported_models/seismic_v1 --benchmark
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from seismic.loss import TASKS
from seismic.model.seismic_net import SeismicNet
from seismic.utils import load_checkpoint, load_config, validate_config_version

logger = logging.getLogger("training.export")

MAX_MEAN_MS, MAX_P95_MS, MAX_SIZE_MB = 150, 250, 50


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for export."""
    parser = argparse.ArgumentParser(description="Export SeismicNet to a deployable artifact")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--preprocessing-config", type=Path, default=REPO_ROOT / "configs/preprocessing_config.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=None, help="Only for checkpoints that do not store one")
    parser.add_argument("--val-predictions", type=Path, default=None,
                        help="predictions.csv from evaluate.py --split val, for threshold tuning")  # fmt: skip
    parser.add_argument("--benchmark", action="store_true", help="Run the CPU benchmark")
    return parser.parse_args(argv)


def tune_detection_threshold(val_predictions_csv: Path) -> float:
    """Return the threshold that maximizes F1 on the validation predictions.

    When several thresholds tie, the middle one is used: with well-separated classes a wide
    range scores the same, and the lowest of them would sit right at the edge of the noise.
    """
    df = pd.read_csv(val_predictions_csv)
    prob, label = df["pred_detection"].to_numpy(), df["label_detection"].to_numpy() > 0.5
    if label.all() or not label.any():
        raise ValueError("Threshold tuning needs both earthquake and noise traces")
    thresholds = np.arange(1, 100) / 100
    predicted = prob[None, :] >= thresholds[:, None]
    tp = (predicted & label).sum(axis=1)
    f1 = 2 * tp / np.maximum(predicted.sum(axis=1) + label.sum(), 1)
    best = thresholds[np.isclose(f1, f1.max())]
    threshold = float(best[len(best) // 2])
    logger.info("Tuned detection threshold: %.2f (F1=%.4f)", threshold, f1.max())
    return threshold


def benchmark_model(model: nn.Module, num_runs: int = 100) -> dict[str, float]:
    """Measure CPU latency for a single waveform."""
    model = model.cpu().eval()
    waveform, pgv = torch.randn(1, 3, 3000), torch.ones(1, 1)
    latencies = []
    with torch.inference_mode():
        for i in range(num_runs + 10):
            start = time.perf_counter()
            model(waveform, pgv)
            if i >= 10:  # warm-up
                latencies.append((time.perf_counter() - start) * 1000)
    return {
        "mean_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "num_runs": num_runs,
        "torch_threads": torch.get_num_threads(),
    }


def smoke_test(model: Any) -> None:
    """Check a model's outputs on a synthetic waveform.

    Raises:
        RuntimeError: If an output is missing, NaN or out of range.
    """
    with torch.inference_mode():
        output = model(torch.randn(1, 3, 3000), torch.rand(1, 1) + 0.1)

    def check(ok: Any, message: str) -> None:
        if not bool(ok):
            raise RuntimeError(f"Smoke test failed: {message}")

    missing = set(TASKS) - set(output)
    check(not missing, f"missing outputs {missing}")
    for key, tensor in output.items():
        check(torch.isfinite(tensor).all(), f"non-finite values in {key}")
    picks = output["phase_pick"]
    check(((picks >= 0) & (picks <= 1)).all(), f"phase picks outside [0, 1]: {picks}")
    check(output["risk"].shape == (1, 4), f"unexpected risk shape {tuple(output['risk'].shape)}")


def assert_same_outputs(reference: nn.Module, exported: Any, atol: float = 1e-4) -> None:
    """Fail unless the exported model reproduces the trained one."""
    waveform, pgv = torch.randn(4, 3, 3000), torch.rand(4, 1) * 1000 + 1
    with torch.inference_mode():
        expected, actual = reference(waveform, pgv), exported(waveform, pgv)
    for key in TASKS:
        if not torch.allclose(expected[key], actual[key], atol=atol):
            raise RuntimeError(f"Exported model disagrees with the checkpoint on {key}")


def main(argv: list[str] | None = None) -> None:
    """Main export entry point."""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)

    # Step 1: load and validate
    preprocess_config = load_config(args.preprocessing_config)
    ckpt = load_checkpoint(args.checkpoint, None, preprocess_config)
    model_config = (load_config(args.model_config) if args.model_config else None) or ckpt.get("model_config")
    if model_config is None:
        raise SystemExit("This checkpoint does not store its model config; pass --model-config")
    model_config = dict(model_config)
    validate_config_version(preprocess_config)
    validate_config_version(model_config)
    model = SeismicNet(model_config)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    model_config["trained_tasks"] = list(ckpt.get("active_tasks", TASKS))
    if set(model_config["trained_tasks"]) != set(TASKS):
        logger.warning("Checkpoint was only trained for %s; other outputs are random", model_config["trained_tasks"])

    # Step 2: tune the detection threshold
    if args.val_predictions:
        model_config["detection_threshold"] = tune_detection_threshold(args.val_predictions)
    else:
        logger.warning("No --val-predictions given, keeping threshold %.2f", model_config["detection_threshold"])

    # Step 3: write the bundle
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    weights_path, scripted_path = out / "model_weights.pt", out / "model_scripted.pt"
    torch.save(model.state_dict(), weights_path)
    scripted_path.unlink(missing_ok=True)  # never leave a stale copy next to new weights
    (out / "preprocessing_config.json").write_text(json.dumps(preprocess_config, indent=2))
    (out / "model_config.json").write_text(json.dumps(model_config, indent=2))
    label_schema = {
        "risk_classes": model_config["risk_classes"],
        "p_arrival_sample_index": preprocess_config["p_arrival_sample_index"],
        "window_length_samples": preprocess_config["window_length_samples"],
    }
    (out / "label_schema.json").write_text(json.dumps(label_schema, indent=2))

    if hasattr(torch.jit, "script") and hasattr(torch.jit, "load"):
        torch.jit.script(model).save(str(scripted_path))
        scripted = torch.jit.load(str(scripted_path))
        smoke_test(scripted)
        assert_same_outputs(model, scripted)
    else:
        logger.info("PyTorch %s has no TorchScript; the bundle holds weights only", torch.__version__)

    # Step 4: check what was written, loaded back the way the server does it
    from seismic.inference import SeismicInferenceEngine

    engine = SeismicInferenceEngine(out)
    smoke_test(engine._model)
    assert_same_outputs(model, engine._model)

    # Step 5: benchmark
    if args.benchmark:
        results = benchmark_model(model)
        results["model_size_mb"] = weights_path.stat().st_size / 2**20
        (out / "benchmark_results.json").write_text(json.dumps(results, indent=2))
        logger.info("Benchmark: %s", {k: round(v, 1) for k, v in results.items()})
        limits = {"mean_latency_ms": MAX_MEAN_MS, "p95_latency_ms": MAX_P95_MS, "model_size_mb": MAX_SIZE_MB}
        for key, limit in limits.items():
            if results[key] >= limit:
                logger.warning("%s = %.1f misses the target of < %d", key, results[key], limit)

    print(f"\nExport complete: {out}\nFiles: {', '.join(sorted(f.name for f in out.iterdir()))}\nSmoke test: PASSED")


if __name__ == "__main__":
    main()
