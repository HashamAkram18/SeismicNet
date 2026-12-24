"""Evaluation metrics for all four seismic tasks.

Defined in docs/03_model_architecture.md § metrics.py. Metrics of tasks that were not
evaluated are left out. Reporting 0.0 for them would read as a perfect pick error.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.stats import rankdata
from torch import Tensor

from seismic.labels import log_to_magnitude

N_RISK_CLASSES = 4


class SeismicMetrics:
    """Accumulates predictions over an epoch and computes per-task metrics.

    Usage:
        metrics = SeismicMetrics()
        for batch in dataloader:
            metrics.update(model(batch["waveform"], batch["pgv"]), batch)
        results = metrics.compute()

    Keys:
        Task A: detection_{precision, recall, f1, roc_auc, false_alarm_rate}
        Task B: {p,s}_pick_{mae_samples, median_ae_samples, within_0.1s, within_0.5s}
        Task C: magnitude_{rmse, mae, bias}
        Task D: risk_{accuracy, f1_macro, confusion_matrix, critical_recall}
        multitask_score: mean of one 0-1 score per evaluated task, used to pick checkpoints
    """

    def __init__(self, detection_threshold: float = 0.5, window_length: int = 3000, sampling_rate: int = 100) -> None:
        self.detection_threshold = detection_threshold
        self.window_length = window_length
        self.sampling_rate = sampling_rate
        self.reset()

    def reset(self) -> None:
        """Reset all accumulators."""
        self._data: dict[str, list[np.ndarray]] = {}

    def _add(self, key: str, value: Tensor) -> None:
        self._data.setdefault(key, []).append(value.detach().float().cpu().numpy())

    def _get(self, key: str) -> np.ndarray:
        return np.concatenate(self._data[key])

    def update(self, outputs: dict[str, Tensor], batch: dict[str, Tensor]) -> None:
        """Accumulate one batch. Samples without a usable label are skipped per task."""
        seismic = ~batch["is_noise"].reshape(-1)

        if "detection" in outputs:
            self._add("det_prob", torch.sigmoid(outputs["detection"].reshape(-1)))
            self._add("det_label", batch["label_detection"].reshape(-1))

        if "phase_pick" in outputs:
            errors = (outputs["phase_pick"] - batch["label_phase_pick"]).abs() * self.window_length
            valid = batch.get("phase_pick_valid", torch.ones_like(errors, dtype=torch.bool))
            for i, phase in enumerate("ps"):
                self._add(f"{phase}_err", errors[seismic & valid[:, i], i])

        if "magnitude" in outputs:
            target = batch["label_magnitude"].reshape(-1)
            keep = seismic & torch.isfinite(target)
            self._add("mag_err", log_to_magnitude(outputs["magnitude"].reshape(-1)[keep]) - target[keep])

        if "risk" in outputs:
            target = batch["label_risk"].reshape(-1)
            keep = seismic & (target >= 0)
            self._add("risk_pred", outputs["risk"][keep].argmax(dim=-1))
            self._add("risk_label", target[keep])

    def compute(self) -> dict[str, Any]:
        """Compute all metrics for the accumulated batches."""
        results: dict[str, Any] = {}
        scores: list[float] = []

        if "det_prob" in self._data:
            results.update(self._detection(self._get("det_prob"), self._get("det_label") > 0.5))
            scores.append(results["detection_f1"])

        pick_scores = []
        for phase in "ps":
            if f"{phase}_err" in self._data and (err := self._get(f"{phase}_err")).size:
                results[f"{phase}_pick_mae_samples"] = float(err.mean())
                results[f"{phase}_pick_median_ae_samples"] = float(np.median(err))
                for seconds in (0.1, 0.5):
                    results[f"{phase}_pick_within_{seconds}s"] = float((err < seconds * self.sampling_rate).mean())
                pick_scores.append(results[f"{phase}_pick_within_0.5s"])
        if pick_scores:
            scores.append(float(np.mean(pick_scores)))

        if "mag_err" in self._data and (err := self._get("mag_err")).size:
            results["magnitude_rmse"] = float(np.sqrt(np.mean(err**2)))
            results["magnitude_mae"] = float(np.abs(err).mean())
            results["magnitude_bias"] = float(err.mean())
            scores.append(max(0.0, 1.0 - results["magnitude_mae"]))

        if "risk_pred" in self._data and (label := self._get("risk_label").astype(int)).size:
            results.update(self._risk(self._get("risk_pred").astype(int), label))
            scores.append(results["risk_f1_macro"])

        if scores:
            results["multitask_score"] = float(np.mean(scores))
        return results

    def _detection(self, prob: np.ndarray, label: np.ndarray) -> dict[str, float]:
        pred = prob >= self.detection_threshold
        tp, fp = int((pred & label).sum()), int((pred & ~label).sum())
        n_pos, n_neg = int(label.sum()), int((~label).sum())
        precision, recall = tp / max(tp + fp, 1), tp / max(n_pos, 1)
        # Mann-Whitney form of the AUC: ties count half, and it is undefined for a single class.
        auc = float("nan")
        if n_pos and n_neg:
            auc = float((rankdata(prob)[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        return {
            "detection_precision": precision,
            "detection_recall": recall,
            "detection_f1": 2 * precision * recall / max(precision + recall, 1e-8),
            "detection_roc_auc": auc,
            "detection_false_alarm_rate": fp / max(n_neg, 1),
        }

    @staticmethod
    def _risk(pred: np.ndarray, label: np.ndarray) -> dict[str, Any]:
        cm = np.zeros((N_RISK_CLASSES, N_RISK_CLASSES), dtype=int)  # rows: label, columns: prediction
        np.add.at(cm, (label, pred), 1)
        hits, n_label, n_pred = np.diag(cm), cm.sum(axis=1), cm.sum(axis=0)
        present = (n_label + n_pred) > 0  # a class nobody has or predicts says nothing about F1
        f1 = 2 * hits / np.maximum(n_label + n_pred, 1)
        return {
            "risk_accuracy": float(hits.sum() / cm.sum()),
            "risk_f1_macro": float(f1[present].mean()),
            "risk_confusion_matrix": cm.tolist(),
            "risk_critical_recall": float(hits[3] / n_label[3]) if n_label[3] else float("nan"),
        }
