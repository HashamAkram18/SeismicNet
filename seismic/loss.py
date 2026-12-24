"""Per-task losses and weighted combiner for SeismicNet.

Noise windows (Task A label = 0) must have Tasks B, C, D losses masked to zero (Invariant 4).
A sample whose individual label is unknown (NaN magnitude, missing pick, undetermined risk)
is masked for that task only.

Masked samples are removed BEFORE the loss is computed. Multiplying by zero afterwards does
not work: noise labels are NaN and -1, NaN * 0 is NaN, and class -1 raises.

Loss weights come from training_config.json, never hardcoded.
Defined in docs/03_model_architecture.md § loss.py.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from seismic.labels import magnitude_to_log

logger = logging.getLogger(__name__)

TASKS = ("detection", "phase_pick", "magnitude", "risk")


def resolve_class_weights(training_config: dict[str, Any], n_seismic: int, n_noise: int, risk_counts: Any) -> dict:
    """Replace "auto" weights in the config with values derived from the training split.

    detection_pos_weight becomes noise / earthquake, which balances the two classes. STEAD has
    about five earthquake traces per noise trace, so the previous fixed value of 10 pushed the
    model further towards calling everything an earthquake.

    risk_class_weights become inverse square-root frequencies, capped at 10x and scaled to an
    average of 1 per sample. Full inverse frequency would let a handful of M6+ traces
    dominate the loss.
    """
    config = dict(training_config)
    if config.get("detection_pos_weight") == "auto":
        config["detection_pos_weight"] = float(min(max(n_noise, 1) / max(n_seismic, 1), 10.0))
    if config.get("risk_class_weights") == "auto":
        counts = torch.as_tensor(risk_counts, dtype=torch.float32)
        weights = (counts.max().clamp(min=1) / counts.clamp(min=1)).sqrt().clamp(max=10.0)
        weights = weights * counts.sum().clamp(min=1) / (weights * counts).sum().clamp(min=1)
        config["risk_class_weights"] = weights.tolist()
    return config


class SeismicLoss(nn.Module):
    """Multi-task loss combiner with noise masking.

    Per-task losses (docs/03_model_architecture.md § loss.py):
        Task A: BCEWithLogitsLoss(pos_weight from config)
        Task B: Huber loss on the pick position, plus cross-entropy on the pick distribution
        Task C: MSE on log10(Ml + 1)
        Task D: cross-entropy with class weights

    Args:
        training_config: Training configuration, with any "auto" weight already resolved.
        phase_config: One entry from the phases list.
    """

    def __init__(self, training_config: dict[str, Any], phase_config: dict[str, Any]) -> None:
        super().__init__()
        if "auto" in (training_config["detection_pos_weight"], training_config.get("risk_class_weights")):
            raise ValueError('Resolve "auto" weights with resolve_class_weights() first')
        self.task_weights = {task: float(phase_config["loss_weights"][task]) for task in TASKS}
        self.huber_delta = float(training_config["huber_delta"])
        self.pick_distribution_weight = float(training_config.get("pick_distribution_weight", 0.0))
        self.pick_sigma_samples = float(training_config.get("pick_sigma_samples", 10.0))
        self.window_length = int(training_config.get("window_length_samples", 3000))
        self.register_buffer("pos_weight", torch.tensor([float(training_config["detection_pos_weight"])]))
        risk_weights = training_config.get("risk_class_weights")
        self.register_buffer("risk_weights", None if risk_weights is None else torch.tensor(risk_weights))
        logger.info(
            "SeismicLoss: weights=%s, pos_weight=%.3f, risk_class_weights=%s",
            self.task_weights, float(training_config["detection_pos_weight"]), risk_weights,
        )  # fmt: skip

    def forward(self, outputs: dict[str, Tensor], batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Compute per-task losses and their weighted total.

        Args:
            outputs: Model output dict.
            batch: Batch dict with labels and the is_noise flag.

        Returns:
            Dict with keys "detection", "phase_pick", "magnitude", "risk", "total".
            Inactive tasks are zero.
        """
        is_noise = batch["is_noise"].reshape(-1)  # reshape, not squeeze: a batch of one must stay 1-D
        seismic = ~is_noise
        zero = torch.zeros((), device=is_noise.device)
        losses = dict.fromkeys(TASKS, zero)

        if "detection" in outputs:
            losses["detection"] = F.binary_cross_entropy_with_logits(
                outputs["detection"].reshape(-1).float(),
                batch["label_detection"].reshape(-1).float(),
                pos_weight=self.pos_weight,
            )

        if "phase_pick" in outputs:
            valid = seismic.unsqueeze(-1).expand(-1, 2)
            if "phase_pick_valid" in batch:
                valid = valid & batch["phase_pick_valid"]
            losses["phase_pick"] = self._phase_pick_loss(outputs, batch["label_phase_pick"], valid)

        if "magnitude" in outputs:
            target = batch["label_magnitude"].reshape(-1)
            keep = seismic & torch.isfinite(target)
            error = outputs["magnitude"].reshape(-1)[keep].float() - magnitude_to_log(target[keep])
            losses["magnitude"] = error.square().sum() / keep.sum().clamp(min=1)

        if "risk" in outputs:
            target = batch["label_risk"].reshape(-1).long()
            keep = seismic & (target >= 0)
            losses["risk"] = F.cross_entropy(
                outputs["risk"][keep].float(), target[keep], weight=self.risk_weights, reduction="sum"
            ) / keep.sum().clamp(min=1)

        losses["total"] = sum((self.task_weights[t] * losses[t] for t in TASKS), zero)
        return losses

    def _phase_pick_loss(self, outputs: dict[str, Tensor], target: Tensor, valid: Tensor) -> Tensor:
        """Pick loss averaged over valid picks."""
        n_valid = valid.sum().clamp(min=1)
        # Dividing by delta makes the gradient of a large error 1 instead of delta (0.02).
        # Undivided, this loss was a few thousandths and training all but ignored it.
        error = F.huber_loss(
            outputs["phase_pick"][valid].float(), target[valid], delta=self.huber_delta, reduction="sum"
        )
        loss = error / self.huber_delta / n_valid
        if self.pick_distribution_weight > 0 and "phase_pick_scores" in outputs:
            scores = outputs["phase_pick_scores"][valid].float()  # [n_valid, T]
            n_steps = scores.shape[-1]
            steps = torch.arange(n_steps, device=scores.device, dtype=scores.dtype)
            sigma = self.pick_sigma_samples / self.window_length * n_steps
            goal = torch.softmax(-0.5 * ((steps - target[valid].unsqueeze(-1) * n_steps) / sigma).square(), dim=-1)
            cross_entropy = -(goal * torch.log_softmax(scores, dim=-1)).sum()
            loss = loss + self.pick_distribution_weight * cross_entropy / n_valid
        return loss
