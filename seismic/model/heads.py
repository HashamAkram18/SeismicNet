"""Task-specific heads for SeismicNet.

Four heads: detection, phase picking, magnitude estimation, risk classification.
Defined in docs/03_model_architecture.md § heads.py.

CRITICAL: PhasePickHead reads from sequence_features [B, 256, 375], NOT pooled_features.
This is the most important architectural constraint in the entire system.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class DetectionHead(nn.Module):
    """Binary seismic event detection head.

    Input: pooled_features [B, d_model]
    Output: logits [B, 1] (sigmoid applied in loss, not here)

    Architecture: Linear(d_model, 64) → ReLU → Dropout(0.1) → Linear(64, 1)

    At inference, apply torch.sigmoid() to logits.
    Classification threshold loaded from model_config.json:detection_threshold.
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pooled_features: Tensor) -> Tensor:
        """Forward pass.

        Args:
            pooled_features: Pooled encoder features [B, 256].

        Returns:
            Detection logits [B, 1].
        """
        return self.net(pooled_features)


class PhasePickHead(nn.Module):
    """Phase picking head with attention pointer mechanism.

    Input: sequence_features [B, 256, 375] — NOT pooled_features
    Output: [B, 2] (p_pick_normalized, s_pick_normalized) in [0, 1]

    Uses soft argmax / differentiable pointer for gradient flow through pick position.
    Separate attention pointers for P and S picks.

    This head MUST receive sequence_features. If it reads pooled_features,
    the model will be physically incapable of learning accurate phase picks.
    """

    def __init__(self, d_model: int = 256, hidden_dim: int = 64, decode_radius: int = 0) -> None:
        super().__init__()
        # Encoder steps on each side of the peak used to decode a pick at inference (0 = all).
        self.decode_radius = decode_radius
        # P-pick attention pointer
        self.p_query = nn.Linear(d_model, hidden_dim)
        self.p_score = nn.Linear(hidden_dim, 1)

        # S-pick attention pointer (separate parameters)
        self.s_query = nn.Linear(d_model, hidden_dim)
        self.s_score = nn.Linear(hidden_dim, 1)

    def forward(self, sequence_features: Tensor) -> Tensor:
        """Forward pass.

        Args:
            sequence_features: Sequence features from encoder [B, 256, 375].

        Returns:
            Phase pick positions [B, 2] in normalized [0, 1] range.
            [p_pick_normalized, s_pick_normalized]
        """
        return self.decode(self.scores(sequence_features))

    def scores(self, sequence_features: Tensor) -> Tensor:
        """Return unnormalised pick scores per time step, [B, 2, T], for P and S."""
        x = sequence_features.permute(0, 2, 1)  # [B, T, d_model]
        p_scores = self.p_score(torch.relu(self.p_query(x)))
        s_scores = self.s_score(torch.relu(self.s_query(x)))
        return torch.cat([p_scores, s_scores], dim=-1).permute(0, 2, 1)

    def decode(self, scores: Tensor) -> Tensor:
        """Turn scores into normalized positions [B, 2] with a soft argmax.

        A plain soft argmax averages over the whole window, so a small second peak drags
        the pick into the gap between the two. At inference only the steps around the
        highest peak are averaged. Training uses all steps to keep gradients flowing.
        """
        n_steps = scores.shape[-1]
        steps = torch.arange(n_steps, device=scores.device)
        if self.decode_radius > 0 and not self.training:
            peak = scores.argmax(dim=-1, keepdim=True)
            scores = scores.masked_fill((steps - peak).abs() > self.decode_radius, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1)
        # Step i of the encoder is centred on sample i * stride, i.e. i / n_steps of the window.
        return (weights * steps.to(weights.dtype)).sum(dim=-1) / n_steps


class MagnitudeHead(nn.Module):
    """Magnitude estimation head.

    Input: concat([pooled_features [B, d_model], pgv [B, 1]]) → [B, d_model+1]
    Output: magnitude_pred [B, 1] (log10(Ml+1) scale)

    Architecture: Linear(d_model+1, 64) → ReLU → Dropout(0.1) → Linear(64, 1)

    PGV concatenation is mandatory. Without it the head must infer magnitude
    purely from waveform shape (which is z-score normalized and has no amplitude
    information). The PGV carries the only amplitude signal that survives normalization.
    """

    def __init__(self, input_dim: int = 256, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),  # d_model pooled + 1 pgv
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, pooled_features: Tensor, pgv: Tensor) -> Tensor:
        """Forward pass.

        Args:
            pooled_features: Pooled encoder features [B, 256].
            pgv: Peak ground velocity scalar [B, 1].

        Returns:
            Predicted magnitude [B, 1] in log10(Ml+1) scale.
        """
        x = torch.cat([pooled_features, pgv], dim=-1)  # [B, 257]
        return self.net(x)


class RiskHead(nn.Module):
    """Structural damage risk classification head.

    Input: pooled_features [B, d_model], plus pgv [B, 1] when use_pgv is set
    Output: logits [B, 4] (softmax applied in loss, not here)
    Classes: {0: low, 1: moderate, 2: high, 3: critical}

    Architecture: Linear(d_model, 64) → ReLU → Dropout(0.1) → Linear(64, 4)

    At inference, apply torch.softmax() to get class probabilities.
    Return both the argmax class and the full probability vector.

    The risk label is a function of magnitude, and normalization removes amplitude from the
    waveform, so without pgv the head cannot see the main quantity its label depends on.
    """

    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        num_classes: int = 4,
        use_pgv: bool = False,
    ) -> None:
        super().__init__()
        self.use_pgv = use_pgv
        self.net = nn.Sequential(
            nn.Linear(input_dim + int(use_pgv), hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, pooled_features: Tensor, pgv: Optional[Tensor] = None) -> Tensor:  # noqa: UP045 (TorchScript)
        """Forward pass.

        Args:
            pooled_features: Pooled encoder features [B, 256].
            pgv: Normalized log amplitude [B, 1]; required when use_pgv is set.

        Returns:
            Risk class logits [B, 4].
        """
        if self.use_pgv:
            assert pgv is not None
            pooled_features = torch.cat([pooled_features, pgv], dim=-1)
        return self.net(pooled_features)
