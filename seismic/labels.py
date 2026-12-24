"""Label definitions shared by the dataset, loss, metrics and inference code.

Keeping the magnitude transform in one place matters: the dataset emits raw Ml,
while the magnitude head is trained on log10(Ml + 1).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

# Ml values outside this range are not physically meaningful for local events.
# log10(Ml + 1) is undefined at Ml <= -1, so the lower bound sits just above it.
MIN_ML = -0.9
MAX_ML = 10.0

RISK_IGNORE_INDEX = -1


def magnitude_to_log(ml: Tensor) -> Tensor:
    """Transform local magnitude to the training scale, log10(Ml + 1). NaN stays NaN."""
    return torch.log10(ml.clamp(MIN_ML, MAX_ML) + 1.0)


def log_to_magnitude(log_ml: Tensor) -> Tensor:
    """Inverse of magnitude_to_log, clamped so an outlier cannot overflow."""
    lo, hi = math.log10(MIN_ML + 1.0), math.log10(MAX_ML + 1.0)
    return torch.pow(10.0, log_ml.clamp(lo, hi)) - 1.0


def derive_risk_label(magnitude: float, depth: float) -> int:
    """Derive the structural damage risk class from magnitude and depth.

    Rule (docs/01_project_overview.md § label_schema):
        Ml < 3.0:           always low (0)
        3.0 <= Ml < 4.5:    moderate (1) if depth < 20km, else low (0)
        4.5 <= Ml < 6.0:    high (2) if depth < 20km, else moderate (1)
        Ml >= 6.0:          critical (3) if depth < 20km, else high (2)

    Returns:
        Class index 0-3, or RISK_IGNORE_INDEX when the label cannot be determined
        (unknown magnitude, or unknown depth where depth changes the answer).
    """
    if math.isnan(magnitude):
        return RISK_IGNORE_INDEX
    if magnitude < 3.0:
        return 0
    if math.isnan(depth):
        return RISK_IGNORE_INDEX
    band = 1 if magnitude < 4.5 else 2 if magnitude < 6.0 else 3
    return band if depth < 20.0 else band - 1
