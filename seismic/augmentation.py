"""Waveform augmentation for training.

Applied AFTER preprocessing, ONLY to the training split, and never alters pgv.

Augmentation must be applied to earthquake and noise windows alike. If only
earthquakes are augmented, artefacts such as a zeroed channel or a non-unit
standard deviation become a perfect "this is an earthquake" cue, and the detection
head learns the artefact instead of the signal.

Time shifting is not done here. SeismicDataset draws a random window position from
the 60 s record instead, which moves the picks without zero-padding the window.

Spec: docs/02_data_pipeline.md § seismic/augmentation.py
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def augment_waveform(
    trace: NDArray[np.floating],
    pgv: float,
    rng: np.random.Generator | None = None,
    noise_std_range: tuple[float, float] = (0.005, 0.02),
    amp_scale_range: tuple[float, float] = (0.5, 2.0),
    amp_scale_prob: float = 0.5,
    noise_prob: float = 0.3,
    channel_dropout_prob: float = 0.1,
) -> tuple[NDArray[np.floating], float]:
    """Apply the random augmentation pipeline: amplitude scale, noise, channel dropout.

    Args:
        trace: Preprocessed waveform of shape [3, samples].
        pgv: Peak amplitude scalar, returned unchanged.
        rng: Random generator. Pass a seeded one for reproducible runs.
        noise_std_range: Noise std range, as a fraction of each channel's std.
        amp_scale_range: Amplitude scale range.
        amp_scale_prob: Probability of amplitude scaling.
        noise_prob: Probability of additive noise.
        channel_dropout_prob: Probability of channel dropout.

    Returns:
        Tuple of (augmented_trace, pgv).
    """
    rng = rng if rng is not None else np.random.default_rng()
    if rng.random() < amp_scale_prob:
        trace = amplitude_scale(trace, rng, amp_scale_range)
    if rng.random() < noise_prob:
        trace = additive_noise(trace, rng, noise_std_range)
    if rng.random() < channel_dropout_prob:
        trace = channel_dropout(trace, rng)
    return trace, pgv


def amplitude_scale(
    trace: NDArray[np.floating],
    rng: np.random.Generator,
    scale_range: tuple[float, float] = (0.5, 2.0),
) -> NDArray[np.floating]:
    """Multiply the whole waveform by one random scalar."""
    return (trace * rng.uniform(*scale_range)).astype(trace.dtype)


def additive_noise(
    trace: NDArray[np.floating],
    rng: np.random.Generator,
    std_range: tuple[float, float] = (0.005, 0.02),
) -> NDArray[np.floating]:
    """Add Gaussian noise scaled to each channel's own standard deviation."""
    std = trace.std(axis=-1, keepdims=True) * rng.uniform(*std_range, size=(trace.shape[0], 1))
    return (trace + rng.normal(size=trace.shape) * std).astype(trace.dtype)


def channel_dropout(trace: NDArray[np.floating], rng: np.random.Generator) -> NDArray[np.floating]:
    """Simulate missing components.

    Usually zeroes one random channel. A third of the time it zeroes both horizontals,
    because vertical-only stations are common and inference zero-fills what is missing.
    """
    output = trace.copy()
    if rng.random() < 1 / 3:
        output[:2] = 0.0
    else:
        output[rng.integers(0, trace.shape[0])] = 0.0
    return output
