"""Seismic waveform preprocessing.

All signal processing logic lives in this module and only here.
The inference endpoint and training DataLoader both call these functions.

Order (frozen — see docs/01_project_overview.md and docs/02_data_pipeline.md):
1. Validate sampling rate (assert == 100 Hz)
2. Sub-window extraction (P-arrival at sample index 1000)
3. Detrend (linear, per channel)
4. Taper (5% cosine taper, both ends, per channel)
5. Bandpass filter (1–45 Hz, Butterworth order 4, zero-phase)
6. Extract PGV scalar (max(abs(waveform)) across all channels, before normalization)
7. Per-trace z-score normalization (each of 3 channels independently)
"""

from __future__ import annotations

import io
import logging
from fractions import Fraction
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.signal import detrend as sp_detrend

logger = logging.getLogger(__name__)


def _validate_waveform(waveform: NDArray[Any]) -> NDArray[np.float64]:
    """Check the shape and repair non-finite samples.

    One NaN would otherwise spread through the filter and turn every output into NaN.
    Integer counts are promoted so that detrending does not truncate them.
    """
    waveform = np.asarray(waveform)
    if waveform.ndim != 2 or waveform.shape[0] != 3 or waveform.shape[1] == 0:
        raise ValueError(f"Expected a waveform of shape [3, samples], got {waveform.shape}")
    waveform = waveform.astype(np.float64)
    bad = ~np.isfinite(waveform)
    if bad.any():
        logger.warning("Replacing %d non-finite samples with zero", int(bad.sum()))
        waveform[bad] = 0.0
    return waveform


def validate_sampling_rate(sampling_rate: int, expected_hz: int = 100) -> None:
    """Validate that the sampling rate matches expected_hz.

    Args:
        sampling_rate: Sampling rate of the input waveform in Hz.
        expected_hz: Expected sampling rate in Hz.

    Raises:
        ValueError: If sampling rate does not match expected_hz.
    """
    if sampling_rate != expected_hz:
        raise ValueError(f"Sampling rate mismatch: expected {expected_hz} Hz, got {sampling_rate} Hz")


def extract_subwindow(
    trace: NDArray[np.floating],
    p_arrival_sample: int,
    p_arrival_target: int = 1000,
    window_length: int = 3000,
) -> NDArray[np.floating]:
    """Extract a fixed-length sub-window such that p_arrival maps to p_arrival_target.

    The P-arrival in the original trace is placed at sample index p_arrival_target
    in the output window. Zero-padding is applied symmetrically if the window extends
    before index 0 or after the array end.

    Args:
        trace: Input waveform of shape [channels, samples].
        p_arrival_sample: Sample index of the P-arrival in the original trace.
        p_arrival_target: Target sample index for P-arrival in output (default 1000).
        window_length: Output window length in samples (default 3000).

    Returns:
        Sub-windowed waveform of shape [channels, window_length].
    """
    n_channels, n_samples = trace.shape

    # Compute the start index in the original array
    start = p_arrival_sample - p_arrival_target
    end = start + window_length

    # Determine padding needed
    pad_before = max(0, -start)
    pad_after = max(0, end - n_samples)

    if pad_before > 0 or pad_after > 0:
        logger.warning(
            "Zero-padding applied: pad_before=%d, pad_after=%d (original samples=%d, p_arrival=%d, window_length=%d)",
            pad_before,
            pad_after,
            n_samples,
            p_arrival_sample,
            window_length,
        )

    # Clip the valid range in the original array
    src_start = max(0, start)
    src_end = min(n_samples, end)
    valid_length = src_end - src_start

    # Build output array
    output = np.zeros((n_channels, window_length), dtype=trace.dtype)
    output[:, pad_before : pad_before + valid_length] = trace[:, src_start:src_end]

    return output


def detrend_trace(
    trace: NDArray[np.floating],
    detrend_type: str = "linear",
) -> NDArray[np.floating]:
    """Remove trend from each channel independently along the time axis.

    Args:
        trace: Input waveform of shape [channels, samples].
        detrend_type: Type of detrending (default: "linear").

    Returns:
        Detrended waveform of same shape.
    """
    return sp_detrend(trace, type=detrend_type, axis=-1).astype(trace.dtype)


def cosine_taper(
    trace: NDArray[np.floating],
    taper_fraction: float = 0.05,
) -> NDArray[np.floating]:
    """Apply cosine taper to both ends of each channel.

    Args:
        trace: Input waveform of shape [channels, samples].
        taper_fraction: Fraction of the trace to taper at each end.

    Returns:
        Tapered waveform of same shape.
    """
    n_samples = trace.shape[-1]
    taper_length = int(n_samples * taper_fraction)
    taper = np.ones(n_samples)
    if taper_length > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper_length) / taper_length))
        taper[:taper_length] = ramp
        taper[-taper_length:] = ramp[::-1]
    return (trace * taper).astype(trace.dtype)


@lru_cache(maxsize=8)
def _bandpass_sos(low_hz: float, high_hz: float, order: int, sampling_rate_hz: int) -> NDArray[np.floating]:
    """Design the Butterworth filter once per configuration rather than once per trace."""
    nyquist = sampling_rate_hz / 2.0
    return butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band", output="sos")


def bandpass_filter(
    trace: NDArray[np.floating],
    low_hz: float = 1.0,
    high_hz: float = 45.0,
    order: int = 4,
    sampling_rate_hz: int = 100,
) -> NDArray[np.floating]:
    """Apply zero-phase Butterworth bandpass filter to each channel.

    Uses scipy.signal.sosfiltfilt for zero-phase filtering (no phase distortion).

    Args:
        trace: Input waveform of shape [channels, samples].
        low_hz: Low cutoff frequency in Hz.
        high_hz: High cutoff frequency in Hz.
        order: Filter order.
        sampling_rate_hz: Sampling rate of the signal in Hz.

    Returns:
        Filtered waveform of same shape.
    """
    sos = _bandpass_sos(low_hz, high_hz, order, sampling_rate_hz)
    return sosfiltfilt(sos, trace, axis=-1).astype(trace.dtype)


def extract_pgv(trace: NDArray[np.floating]) -> np.floating:
    """Extract peak ground velocity scalar before normalization.

    Computes max absolute amplitude across all channels and all samples.
    This is the amplitude feature that survives normalization and is passed
    to the magnitude head.

    Args:
        trace: Input waveform of shape [channels, samples].

    Returns:
        Scalar PGV value (max absolute amplitude across all channels).
    """
    return np.float32(np.max(np.abs(trace)))


def normalize(trace: NDArray[np.floating]) -> NDArray[np.floating]:
    """Apply per-trace z-score normalization to each channel independently.

    For each of the 3 channels independently:
    - Compute mean and std of that channel's samples
    - If std < 1e-10 (flat channel), set the channel to all zeros and log a warning
    - Otherwise apply (x - mean) / std

    Args:
        trace: Input waveform of shape [channels, samples].

    Returns:
        Normalized waveform of same shape.
    """
    n_channels = trace.shape[0]
    output = np.zeros_like(trace, dtype=np.float32)

    for ch in range(n_channels):
        mean = np.mean(trace[ch])
        std = np.std(trace[ch])
        if std < 1e-10:
            logger.warning("Channel %d has near-zero std (%.2e), setting to zeros", ch, std)
            output[ch] = 0.0
        else:
            output[ch] = (trace[ch] - mean) / std

    return output


def preprocess_waveform(
    waveform: NDArray[np.floating],
    sampling_rate: int,
    config: dict[str, Any],
    p_arrival_sample: int,
    extract_pgv_flag: bool = True,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline on a single waveform.

    This is the single entry point called by both the training DataLoader
    and the Django inference endpoint. It implements the frozen 7-step pipeline.

    Args:
        waveform: Raw waveform of shape [channels, samples].
        sampling_rate: Sampling rate of the input waveform in Hz.
        config: Preprocessing configuration dict from preprocessing_config.json.
        p_arrival_sample: P-arrival sample index in the original waveform.
        extract_pgv_flag: Whether to compute PGV before normalization.

    Returns:
        Dict with keys:
            "waveform": np.ndarray [3, 3000] float32, processed and normalized
            "pgv": float32 scalar, peak ground velocity (before normalization)

    Raises:
        ValueError: If sampling_rate does not match config sampling_rate_hz.
    """
    logger.debug("Preprocessing entry: shape=%s, sampling_rate=%d Hz", waveform.shape, sampling_rate)

    waveform = _validate_waveform(waveform)

    # Step 1: Validate sampling rate
    validate_sampling_rate(sampling_rate, config["sampling_rate_hz"])
    logger.debug("Step 1/7: validate_sampling_rate passed (%d Hz)", sampling_rate)

    # Step 2: Sub-window extraction
    trace = extract_subwindow(
        waveform,
        p_arrival_sample=p_arrival_sample,
        p_arrival_target=config["p_arrival_sample_index"],
        window_length=config["window_length_samples"],
    )
    logger.debug("Step 2/7: extract_subwindow complete, shape=%s", trace.shape)

    # Step 3: Detrend
    trace = detrend_trace(trace, detrend_type=config["detrend_type"])
    logger.debug("Step 3/7: detrend complete")

    # Step 4: Taper
    trace = cosine_taper(trace, taper_fraction=config["taper_fraction"])
    logger.debug("Step 4/7: cosine_taper complete")

    # Step 5: Bandpass filter
    trace = bandpass_filter(
        trace,
        low_hz=config["bandpass_low_hz"],
        high_hz=config["bandpass_high_hz"],
        order=config["bandpass_order"],
        sampling_rate_hz=config["sampling_rate_hz"],
    )
    logger.debug("Step 5/7: bandpass_filter complete (%s-%s Hz)", config["bandpass_low_hz"], config["bandpass_high_hz"])

    # Step 6: Extract PGV scalar (before normalization)
    pgv = extract_pgv(trace) if extract_pgv_flag else np.float32(0.0)
    logger.debug("Step 6/7: extract_pgv complete, pgv=%.6f", pgv)

    # Step 7: Per-trace z-score normalization
    trace = normalize(trace)
    logger.debug("Step 7/7: normalize complete")

    logger.debug("Preprocessing done: output shape=%s", trace.shape)
    return {"waveform": trace.astype(np.float32), "pgv": np.float32(pgv)}


def window_anchor(n_samples: int, p_sample: int, config: dict[str, Any], p_target: int | None = None) -> int:
    """Return the p_arrival_sample to pass to preprocess_waveform so the window stays inside the record.

    preprocess_waveform zero-pads when the requested window overruns the record. Padding is a
    problem because STEAD earthquakes often have P before sample 1000 while noise windows can
    sit anywhere, so padding alone would reveal the class. This shifts the window instead.

    Args:
        n_samples: Record length.
        p_sample: P-arrival sample in the record.
        config: Preprocessing config.
        p_target: Desired position of P in the window. Defaults to p_arrival_sample_index.

    Returns:
        Anchor sample. The window starts at anchor - p_arrival_sample_index.
    """
    index = config["p_arrival_sample_index"]
    target = index if p_target is None else p_target
    start = int(np.clip(p_sample - target, 0, max(0, n_samples - config["window_length_samples"])))
    return start + index


def resample_waveform(waveform: NDArray[np.floating], rate_in: float, rate_out: float) -> NDArray[np.floating]:
    """Resample [channels, samples] with a polyphase anti-aliasing filter."""
    ratio = Fraction(rate_out / rate_in).limit_denominator(1000)
    if ratio == 1:
        return waveform
    return resample_poly(waveform, ratio.numerator, ratio.denominator, axis=-1, padtype="line")


# Last letter of a SEED channel code -> row in the [E, N, Z] array. 1/2 are unrotated horizontals.
_COMPONENT_ROW = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2, "3": 2}


def load_mseed(
    file_bytes: bytes,
    config: dict[str, Any],
    stationxml_bytes: bytes | None = None,
) -> tuple[NDArray[np.float32], list[str]]:
    """Read MiniSEED into an [E, N, Z] array at the configured sampling rate.

    Args:
        file_bytes: MiniSEED file content.
        config: Preprocessing config. `waveform_units` says what the model was trained on.
        stationxml_bytes: Optional StationXML. Only used when the model expects velocity:
            removing the response for a model trained on raw counts would shift the
            amplitude by many orders of magnitude.

    Returns:
        Tuple of (waveform [3, samples], warnings).

    Raises:
        ValueError: If the file holds no usable component data.
    """
    from obspy import read, read_inventory

    warnings: list[str] = []
    rate = float(config["sampling_rate_hz"])
    try:
        stream = read(io.BytesIO(file_bytes))
    except Exception as e:
        raise ValueError(f"Failed to parse MiniSEED file: {e}") from e

    # Group by instrument: "BH" and "HN" on one station are different sensors.
    groups: dict[str, list[Any]] = {}
    for trace in stream:
        if trace.stats.npts > 0 and trace.stats.channel[-1:] in _COMPONENT_ROW:
            groups.setdefault(trace.id[:-1], []).append(trace)
    if not groups:
        raise ValueError("No E/N/Z (or 1/2/3) component traces found in the MiniSEED file")
    chosen = max(
        groups, key=lambda k: (len({t.stats.channel[-1] for t in groups[k]}), sum(t.stats.npts for t in groups[k]))
    )
    if len(groups) > 1:
        warnings.append(f"File holds {len(groups)} instruments; analysed only {chosen}*")
    stream = type(stream)(groups[chosen])

    units = config.get("waveform_units", "counts")
    if units == "velocity" and stationxml_bytes is not None:
        try:
            stream.remove_response(inventory=read_inventory(io.BytesIO(stationxml_bytes)), output="VEL")
        except Exception as e:
            warnings.append(f"Instrument response not removed, magnitude is unreliable: {e}")
    elif units == "velocity":
        warnings.append("Model expects velocity but no StationXML was given; magnitude is unreliable")
    elif stationxml_bytes is not None:
        warnings.append("StationXML ignored: this model was trained on raw counts")

    if any(t.stats.channel[-1] in "12" for t in stream):
        warnings.append("Unrotated horizontal channels (1/2) used as N/E")

    n_gaps = len(stream.get_gaps(min_gap=0))
    if n_gaps:
        warnings.append(f"{n_gaps} gap(s) in the record were interpolated")
    for trace in stream:
        trace.data = np.asarray(trace.data, dtype=np.float64)
    rates = {t.stats.sampling_rate for t in stream}
    try:
        stream.merge(method=1, fill_value="interpolate")
    except Exception as e:
        raise ValueError(f"Could not merge trace segments: {e}") from e

    start = max(t.stats.starttime for t in stream)
    end = min(t.stats.endtime for t in stream)
    if end <= start:
        raise ValueError("Components do not overlap in time")
    stream.trim(start, end, nearest_sample=True)

    if any(abs(r - rate) / rate > 1e-3 for r in rates):
        warnings.append(f"Resampled from {sorted(rates)} Hz to {rate:g} Hz")
        if min(rates) < 2 * config["bandpass_high_hz"]:
            warnings.append("Input rate is too low to cover the model's frequency band; accuracy may suffer")

    rows: dict[int, NDArray[np.floating]] = {}
    for trace in stream:
        row = _COMPONENT_ROW[trace.stats.channel[-1]]
        rows.setdefault(row, resample_waveform(trace.data[np.newaxis], trace.stats.sampling_rate, rate)[0])
    n_samples = min(len(r) for r in rows.values())
    waveform = np.zeros((3, n_samples), dtype=np.float32)
    for row, data in rows.items():
        waveform[row] = data[:n_samples]
    missing = [c for i, c in enumerate("ENZ") if i not in rows]
    if missing:
        # Do not copy Z into the horizontals: STEAD does that only for some noise traces.
        warnings.append(f"Missing component(s) {', '.join(missing)} filled with zeros")
    return waveform, warnings
