"""Inference engine shared by the REST API and the command line.

Loads an artifact bundle written by training/export.py and turns raw waveforms into
structured results. All signal processing comes from seismic.preprocessing (Invariant 1).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from seismic.labels import log_to_magnitude
from seismic.model.seismic_net import SeismicNet
from seismic.preprocessing import load_mseed, preprocess_waveform, resample_waveform, window_anchor

logger = logging.getLogger(__name__)

TASKS = ["detection", "phase_pick", "magnitude", "risk"]
SCAN_BATCH = 32
PREVIEW_POINTS = 1000


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name} in {path.parent}")
    return json.loads(path.read_text())


class SeismicInferenceEngine:
    """Loads an exported model once and runs predictions on it.

    Args:
        artifact_dir: Directory with model_weights.pt (or model_scripted.pt),
            preprocessing_config.json, model_config.json and label_schema.json.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If the bundle's config versions disagree.
    """

    def __init__(self, artifact_dir: str | Path) -> None:
        path = Path(artifact_dir)
        if not path.exists():
            raise FileNotFoundError(f"Artifact directory not found: {artifact_dir}")
        self._preprocessing_config = _read_json(path / "preprocessing_config.json")
        self._model_config = _read_json(path / "model_config.json")
        classes = _read_json(path / "label_schema.json").get("risk_classes", ["low", "moderate", "high", "critical"])
        # Bundles written by older exports stored {"0": "low", ...} instead of a list.
        self._risk_classes = [classes[k] for k in sorted(classes, key=int)] if isinstance(classes, dict) else classes
        self._detection_threshold = float(self._model_config.get("detection_threshold", 0.5))
        self._trained_tasks = self._model_config.get("trained_tasks", TASKS)
        self._model = self._load_model(path)
        self._model_version = self._model_config.get("schema_version", "unknown")
        self._preprocessing_config_version = self._preprocessing_config["schema_version"]
        if self._model_version != self._preprocessing_config_version:
            raise ValueError(
                f"Schema version mismatch: model {self._model_version}, "
                f"preprocessing {self._preprocessing_config_version}"
            )
        self._forward(np.zeros((1, 3, self._window), dtype=np.float32), np.ones(1))  # warm-up
        logger.info("Inference engine loaded from %s (threshold %.3f)", artifact_dir, self._detection_threshold)

    def _load_model(self, path: Path) -> torch.nn.Module:
        """Prefer plain weights: they load on every PyTorch version, TorchScript does not."""
        weights = path / "model_weights.pt"
        if weights.exists():
            model: torch.nn.Module = SeismicNet(self._model_config)
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        elif not (path / "model_scripted.pt").exists():
            raise FileNotFoundError(f"Missing model_weights.pt (or model_scripted.pt) in {path}")
        elif not hasattr(torch.jit, "load"):
            raise RuntimeError(
                f"This bundle only has a TorchScript model, which PyTorch {torch.__version__} cannot load. "
                "Re-export it with training/export.py."
            )
        else:
            model = torch.jit.load(str(path / "model_scripted.pt"), map_location="cpu")
        return model.eval()

    @property
    def model_version(self) -> str:
        """Schema version of the model."""
        return self._model_version

    @property
    def preprocessing_config_version(self) -> str:
        """Schema version of the preprocessing config."""
        return self._preprocessing_config_version

    @property
    def risk_classes(self) -> list[str]:
        """Risk class names, by class index."""
        return self._risk_classes

    @property
    def detection_threshold(self) -> float:
        """Probability at or above which a window counts as seismic."""
        return self._detection_threshold

    @property
    def _window(self) -> int:
        return self._preprocessing_config["window_length_samples"]

    def _forward(self, waveforms: NDArray[np.float32], pgv: NDArray[np.floating]) -> dict[str, torch.Tensor]:
        pgv_tensor = torch.as_tensor(np.asarray(pgv, dtype=np.float32)).reshape(-1, 1)
        with torch.inference_mode():
            return self._model(torch.from_numpy(waveforms), pgv_tensor, active_tasks=TASKS)

    def _run(self, waveform: NDArray[np.floating], anchors: list[int]) -> dict[str, torch.Tensor]:
        """Preprocess the windows at the given anchors and run the model on them as one batch."""
        rate = self._preprocessing_config["sampling_rate_hz"]
        items = [preprocess_waveform(waveform, rate, self._preprocessing_config, anchor) for anchor in anchors]
        return self._forward(np.stack([i["waveform"] for i in items]), np.array([i["pgv"] for i in items]))

    def _scan(self, waveform: NDArray[np.floating]) -> tuple[int, int]:
        """Find the most earthquake-like window. Returns (anchor, number of windows scanned).

        Windows overlap by two thirds, so every onset is seen well inside at least one window.
        """
        index = self._preprocessing_config["p_arrival_sample_index"]
        last = max(0, waveform.shape[1] - self._window)
        starts = [*range(0, last, self._window // 3), last]
        scores: list[float] = []
        p_picks: list[float] = []
        for i in range(0, len(starts), SCAN_BATCH):
            out = self._run(waveform, [s + index for s in starts[i : i + SCAN_BATCH]])
            scores += out["detection"].reshape(-1).tolist()
            p_picks += out["phase_pick"][:, 0].tolist()
        best = int(np.argmax(scores))
        # Second pass with P moved to where the model expects it, which leaves room for S.
        p_sample = starts[best] + round(p_picks[best] * self._window)
        return window_anchor(waveform.shape[1], p_sample, self._preprocessing_config), len(starts)

    def predict(
        self,
        waveform_np: NDArray[np.floating],
        sampling_rate: float,
        p_arrival_sample: int | None = None,
    ) -> dict[str, Any]:
        """Analyse a raw record of any length.

        Args:
            waveform_np: Raw waveform [3, samples] in E, N, Z order.
            sampling_rate: Sampling rate in Hz. Other rates than the model's are resampled.
            p_arrival_sample: Approximate P sample in the input, if known. Without it the whole
                record is scanned and the most earthquake-like 30 s window is analysed.

        Returns:
            Result dict matching docs/05_api_schema.md. Pick samples count from the start of the
            record at the model's sampling rate, not from the start of the window.
        """
        t0 = time.perf_counter()
        warnings: list[str] = []
        config = self._preprocessing_config
        rate = config["sampling_rate_hz"]
        waveform = np.asarray(waveform_np)
        if waveform.ndim != 2 or waveform.shape[0] != 3 or waveform.shape[1] == 0:
            raise ValueError(f"Expected a waveform of shape [3, samples], got {waveform.shape}")
        if not np.isfinite(waveform).all():
            warnings.append("Non-finite samples were replaced with zero")
            waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.any(waveform != waveform[:, :1]):
            warnings.append("All channels are flat; the results are meaningless")
        if abs(sampling_rate - rate) / rate > 1e-3:
            warnings.append(f"Resampled from {sampling_rate:g} Hz to {rate} Hz")
            waveform = resample_waveform(waveform, sampling_rate, rate)
            if p_arrival_sample is not None:
                p_arrival_sample = round(p_arrival_sample * rate / sampling_rate)

        n_samples = waveform.shape[1]
        if n_samples < self._window:
            warnings.append(f"Record is shorter than {self._window / rate:g} s and was zero-padded")
        n_windows = 1
        if p_arrival_sample is not None:
            if not 0 <= p_arrival_sample < n_samples:
                raise ValueError(f"p_arrival_sample {p_arrival_sample} is outside the record (0-{n_samples - 1})")
            anchor = window_anchor(n_samples, p_arrival_sample, config)
        elif n_samples <= self._window:
            anchor = config["p_arrival_sample_index"]
        else:
            anchor, n_windows = self._scan(waveform)
            warnings.append(f"No P-arrival given; analysed the strongest of {n_windows} windows")
        window_start = anchor - config["p_arrival_sample_index"]

        out = {k: v[0].float() for k, v in self._run(waveform, [anchor]).items()}
        results = self._postprocess(out, window_start, warnings)
        results["window"] = {"start_sample": window_start, "length_samples": self._window, "windows_scanned": n_windows}
        results["waveform_preview"] = self._preview(waveform, window_start)
        untrained = [t for t in TASKS if t not in self._trained_tasks]
        if untrained:
            warnings.append(f"This model was not trained for: {', '.join(untrained)}. Ignore those results")

        return {
            "inference_time_ms": int((time.perf_counter() - t0) * 1000),
            "results": results,
            "warnings": warnings,
            "model_version": self._model_version,
            "preprocessing_config_version": self._preprocessing_config_version,
        }

    def _postprocess(self, out: dict[str, torch.Tensor], window_start: int, warnings: list[str]) -> dict[str, Any]:
        rate = self._preprocessing_config["sampling_rate_hz"]
        prob = torch.sigmoid(out["detection"]).item()
        is_seismic = prob >= self._detection_threshold
        if not is_seismic:
            warnings.append("No earthquake detected; picks, magnitude and risk are not meaningful")

        p, s = (window_start + round(v * self._window) for v in out["phase_pick"].clamp(0, 1).tolist())
        if is_seismic and s <= p:
            warnings.append("The S pick is not after the P pick; treat the picks as unreliable")
        risk_probs = torch.softmax(out["risk"], dim=-1).tolist()
        risk_index = int(np.argmax(risk_probs))
        log_ml = out["magnitude"].item()
        return {
            "detection": {
                "is_seismic": is_seismic,
                "confidence": round(prob, 6),
                "threshold_used": self._detection_threshold,
            },
            "phase_picks": {
                "p_arrival_sample": p,
                "s_arrival_sample": s,
                "p_arrival_time_s": round(p / rate, 4),
                "s_arrival_time_s": round(s / rate, 4),
                "sp_interval_s": round((s - p) / rate, 4),
            },
            "magnitude": {
                "ml": round(log_to_magnitude(out["magnitude"]).item(), 4),
                "ml_log_raw": round(log_ml, 6),
            },
            "risk": {
                "level": self._risk_classes[risk_index],
                "class_index": risk_index,
                "probabilities": {c: round(q, 6) for c, q in zip(self._risk_classes, risk_probs, strict=True)},
            },
        }

    def _preview(self, waveform: NDArray[np.floating], start: int) -> dict[str, Any]:
        """Downsampled copy of the analysed window for plotting, scaled to a peak of 1."""
        rate = self._preprocessing_config["sampling_rate_hz"]
        window = waveform[:, start : start + self._window].astype(np.float64)
        window = window - window.mean(axis=1, keepdims=True)
        step = max(1, window.shape[1] // PREVIEW_POINTS)
        window = window[:, ::step] / max(float(np.abs(window).max()), 1e-12)
        return {
            "start_time_s": start / rate,
            "sample_interval_s": step / rate,
            **{c: np.round(window[i], 4).tolist() for i, c in enumerate("ENZ")},
        }

    def load_from_mseed(
        self, file_bytes: bytes, stationxml_bytes: bytes | None = None
    ) -> tuple[NDArray[np.floating], int, int | None, list[str]]:
        """Parse MiniSEED. Returns (waveform, sampling rate, P sample or None, warnings)."""
        waveform, warnings = load_mseed(file_bytes, self._preprocessing_config, stationxml_bytes)
        return waveform, self._preprocessing_config["sampling_rate_hz"], None, warnings
