"""PyTorch Dataset for reading STEAD HDF5 files.

STEAD layout (https://github.com/smousavi05/STEAD):
    HDF5: data/<trace_name> is a dataset of shape (6000, 3) in raw counts, columns E, N, Z.
    CSV:  one row per trace, with trace_name, source_id, trace_category and the picks.
          Noise rows have no picks, magnitude or depth.

One earthquake (source_id) is recorded by many stations, so it owns many traces.
Split files list trace names; scripts/generate_splits.py keeps every trace of an
earthquake in the same split.
"""

from __future__ import annotations

import logging
import os
import zlib
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from seismic.augmentation import augment_waveform
from seismic.labels import RISK_IGNORE_INDEX, derive_risk_label
from seismic.preprocessing import preprocess_waveform, window_anchor

__all__ = ["SeismicDataset", "derive_risk_label", "get_dataloader", "load_event_ids", "load_metadata"]

logger = logging.getLogger(__name__)

_NUMERIC_COLUMNS = ["p_arrival_sample", "s_arrival_sample", "source_magnitude", "source_depth_km"]


def load_event_ids(split_path: Path) -> list[str]:
    """Load trace names from a split file (one per line, blank lines skipped)."""
    return [line.strip() for line in split_path.read_text().splitlines() if line.strip()]


def load_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    """Load STEAD metadata indexed by trace name.

    STEAD's first column is network_code, so the index must be chosen by name.
    Files without a trace_name column fall back to using the first column.
    """
    columns = pd.read_csv(metadata_csv, nrows=0).columns
    index = "trace_name" if "trace_name" in columns else columns[0]
    df = pd.read_csv(metadata_csv, dtype={index: str, "source_id": str}, low_memory=False).set_index(index)
    if df.index.has_duplicates:
        raise ValueError(f"Duplicate trace names in {metadata_csv}")
    return df


class SeismicDataset(Dataset):
    """Dataset for STEAD HDF5 seismic waveforms.

    Args:
        hdf5_paths: Paths to STEAD HDF5 files.
        metadata_csv: Path to the STEAD metadata CSV.
        split_file: Path to a split file (train.txt, val.txt or test.txt).
        preprocessing_config: Preprocessing configuration dict.
        label_schema_config: Reserved for future use.
        augment: Apply augmentation and draw a new window position on every access.
            Without it each trace gets one fixed position, so evaluation is repeatable.
        p_position_range: Range of positions at which P may fall in the window. Defaults to the
            fixed p_arrival_sample_index. A fixed position makes the P label a constant, so
            the picker learns to output that constant without looking at the waveform.
    """

    def __init__(
        self,
        hdf5_paths: list[str],
        metadata_csv: str,
        split_file: str,
        preprocessing_config: dict[str, Any],
        label_schema_config: dict[str, Any] | None = None,
        augment: bool = False,
        p_position_range: tuple[int, int] | None = None,
    ) -> None:
        if not hdf5_paths:
            raise FileNotFoundError("No HDF5 files given; expected STEAD *.hdf5 files in <data-dir>/raw/")
        self.preprocessing_config = preprocessing_config
        self.augment = augment
        index = preprocessing_config["p_arrival_sample_index"]
        self.p_position_range = tuple(p_position_range) if p_position_range else (index, index)
        lo, hi = self.p_position_range
        if not 0 <= lo <= hi < preprocessing_config["window_length_samples"]:
            raise ValueError(f"Invalid p_position_range {self.p_position_range}")

        self.event_ids = load_event_ids(Path(split_file))
        if not self.event_ids:
            raise ValueError(f"Split file is empty: {split_file}")

        metadata = load_metadata(metadata_csv)
        missing = set(self.event_ids) - set(metadata.index)
        if missing:
            raise ValueError(
                f"{len(missing)} trace names in {split_file} not found in {metadata_csv}, e.g. {sorted(missing)[:3]}"
            )
        # Plain arrays are far cheaper to copy into DataLoader workers than a DataFrame.
        rows = metadata.loc[self.event_ids]
        for name in _NUMERIC_COLUMNS:
            # STEAD stores unknown depths as the string "None".
            setattr(self, name, pd.to_numeric(rows[name], errors="coerce").to_numpy(dtype=np.float64))
        self.is_noise: NDArray[np.bool_] = rows["trace_category"].eq("noise").to_numpy()
        no_p = ~self.is_noise & np.isnan(self.p_arrival_sample)
        if no_p.any():
            raise ValueError(f"{int(no_p.sum())} earthquake traces in {split_file} have no P pick")
        self.risk_labels = np.array(
            [
                RISK_IGNORE_INDEX if noise else derive_risk_label(m, d)
                for noise, m, d in zip(self.is_noise, self.source_magnitude, self.source_depth_km, strict=True)
            ],
            dtype=np.int64,
        )

        wanted = set(self.event_ids)
        self._event_to_hdf5: dict[str, str] = {}
        for path in hdf5_paths:
            with h5py.File(path, "r") as f:
                self._event_to_hdf5.update(dict.fromkeys(wanted.intersection(f["data"]), str(path)))
        absent = wanted - self._event_to_hdf5.keys()
        if absent:
            raise ValueError(
                f"{len(absent)} traces in {split_file} are missing from the HDF5 files "
                f"(is a chunk not downloaded?), e.g. {sorted(absent)[:3]}"
            )

        self._handles: dict[str, h5py.File] = {}
        self._handles_pid = os.getpid()
        logger.info(
            "Loaded %d traces from %s (%d earthquake, %d noise)",
            len(self), split_file, int((~self.is_noise).sum()), int(self.is_noise.sum()),
        )  # fmt: skip

    def __len__(self) -> int:
        """Return the number of traces."""
        return len(self.event_ids)

    def __getstate__(self) -> dict[str, Any]:
        """Drop open file handles when the dataset is sent to a worker process."""
        return {**self.__dict__, "_handles": {}}

    def _read_waveform(self, trace_name: str) -> NDArray[np.floating]:
        """Read one trace as [3, samples], keeping one open handle per process and file."""
        if self._handles_pid != os.getpid():  # forked worker: HDF5 handles must not be shared
            self._handles, self._handles_pid = {}, os.getpid()
        path = self._event_to_hdf5[trace_name]
        if path not in self._handles:
            self._handles[path] = h5py.File(path, "r")
        node = self._handles[path]["data"][trace_name]
        data = np.asarray(node["waveforms"] if isinstance(node, h5py.Group) else node)
        return data if data.shape[0] == 3 else data.T

    def class_counts(self) -> tuple[int, int, NDArray[np.int64]]:
        """Return (earthquake count, noise count, count per risk class)."""
        n_noise = int(self.is_noise.sum())
        risk = np.bincount(self.risk_labels[self.risk_labels >= 0], minlength=4)
        return len(self) - n_noise, n_noise, risk

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return one sample.

        Keys: waveform [3, 3000], pgv [1], label_detection [1], label_phase_pick [2] (0-1),
        phase_pick_valid [2] (False where a pick is missing or outside the window),
        label_magnitude [1] (raw Ml, NaN if unknown), label_risk [1] (-1 if unknown),
        is_noise [1], event_id (trace name).
        """
        trace_name = self.event_ids[idx]
        config = self.preprocessing_config
        window = config["window_length_samples"]
        is_noise = bool(self.is_noise[idx])
        waveform = self._read_waveform(trace_name)

        # Training draws from torch's RNG, which DataLoader seeds per worker and epoch (Invariant 5).
        seed = int(torch.randint(2**62, ()).item()) if self.augment else zlib.crc32(trace_name.encode())
        rng = np.random.default_rng(seed)

        if is_noise:
            p_sample = s_sample = float("nan")
            start = int(rng.integers(0, max(0, waveform.shape[1] - window) + 1))
            anchor = start + config["p_arrival_sample_index"]
        else:
            p_sample, s_sample = self.p_arrival_sample[idx], self.s_arrival_sample[idx]
            lo, hi = self.p_position_range
            anchor = window_anchor(waveform.shape[1], int(p_sample), config, int(rng.integers(lo, hi + 1)))
            start = anchor - config["p_arrival_sample_index"]

        result = preprocess_waveform(waveform, config["sampling_rate_hz"], config, p_arrival_sample=anchor)
        processed, pgv = result["waveform"], float(result["pgv"])
        if self.augment:
            processed, pgv = augment_waveform(processed, pgv, rng)

        # S often arrives after the window ends for distant events. Clipping it to the window
        # edge would teach the picker a wrong position, so those picks are masked instead.
        picks = np.array([p_sample - start, s_sample - start])
        valid = np.isfinite(picks) & (picks >= 0) & (picks < window)
        picks = np.where(valid, picks / window, 0.0)

        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(processed)).float(),
            "pgv": torch.tensor([pgv], dtype=torch.float32),
            "label_detection": torch.tensor([0.0 if is_noise else 1.0], dtype=torch.float32),
            "label_phase_pick": torch.tensor(picks, dtype=torch.float32),
            "phase_pick_valid": torch.tensor(valid, dtype=torch.bool),
            "label_magnitude": torch.tensor(
                [float("nan") if is_noise else self.source_magnitude[idx]], dtype=torch.float32
            ),
            "label_risk": torch.tensor([self.risk_labels[idx]], dtype=torch.long),
            "is_noise": torch.tensor([is_noise], dtype=torch.bool),
            "event_id": trace_name,
        }


def get_dataloader(
    hdf5_paths: list[str],
    metadata_csv: str,
    split_file: str,
    preprocessing_config: dict[str, Any],
    augment: bool = False,
    batch_size: int = 256,
    num_workers: int = 8,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    drop_last: bool | None = None,
    p_position_range: tuple[int, int] | None = None,
) -> DataLoader:
    """Build a DataLoader. Training (augment=True) shuffles and drops the last partial batch.

    Validation and test keep every sample: dropping the last batch would skew the metrics
    and, for a split smaller than one batch, evaluate nothing at all.
    """
    dataset = SeismicDataset(
        hdf5_paths=hdf5_paths,
        metadata_csv=metadata_csv,
        split_file=split_file,
        preprocessing_config=preprocessing_config,
        augment=augment,
        p_position_range=p_position_range,
    )
    if drop_last is None:
        drop_last = augment and len(dataset) >= batch_size
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        drop_last=drop_last,
    )
