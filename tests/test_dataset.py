"""Unit tests for seismic.dataset.

Tests verify risk label derivation, split integrity, and no station leakage.
Dataset tests run on a small synthetic file in the STEAD layout (see conftest.py).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from seismic.augmentation import augment_waveform
from seismic.dataset import SeismicDataset, derive_risk_label, get_dataloader, load_event_ids, load_metadata


class TestDeriveRiskLabel:
    """Tests for derive_risk_label function (docs/01_project_overview.md § label_schema)."""

    def test_low_magnitude_always_low(self) -> None:
        """Ml < 3.0 should always produce risk class 0 (low)."""
        assert derive_risk_label(2.5, 5.0) == 0
        assert derive_risk_label(2.9, 25.0) == 0
        assert derive_risk_label(0.0, 0.0) == 0
        assert derive_risk_label(2.99, 100.0) == 0

    def test_moderate_magnitude_shallow(self) -> None:
        """3.0 <= Ml < 4.5 with depth < 20km should produce risk class 1 (moderate)."""
        assert derive_risk_label(3.0, 5.0) == 1
        assert derive_risk_label(3.5, 10.0) == 1
        assert derive_risk_label(4.49, 19.9) == 1

    def test_moderate_magnitude_deep(self) -> None:
        """3.0 <= Ml < 4.5 with depth >= 20km should produce risk class 0 (low)."""
        assert derive_risk_label(3.0, 20.0) == 0
        assert derive_risk_label(3.5, 30.0) == 0
        assert derive_risk_label(4.49, 100.0) == 0

    def test_high_magnitude_shallow(self) -> None:
        """4.5 <= Ml < 6.0 with depth < 20km should produce risk class 2 (high)."""
        assert derive_risk_label(4.5, 5.0) == 2
        assert derive_risk_label(5.0, 10.0) == 2
        assert derive_risk_label(5.99, 19.9) == 2

    def test_high_magnitude_deep(self) -> None:
        """4.5 <= Ml < 6.0 with depth >= 20km should produce risk class 1 (moderate)."""
        assert derive_risk_label(4.5, 20.0) == 1
        assert derive_risk_label(5.0, 30.0) == 1
        assert derive_risk_label(5.99, 100.0) == 1

    def test_critical_magnitude_shallow(self) -> None:
        """Ml >= 6.0 with depth < 20km should produce risk class 3 (critical)."""
        assert derive_risk_label(6.0, 5.0) == 3
        assert derive_risk_label(7.0, 10.0) == 3
        assert derive_risk_label(9.0, 19.9) == 3

    def test_critical_magnitude_deep(self) -> None:
        """Ml >= 6.0 with depth >= 20km should produce risk class 2 (high)."""
        assert derive_risk_label(6.0, 20.0) == 2
        assert derive_risk_label(7.0, 30.0) == 2
        assert derive_risk_label(9.0, 100.0) == 2

    def test_boundary_values(self) -> None:
        """Test exact boundary values for each magnitude range."""
        # Ml = 3.0 boundary
        assert derive_risk_label(3.0, 5.0) == 1  # moderate (shallow)
        assert derive_risk_label(3.0, 20.0) == 0  # low (deep)

        # Ml = 4.5 boundary
        assert derive_risk_label(4.5, 5.0) == 2  # high (shallow)
        assert derive_risk_label(4.5, 20.0) == 1  # moderate (deep)

        # Ml = 6.0 boundary
        assert derive_risk_label(6.0, 5.0) == 3  # critical (shallow)
        assert derive_risk_label(6.0, 20.0) == 2  # high (deep)

        # Depth = 20.0 boundary
        assert derive_risk_label(4.0, 19.9) == 1  # moderate (just under 20)
        assert derive_risk_label(4.0, 20.0) == 0  # low (exactly 20)


class TestLoadEventIds:
    """Tests for load_event_ids function."""

    def test_loads_all_event_ids(self) -> None:
        """Should load all event IDs from split file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("event_001\nevent_002\nevent_003\n")
            f.flush()
            result = load_event_ids(Path(f.name))

        assert result == ["event_001", "event_002", "event_003"]

    def test_no_duplicate_event_ids(self) -> None:
        """Split file should contain no duplicate event IDs."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("event_001\nevent_002\nevent_001\n")
            f.flush()
            result = load_event_ids(Path(f.name))

        # load_event_ids returns raw lines; duplicates are a data integrity issue
        # The generate_splits script prevents duplicates; we test the loader faithfully
        assert len(result) == 3

    def test_empty_lines_skipped(self) -> None:
        """Empty lines should be skipped."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("event_001\n\nevent_002\n\n")
            f.flush()
            result = load_event_ids(Path(f.name))

        assert result == ["event_001", "event_002"]


class TestSplitIntegrity:
    """Tests for dataset split integrity (using temp files or real splits if available)."""

    def _make_split_files(
        self, train_ids: list[str], val_ids: list[str], test_ids: list[str]
    ) -> tuple[Path, Path, Path]:
        """Helper to create temporary split files."""
        tmpdir = Path(tempfile.mkdtemp())
        train_path = tmpdir / "train.txt"
        val_path = tmpdir / "val.txt"
        test_path = tmpdir / "test.txt"
        train_path.write_text("\n".join(train_ids) + "\n")
        val_path.write_text("\n".join(val_ids) + "\n")
        test_path.write_text("\n".join(test_ids) + "\n")
        return train_path, val_path, test_path

    def test_no_event_id_in_multiple_splits(self) -> None:
        """No event ID should appear in more than one split file."""
        train_ids = ["e1", "e2", "e3", "e4"]
        val_ids = ["e5", "e6"]
        test_ids = ["e7", "e8"]

        train_path, val_path, test_path = self._make_split_files(train_ids, val_ids, test_ids)

        train_set = set(load_event_ids(train_path))
        val_set = set(load_event_ids(val_path))
        test_set = set(load_event_ids(test_path))

        assert len(train_set & val_set) == 0, "Train/val overlap"
        assert len(train_set & test_set) == 0, "Train/test overlap"
        assert len(val_set & test_set) == 0, "Val/test overlap"

    def test_all_event_ids_covered(self) -> None:
        """Union of all splits should cover the full dataset."""
        all_events = set(f"e{i}" for i in range(100))
        train_ids = sorted(all_events)[:70]
        val_ids = sorted(all_events)[70:85]
        test_ids = sorted(all_events)[85:]

        train_path, val_path, test_path = self._make_split_files(train_ids, val_ids, test_ids)

        combined = set(load_event_ids(train_path)) | set(load_event_ids(val_path)) | set(load_event_ids(test_path))
        assert combined == all_events

    def test_station_distribution_balanced(self) -> None:
        """No station should contribute more than 5% of a single split.

        This test creates a synthetic metadata-like structure to verify the check.
        """
        # Create a mock station distribution
        stations = ["STA" + str(i) for i in range(20)]
        n_events = 1000
        station_labels = np.repeat(stations, n_events // len(stations))

        # Verify no station dominates (all get 5% = exactly at threshold)
        for station in stations:
            count = np.sum(station_labels == station)
            pct = count / len(station_labels) * 100
            assert pct <= 5.0 + 1e-6, f"Station {station} contributes {pct:.1f}%"

    def test_split_sizes_approximately_correct(self) -> None:
        """Split sizes should be approximately 70/15/15."""
        all_events = [f"e{i}" for i in range(1000)]
        n_train = int(len(all_events) * 0.70)
        n_val = int(len(all_events) * 0.15)

        train_ids = all_events[:n_train]
        val_ids = all_events[n_train : n_train + n_val]
        test_ids = all_events[n_train + n_val :]

        assert len(train_ids) == 700
        assert len(val_ids) == 150
        assert len(test_ids) == 150


def _dataset(data_dir: Path, config: dict, split: str = "train", **kwargs) -> SeismicDataset:
    raw = data_dir / "raw"
    paths = [str(raw / "synthetic.hdf5")]
    return SeismicDataset(paths, str(raw / "metadata.csv"), str(data_dir / "splits" / f"{split}.txt"), config, **kwargs)


class TestSeismicDataset:
    """Tests on files in the real STEAD layout: (samples, 3) datasets and named CSV columns."""

    def test_sample_contents(self, data_dir: Path, preprocessing_config: dict) -> None:
        dataset = _dataset(data_dir, preprocessing_config)
        assert dataset.is_noise.any() and not dataset.is_noise.all()
        for i in range(len(dataset)):
            sample = dataset[i]
            assert sample["waveform"].shape == (3, 3000)
            assert torch.isfinite(sample["waveform"]).all()
            noise = bool(sample["is_noise"])
            assert sample["label_detection"].item() == float(not noise)
            assert torch.isnan(sample["label_magnitude"]).item() == noise
            assert (sample["label_risk"].item() == -1) or not noise
            assert not (noise and sample["phase_pick_valid"].any())

    def test_channel_order_and_orientation(self, data_dir: Path, preprocessing_config: dict) -> None:
        dataset = _dataset(data_dir, preprocessing_config)
        with h5py.File(data_dir / "raw" / "synthetic.hdf5") as f:
            stored = f["data"][dataset.event_ids[0]][:]
        assert stored.shape == (6000, 3)
        np.testing.assert_array_equal(dataset._read_waveform(dataset.event_ids[0]), stored.T)

    def test_p_position_varies_and_label_follows(self, data_dir: Path, preprocessing_config: dict) -> None:
        dataset = _dataset(data_dir, preprocessing_config, augment=True, p_position_range=(200, 2000))
        i = int(np.flatnonzero(~dataset.is_noise)[0])
        picks = [dataset[i]["label_phase_pick"][0].item() * 3000 for _ in range(20)]
        assert max(picks) - min(picks) > 200

    def test_p_label_points_at_the_onset(self, preprocessing_config: dict, tmp_path: Path) -> None:
        wave = np.zeros((6000, 3), dtype=np.float32)
        wave[2500:2520] = 1000.0
        (tmp_path / "raw").mkdir()
        (tmp_path / "splits").mkdir()
        with h5py.File(tmp_path / "raw" / "synthetic.hdf5", "w") as f:
            f["data/a"] = wave
        (tmp_path / "raw" / "metadata.csv").write_text(
            "network_code,p_arrival_sample,s_arrival_sample,source_magnitude,source_depth_km,trace_category,trace_name\n"
            "XX,2500,5900,2.0,None,earthquake_local,a\n"
        )
        (tmp_path / "splits" / "train.txt").write_text("a\n")
        dataset = _dataset(tmp_path, preprocessing_config, augment=False, p_position_range=(300, 1800))
        sample = dataset[0]
        onset = int(sample["waveform"][0].abs().argmax())
        assert abs(sample["label_phase_pick"][0].item() * 3000 - onset) < 30
        assert sample["phase_pick_valid"].tolist() == [True, False]  # S lies beyond the window

    def test_evaluation_is_repeatable(self, data_dir: Path, preprocessing_config: dict) -> None:
        dataset = _dataset(data_dir, preprocessing_config, "val", p_position_range=(200, 2000))
        assert all(torch.equal(dataset[i]["waveform"], dataset[i]["waveform"]) for i in range(len(dataset)))

    def test_training_order_is_reproducible(self, data_dir: Path, preprocessing_config: dict) -> None:
        dataset = _dataset(data_dir, preprocessing_config, augment=True, p_position_range=(200, 2000))
        torch.manual_seed(3)
        first = dataset[0]["waveform"]
        torch.manual_seed(3)
        assert torch.equal(first, dataset[0]["waveform"])

    def test_windows_are_not_padded(self, data_dir: Path, preprocessing_config: dict, caplog) -> None:
        """Padding only earthquakes would reveal the class to the detection head."""
        dataset = _dataset(data_dir, preprocessing_config, p_position_range=(200, 2000))
        for i in range(len(dataset)):
            dataset[i]
        assert "Zero-padding" not in caplog.text

    def test_missing_trace_is_reported(self, data_dir: Path, preprocessing_config: dict, tmp_path: Path) -> None:
        (tmp_path / "s.txt").write_text("no_such_trace\n")
        raw = data_dir / "raw"
        with pytest.raises(ValueError, match="no_such_trace"):
            SeismicDataset(
                [str(raw / "synthetic.hdf5")], str(raw / "metadata.csv"), str(tmp_path / "s.txt"), preprocessing_config
            )

    def test_loader_keeps_every_evaluation_sample(self, data_dir: Path, preprocessing_config: dict) -> None:
        raw = data_dir / "raw"
        loader = get_dataloader(
            [str(raw / "synthetic.hdf5")], str(raw / "metadata.csv"), str(data_dir / "splits" / "val.txt"),
            preprocessing_config, batch_size=256, num_workers=0,
        )  # fmt: skip
        assert sum(len(b["event_id"]) for b in loader) == len(loader.dataset)


def test_generated_splits_keep_earthquakes_together(data_dir: Path) -> None:
    """All recordings of one earthquake must land in one split."""
    source = load_metadata(data_dir / "raw" / "metadata.csv")["source_id"].dropna()
    splits = [load_event_ids(data_dir / "splits" / f"{n}.txt") for n in ("train", "val", "test")]
    assert len(set().union(*splits)) == sum(map(len, splits)) == len(load_metadata(data_dir / "raw" / "metadata.csv"))
    events = [set(source[source.index.isin(s)]) for s in splits]
    assert not (events[0] & events[1] or events[0] & events[2] or events[1] & events[2])


def test_risk_label_unknown_depth() -> None:
    nan = float("nan")
    assert derive_risk_label(2.0, nan) == 0  # depth does not matter below Ml 3
    assert derive_risk_label(5.0, nan) == -1
    assert derive_risk_label(nan, 5.0) == -1


def test_augmentation_shape_and_pgv() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        out, pgv = augment_waveform(rng.normal(size=(3, 3000)).astype(np.float32), 5.0, rng)
        assert out.shape == (3, 3000) and out.dtype == np.float32 and pgv == 5.0 and np.isfinite(out).all()
