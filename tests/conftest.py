"""Shared fixtures: a small STEAD-format dataset, a tiny model and fast training configs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from generate_splits import generate_splits
from make_synthetic_stead import make_dataset

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """STEAD-format data with splits, laid out as --data-dir expects."""
    root = tmp_path_factory.mktemp("stead")
    make_dataset(root, n_events=20, seed=1, stations_per_event=2)
    generate_splits(root / "raw" / "metadata.csv", root / "splits", seed=0)
    return root


@pytest.fixture(scope="session")
def preprocessing_config() -> dict:
    return json.loads((REPO / "configs/preprocessing_config.json").read_text())


@pytest.fixture(scope="session")
def tiny_model_config() -> dict:
    config = json.loads((REPO / "configs/model_config.json").read_text())
    config.update(
        stem_channels=4, stage_channels=[4, 8, 16, 16], stage_blocks=[1, 1, 1, 1],
        transformer_d_model=16, transformer_nhead=2, transformer_layers=1, transformer_ffn_dim=16, head_hidden_dim=8,
    )  # fmt: skip
    return config
