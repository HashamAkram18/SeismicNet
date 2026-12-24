"""End-to-end tests: train, resume, change phase, evaluate, export and predict on real files."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from seismic.inference import SeismicInferenceEngine
from seismic.model.seismic_net import SeismicNet
from seismic.utils import best_checkpoint, carry_over_best
from training import evaluate, export, train

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def train_args(data_dir: Path, tiny_model_config: dict, tmp_path_factory: pytest.TempPathFactory) -> list[str]:
    tmp_path = tmp_path_factory.mktemp("train")
    model_config = tmp_path / "model.json"
    model_config.write_text(json.dumps(tiny_model_config))
    return [
        "--data-dir", str(data_dir), "--output-dir", str(tmp_path / "ckpt"), "--model-config", str(model_config),
        "--num-workers", "0", "--batch-size", "8",
    ]  # fmt: skip


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.fixture(scope="module")
def phase1(train_args: list[str]) -> Path:
    """Best checkpoint of a finished two-epoch phase 1 run."""
    return train.main([*train_args, "--phase", "1", "--epochs", "2", "--run-name", "shared"])


def test_train_evaluate_export_predict(train_args: list[str], data_dir: Path, tmp_path: Path) -> None:
    best = train.main([*train_args, "--phase", "all", "--epochs", "1"])
    ckpt = _load(best)
    assert ckpt["phase_id"] == 3
    assert (best.parent / "preprocessing_config.json").exists()  # Invariant 2
    assert all(torch.isfinite(v).all() for v in ckpt["model_state_dict"].values())
    assert len(list(best.parent.parent.glob("run_baseline_phase*"))) == 3

    common = ["--checkpoint", str(best), "--data-dir", str(data_dir), "--num-workers", "0"]
    metrics = evaluate.main([*common, "--split", "val", "--output-dir", str(tmp_path / "val")])
    n_val = len((data_dir / "splits" / "val.txt").read_text().split())
    assert json.loads((tmp_path / "val" / "metrics.json").read_text())["n_traces"] == n_val  # nothing dropped
    assert {"detection_f1", "p_pick_mae_samples", "magnitude_rmse", "risk_f1_macro"} <= metrics.keys()

    bundle = tmp_path / "bundle"
    export.main(
        ["--checkpoint", str(best), "--output-dir", str(bundle),
         "--val-predictions", str(tmp_path / "val" / "predictions.csv")]
    )  # fmt: skip
    engine = SeismicInferenceEngine(bundle)
    result = engine.predict(np.random.default_rng(0).normal(size=(3, 9000)), 100)
    assert result["results"]["risk"]["level"] in engine.risk_classes
    json.dumps(result, allow_nan=False)


def test_resume_same_phase_continues(train_args: list[str], phase1: Path) -> None:
    first = _load(phase1.parent / "last.pt")
    resumed = train.main(
        [*train_args, "--phase", "1", "--epochs", "3", "--run-name", "r", "--resume", str(phase1.parent / "last.pt")]
    )
    last = _load(resumed.parent / "last.pt")
    assert last["epoch"] == 2
    assert last["global_step"] == first["global_step"] * 3 // 2
    assert last["best_metric"] >= first["best_metric"]


def test_resume_carries_over_the_best_checkpoint(phase1: Path, tmp_path: Path) -> None:
    """Resuming from last.pt used to relabel the last weights as the best ones."""
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    base = _load(phase1)
    for name, epoch, score in (("epoch_000.pt", 0, 0.9), ("last.pt", 1, 0.4)):
        torch.save({**base, "epoch": epoch, "val_metrics": {"m": score}, "best_metric": 0.9}, old / name)
    (old / "scores.json").write_text(json.dumps({"epoch_000.pt": 0.9}))

    assert carry_over_best(old / "last.pt", _load(old / "last.pt"), new, "m") == 0.9
    assert _load(best_checkpoint(new))["epoch"] == 0

    # Without the best file, the bar drops to the score of what was actually copied.
    (old / "epoch_000.pt").unlink()
    other = tmp_path / "other"
    other.mkdir()
    assert carry_over_best(old / "last.pt", _load(old / "last.pt"), other, "m") == 0.4
    assert _load(best_checkpoint(other))["epoch"] == 1


def test_next_phase_restarts_epochs(train_args: list[str], phase1: Path) -> None:
    """Resuming phase 2 from a finished phase 1 used to train for zero epochs."""
    phase2 = train.main([*train_args, "--phase", "2", "--epochs", "2", "--resume", str(phase1)])
    ckpt = _load(phase2.parent / "last.pt")
    assert (ckpt["phase_id"], ckpt["epoch"]) == (2, 1)
    assert ckpt["active_tasks"] == ["detection", "phase_pick", "magnitude"]


@pytest.mark.parametrize(
    "script", ["training/train.py", "training/evaluate.py", "training/export.py", "scripts/predict.py"]
)
def test_scripts_run_from_any_directory(script: str, tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, str(REPO / script), "--help"], cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_threshold_tuning_takes_the_middle_of_a_tie(tmp_path: Path) -> None:
    csv = tmp_path / "p.csv"
    csv.write_text("pred_detection,label_detection\n0.1,0\n0.2,0\n0.8,1\n0.9,1\n")
    assert 0.4 < export.tune_detection_threshold(csv) < 0.6


# --- Inference engine ---------------------------------------------------------------------


@pytest.fixture
def bundle(tiny_model_config: dict, preprocessing_config: dict, tmp_path: Path) -> Path:
    torch.manual_seed(0)
    torch.save(SeismicNet(tiny_model_config).state_dict(), tmp_path / "model_weights.pt")
    (tmp_path / "model_config.json").write_text(json.dumps(tiny_model_config))
    (tmp_path / "preprocessing_config.json").write_text(json.dumps(preprocessing_config))
    classes = {str(i): c for i, c in enumerate(tiny_model_config["risk_classes"])}  # layout of older exports
    (tmp_path / "label_schema.json").write_text(json.dumps({"risk_classes": classes}))
    return tmp_path


def _mseed(channels: dict[str, np.ndarray], rate: float = 100.0, gap: bool = False) -> bytes:
    from obspy import Stream, Trace, UTCDateTime

    stream = Stream()
    for name, data in channels.items():
        header = {"network": "XX", "station": "TST", "channel": name, "sampling_rate": rate}
        t0 = UTCDateTime(2024, 1, 1)
        parts = [(0, data)] if not gap else [(0, data[:2000]), (2100, data[2100:])]
        for start, part in parts:
            stream += Trace(part.astype(np.float32), {**header, "starttime": t0 + start / rate})
    buffer = io.BytesIO()
    stream.write(buffer, format="MSEED")
    return buffer.getvalue()


def test_mseed_components_are_mapped_by_name(bundle: Path) -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(size=(3, 4000))
    data = _mseed({"BHZ": 100 * noise[0], "BHE": noise[1], "BHN": 10 * noise[2]})
    waveform, rate, p, warnings = SeismicInferenceEngine(bundle).load_from_mseed(data)
    assert waveform.shape == (3, 4000) and rate == 100 and p is None and warnings == []
    np.testing.assert_allclose(waveform.std(axis=1), [1, 10, 100], rtol=0.1)  # E, N, Z


def test_mseed_vertical_only_is_zero_filled(bundle: Path) -> None:
    waveform, _, _, warnings = SeismicInferenceEngine(bundle).load_from_mseed(_mseed({"EHZ": np.ones(4000)}))
    assert not waveform[:2].any() and waveform[2].any()
    assert any("Missing component" in w for w in warnings)


def test_mseed_gap_and_resampling_are_reported(bundle: Path) -> None:
    rng = np.random.default_rng(0)
    data = _mseed({c: rng.normal(size=8000) for c in ("HHE", "HHN", "HHZ")}, rate=200.0, gap=True)
    waveform, rate, _, warnings = SeismicInferenceEngine(bundle).load_from_mseed(data)
    assert rate == 100 and waveform.shape == (3, 4000) and np.isfinite(waveform).all()
    assert any("gap" in w for w in warnings) and any("Resampled" in w for w in warnings)


def test_garbage_file_raises_value_error(bundle: Path) -> None:
    with pytest.raises(ValueError, match="MiniSEED"):
        SeismicInferenceEngine(bundle).load_from_mseed(b"not a seismogram")


@pytest.mark.parametrize("n_samples", [500, 3000, 3001, 20000])
def test_predict_accepts_any_record_length(bundle: Path, n_samples: int) -> None:
    result = SeismicInferenceEngine(bundle).predict(np.random.default_rng(0).normal(size=(3, n_samples)), 100)
    window = result["results"]["window"]
    assert 0 <= window["start_sample"] <= max(0, n_samples - 3000)
    json.dumps(result, allow_nan=False)


def test_picks_are_reported_in_record_coordinates(bundle: Path) -> None:
    waveform = np.random.default_rng(0).normal(size=(3, 20000))
    result = SeismicInferenceEngine(bundle).predict(waveform, 100, p_arrival_sample=12000)["results"]
    assert result["window"]["start_sample"] == 11000
    assert 11000 <= result["phase_picks"]["p_arrival_sample"] <= 14000


def test_nan_samples_do_not_reach_the_output(bundle: Path) -> None:
    waveform = np.random.default_rng(0).normal(size=(3, 3000))
    waveform[1, 100:200] = np.nan
    result = SeismicInferenceEngine(bundle).predict(waveform, 100)
    json.dumps(result, allow_nan=False)
    assert any("Non-finite" in w for w in result["warnings"])


def test_partly_trained_model_is_flagged(bundle: Path) -> None:
    config = json.loads((bundle / "model_config.json").read_text())
    (bundle / "model_config.json").write_text(json.dumps({**config, "trained_tasks": ["detection", "phase_pick"]}))
    result = SeismicInferenceEngine(bundle).predict(np.random.default_rng(0).normal(size=(3, 3000)), 100)
    assert any("not trained for: magnitude, risk" in w for w in result["warnings"])
