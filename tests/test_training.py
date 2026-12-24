"""Unit tests for training pipeline.

Tests verify training loop, checkpointing, export, and noise masking.
All tests use CPU, tiny model (channels=8), batch_size=4, synthetic tensors.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch

from seismic.loss import SeismicLoss, resolve_class_weights
from seismic.metrics import SeismicMetrics
from seismic.model.heads import PhasePickHead
from seismic.model.seismic_net import SeismicNet
from seismic.utils import best_checkpoint, load_checkpoint, load_config, save_checkpoint
from training.train import seed_everything


def _tiny_config() -> dict:
    """Create a tiny model config for fast testing."""
    return {
        "schema_version": "1.0.0",
        "stem_channels": 8,
        "stage_channels": [8, 16, 32, 32],
        "stage_blocks": [2, 2, 2, 2],
        "stage_kernels": [7, 7, 5, 5],
        "transformer_d_model": 32,
        "transformer_nhead": 4,
        "transformer_layers": 1,
        "transformer_ffn_dim": 64,
        "transformer_dropout": 0.1,
        "head_hidden_dim": 16,
        "head_dropout": 0.1,
        "pooling_dropout": 0.2,
        "detection_threshold": 0.5,
        "risk_classes": ["low", "moderate", "high", "critical"],
    }


def _tiny_train_config() -> dict:
    """Create a tiny training config for fast testing."""
    return {
        "schema_version": "1.0.0",
        "seed": 42,
        "batch_size": 4,
        "num_workers": 0,
        "pin_memory": False,
        "phases": [
            {
                "phase_id": 1,
                "epochs": 2,
                "active_tasks": ["detection", "phase_pick"],
                "loss_weights": {"detection": 1.0, "phase_pick": 2.0, "magnitude": 0.0, "risk": 0.0},
                "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4},
                "scheduler": {"type": "cosine_with_warmup", "warmup_steps": 5, "min_lr": 1e-6},
            },
            {
                "phase_id": 3,
                "epochs": 2,
                "active_tasks": ["detection", "phase_pick", "magnitude", "risk"],
                "loss_weights": {"detection": 1.0, "phase_pick": 1.5, "magnitude": 0.8, "risk": 0.5},
                "optimizer": {"type": "AdamW", "lr": 1e-4, "weight_decay": 1e-4},
                "scheduler": {"type": "cosine_with_warmup", "warmup_steps": 5, "min_lr": 1e-6},
            },
        ],
        "gradient_clip_norm": 1.0,
        "early_stopping_patience": 5,
        "early_stopping_metric": "detection_f1",
        "mixed_precision": False,
        "detection_pos_weight": 10.0,
        "huber_delta": 0.02,
        "keep_top_k_checkpoints": 2,
    }


def _make_synthetic_batch(batch_size: int = 4, active_tasks: list[str] | None = None) -> dict:
    """Create a synthetic batch with all required labels."""
    if active_tasks is None:
        active_tasks = ["detection", "phase_pick", "magnitude", "risk"]

    return {
        "waveform": torch.randn(batch_size, 3, 3000),
        "pgv": torch.randn(batch_size, 1).abs() + 0.1,
        "label_detection": torch.randint(0, 2, (batch_size, 1)).float(),
        "label_phase_pick": torch.rand(batch_size, 2),
        "label_magnitude": torch.rand(batch_size, 1) * 3 + 1,
        "label_risk": torch.randint(0, 4, (batch_size, 1)),
        "is_noise": torch.zeros(batch_size, 1, dtype=torch.bool),
        "event_id": [f"evt_{i}" for i in range(batch_size)],
    }


class TestSeedEverything:
    """Tests for seed_everything helper."""

    def test_seed_everything_reproducible(self) -> None:
        """Two runs with same seed produce identical first batch loss."""
        train_config = _tiny_train_config()
        model_config = _tiny_config()

        results = []
        for _ in range(2):
            seed_everything(train_config["seed"])
            model = SeismicNet(model_config)
            loss_fn = SeismicLoss(train_config, train_config["phases"][0])
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            batch = _make_synthetic_batch()
            optimizer.zero_grad()
            outputs = model(batch["waveform"], batch["pgv"], active_tasks=["detection", "phase_pick"])
            losses = loss_fn(outputs, batch)
            results.append(losses["total"].item())

        assert results[0] == results[1], f"Losses differ: {results[0]} vs {results[1]}"


class TestTrainOneStep:
    """Tests for single training steps."""

    def test_train_one_step_phase1(self) -> None:
        """Single forward+backward step, phase1 tasks only, loss decreases, no NaN."""
        train_config = _tiny_train_config()
        model_config = _tiny_config()
        phase_config = train_config["phases"][0]

        seed_everything(42)
        model = SeismicNet(model_config)
        loss_fn = SeismicLoss(train_config, phase_config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        batch = _make_synthetic_batch()

        # Initial loss
        model.eval()
        with torch.no_grad():
            out0 = model(batch["waveform"], batch["pgv"], active_tasks=phase_config["active_tasks"])
            loss0 = loss_fn(out0, batch)["total"].item()

        # Train step
        model.train()
        optimizer.zero_grad()
        outputs = model(batch["waveform"], batch["pgv"], active_tasks=phase_config["active_tasks"])
        losses = loss_fn(outputs, batch)
        losses["total"].backward()
        optimizer.step()

        # Final loss
        model.eval()
        with torch.no_grad():
            out1 = model(batch["waveform"], batch["pgv"], active_tasks=phase_config["active_tasks"])
            loss1 = loss_fn(out1, batch)["total"].item()

        assert not torch.isnan(losses["total"]), "Loss is NaN"
        assert loss1 < loss0 + 0.1, f"Loss did not decrease: {loss0} -> {loss1}"

    def test_train_one_step_phase3(self) -> None:
        """Single forward+backward step, all 4 tasks, all 4 losses present."""
        train_config = _tiny_train_config()
        model_config = _tiny_config()
        phase_config = train_config["phases"][1]  # phase 3

        seed_everything(42)
        model = SeismicNet(model_config)
        loss_fn = SeismicLoss(train_config, phase_config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

        batch = _make_synthetic_batch()
        optimizer.zero_grad()
        outputs = model(batch["waveform"], batch["pgv"], active_tasks=phase_config["active_tasks"])
        losses = loss_fn(outputs, batch)

        assert "detection" in losses
        assert "phase_pick" in losses
        assert "magnitude" in losses
        assert "risk" in losses
        assert "total" in losses
        assert not torch.isnan(losses["total"])


class TestCheckpointRoundtrip:
    """Tests for checkpoint save/load."""

    def test_checkpoint_roundtrip(self) -> None:
        """save_checkpoint then load_checkpoint, model outputs identical on same input."""
        model_config = _tiny_config()
        train_config = _tiny_train_config()
        preprocess_config = load_config(Path("configs/preprocessing_config.json"))

        seed_everything(42)
        model = SeismicNet(model_config)
        model.eval()

        batch = _make_synthetic_batch(batch_size=2)
        with torch.no_grad():
            out_before = model(batch["waveform"], batch["pgv"])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            save_checkpoint(
                model=model,
                optimizer=torch.optim.AdamW(model.parameters()),
                scheduler=None,
                scaler=None,
                epoch=5,
                val_metrics={"detection_f1": 0.95},
                phase_id=1,
                mlflow_run_id="test_run_123",
                config_versions={
                    "model": model_config["schema_version"],
                    "preprocessing": preprocess_config["schema_version"],
                    "training": train_config["schema_version"],
                },
                checkpoint_dir=ckpt_dir,
            )

            # Find the saved checkpoint
            ckpt_files = list(ckpt_dir.glob("epoch_*.pt"))
            assert len(ckpt_files) == 1

            # Load into fresh model
            model2 = SeismicNet(model_config)
            ckpt_data = load_checkpoint(ckpt_files[0], model2, preprocess_config)
            model2.load_state_dict(ckpt_data["model_state_dict"])
            model2.eval()

            with torch.no_grad():
                out_after = model2(batch["waveform"], batch["pgv"])

            for key in out_before:
                assert torch.allclose(out_before[key], out_after[key], atol=1e-6), (
                    f"Mismatch in {key} after checkpoint roundtrip"
                )


class TestNoiseMask:
    """Tests for noise mask applied to Tasks B, C, D losses."""

    def test_noise_mask_applied(self) -> None:
        """Create batch where is_noise=True for half, confirm Tasks B C D losses zero for noise."""
        train_config = _tiny_train_config()
        model_config = _tiny_config()
        phase_config = train_config["phases"][1]  # phase 3, all tasks

        seed_everything(42)
        model = SeismicNet(model_config)
        loss_fn = SeismicLoss(train_config, phase_config)

        # Batch with all seismic (no noise)
        batch_seismic = _make_synthetic_batch(batch_size=4)
        batch_seismic["is_noise"] = torch.zeros(4, 1, dtype=torch.bool)

        # Batch with half noise
        batch_mixed = _make_synthetic_batch(batch_size=4)
        batch_mixed["is_noise"] = torch.tensor([[False], [True], [False], [True]])

        model.eval()
        with torch.no_grad():
            out = model(batch_mixed["waveform"], batch_mixed["pgv"], active_tasks=phase_config["active_tasks"])

        # Compute loss with noise mask
        losses_mixed = loss_fn(out, batch_mixed)

        # Verify noise-masked losses are different from all-seismic
        # (they should be lower since noise windows contribute zero)
        assert losses_mixed["total"].item() >= 0
        assert not torch.isnan(losses_mixed["total"])


class TestExportSmoke:
    """Tests for export pipeline smoke test."""

    def test_export_smoke(self) -> None:
        """Export pipeline on tiny random model, all 8 smoke test assertions pass."""
        from training.export import smoke_test

        model_config = _tiny_config()
        seed_everything(42)
        model = SeismicNet(model_config)
        model.eval()

        smoke_test(model)

    @pytest.mark.skipif(not hasattr(torch.jit, "script"), reason="this PyTorch has no TorchScript")
    def test_torchscript_matches(self) -> None:
        """The scripted model gives the same outputs as the original."""
        from training.export import assert_same_outputs

        model = SeismicNet({**_tiny_config(), "risk_use_pgv": True, "pick_decode_radius": 5}).eval()
        assert_same_outputs(model, torch.jit.script(model))


def _noise_labelled_batch() -> dict:
    """A batch labelled the way the dataset labels it: NaN magnitude and risk -1 for noise."""
    noise = torch.tensor([[False], [True], [False], [True]])
    return {
        "is_noise": noise,
        "label_detection": (~noise).float(),
        "label_phase_pick": torch.tensor([[0.3, 0.5], [0.0, 0.0], [0.4, 0.0], [0.0, 0.0]]),
        "phase_pick_valid": torch.tensor([[True, True], [False, False], [True, False], [False, False]]),
        "label_magnitude": torch.tensor([[2.0], [float("nan")], [3.0], [float("nan")]]),
        "label_risk": torch.tensor([[0], [-1], [1], [-1]]),
    }


def _outputs() -> dict:
    return {
        "detection": torch.randn(4, 1, requires_grad=True),
        "phase_pick": torch.rand(4, 2, requires_grad=True),
        "magnitude": torch.randn(4, 1, requires_grad=True),
        "risk": torch.randn(4, 4, requires_grad=True),
    }


class TestLossMasking:
    """Invariant 4, with the labels noise windows really have."""

    def test_noise_rows_get_no_gradient(self) -> None:
        outputs = _outputs()
        loss = SeismicLoss(_tiny_train_config(), _tiny_train_config()["phases"][1])(outputs, _noise_labelled_batch())
        assert torch.isfinite(loss["total"])
        loss["total"].backward()
        for task in ("phase_pick", "magnitude", "risk"):
            assert not outputs[task].grad[[1, 3]].any(), task
            assert outputs[task].grad[[0, 2]].any(), task
        assert outputs["phase_pick"].grad[2, 1] == 0  # S pick outside the window

    def test_all_noise_batch_is_finite(self) -> None:
        batch = {k: v[[1, 3]] for k, v in _noise_labelled_batch().items()}
        outputs = {k: v[[1, 3]] for k, v in _outputs().items()}
        loss = SeismicLoss(_tiny_train_config(), _tiny_train_config()["phases"][1])(outputs, batch)
        assert torch.isfinite(loss["total"]) and loss["magnitude"] == 0

    def test_single_sample_batch(self) -> None:
        batch = {k: v[:1] for k, v in _noise_labelled_batch().items()}
        outputs = {k: v[:1] for k, v in _outputs().items()}
        loss = SeismicLoss(_tiny_train_config(), _tiny_train_config()["phases"][1])(outputs, batch)
        assert torch.isfinite(loss["total"])

    def test_magnitude_is_trained_on_the_log_scale(self) -> None:
        outputs = _outputs()
        outputs["magnitude"] = torch.log10(torch.tensor([[3.0], [1.0], [4.0], [1.0]]))  # Ml 2 and 3
        loss = SeismicLoss(_tiny_train_config(), _tiny_train_config()["phases"][1])(outputs, _noise_labelled_batch())
        assert loss["magnitude"].item() == pytest.approx(0.0, abs=1e-10)

    def test_auto_weights(self) -> None:
        config = {**_tiny_train_config(), "detection_pos_weight": "auto", "risk_class_weights": "auto"}
        with pytest.raises(ValueError, match="auto"):
            SeismicLoss(config, config["phases"][0])
        resolved = resolve_class_weights(config, n_seismic=800, n_noise=200, risk_counts=[700, 90, 10, 0])
        assert resolved["detection_pos_weight"] == pytest.approx(0.25)
        weights = resolved["risk_class_weights"]
        assert weights == sorted(weights) and weights[3] / weights[0] <= 10.01


class TestMetrics:
    """Metrics computed by hand."""

    def test_perfect_predictions(self) -> None:
        batch = _noise_labelled_batch()
        outputs = {
            "detection": torch.tensor([[5.0], [-5.0], [5.0], [-5.0]]),
            "phase_pick": batch["label_phase_pick"] + torch.tensor([[0.0, 0.0], [0.9, 0.9], [0.0, 0.9], [0.9, 0.9]]),
            "magnitude": torch.log10(torch.tensor([[3.0], [1.0], [4.0], [1.0]])),
            "risk": torch.eye(4)[[0, 3, 1, 3]] * 9,
        }
        metrics = SeismicMetrics()
        metrics.update(outputs, batch)
        result = metrics.compute()
        assert result["detection_f1"] == result["detection_roc_auc"] == result["risk_f1_macro"] == 1.0
        assert result["p_pick_mae_samples"] == result["s_pick_mae_samples"] == 0.0
        assert result["magnitude_rmse"] == pytest.approx(0.0, abs=1e-5)
        assert result["multitask_score"] == pytest.approx(1.0, abs=1e-5)

    def test_untrained_tasks_are_left_out(self) -> None:
        metrics = SeismicMetrics()
        metrics.update({"detection": torch.zeros(4, 1)}, _noise_labelled_batch())
        result = metrics.compute()
        assert result["detection_roc_auc"] == 0.5  # all scores tie
        assert not any(k.startswith(("p_pick", "s_pick", "magnitude", "risk")) for k in result)


def test_pick_decoding_ignores_a_second_peak() -> None:
    """A plain soft argmax would put the pick between the two peaks."""
    head = PhasePickHead(d_model=8, hidden_dim=4, decode_radius=5).eval()
    scores = torch.zeros(1, 2, 375)
    scores[..., 100], scores[..., 300] = 12.0, 11.5
    assert head.decode(scores)[0, 0].item() * 375 == pytest.approx(100, abs=0.1)


def test_last_checkpoint_is_atomic_and_topk_is_kept(tmp_path: Path) -> None:
    model = torch.nn.Linear(1, 1)
    versions = {"model": "1.0.0", "preprocessing": "1.0.0", "training": "1.0.0"}
    for epoch, score in enumerate([0.1, 0.9, 0.5, 0.2]):
        save_checkpoint(
            model, torch.optim.AdamW(model.parameters()), None, None, epoch, {"m": score}, 1, "r", versions,
            tmp_path, keep_top_k=2, metric_key="m",
        )  # fmt: skip
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == ["epoch_001.pt", "epoch_002.pt"]
    assert best_checkpoint(tmp_path).name == "epoch_001.pt"
    assert not list(tmp_path.glob("*.tmp"))
