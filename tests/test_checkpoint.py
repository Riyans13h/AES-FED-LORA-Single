"""Tests for checkpointing, experiment tracking, and model registry."""

from __future__ import annotations

from pathlib import Path

import torch

from aes_fedlora.server.checkpoint import CheckpointManager
from aes_fedlora.server.experiment_tracker import ExperimentTracker, compare_experiments
from aes_fedlora.server.model_registry import ModelRegistry
from aes_fedlora.utils.config_loader import (
    AESFedLoRAConfig,
    FederatedConfig,
    LoggingConfig,
    LoRAConfig,
    ModelConfig,
    TrainingConfig,
)


def _config() -> AESFedLoRAConfig:
    """Build a typed config for checkpoint and experiment tests."""

    return AESFedLoRAConfig(
        project_name="AES-FedLoRA",
        project_description="test",
        seed=42,
        model=ModelConfig("distilbert-base-uncased", "distilbert", "imdb", 2, 16),
        training=TrainingConfig(
            learning_rate=0.001,
            batch_size=2,
            local_epochs=1,
            weight_decay=0.0,
            warmup_ratio=0.0,
            early_stopping_epsilon=0.01,
            early_stopping_patience=2,
            gradient_accumulation_steps=1,
            max_grad_norm=1.0,
        ),
        federated=FederatedConfig(
            num_clients=10,
            buffer_size=5,
            global_rounds=3,
            client_fraction=0.5,
            staleness_weighting=True,
        ),
        lora=LoRAConfig(8, 16, 0.05, ("q_lin", "v_lin")),
        logging=LoggingConfig("INFO", Path("logs"), "metrics.jsonl", True, True),
    )


def _model() -> torch.nn.Module:
    """Create a tiny model for checkpoint tests."""

    return torch.nn.Linear(3, 2)


def test_save_and_load_checkpoint(tmp_path: Path) -> None:
    """CheckpointManager should save and load checkpoint contents."""

    manager = CheckpointManager(checkpoint_dir=tmp_path / "checkpoints")
    model = _model()

    checkpoint_path = manager.save_checkpoint(
        global_model=model,
        global_version=2,
        round_number=1,
        optimizer_state=None,
        metrics={"loss": 0.5, "accuracy": 0.7},
        config=_config(),
    )
    checkpoint = manager.load_checkpoint(checkpoint_path)

    assert checkpoint_path.exists()
    assert checkpoint["global_version"] == 2
    assert checkpoint["round_number"] == 1
    assert "weight" in checkpoint["global_model"]
    assert checkpoint["metrics"]["loss"] == 0.5


def test_resume_training_restores_model_and_optimizer(tmp_path: Path) -> None:
    """Resume should restore model and optimizer state from latest checkpoint."""

    manager = CheckpointManager(checkpoint_dir=tmp_path / "checkpoints")
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    original_weight = model.weight.detach().clone()
    manager.save_checkpoint(
        global_model=model,
        global_version=4,
        round_number=3,
        optimizer_state=optimizer.state_dict(),
        metrics={"loss": 0.4},
        config=_config(),
    )
    with torch.no_grad():
        model.weight.add_(10.0)

    resume_state = manager.resume_training(model=model, optimizer=optimizer)

    assert resume_state.global_version == 4
    assert resume_state.round_number == 3
    assert torch.allclose(model.weight.detach(), original_weight)


def test_save_best_model_tracks_loss_accuracy_and_f1(tmp_path: Path) -> None:
    """Best model should be saved according to configured best_metric."""

    loss_manager = CheckpointManager(checkpoint_dir=tmp_path / "loss", best_metric="loss")
    accuracy_manager = CheckpointManager(checkpoint_dir=tmp_path / "accuracy", best_metric="accuracy")
    f1_manager = CheckpointManager(checkpoint_dir=tmp_path / "f1", best_metric="f1")
    model = _model()

    loss_manager.save_checkpoint(model, 1, 1, metrics={"loss": 0.5})
    loss_manager.save_checkpoint(model, 2, 2, metrics={"loss": 0.4})
    accuracy_manager.save_checkpoint(model, 1, 1, metrics={"accuracy": 0.7})
    f1_manager.save_checkpoint(model, 1, 1, metrics={"f1": 0.8})

    assert (tmp_path / "loss" / "best_model.pt").exists()
    assert loss_manager.load_best()["round_number"] == 2
    assert (tmp_path / "accuracy" / "best_model.pt").exists()
    assert (tmp_path / "f1" / "best_model.pt").exists()


def test_register_model_and_get_best(tmp_path: Path) -> None:
    """ModelRegistry should register, query, list, and delete entries."""

    registry = ModelRegistry(registry_path=tmp_path / "model_registry.json")

    registry.register_model("m1", tmp_path / "a.pt", "exp1", {"accuracy": 0.8}, ["best"])
    registry.register_model("m2", tmp_path / "b.pt", "exp2", {"accuracy": 0.9}, ["best"])
    best = registry.get_best_model(metric="accuracy", mode="max")

    assert best is not None
    assert best.model_id == "m2"
    assert len(registry.list_models()) == 2
    assert registry.delete_model("m1") is True
    assert len(registry.list_models()) == 1


def test_export_experiment_metrics_metadata_plots_and_comparison(tmp_path: Path) -> None:
    """ExperimentTracker should export JSON, CSV metrics, metadata, plots, and comparison."""

    tracker = ExperimentTracker(output_dir=tmp_path / "experiments")

    experiment_id = tracker.start_experiment(
        config=_config(),
        experiment_id="experiment_001",
        aggregation_mode="AES-FedLoRA",
        svd_mode="MODE_B",
    )
    tracker.log_metric("loss", 0.5, round_number=1)
    tracker.log_round(
        1,
        {
            "loss": 0.5,
            "accuracy": 0.7,
            "precision": 0.6,
            "recall": 0.65,
            "f1": 0.62,
            "communication": 100.0,
            "energy": 2.5,
            "staleness": 1.0,
            "training_time": 3.0,
        },
    )
    export_path = tracker.end_experiment({"method": "AES-FedLoRA"})
    plot_paths = tracker.generate_plots(tmp_path / "plots")
    comparison_path = compare_experiments(
        [export_path],
        output_path=tmp_path / "comparison.csv",
    )

    assert experiment_id == "experiment_001"
    assert export_path.exists()
    assert (tmp_path / "experiments" / "metrics_history.csv").exists()
    assert (tmp_path / "experiments" / "experiment_metadata.json").exists()
    assert len(plot_paths) == 5
    assert all(path.exists() for path in plot_paths)
    assert comparison_path.exists()
