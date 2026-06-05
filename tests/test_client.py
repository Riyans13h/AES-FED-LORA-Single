"""Tests for the local federated client engine."""

from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from aes_fedlora.clients.client import FederatedClient
from aes_fedlora.clients.trainer import LocalTrainer
from aes_fedlora.clients.updater import extract_lora_state
from aes_fedlora.models.lora_model import LoRAAdapterManager
from aes_fedlora.utils.config_loader import TrainingConfig
from peft import TaskType


def _training_config() -> TrainingConfig:
    """Return a minimal local training config for tests."""

    return TrainingConfig(
        learning_rate=0.01,
        batch_size=4,
        local_epochs=1,
        weight_decay=0.0,
        warmup_ratio=0.0,
        early_stopping_epsilon=0.01,
        early_stopping_patience=2,
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
    )


def _dataset(num_samples: int = 12) -> Dataset:
    """Create a tiny tokenized classification dataset."""

    dataset = Dataset.from_dict(
        {
            "input_ids": [[1, 2, 3, 4, 0, 0, 0, 0] for _ in range(num_samples)],
            "attention_mask": [[1, 1, 1, 1, 0, 0, 0, 0] for _ in range(num_samples)],
            "labels": [index % 2 for index in range(num_samples)],
        }
    )
    return dataset


def _lora_model() -> torch.nn.Module:
    """Build a tiny DistilBERT model with LoRA adapters."""

    base_model = DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=32,
            n_layers=1,
            dim=32,
            hidden_dim=64,
            n_heads=4,
            num_labels=2,
        )
    )
    return LoRAAdapterManager(rank=2, alpha=4, dropout=0.0).inject_adapters(
        model=base_model,
        task_type=TaskType.SEQ_CLS,
        target_modules=("q_lin", "v_lin"),
    )


def test_client_receives_model_and_trains_locally() -> None:
    """Client should receive a global adapter state and complete local training."""

    model = _lora_model()
    client = FederatedClient(
        client_id=3,
        dataset=_dataset(),
        validation_dataset=_dataset(4),
        model=model,
        tokenizer=None,
        training_config=_training_config(),
        device="cpu",
    )
    global_state = extract_lora_state(model)

    client.receive_global_model(global_state, version=7)
    history = client.train_local()
    metrics = client.get_metrics()

    assert client.current_version == 7
    assert len(history) == 1
    assert metrics["loss_history"]
    assert metrics["accuracy_history"]
    assert metrics["training_time"] > 0


def test_client_generates_lora_only_update_and_serializes_payload(tmp_path: Path) -> None:
    """Client updates should contain LoRA deltas and no base-model weights."""

    model = _lora_model()
    client = FederatedClient(
        client_id=3,
        dataset=_dataset(),
        validation_dataset=_dataset(4),
        model=model,
        tokenizer=None,
        training_config=_training_config(),
        device="cpu",
    )
    client.receive_global_model(extract_lora_state(model), version=7)
    client.train_local()

    update = client.generate_update()
    payload = update.to_payload()
    json_path = update.save_json(tmp_path / "client_update.json")
    torch_path = update.save_torch(tmp_path / "client_update.pt")

    assert update.client_id == 3
    assert update.version == 7
    assert update.epochs == 1
    assert update.A_delta
    assert update.B_delta
    assert update.val_loss is not None
    assert update.accuracy is not None
    assert json_path.exists()
    assert torch_path.exists()
    assert "delta_A" in payload
    assert "delta_B" in payload
    assert "base_model" not in payload
    assert all("lora_A" in name for name in update.A_delta)
    assert all("lora_B" in name for name in update.B_delta)
    assert all("lora_" in name for name in list(update.A_delta) + list(update.B_delta))


def test_client_metrics_save_and_plot(tmp_path: Path) -> None:
    """Client metrics should be persisted and visualized."""

    model = _lora_model()
    client = FederatedClient(
        client_id=5,
        dataset=_dataset(),
        validation_dataset=_dataset(4),
        model=model,
        tokenizer=None,
        training_config=_training_config(),
        device="cpu",
    )
    client.receive_global_model(extract_lora_state(model), version=1)
    client.train_local()

    metrics_path = client.local_metrics.save_json(tmp_path / "logs")
    plot_paths = client.local_metrics.plot_metrics(tmp_path / "client_metrics")

    assert metrics_path.exists()
    assert len(plot_paths) == 3
    assert all(path.exists() for path in plot_paths)


def test_simulation_helpers_are_available() -> None:
    """Simulation hooks should return deterministic edge-case behavior."""

    client = FederatedClient(
        client_id=1,
        dataset=_dataset(),
        model=_lora_model(),
        tokenizer=None,
        training_config=_training_config(),
        device="cpu",
    )

    assert client.simulate_latency(0.0, 0.0) == 0.0
    assert client.simulate_dropout(0.0) is False
    assert client.simulate_dropout(1.0) is True


def test_local_trainer_uses_adaptive_early_stopping(monkeypatch) -> None:
    """LocalTrainer should stop before max epochs when validation stalls."""

    class TinyLoRAModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_A = torch.nn.Parameter(torch.tensor([1.0]))

    config = TrainingConfig(
        learning_rate=0.01,
        batch_size=2,
        local_epochs=5,
        weight_decay=0.0,
        warmup_ratio=0.0,
        early_stopping_epsilon=0.05,
        early_stopping_patience=1,
        gradient_accumulation_steps=1,
        max_grad_norm=1.0,
    )
    trainer = LocalTrainer(
        model=TinyLoRAModel(),
        train_dataset=_dataset(4),
        validation_dataset=_dataset(4),
        training_config=config,
        device="cpu",
    )
    validation_losses = iter([1.0, 0.99, 0.98, 0.97])

    monkeypatch.setattr(trainer, "_train_epoch", lambda train_loader, optimizer: 0.5)
    monkeypatch.setattr(
        trainer,
        "validate",
        lambda: {
            "validation_loss": next(validation_losses),
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
        },
    )

    history = trainer.train()

    assert len(history) == 2
