"""Tests for AES-FedLoRA server orchestration and update management."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from aes_fedlora.clients.updater import ClientUpdate, LoRAState
from aes_fedlora.server.coordinator import FederatedCoordinator
from aes_fedlora.server.scheduler import ClientScheduler, ParticipationMode
from aes_fedlora.server.server import AESFedServer, UpdateBuffer
from aes_fedlora.server.version_manager import VersionManager
from aes_fedlora.utils.config_loader import (
    AESFedLoRAConfig,
    FederatedConfig,
    LoggingConfig,
    LoRAConfig,
    ModelConfig,
    TrainingConfig,
)


def _config(buffer_size: int = 5, num_clients: int = 10) -> AESFedLoRAConfig:
    """Build a small typed config for server tests."""

    return AESFedLoRAConfig(
        project_name="AES-FedLoRA",
        project_description="test",
        seed=42,
        model=ModelConfig("test-model", "distilbert", "test", 2, 16),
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
            num_clients=num_clients,
            buffer_size=buffer_size,
            global_rounds=2,
            client_fraction=0.5,
            staleness_weighting=True,
        ),
        lora=LoRAConfig(8, 16, 0.05, ("q_lin", "v_lin")),
        logging=LoggingConfig("INFO", Path("logs"), "metrics.jsonl", True, True),
    )


def _lora_state(value: float = 0.0) -> LoRAState:
    """Create a dummy LoRA adapter state."""

    return {
        "base_model.model.layer.lora_A.default.weight": torch.full((2, 3), value),
        "base_model.model.layer.lora_B.default.weight": torch.full((3, 2), value),
    }


def _update(client_id: int, version: int = 0) -> ClientUpdate:
    """Create a dummy client update with LoRA deltas only."""

    return ClientUpdate(
        client_id=client_id,
        version=version,
        epochs=1,
        A_delta={"base_model.model.layer.lora_A.default.weight": torch.ones((2, 3))},
        B_delta={"base_model.model.layer.lora_B.default.weight": torch.ones((3, 2))},
        train_loss=0.5,
        val_loss=0.4,
        accuracy=0.8,
        training_time=0.1,
    )


class DummyClient:
    """Small client double for coordinator lifecycle tests."""

    def __init__(self, client_id: int) -> None:
        self.client_id = client_id
        self.received_version: int | None = None
        self.trained = False

    def receive_global_model(self, global_model: LoRAState, version: int) -> None:
        self.received_model = global_model
        self.received_version = version

    def train_local(self) -> None:
        self.trained = True

    def generate_update(self) -> ClientUpdate:
        return _update(self.client_id, self.received_version or 0)

    def simulate_dropout(self, probability: float = 0.0) -> bool:
        return False


def test_clients_register_and_broadcast_works() -> None:
    """Server should register clients and broadcast LoRA state."""

    server = AESFedServer(global_model=_lora_state(), config=_config())
    server.initialize()
    clients = [DummyClient(index) for index in range(3)]

    server.register_clients(clients)
    payloads = server.broadcast_model([0, 2])

    assert sorted(server.client_registry) == [0, 1, 2]
    assert sorted(payloads) == [0, 2]
    assert clients[0].received_version == 0
    assert clients[2].received_version == 0
    assert all("lora_" in name for payload in payloads.values() for name in payload)


def test_update_buffer_preserves_updates_and_full_state() -> None:
    """UpdateBuffer should store updates until K capacity."""

    buffer = UpdateBuffer(max_size=2)

    assert buffer.add(_update(1)) is True
    assert buffer.add(_update(2)) is True
    assert buffer.is_full() is True
    assert buffer.add(_update(3)) is False
    assert buffer.size() == 2
    assert buffer.remove(1).client_id == 1
    buffer.clear()
    assert buffer.size() == 0


def test_scheduler_modes_work() -> None:
    """Scheduler should support full, random, and top-k participation."""

    full = ClientScheduler(num_clients=10, participation_rate=1.0, mode=ParticipationMode.FULL)
    random_scheduler = ClientScheduler(
        num_clients=10,
        participation_rate=0.5,
        mode=ParticipationMode.RANDOM,
        seed=1,
    )
    top_k = ClientScheduler(num_clients=10, participation_rate=0.5, mode=ParticipationMode.TOP_K)

    assert full.select_clients() == list(range(10))
    assert len(random_scheduler.select_clients()) == 5
    assert top_k.select_clients() == [0, 1, 2, 3, 4]


def test_version_manager_tracks_versions_and_staleness() -> None:
    """VersionManager should compute raw version difference."""

    manager = VersionManager(initial_version=7)

    manager.update_client_version(client_id=3, version=5)

    assert manager.get_version() == 7
    assert manager.check_staleness(client_id=3) == 2
    assert manager.increment() == 8
    assert manager.check_staleness(client_id=3) == 3


def test_round_lifecycle_collects_updates_and_writes_logs(tmp_path: Path) -> None:
    """Coordinator should run one orchestration round and fill the update buffer."""

    server = AESFedServer(
        global_model=_lora_state(),
        config=_config(buffer_size=5, num_clients=10),
    )
    server.logger = server.logger.__class__(output_dir=tmp_path / "logs")
    server.initialize()
    server.register_clients([DummyClient(index) for index in range(10)])
    scheduler = ClientScheduler(
        num_clients=10,
        participation_rate=0.5,
        mode=ParticipationMode.TOP_K,
    )
    coordinator = FederatedCoordinator(server=server, scheduler=scheduler)

    report = coordinator.run_round()
    metrics = server.record_round_metrics([0, 1, 2, 3, 4], tmp_path / "server_metrics.csv")
    state = server.get_server_state([0, 1, 2, 3, 4])
    state_path = state.save(tmp_path / "state.json")

    assert report["round_number"] == 1
    assert report["global_version"] == 0
    assert report["selected_clients"] == [0, 1, 2, 3, 4]
    assert report["updates_received"] == 5
    assert report["buffer_full"] is True
    assert report["ready_for_aggregation"] is True
    assert server.update_buffer.size() == 5
    assert metrics["num_updates"] == 5
    assert state_path.exists()
    assert (tmp_path / "logs" / "round_1.json").exists()
