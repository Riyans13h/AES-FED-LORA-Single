"""Federated client abstraction for local LoRA fine-tuning."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import logging
import random
import time

import torch

from aes_fedlora.clients.metrics import ClientMetrics
from aes_fedlora.clients.trainer import LocalTrainer, TaskTypeName
from aes_fedlora.clients.updater import ClientUpdate, LoRAState, UpdateGenerator, extract_lora_state
from aes_fedlora.utils.config_loader import TrainingConfig


LOGGER = logging.getLogger(__name__)


@dataclass
class FederatedClient:
    """A local federated client that trains and returns LoRA-only updates.

    The client has no knowledge of server scheduling, aggregation, staleness
    weighting, SVD reconstruction, or federated rounds. It receives a global
    adapter state, trains locally, and packages a local LoRA delta.
    """

    client_id: int
    dataset: torch.utils.data.Dataset
    model: torch.nn.Module
    tokenizer: Any
    training_config: TrainingConfig
    device: torch.device | str = "cpu"
    validation_dataset: torch.utils.data.Dataset | None = None
    task_type: TaskTypeName = "classification"
    current_version: int = 0
    local_metrics: ClientMetrics = field(init=False)
    _global_lora_state: LoRAState = field(default_factory=dict, init=False, repr=False)
    _last_history: list[Any] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        """Initialize metrics and normalize the device."""

        self.device = torch.device(self.device)
        self.model.to(self.device)
        self.local_metrics = ClientMetrics(client_id=self.client_id)
        self._global_lora_state = extract_lora_state(self.model)

    def receive_global_model(self, global_model: torch.nn.Module | LoRAState, version: int) -> None:
        """Receive global LoRA adapters and record the version."""

        state = (
            extract_lora_state(global_model)
            if isinstance(global_model, torch.nn.Module)
            else {
                name: tensor.detach().cpu().clone()
                for name, tensor in global_model.items()
                if "lora_" in name
            }
        )
        if not state:
            raise ValueError("Global model payload contains no LoRA parameters")

        model_state = self.model.state_dict()
        model_state.update(state)
        self.model.load_state_dict(model_state, strict=False)
        self._global_lora_state = state
        self.current_version = int(version)
        LOGGER.info("Client %d received global LoRA version %d", self.client_id, version)

    def train_local(self) -> list[Any]:
        """Run local fine-tuning and return epoch metric history."""

        trainer = LocalTrainer(
            model=self.model,
            train_dataset=self.dataset,
            validation_dataset=self.validation_dataset,
            training_config=self.training_config,
            device=self.device,
            task_type=self.task_type,
            metrics=self.local_metrics,
            client_id=self.client_id,
        )
        self._last_history = trainer.train()
        return self._last_history

    def generate_update(self) -> ClientUpdate:
        """Generate a LoRA-only update relative to the received global state."""

        latest_metrics = self.local_metrics.latest()
        return UpdateGenerator().generate(
            client_id=self.client_id,
            version=self.current_version,
            epochs=int(latest_metrics.get("epochs") or 0),
            global_model=self._global_lora_state,
            local_model=self.model,
            metrics=latest_metrics,
        )

    def reset_state(self) -> None:
        """Reset local metrics and cached training history."""

        self.local_metrics = ClientMetrics(client_id=self.client_id)
        self._last_history = []
        LOGGER.info("Reset local state for client %d", self.client_id)

    def get_metrics(self) -> dict[str, Any]:
        """Return all tracked client metrics as a dictionary."""

        return self.local_metrics.to_dict()

    def simulate_latency(self, min_seconds: float = 0.0, max_seconds: float = 1.0) -> float:
        """Sleep for a random latency interval and return the elapsed delay."""

        if min_seconds < 0 or max_seconds < min_seconds:
            raise ValueError("Latency bounds must satisfy 0 <= min_seconds <= max_seconds")
        delay = random.uniform(min_seconds, max_seconds)
        time.sleep(delay)
        return delay

    def simulate_slow_client(self, slowdown_factor: float = 2.0) -> None:
        """Mark the client as slow by scaling recorded training time."""

        if slowdown_factor <= 0:
            raise ValueError("slowdown_factor must be greater than zero")
        self.local_metrics.training_time *= slowdown_factor
        LOGGER.info("Simulated slow client %d with factor %.2f", self.client_id, slowdown_factor)

    def simulate_dropout(self, probability: float = 0.1) -> bool:
        """Randomly decide whether this client drops out of a future request."""

        if probability < 0.0 or probability > 1.0:
            raise ValueError("Dropout probability must be in [0, 1]")
        dropped = random.random() < probability
        LOGGER.info("Client %d dropout simulation result: %s", self.client_id, dropped)
        return dropped
