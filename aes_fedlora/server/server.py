"""Core AES-FedLoRA server orchestration and update management.

This module intentionally stops at orchestration: it maintains global LoRA
adapter state, registers clients, broadcasts the current adapter state, receives
client updates, buffers them, tracks rounds and versions, and writes server-side
logs/metrics. It does not implement aggregation, staleness weighting, SVD,
checkpoint persistence, dashboard logic, or evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter, time
from typing import Any, Iterable, Mapping
import csv
import json
import logging

import torch

from aes_fedlora.clients.updater import ClientUpdate, LoRAState, clone_lora_state, extract_lora_state
from aes_fedlora.server.version_manager import VersionManager
from aes_fedlora.utils.config_loader import AESFedLoRAConfig


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ServerState:
    """Snapshot of the server state at a point in time."""

    round_number: int
    global_version: int
    active_clients: list[int]
    buffer_size: int
    received_updates: int
    timestamp: float = field(default_factory=time)

    def to_json(self) -> str:
        """Serialize the server state as a JSON string."""

        return json.dumps(asdict(self), indent=2, sort_keys=True)

    def save(self, output_path: str | Path) -> Path:
        """Save the server state to a JSON file."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(self.to_json())
        LOGGER.info("Saved server state to %s", path)
        return path


@dataclass
class UpdateBuffer:
    """Bounded buffer preserving client LoRA updates until aggregation is added."""

    max_size: int = 5
    updates: list[ClientUpdate] = field(default_factory=list)

    def add(self, update: ClientUpdate) -> bool:
        """Add an update if the buffer has capacity.

        Returns:
            ``True`` when the update is stored, ``False`` when the buffer is
            already full.
        """

        if self.is_full():
            LOGGER.warning("Update buffer is full; rejecting update from client %d", update.client_id)
            return False
        self.updates.append(update)
        LOGGER.info("Buffered update from client %d (%d/%d)", update.client_id, self.size(), self.max_size)
        return True

    def remove(self, client_id: int) -> ClientUpdate | None:
        """Remove and return the first update for ``client_id`` if present."""

        for index, update in enumerate(self.updates):
            if update.client_id == client_id:
                return self.updates.pop(index)
        return None

    def clear(self) -> None:
        """Remove all buffered updates."""

        self.updates.clear()

    def is_full(self) -> bool:
        """Return whether the buffer has reached its configured capacity."""

        return self.size() >= self.max_size

    def size(self) -> int:
        """Return the number of buffered updates."""

        return len(self.updates)

    def get_updates(self) -> list[ClientUpdate]:
        """Return a shallow copy of buffered updates."""

        return list(self.updates)


@dataclass(frozen=True)
class CheckpointHooks:
    """No-op extension hooks for future checkpoint integration."""

    def on_round_end(self, server: "AESFedServer") -> None:
        """Hook called when a round ends. Saving is intentionally not implemented."""

        LOGGER.debug("Checkpoint hook on_round_end called for round %d", server.round_number)

    def on_best_model(self, server: "AESFedServer") -> None:
        """Hook called when a future best model is detected."""

        LOGGER.debug("Checkpoint hook on_best_model called at version %d", server.global_version)

    def on_training_end(self, server: "AESFedServer") -> None:
        """Hook called when future training lifecycle completes."""

        LOGGER.debug("Checkpoint hook on_training_end called at round %d", server.round_number)


@dataclass(frozen=True)
class ServerLogger:
    """Persist per-round server orchestration logs."""

    output_dir: str | Path = "aes_fedlora/logs/server"

    def log_round(
        self,
        round_number: int,
        active_clients: Iterable[int],
        received_updates: Iterable[ClientUpdate],
        version: int,
        buffer_size: int,
    ) -> Path:
        """Save round metadata to ``logs/server/round_{r}.json``."""

        update_list = list(received_updates)
        payload = {
            "round_number": int(round_number),
            "active_clients": [int(client_id) for client_id in active_clients],
            "received_updates": [
                {
                    "client_id": update.client_id,
                    "version": update.version,
                    "epochs": update.epochs,
                    "metrics": update.to_payload(tensor_format="list")["metrics"],
                }
                for update in update_list
            ],
            "global_version": int(version),
            "buffer_size": int(buffer_size),
            "timestamp": time(),
        }
        output_path = Path(self.output_dir) / f"round_{round_number}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        LOGGER.info("Saved server round log to %s", output_path)
        return output_path


@dataclass
class AESFedServer:
    """Core federated server for model-state broadcast and update buffering."""

    global_model: torch.nn.Module | Mapping[str, torch.Tensor]
    config: AESFedLoRAConfig
    global_version: int = 0
    round_number: int = 0
    update_buffer: UpdateBuffer | None = None
    client_registry: dict[int, Any] = field(default_factory=dict)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    version_manager: VersionManager | None = None
    logger: ServerLogger = field(default_factory=ServerLogger)
    checkpoint_hooks: CheckpointHooks = field(default_factory=CheckpointHooks)
    _global_lora_state: LoRAState = field(default_factory=dict, init=False, repr=False)
    _round_started_at: float | None = field(default=None, init=False, repr=False)
    _buffer_started_at: float | None = field(default=None, init=False, repr=False)

    def initialize(self) -> None:
        """Initialize server state, global LoRA adapters, buffer, and versioning."""

        self.update_buffer = self.update_buffer or UpdateBuffer(
            max_size=self.config.federated.buffer_size
        )
        self.version_manager = self.version_manager or VersionManager(
            initial_version=self.global_version
        )
        self._global_lora_state = self._extract_global_lora_state()
        self._round_started_at = perf_counter()
        self._buffer_started_at = None
        LOGGER.info(
            "Initialized AES-FedLoRA server at version %d with buffer K=%d",
            self.global_version,
            self.update_buffer.max_size,
        )

    def register_clients(self, clients: Iterable[Any]) -> None:
        """Register clients by their ``client_id`` attribute."""

        for client in clients:
            client_id = int(getattr(client, "client_id"))
            self.client_registry[client_id] = client
            if self.version_manager is not None:
                self.version_manager.update_client_version(client_id, self.global_version)
        LOGGER.info("Registered %d clients", len(self.client_registry))

    def broadcast_model(self, client_ids: Iterable[int] | None = None) -> dict[int, LoRAState]:
        """Broadcast the current global LoRA adapter state to selected clients."""

        if not self._global_lora_state:
            self._global_lora_state = self._extract_global_lora_state()
        selected_ids = list(client_ids) if client_ids is not None else list(self.client_registry)
        payloads: dict[int, LoRAState] = {}
        for client_id in selected_ids:
            payload = clone_lora_state(self._global_lora_state)
            payloads[int(client_id)] = payload
            client = self.client_registry.get(int(client_id))
            if client is not None and hasattr(client, "receive_global_model"):
                client.receive_global_model(payload, self.global_version)
        LOGGER.info("Broadcast global version %d to clients: %s", self.global_version, selected_ids)
        return payloads

    def receive_update(self, update: ClientUpdate) -> bool:
        """Receive a client update and add it to the update buffer."""

        if self.version_manager is not None:
            self.version_manager.update_client_version(update.client_id, update.version)
        return self.buffer_update(update)

    def buffer_update(self, update: ClientUpdate) -> bool:
        """Add one update to the bounded update buffer."""

        if self.update_buffer is None:
            self.update_buffer = UpdateBuffer(max_size=self.config.federated.buffer_size)
        if self._buffer_started_at is None:
            self._buffer_started_at = perf_counter()
        return self.update_buffer.add(update)

    def clear_buffer(self) -> None:
        """Clear all buffered updates."""

        if self.update_buffer is not None:
            self.update_buffer.clear()

    def increment_round(self) -> int:
        """Increment and return the federated round number."""

        self.round_number += 1
        self._round_started_at = perf_counter()
        self._buffer_started_at = None
        LOGGER.info("Advanced to round %d", self.round_number)
        return self.round_number

    def increment_version(self) -> int:
        """Increment and return the global model version."""

        if self.version_manager is None:
            self.version_manager = VersionManager(initial_version=self.global_version)
        self.global_version = self.version_manager.increment()
        LOGGER.info("Advanced to global version %d", self.global_version)
        return self.global_version

    def get_server_state(self, active_clients: Iterable[int] | None = None) -> ServerState:
        """Return a serializable server state snapshot."""

        active = list(active_clients) if active_clients is not None else list(self.client_registry)
        buffer_size = self.update_buffer.size() if self.update_buffer is not None else 0
        return ServerState(
            round_number=self.round_number,
            global_version=self.global_version,
            active_clients=[int(client_id) for client_id in active],
            buffer_size=buffer_size,
            received_updates=buffer_size,
        )

    def ready_for_aggregation(self) -> bool:
        """Return whether the update buffer is full.

        Aggregation itself is intentionally not implemented in this phase.
        """

        return bool(self.update_buffer and self.update_buffer.is_full())

    def record_round_metrics(
        self,
        active_clients: Iterable[int],
        output_path: str | Path = "aes_fedlora/results/server_metrics.csv",
    ) -> dict[str, Any]:
        """Record and append server round metrics to CSV."""

        updates = self.update_buffer.get_updates() if self.update_buffer is not None else []
        now = perf_counter()
        round_time = now - self._round_started_at if self._round_started_at is not None else 0.0
        buffer_fill_time = now - self._buffer_started_at if self._buffer_started_at is not None else 0.0
        active_list = list(active_clients)
        average_client_time = (
            sum(update.training_time for update in updates) / len(updates) if updates else 0.0
        )
        participation_rate = (
            len(active_list) / self.config.federated.num_clients
            if self.config.federated.num_clients
            else 0.0
        )
        row = {
            "round_number": self.round_number,
            "global_version": self.global_version,
            "round_time": round_time,
            "num_updates": len(updates),
            "participation_rate": participation_rate,
            "average_client_time": average_client_time,
            "buffer_fill_time": buffer_fill_time,
        }
        self.metrics.append(row)
        self._append_metrics_csv(row, output_path)
        return row

    def simulate_client_dropout(self, client_id: int) -> Any | None:
        """Temporarily remove a client from the active registry."""

        client = self.client_registry.pop(int(client_id), None)
        LOGGER.info("Simulated dropout for client %d", client_id)
        return client

    def simulate_delayed_client(self, client_id: int, delay_seconds: float = 0.0) -> float:
        """Ask a client to simulate latency when that hook exists."""

        client = self.client_registry.get(int(client_id))
        if client is not None and hasattr(client, "simulate_latency"):
            return float(client.simulate_latency(delay_seconds, delay_seconds))
        return float(delay_seconds)

    def simulate_client_rejoin(self, client: Any) -> None:
        """Re-register a previously dropped client."""

        self.register_clients([client])

    def on_round_end(self) -> None:
        """Checkpoint hook for round end. Saving is intentionally not implemented."""

        self.checkpoint_hooks.on_round_end(self)

    def on_best_model(self) -> None:
        """Checkpoint hook for future best-model events."""

        self.checkpoint_hooks.on_best_model(self)

    def on_training_end(self) -> None:
        """Checkpoint hook for future training-end events."""

        self.checkpoint_hooks.on_training_end(self)

    def _extract_global_lora_state(self) -> LoRAState:
        """Extract or clone LoRA adapter state from the configured global model."""

        if isinstance(self.global_model, torch.nn.Module):
            return extract_lora_state(self.global_model)
        return clone_lora_state(self.global_model)

    @staticmethod
    def _append_metrics_csv(row: dict[str, Any], output_path: str | Path) -> Path:
        """Append one round metric row to a CSV file."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_exists = path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        LOGGER.info("Appended server metrics to %s", path)
        return path
