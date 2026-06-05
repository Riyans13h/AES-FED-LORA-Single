"""Federated lifecycle coordinator for server/client orchestration only."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import logging

from aes_fedlora.clients.updater import ClientUpdate
from aes_fedlora.server.scheduler import ClientScheduler
from aes_fedlora.server.server import AESFedServer


LOGGER = logging.getLogger(__name__)


@dataclass
class FederatedCoordinator:
    """Coordinate broadcast, local client execution, and update collection.

    No aggregation, SVD, staleness weighting, checkpoint saving, dashboard, or
    evaluation logic is implemented here.
    """

    server: AESFedServer
    scheduler: ClientScheduler
    active_clients: list[int] = field(default_factory=list)

    def start_training(self, num_rounds: int | None = None) -> list[dict[str, Any]]:
        """Run the orchestration lifecycle for a bounded number of rounds."""

        rounds = num_rounds if num_rounds is not None else self.server.config.federated.global_rounds
        reports: list[dict[str, Any]] = []
        for _ in range(rounds):
            reports.append(self.run_round())
        self.server.on_training_end()
        return reports

    def run_round(self) -> dict[str, Any]:
        """Run one round: select, broadcast, train clients, collect updates."""

        self.server.increment_round()
        self.active_clients = self.scheduler.select_clients(self.server.client_registry.keys())
        self.server.broadcast_model(self.active_clients)
        updates = self.collect_updates(self.active_clients)
        self.end_round(updates)
        return {
            "round_number": self.server.round_number,
            "global_version": self.server.global_version,
            "selected_clients": self.active_clients,
            "updates_received": len(updates),
            "buffer_full": self.server.update_buffer.is_full()
            if self.server.update_buffer is not None
            else False,
            "ready_for_aggregation": self.server.ready_for_aggregation(),
        }

    def collect_updates(self, client_ids: list[int] | None = None) -> list[ClientUpdate]:
        """Trigger local client training and collect generated updates."""

        selected_ids = client_ids if client_ids is not None else self.active_clients
        updates: list[ClientUpdate] = []
        for client_id in selected_ids:
            client = self.server.client_registry.get(int(client_id))
            if client is None:
                LOGGER.warning("Skipping missing client %d", client_id)
                continue
            if hasattr(client, "simulate_dropout") and client.simulate_dropout(0.0):
                LOGGER.info("Client %d dropped out", client_id)
                continue
            if hasattr(client, "train_local"):
                client.train_local()
            if hasattr(client, "generate_update"):
                update = client.generate_update()
                updates.append(update)
                self.server.receive_update(update)
        return updates

    def end_round(self, updates: list[ClientUpdate]) -> None:
        """Write round logs/metrics and run end-of-round hooks."""

        self.server.logger.log_round(
            round_number=self.server.round_number,
            active_clients=self.active_clients,
            received_updates=updates,
            version=self.server.global_version,
            buffer_size=self.server.update_buffer.size() if self.server.update_buffer else 0,
        )
        self.server.record_round_metrics(self.active_clients)
        self.server.on_round_end()
