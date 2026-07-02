"""Asynchronous LoRA delta aggregation for AES-FedLoRA.

This module implements only aggregation of already-produced LoRA deltas. It
does not apply SVD reconstruction, checkpointing, dashboarding, evaluation, or
server lifecycle logic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping
import json
import logging
import os

import numpy as np
import torch

from aes_fedlora.clients.updater import ClientUpdate, LoRAState
from aes_fedlora.server.staleness import StalenessCalculator
from aes_fedlora.server.weighting import WeightCalculator, WeightingMode


LOGGER = logging.getLogger(__name__)


@dataclass
class AggregatedUpdate:
    """Weighted aggregate of client LoRA deltas.

    Attributes:
        aggregated_A: Aggregated LoRA A delta tensors.
        aggregated_B: Aggregated LoRA B delta tensors.
        weights: Normalized aggregation weights keyed by client id.
        average_staleness: Mean raw staleness across included updates.
        num_clients: Number of client updates included in aggregation.
        round_number: Federated round number associated with this aggregate.
    """

    aggregated_A: LoRAState
    aggregated_B: LoRAState
    weights: dict[int, float]
    average_staleness: float
    num_clients: int
    round_number: int


@dataclass(frozen=True)
class AggregationStatistics:
    """Diagnostics generated for one asynchronous aggregation."""

    average_staleness: float
    max_staleness: int
    min_staleness: int
    weight_distribution: dict[int, float]
    epoch_distribution: dict[int, int]
    staleness_distribution: dict[int, int]
    mode: str
    reduction: str
    round_number: int
    num_clients: int

    def save(self, output_path: str | Path = "aes_fedlora/results/aggregation_stats.json") -> Path:
        """Save aggregation statistics as JSON."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(_json_ready(asdict(self)), handle, indent=2, sort_keys=True)
        LOGGER.info("Saved aggregation statistics to %s", path)
        return path


@dataclass
class AsyncAggregator:
    """Aggregate the first K client updates using a selected weighting mode.

    Args:
        current_version: Current server/global model version.
        buffer_size: Number of updates K to consume from the front of the update
            list.
        mode: ``MODE_A``/``FEDAVG``, ``MODE_B``/``FEDASYNC``, or
            ``MODE_C``/``AES_FEDLORA``.
        round_number: Round number attached to the returned aggregate.
    """

    current_version: int
    buffer_size: int = 5
    mode: WeightingMode | str = WeightingMode.AES_FEDLORA
    reduction: str = "coordinate_median"
    round_number: int = 0

    def __post_init__(self) -> None:
        """Validate aggregator configuration."""

        if self.buffer_size <= 0:
            raise ValueError("buffer_size must be greater than zero")
        self.mode = WeightingMode.from_value(self.mode)
        aliases = {
            "median": "coordinate_median",
            "coordinate_median": "coordinate_median",
            "mean": "weighted_mean",
            "weighted_mean": "weighted_mean",
        }
        normalized_reduction = str(self.reduction).strip().lower().replace("-", "_")
        if normalized_reduction not in aliases:
            raise ValueError("reduction must be coordinate_median or weighted_mean")
        self.reduction = aliases[normalized_reduction]
        self.staleness_calculator = StalenessCalculator()
        self.weight_calculator = WeightCalculator(mode=self.mode)
        self.last_statistics: AggregationStatistics | None = None

    def aggregate(self, updates: list[ClientUpdate]) -> AggregatedUpdate:
        """Aggregate the first K client updates.

        Args:
            updates: Ordered client updates from the server update buffer.

        Returns:
            Aggregated LoRA A and B deltas plus normalized weights.
        """

        selected_updates = list(updates[: self.buffer_size])
        self.validate_updates(selected_updates)

        staleness_values = [
            self.staleness_calculator.compute_staleness(self.current_version, update.version)
            for update in selected_updates
        ]
        raw_weights = [
            self.weight_calculator.compute_weight(update.epochs, staleness)
            for update, staleness in zip(selected_updates, staleness_values)
        ]
        normalized_weights = self.weight_calculator.normalize_weights(raw_weights)
        client_weights = {
            update.client_id: float(weight)
            for update, weight in zip(selected_updates, normalized_weights)
        }

        if self.reduction == "coordinate_median":
            aggregated_A = self.coordinate_median([update.A_delta for update in selected_updates])
            aggregated_B = self.coordinate_median([update.B_delta for update in selected_updates])
        else:
            aggregated_A = self.weighted_average(
                [update.A_delta for update in selected_updates], normalized_weights
            )
            aggregated_B = self.weighted_average(
                [update.B_delta for update in selected_updates], normalized_weights
            )
        average_staleness = self.staleness_calculator.compute_average_staleness(staleness_values)
        self.last_statistics = self._build_statistics(
            selected_updates,
            staleness_values,
            client_weights,
            average_staleness,
        )

        LOGGER.info(
            "Aggregated %d updates in %s mode using %s with average staleness %.4f",
            len(selected_updates),
            self.mode.value,
            self.reduction,
            average_staleness,
        )
        return AggregatedUpdate(
            aggregated_A=aggregated_A,
            aggregated_B=aggregated_B,
            weights=client_weights,
            average_staleness=average_staleness,
            num_clients=len(selected_updates),
            round_number=self.round_number,
        )

    def weighted_average(
        self,
        delta_states: list[LoRAState],
        weights: Iterable[float],
    ) -> LoRAState:
        """Compute ``sum(alpha_i * delta_i)`` for matching LoRA tensors."""

        state_weights = list(weights)
        if not delta_states:
            raise ValueError("Cannot average empty delta states")
        keys = list(delta_states[0].keys())
        averaged: LoRAState = {}

        for key in keys:
            accumulator = torch.zeros_like(delta_states[0][key], dtype=torch.float32)
            for state, weight in zip(delta_states, state_weights):
                accumulator = accumulator + state[key].detach().cpu().float() * float(weight)
            averaged[key] = accumulator

        return averaged

    def coordinate_median(self, delta_states: list[LoRAState]) -> LoRAState:
        """Compute the coordinate-wise median of matching LoRA tensors."""

        if not delta_states:
            raise ValueError("Cannot reduce empty delta states")
        medians: LoRAState = {}
        for key in delta_states[0]:
            stacked = torch.stack(
                [state[key].detach().cpu().float() for state in delta_states], dim=0
            )
            medians[key] = torch.quantile(stacked, 0.5, dim=0)
        return medians

    def validate_updates(self, updates: list[ClientUpdate]) -> None:
        """Validate update robustness requirements before aggregation."""

        if not updates:
            raise ValueError("Cannot aggregate an empty update list")

        seen_clients: set[int] = set()
        expected_A_keys: set[str] | None = None
        expected_B_keys: set[str] | None = None
        expected_shapes: dict[str, torch.Size] = {}

        for update in updates:
            if update.client_id in seen_clients:
                raise ValueError(f"Duplicate update from client {update.client_id}")
            seen_clients.add(update.client_id)
            if update.epochs <= 0:
                raise ValueError("Client update epochs must be greater than zero")
            if not update.A_delta or not update.B_delta:
                raise ValueError("Client update must contain both A_delta and B_delta")

            A_keys = set(update.A_delta)
            B_keys = set(update.B_delta)
            if expected_A_keys is None:
                expected_A_keys = A_keys
                expected_B_keys = B_keys
            elif A_keys != expected_A_keys or B_keys != expected_B_keys:
                raise ValueError("All updates must contain matching LoRA tensor keys")

            for name, tensor in {**update.A_delta, **update.B_delta}.items():
                if not torch.is_floating_point(tensor):
                    tensor = tensor.float()
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"Update tensor contains NaN or Inf values: {name}")
                if name not in expected_shapes:
                    expected_shapes[name] = tensor.shape
                elif tensor.shape != expected_shapes[name]:
                    raise ValueError(f"Shape mismatch for tensor {name}")

    def save_statistics(
        self,
        output_path: str | Path = "aes_fedlora/results/aggregation_stats.json",
    ) -> Path:
        """Save statistics from the most recent aggregation."""

        if self.last_statistics is None:
            raise ValueError("No aggregation statistics are available yet")
        return self.last_statistics.save(output_path)

    def save_plots(
        self,
        output_dir: str | Path = "aes_fedlora/results/aggregation",
    ) -> list[Path]:
        """Save aggregation diagnostic visualizations."""

        if self.last_statistics is None:
            raise ValueError("No aggregation statistics are available yet")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(output_path / ".matplotlib"))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        stats = self.last_statistics
        client_ids = list(stats.weight_distribution.keys())
        weights = list(stats.weight_distribution.values())
        epochs = [stats.epoch_distribution[client_id] for client_id in client_ids]
        staleness = [stats.staleness_distribution[client_id] for client_id in client_ids]
        saved: list[Path] = []

        staleness_path = output_path / "staleness_histogram.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.hist(staleness, bins=max(1, len(set(staleness))), color="#2563EB")
        axis.set_title("Staleness Histogram")
        axis.set_xlabel("Staleness")
        axis.set_ylabel("Count")
        figure.tight_layout()
        figure.savefig(staleness_path)
        plt.close(figure)
        saved.append(staleness_path)

        weight_path = output_path / "weight_distribution.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar([str(client_id) for client_id in client_ids], weights, color="#16A34A")
        axis.set_title("Aggregation Weight Distribution")
        axis.set_xlabel("Client ID")
        axis.set_ylabel("Normalized Weight")
        figure.tight_layout()
        figure.savefig(weight_path)
        plt.close(figure)
        saved.append(weight_path)

        epoch_path = output_path / "epoch_distribution.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar([str(client_id) for client_id in client_ids], epochs, color="#7C3AED")
        axis.set_title("Epoch Distribution")
        axis.set_xlabel("Client ID")
        axis.set_ylabel("Local Epochs")
        figure.tight_layout()
        figure.savefig(epoch_path)
        plt.close(figure)
        saved.append(epoch_path)

        scatter_path = output_path / "weight_vs_staleness.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.scatter(staleness, weights, color="#DC2626")
        axis.set_title("Weight vs Staleness")
        axis.set_xlabel("Staleness")
        axis.set_ylabel("Normalized Weight")
        figure.tight_layout()
        figure.savefig(scatter_path)
        plt.close(figure)
        saved.append(scatter_path)

        LOGGER.info("Saved aggregation plots to %s", output_path)
        return saved

    def _build_statistics(
        self,
        updates: list[ClientUpdate],
        staleness_values: list[int],
        client_weights: dict[int, float],
        average_staleness: float,
    ) -> AggregationStatistics:
        """Create statistics for the most recent aggregation."""

        staleness_by_client = {
            update.client_id: int(staleness)
            for update, staleness in zip(updates, staleness_values)
        }
        return AggregationStatistics(
            average_staleness=average_staleness,
            max_staleness=max(staleness_values),
            min_staleness=min(staleness_values),
            weight_distribution=client_weights,
            epoch_distribution={update.client_id: int(update.epochs) for update in updates},
            staleness_distribution=staleness_by_client,
            mode=self.mode.value,
            reduction=self.reduction,
            round_number=self.round_number,
            num_clients=len(updates),
        )


def _json_ready(value: Any) -> Any:
    """Convert integer-key dictionaries to JSON-stable string-key dictionaries."""

    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value
