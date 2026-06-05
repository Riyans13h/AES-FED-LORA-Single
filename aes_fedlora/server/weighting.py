"""Aggregation weight calculation modes for AES-FedLoRA."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any
import logging

import numpy as np


LOGGER = logging.getLogger(__name__)


class WeightingMode(str, Enum):
    """Supported research ablation weighting modes."""

    FEDAVG = "MODE_A"
    FEDASYNC = "MODE_B"
    AES_FEDLORA = "MODE_C"

    @classmethod
    def from_value(cls, value: "WeightingMode | str") -> "WeightingMode":
        """Parse common mode aliases into a canonical weighting mode."""

        if isinstance(value, cls):
            return value
        normalized = str(value).strip().upper().replace("-", "_")
        aliases = {
            "MODE_A": cls.FEDAVG,
            "FEDAVG": cls.FEDAVG,
            "MODE_B": cls.FEDASYNC,
            "FEDASYNC": cls.FEDASYNC,
            "FED_ASYNC": cls.FEDASYNC,
            "MODE_C": cls.AES_FEDLORA,
            "AES_FEDLORA": cls.AES_FEDLORA,
            "AESFEDLORA": cls.AES_FEDLORA,
        }
        if normalized not in aliases:
            raise ValueError(f"Unsupported weighting mode: {value}")
        return aliases[normalized]


@dataclass(frozen=True)
class WeightCalculator:
    """Compute raw and normalized aggregation weights."""

    mode: WeightingMode | str = WeightingMode.AES_FEDLORA
    async_constant: float = 1.0

    def __post_init__(self) -> None:
        """Normalize mode and validate constants."""

        object.__setattr__(self, "mode", WeightingMode.from_value(self.mode))
        if self.async_constant <= 0:
            raise ValueError("async_constant must be greater than zero")

    def compute_weight(self, epochs: int, staleness: int) -> float:
        """Compute one raw aggregation weight.

        MODE_A/FedAvg and MODE_B/FedAsync produce constant raw weights. MODE_C
        uses the AES-FedLoRA rule ``epochs / (1 + staleness)``.
        """

        if epochs <= 0:
            raise ValueError("epochs must be greater than zero")
        if staleness < 0:
            raise ValueError("staleness cannot be negative")

        if self.mode == WeightingMode.FEDAVG:
            return 1.0
        if self.mode == WeightingMode.FEDASYNC:
            return float(self.async_constant)
        return float(epochs / (1 + staleness))

    def normalize_weights(self, weights: list[float]) -> list[float]:
        """Normalize weights so they sum to one."""

        if not weights:
            raise ValueError("Cannot normalize empty weights")
        weight_array = np.asarray(weights, dtype=float)
        if not np.isfinite(weight_array).all():
            raise ValueError("Weights must not contain NaN or Inf")
        if (weight_array < 0).any():
            raise ValueError("Weights must be non-negative")
        total = float(weight_array.sum())
        if total <= 0:
            raise ValueError("Weight sum must be greater than zero")
        normalized = (weight_array / total).tolist()
        LOGGER.debug("Normalized weights: %s", normalized)
        return [float(weight) for weight in normalized]

    def compute_statistics(self, weights: list[float]) -> dict[str, float]:
        """Return basic distribution statistics for a weight list."""

        normalized = self.normalize_weights(weights)
        array = np.asarray(normalized, dtype=float)
        return {
            "min_weight": float(array.min()),
            "max_weight": float(array.max()),
            "mean_weight": float(array.mean()),
            "std_weight": float(array.std(ddof=0)),
            "sum_weight": float(array.sum()),
        }
