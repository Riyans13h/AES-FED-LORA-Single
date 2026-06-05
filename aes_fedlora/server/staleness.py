"""Raw version staleness calculations for asynchronous aggregation."""

from __future__ import annotations

from dataclasses import dataclass
import logging

import numpy as np


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StalenessCalculator:
    """Compute raw version staleness as ``current_version - client_version``."""

    clamp_negative: bool = True

    def compute_staleness(self, current_version: int, client_version: int) -> int:
        """Return integer staleness for one client update."""

        staleness = int(current_version) - int(client_version)
        if self.clamp_negative:
            staleness = max(staleness, 0)
        LOGGER.debug(
            "Computed staleness current=%d client=%d staleness=%d",
            current_version,
            client_version,
            staleness,
        )
        return staleness

    def compute_average_staleness(self, staleness_values: list[int]) -> float:
        """Return mean staleness."""

        if not staleness_values:
            return 0.0
        return float(np.mean(staleness_values))

    def compute_max_staleness(self, staleness_values: list[int]) -> int:
        """Return maximum staleness."""

        return int(max(staleness_values)) if staleness_values else 0

    def compute_distribution(self, staleness_values: list[int]) -> dict[int, int]:
        """Return counts for each staleness value."""

        distribution: dict[int, int] = {}
        for value in staleness_values:
            key = int(value)
            distribution[key] = distribution.get(key, 0) + 1
        return distribution
