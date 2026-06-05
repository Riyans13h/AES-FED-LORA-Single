"""Client scheduling strategies for federated rounds."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable
import logging

import numpy as np


LOGGER = logging.getLogger(__name__)


class ParticipationMode(str, Enum):
    """Supported client participation modes."""

    FULL = "full"
    RANDOM = "random"
    TOP_K = "top_k"


@dataclass
class ClientScheduler:
    """Select active clients for a federated round."""

    num_clients: int
    participation_rate: float = 1.0
    mode: ParticipationMode | str = ParticipationMode.FULL
    seed: int = 42
    _active_clients: list[int] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate scheduler configuration and create RNG."""

        if self.num_clients <= 0:
            raise ValueError("num_clients must be greater than zero")
        if self.participation_rate <= 0 or self.participation_rate > 1:
            raise ValueError("participation_rate must be in (0, 1]")
        self.mode = (
            self.mode
            if isinstance(self.mode, ParticipationMode)
            else ParticipationMode(str(self.mode).lower())
        )
        self._rng = np.random.default_rng(self.seed)

    def select_clients(self, available_clients: Iterable[int] | None = None) -> list[int]:
        """Select active clients according to the configured strategy."""

        candidates = (
            sorted(int(client_id) for client_id in available_clients)
            if available_clients is not None
            else list(range(self.num_clients))
        )
        if not candidates:
            self._active_clients = []
            return []

        if self.mode == ParticipationMode.FULL:
            selected = candidates
        elif self.mode == ParticipationMode.RANDOM:
            selected = self.sample_clients(candidates)
        elif self.mode == ParticipationMode.TOP_K:
            k = self._target_count(len(candidates))
            selected = candidates[:k]
        else:
            raise ValueError(f"Unsupported participation mode: {self.mode}")

        self._active_clients = list(selected)
        LOGGER.info("Selected active clients: %s", self._active_clients)
        return self.get_active_clients()

    def sample_clients(self, candidates: Iterable[int] | None = None) -> list[int]:
        """Randomly sample clients according to ``participation_rate``."""

        candidate_list = (
            sorted(int(client_id) for client_id in candidates)
            if candidates is not None
            else list(range(self.num_clients))
        )
        k = self._target_count(len(candidate_list))
        selected = self._rng.choice(candidate_list, size=k, replace=False).tolist()
        return sorted(int(client_id) for client_id in selected)

    def get_active_clients(self) -> list[int]:
        """Return the most recently selected clients."""

        return list(self._active_clients)

    def _target_count(self, candidate_count: int) -> int:
        """Return the number of clients selected for a round."""

        return max(1, int(np.ceil(candidate_count * self.participation_rate)))
