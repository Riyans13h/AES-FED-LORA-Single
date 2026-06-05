"""Global and client model-version tracking for AES-FedLoRA."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging


LOGGER = logging.getLogger(__name__)


@dataclass
class VersionManager:
    """Maintain global model version and per-client version state."""

    initial_version: int = 0
    client_version_map: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Initialize the mutable global version value."""

        self.global_version = int(self.initial_version)

    def get_version(self) -> int:
        """Return the current global version."""

        return self.global_version

    def increment(self) -> int:
        """Increment and return the global version."""

        self.global_version += 1
        LOGGER.info("Global version incremented to %d", self.global_version)
        return self.global_version

    def update_client_version(self, client_id: int, version: int) -> None:
        """Record the model version currently associated with a client."""

        self.client_version_map[int(client_id)] = int(version)

    def check_staleness(self, client_id: int, version: int | None = None) -> int:
        """Return ``server_version - client_version``.

        This is raw version difference only. No staleness weighting formula is
        implemented here.
        """

        client_version = (
            int(version)
            if version is not None
            else self.client_version_map.get(int(client_id), self.global_version)
        )
        return int(self.global_version - client_version)
