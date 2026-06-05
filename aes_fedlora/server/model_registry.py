"""JSON-backed model registry for checkpoints and experiment artifacts."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import time
from typing import Any
import json
import logging


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelRegistryEntry:
    """One registered model artifact."""

    model_id: str
    path: str
    experiment_id: str | None
    metrics: dict[str, Any]
    tags: list[str]
    timestamp: float


@dataclass
class ModelRegistry:
    """Register and query saved models/checkpoints in ``model_registry.json``."""

    registry_path: str | Path = "aes_fedlora/results/model_registry.json"
    entries: dict[str, ModelRegistryEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Load existing registry file when present."""

        self.registry_path = Path(self.registry_path)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        if self.registry_path.exists():
            self._load()

    def register_model(
        self,
        model_id: str,
        path: str | Path,
        experiment_id: str | None = None,
        metrics: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> ModelRegistryEntry:
        """Register a model artifact and persist the registry."""

        entry = ModelRegistryEntry(
            model_id=model_id,
            path=str(path),
            experiment_id=experiment_id,
            metrics=dict(metrics or {}),
            tags=list(tags or []),
            timestamp=time(),
        )
        self.entries[model_id] = entry
        self._save()
        LOGGER.info("Registered model %s at %s", model_id, path)
        return entry

    def get_best_model(self, metric: str = "accuracy", mode: str = "max") -> ModelRegistryEntry | None:
        """Return the best registered model by a metric."""

        candidates = [
            entry for entry in self.entries.values() if metric in entry.metrics and entry.metrics[metric] is not None
        ]
        if not candidates:
            return None
        reverse = mode == "max"
        return sorted(candidates, key=lambda entry: float(entry.metrics[metric]), reverse=reverse)[0]

    def list_models(self) -> list[ModelRegistryEntry]:
        """Return registered model entries sorted by timestamp."""

        return sorted(self.entries.values(), key=lambda entry: entry.timestamp)

    def delete_model(self, model_id: str, delete_file: bool = False) -> bool:
        """Delete a registry entry and optionally remove its artifact file."""

        entry = self.entries.pop(model_id, None)
        if entry is None:
            return False
        if delete_file:
            Path(entry.path).unlink(missing_ok=True)
        self._save()
        LOGGER.info("Deleted model registry entry %s", model_id)
        return True

    def _save(self) -> None:
        """Persist registry entries to disk."""

        payload = {
            model_id: asdict(entry)
            for model_id, entry in sorted(self.entries.items())
        }
        with self.registry_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def _load(self) -> None:
        """Load registry entries from disk."""

        with self.registry_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        self.entries = {
            model_id: ModelRegistryEntry(**entry)
            for model_id, entry in payload.items()
        }
