"""Checkpoint save/load and resume utilities for AES-FedLoRA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from time import time
from typing import Any, Mapping
import glob
import logging
import os

import torch


LOGGER = logging.getLogger(__name__)


@dataclass
class CheckpointState:
    """Serializable training state stored in a checkpoint file."""

    global_model: dict[str, torch.Tensor] | Mapping[str, Any]
    global_version: int
    round_number: int
    optimizer_state: dict[str, Any] | None
    metrics: dict[str, Any]
    timestamp: float
    config: dict[str, Any] | None = None


@dataclass
class ResumeState:
    """State returned by ``resume_training``."""

    model_state: dict[str, Any]
    global_version: int
    round_number: int
    optimizer_state: dict[str, Any] | None
    metrics: dict[str, Any]
    config: dict[str, Any] | None
    checkpoint_path: Path


@dataclass
class CheckpointManager:
    """Manage round checkpoints, best model tracking, and resume state."""

    checkpoint_dir: str | Path = "aes_fedlora/checkpoints"
    best_metric: str = "loss"
    keep_last: int | None = None
    best_score: float | None = None
    best_checkpoint_path: Path | None = None

    def __post_init__(self) -> None:
        """Validate configuration and create the checkpoint directory."""

        if self.best_metric not in {"loss", "accuracy", "f1"}:
            raise ValueError("best_metric must be one of: loss, accuracy, f1")
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        global_model: torch.nn.Module | Mapping[str, Any],
        global_version: int,
        round_number: int,
        optimizer_state: dict[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        config: Any | None = None,
        is_best: bool | None = None,
    ) -> Path:
        """Save a round checkpoint and optionally update ``best_model.pt``."""

        metrics_dict = dict(metrics or {})
        state = CheckpointState(
            global_model=_extract_model_state(global_model),
            global_version=int(global_version),
            round_number=int(round_number),
            optimizer_state=optimizer_state,
            metrics=metrics_dict,
            timestamp=time(),
            config=_json_ready(config),
        )
        checkpoint_path = self.checkpoint_dir / f"checkpoint_round_{round_number}.pt"
        torch.save(asdict(state), checkpoint_path)
        LOGGER.info("Saved checkpoint to %s", checkpoint_path)

        should_save_best = self._is_best(metrics_dict) if is_best is None else bool(is_best)
        if should_save_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(asdict(state), best_path)
            self.best_checkpoint_path = best_path
            LOGGER.info("Saved best model checkpoint to %s", best_path)

        if self.keep_last is not None:
            self.cleanup(keep_last=self.keep_last)

        return checkpoint_path

    def load_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        """Load a checkpoint dictionary from disk."""

        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        LOGGER.info("Loading checkpoint from %s", path)
        return torch.load(path, map_location="cpu")

    def load_latest(self) -> dict[str, Any]:
        """Load the checkpoint with the highest round number."""

        latest = self._latest_checkpoint_path()
        if latest is None:
            raise FileNotFoundError(f"No round checkpoints found in {self.checkpoint_dir}")
        return self.load_checkpoint(latest)

    def load_best(self) -> dict[str, Any]:
        """Load ``best_model.pt``."""

        best_path = self.checkpoint_dir / "best_model.pt"
        if not best_path.exists():
            raise FileNotFoundError(f"Best model checkpoint not found: {best_path}")
        return self.load_checkpoint(best_path)

    def resume_training(
        self,
        model: torch.nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> ResumeState:
        """Load checkpoint state and optionally restore model/optimizer objects."""

        path = Path(checkpoint_path) if checkpoint_path is not None else self._latest_checkpoint_path()
        if path is None:
            raise FileNotFoundError(f"No checkpoint available in {self.checkpoint_dir}")

        checkpoint = self.load_checkpoint(path)
        model_state = checkpoint["global_model"]
        if model is not None:
            model.load_state_dict(model_state, strict=False)
        if optimizer is not None and checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(checkpoint["optimizer_state"])

        return ResumeState(
            model_state=model_state,
            global_version=int(checkpoint["global_version"]),
            round_number=int(checkpoint["round_number"]),
            optimizer_state=checkpoint.get("optimizer_state"),
            metrics=dict(checkpoint.get("metrics", {})),
            config=checkpoint.get("config"),
            checkpoint_path=path,
        )

    def cleanup(self, keep_last: int = 5) -> list[Path]:
        """Delete old round checkpoints, keeping the most recent ``keep_last``."""

        if keep_last <= 0:
            raise ValueError("keep_last must be greater than zero")
        checkpoint_paths = sorted(
            self.checkpoint_dir.glob("checkpoint_round_*.pt"),
            key=_round_from_path,
        )
        to_delete = checkpoint_paths[:-keep_last]
        deleted: list[Path] = []
        for path in to_delete:
            path.unlink(missing_ok=True)
            deleted.append(path)
            LOGGER.info("Deleted old checkpoint %s", path)
        return deleted

    def _is_best(self, metrics: Mapping[str, Any]) -> bool:
        """Return whether metrics improve the configured best criterion."""

        metric_name = self.best_metric
        if metric_name not in metrics or metrics[metric_name] is None:
            return False
        value = float(metrics[metric_name])
        if self.best_score is None:
            self.best_score = value
            return True
        improved = value < self.best_score if metric_name == "loss" else value > self.best_score
        if improved:
            self.best_score = value
        return improved

    def _latest_checkpoint_path(self) -> Path | None:
        """Return the newest round checkpoint path."""

        paths = list(self.checkpoint_dir.glob("checkpoint_round_*.pt"))
        if not paths:
            return None
        return max(paths, key=_round_from_path)


def _extract_model_state(global_model: torch.nn.Module | Mapping[str, Any]) -> dict[str, Any]:
    """Extract a torch-saveable model state dictionary."""

    if isinstance(global_model, torch.nn.Module):
        return {
            name: tensor.detach().cpu()
            for name, tensor in global_model.state_dict().items()
        }
    return dict(global_model)


def _round_from_path(path: Path) -> int:
    """Extract round number from ``checkpoint_round_{r}.pt``."""

    stem = path.stem
    try:
        return int(stem.split("_")[-1])
    except ValueError:
        return -1


def _json_ready(value: Any) -> Any:
    """Convert config/dataclass/path values into serialization-friendly data."""

    if value is None:
        return None
    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value
