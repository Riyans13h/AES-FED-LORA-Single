"""Client LoRA delta generation and communication payload serialization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from time import time
from typing import Any, Mapping
import json
import logging

import torch


LOGGER = logging.getLogger(__name__)
LoRAState = dict[str, torch.Tensor]


@dataclass
class ClientUpdate:
    """LoRA-only client update produced after local training."""

    client_id: int
    version: int
    epochs: int
    A_delta: LoRAState
    B_delta: LoRAState
    train_loss: float | None
    val_loss: float | None
    accuracy: float | None
    training_time: float
    estimated_energy_kwh: float | None = None
    timestamp: float = field(default_factory=time)

    def to_payload(self, tensor_format: str = "list") -> dict[str, Any]:
        """Return a communication payload with no base-model weights."""

        return {
            "client_id": self.client_id,
            "version": self.version,
            "epochs": self.epochs,
            "metrics": {
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
                "accuracy": self.accuracy,
                "training_time": self.training_time,
                "estimated_energy_kwh": self.estimated_energy_kwh,
                "timestamp": self.timestamp,
            },
            "delta_A": self._format_tensors(self.A_delta, tensor_format),
            "delta_B": self._format_tensors(self.B_delta, tensor_format),
        }

    def save_json(self, output_path: str | Path) -> Path:
        """Serialize the update as JSON."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_payload(tensor_format="list"), handle, indent=2, sort_keys=True)
        LOGGER.info("Saved client update JSON payload to %s", path)
        return path

    def save_torch(self, output_path: str | Path) -> Path:
        """Serialize the update with ``torch.save`` preserving tensors."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_payload(tensor_format="tensor"), path)
        LOGGER.info("Saved client update torch payload to %s", path)
        return path

    @staticmethod
    def _format_tensors(tensors: LoRAState, tensor_format: str) -> dict[str, Any]:
        """Format tensor dictionaries for JSON or torch serialization."""

        if tensor_format == "tensor":
            return {name: tensor.detach().cpu() for name, tensor in tensors.items()}
        if tensor_format == "list":
            return {
                name: {
                    "shape": list(tensor.shape),
                    "values": tensor.detach().cpu().tolist(),
                }
                for name, tensor in tensors.items()
            }
        raise ValueError("tensor_format must be either 'list' or 'tensor'")


@dataclass(frozen=True)
class UpdateGenerator:
    """Generate LoRA-only deltas between global and locally trained models."""

    def generate(
        self,
        client_id: int,
        version: int,
        epochs: int,
        global_model: torch.nn.Module | Mapping[str, torch.Tensor],
        local_model: torch.nn.Module,
        metrics: Mapping[str, Any],
    ) -> ClientUpdate:
        """Create a ``ClientUpdate`` from global and local LoRA states."""

        global_state = (
            extract_lora_state(global_model)
            if isinstance(global_model, torch.nn.Module)
            else clone_lora_state(global_model)
        )
        local_state = extract_lora_state(local_model)
        A_delta: LoRAState = {}
        B_delta: LoRAState = {}

        for name, local_tensor in local_state.items():
            if name not in global_state:
                continue
            delta = local_tensor.detach().cpu() - global_state[name].detach().cpu()
            if "lora_A" in name:
                A_delta[name] = delta
            elif "lora_B" in name:
                B_delta[name] = delta

        LOGGER.info(
            "Generated LoRA update for client %d with %d A deltas and %d B deltas",
            client_id,
            len(A_delta),
            len(B_delta),
        )
        return ClientUpdate(
            client_id=client_id,
            version=version,
            epochs=epochs,
            A_delta=A_delta,
            B_delta=B_delta,
            train_loss=_optional_float(metrics.get("train_loss")),
            val_loss=_optional_float(metrics.get("validation_loss", metrics.get("val_loss"))),
            accuracy=_optional_float(metrics.get("accuracy")),
            training_time=float(metrics.get("training_time", 0.0)),
            estimated_energy_kwh=_optional_float(metrics.get("estimated_energy_kwh")),
        )


def extract_lora_state(model: torch.nn.Module) -> LoRAState:
    """Return cloned CPU tensors for LoRA adapter parameters only."""

    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }


def clone_lora_state(state: Mapping[str, torch.Tensor]) -> LoRAState:
    """Clone a LoRA state mapping to detached CPU tensors."""

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in state.items()
        if "lora_" in name
    }


def _optional_float(value: Any) -> float | None:
    """Convert scalar metric values to floats while preserving ``None``."""

    return None if value is None else float(value)
