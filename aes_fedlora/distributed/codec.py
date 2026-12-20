"""Safe tensor and client-update conversions for the gRPC protocol."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

import numpy as np
import torch

from aes_fedlora.clients.updater import ClientUpdate, LoRAState
from aes_fedlora.proto import federated_pb2 as pb


MAX_TENSOR_BYTES = 64 * 1024 * 1024


def encode_tensor(name: str, tensor: torch.Tensor) -> pb.Tensor:
    """Encode a LoRA tensor as bounded float32 bytes with an explicit shape."""

    if "lora_" not in name:
        raise ValueError(f"Refusing to send non-LoRA tensor {name!r}")
    normalized = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    data = np.asarray(normalized.numpy(), dtype="<f4").tobytes()
    if len(data) > MAX_TENSOR_BYTES:
        raise ValueError(f"Tensor {name!r} exceeds the {MAX_TENSOR_BYTES}-byte limit")
    return pb.Tensor(name=name, dtype="float32", shape=normalized.shape, data=data)


def decode_tensor(message: pb.Tensor) -> tuple[str, torch.Tensor]:
    """Decode and validate a single float32 LoRA tensor."""

    if not message.name or "lora_" not in message.name:
        raise ValueError("Tensor name must identify a LoRA parameter")
    if message.dtype != "float32":
        raise ValueError(f"Unsupported tensor dtype {message.dtype!r}")
    shape = tuple(int(dimension) for dimension in message.shape)
    if not shape or any(dimension <= 0 for dimension in shape):
        raise ValueError("Tensor dimensions must be positive")
    expected_bytes = math.prod(shape) * np.dtype("<f4").itemsize
    if expected_bytes > MAX_TENSOR_BYTES or len(message.data) != expected_bytes:
        raise ValueError("Tensor payload size does not match its shape")
    tensor = torch.from_numpy(
        np.frombuffer(message.data, dtype="<f4").copy().reshape(shape)
    )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"Tensor {message.name!r} contains non-finite values")
    return message.name, tensor


def encode_state(state: Mapping[str, torch.Tensor]) -> list[pb.Tensor]:
    return [encode_tensor(name, tensor) for name, tensor in sorted(state.items())]


def decode_state(messages: Iterable[pb.Tensor]) -> LoRAState:
    """Decode tensor messages while rejecting duplicate parameter names."""

    state: LoRAState = {}
    for message in messages:
        name, tensor = decode_tensor(message)
        if name in state:
            raise ValueError(f"Duplicate tensor name {name!r}")
        state[name] = tensor
    if not state:
        raise ValueError("Update contains no LoRA tensors")
    return state


def encode_update(update: ClientUpdate) -> pb.ClientUpdate:
    return pb.ClientUpdate(
        client_id=update.client_id,
        version=update.version,
        epochs=update.epochs,
        delta_a=encode_state(update.A_delta),
        delta_b=encode_state(update.B_delta),
        train_loss=update.train_loss or 0.0,
        has_train_loss=update.train_loss is not None,
        validation_loss=update.val_loss or 0.0,
        has_validation_loss=update.val_loss is not None,
        accuracy=update.accuracy or 0.0,
        has_accuracy=update.accuracy is not None,
        training_time=update.training_time,
        estimated_energy_kwh=update.estimated_energy_kwh or 0.0,
        has_estimated_energy_kwh=update.estimated_energy_kwh is not None,
        timestamp=update.timestamp,
    )


def decode_update(message: pb.ClientUpdate) -> ClientUpdate:
    numeric_metrics = {
        "training_time": message.training_time,
        "timestamp": message.timestamp,
    }
    if message.has_train_loss:
        numeric_metrics["train_loss"] = message.train_loss
    if message.has_validation_loss:
        numeric_metrics["validation_loss"] = message.validation_loss
    if message.has_accuracy:
        numeric_metrics["accuracy"] = message.accuracy
    if message.has_estimated_energy_kwh:
        numeric_metrics["estimated_energy_kwh"] = message.estimated_energy_kwh
    if any(not math.isfinite(value) for value in numeric_metrics.values()):
        raise ValueError("update metrics must contain finite values")
    if message.training_time < 0:
        raise ValueError("training_time must be non-negative")
    return ClientUpdate(
        client_id=int(message.client_id),
        version=int(message.version),
        epochs=int(message.epochs),
        A_delta=decode_state(message.delta_a),
        B_delta=decode_state(message.delta_b),
        train_loss=message.train_loss if message.has_train_loss else None,
        val_loss=message.validation_loss if message.has_validation_loss else None,
        accuracy=message.accuracy if message.has_accuracy else None,
        training_time=float(message.training_time),
        estimated_energy_kwh=(
            float(message.estimated_energy_kwh)
            if message.has_estimated_energy_kwh
            else None
        ),
        timestamp=float(message.timestamp),
    )
