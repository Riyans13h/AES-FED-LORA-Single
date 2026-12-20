"""Integration dataclasses and helpers for SVD LoRA reconstruction."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any
import json
import logging
import os

import torch

from aes_fedlora.clients.updater import LoRAState
from aes_fedlora.server.aggregation import AggregatedUpdate


LOGGER = logging.getLogger(__name__)


class ReconstructionMode(str, Enum):
    """Research modes for post-aggregation low-rank restoration."""

    NO_SVD = "MODE_A"
    FIXED_RANK_SVD = "MODE_B"
    ADAPTIVE_RANK_SVD = "MODE_C"

    @classmethod
    def from_value(cls, value: "ReconstructionMode | str") -> "ReconstructionMode":
        """Parse common mode aliases."""

        if isinstance(value, cls):
            return value
        normalized = str(value).strip().upper().replace("-", "_")
        aliases = {
            "MODE_A": cls.NO_SVD,
            "NO_SVD": cls.NO_SVD,
            "NOSVD": cls.NO_SVD,
            "MODE_B": cls.FIXED_RANK_SVD,
            "FIXED_RANK_SVD": cls.FIXED_RANK_SVD,
            "FIXED": cls.FIXED_RANK_SVD,
            "MODE_C": cls.ADAPTIVE_RANK_SVD,
            "ADAPTIVE_RANK_SVD": cls.ADAPTIVE_RANK_SVD,
            "ADAPTIVE": cls.ADAPTIVE_RANK_SVD,
        }
        if normalized not in aliases:
            raise ValueError(f"Unsupported reconstruction mode: {value}")
        return aliases[normalized]


@dataclass(frozen=True)
class ReconstructionStatistics:
    """Numerical diagnostics for one reconstructed adapter matrix."""

    rank: int
    effective_rank: int
    reconstruction_error: float
    frobenius_norm: float
    spectral_norm: float
    energy_retained: float
    singular_values: list[float]
    error_curve: list[float] = field(default_factory=list)
    energy_curve: list[float] = field(default_factory=list)

    @classmethod
    def from_tensors(
        cls,
        rank: int,
        effective_rank: int,
        original: torch.Tensor,
        reconstructed: torch.Tensor,
        singular_values: torch.Tensor,
        retained_rank: int,
    ) -> "ReconstructionStatistics":
        """Build statistics from original and reconstructed matrices."""

        residual = original.float() - reconstructed.float()
        reconstruction_error = float(torch.linalg.norm(residual, ord="fro").item())
        frobenius_norm = float(torch.linalg.norm(original.float(), ord="fro").item())
        spectral_norm = float(singular_values[0].item()) if singular_values.numel() else 0.0
        values = torch.clamp(singular_values.detach().float().cpu(), min=0.0)
        total_energy = float(values.sum().item())
        cumulative = torch.cumsum(values, dim=0)
        energy_curve = (
            (cumulative / total_energy * 100.0).tolist() if total_energy > 0 else [0.0] * len(values)
        )
        energy_retained = (
            float(energy_curve[retained_rank - 1]) if retained_rank > 0 and energy_curve else 0.0
        )
        error_curve = _reconstruction_error_curve(values)
        return cls(
            rank=int(rank),
            effective_rank=int(effective_rank),
            reconstruction_error=reconstruction_error,
            frobenius_norm=frobenius_norm,
            spectral_norm=spectral_norm,
            energy_retained=energy_retained,
            singular_values=[float(value) for value in values.tolist()],
            error_curve=error_curve,
            energy_curve=[float(value) for value in energy_curve],
        )

    @staticmethod
    def save_many(
        statistics: dict[str, "ReconstructionStatistics"],
        output_path: str | Path = "aes_fedlora/results/reconstruction_stats.json",
    ) -> Path:
        """Save reconstruction statistics for all restored adapters."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: asdict(statistic) for name, statistic in statistics.items()}
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        LOGGER.info("Saved reconstruction statistics to %s", path)
        return path

    @staticmethod
    def save_plots(
        statistics: dict[str, "ReconstructionStatistics"],
        output_dir: str | Path = "aes_fedlora/results/reconstruction",
    ) -> list[Path]:
        """Generate reconstruction diagnostic plots."""

        if not statistics:
            raise ValueError("statistics cannot be empty")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(output_path / ".matplotlib"))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        first = next(iter(statistics.values()))
        saved: list[Path] = []

        spectrum_path = output_path / "singular_value_spectrum.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(range(1, len(first.singular_values) + 1), first.singular_values, marker="o")
        axis.set_title("Singular Value Spectrum")
        axis.set_xlabel("Index")
        axis.set_ylabel("Singular Value")
        figure.tight_layout()
        figure.savefig(spectrum_path)
        plt.close(figure)
        saved.append(spectrum_path)

        energy_path = output_path / "energy_retained_curve.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(range(1, len(first.energy_curve) + 1), first.energy_curve, marker="o")
        axis.set_title("Energy Retained Curve")
        axis.set_xlabel("Rank")
        axis.set_ylabel("Energy Retained (%)")
        figure.tight_layout()
        figure.savefig(energy_path)
        plt.close(figure)
        saved.append(energy_path)

        rank_path = output_path / "rank_comparison.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.bar(["configured", "effective"], [first.rank, first.effective_rank], color=["#2563EB", "#16A34A"])
        axis.set_title("Rank Comparison")
        axis.set_ylabel("Rank")
        figure.tight_layout()
        figure.savefig(rank_path)
        plt.close(figure)
        saved.append(rank_path)

        error_path = output_path / "reconstruction_error_curve.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(range(1, len(first.error_curve) + 1), first.error_curve, marker="o")
        axis.set_title("Reconstruction Error Curve")
        axis.set_xlabel("Rank")
        axis.set_ylabel("Tail Singular Value Sum")
        figure.tight_layout()
        figure.savefig(error_path)
        plt.close(figure)
        saved.append(error_path)

        LOGGER.info("Saved reconstruction plots to %s", output_path)
        return saved


@dataclass
class RestoredLoRAUpdate:
    """Restored low-rank LoRA update returned after SVD reconstruction."""

    A_restored: LoRAState
    B_restored: LoRAState
    rank: int
    effective_rank: int
    error: float
    energy_retained: float
    statistics: dict[str, ReconstructionStatistics] = field(default_factory=dict)


def restore_global_adapters(
    aggregated_update: AggregatedUpdate,
    rank: int,
    mode: ReconstructionMode | str = ReconstructionMode.FIXED_RANK_SVD,
    adaptive_rank: bool = False,
    energy_threshold: float = 0.95,
) -> RestoredLoRAUpdate:
    """Restore low-rank LoRA adapters from an ``AggregatedUpdate``.

    This function does not update any global model. It only returns restored
    adapter deltas for a future server step to consume.
    """

    from aes_fedlora.server.svd import SVDReconstructor

    reconstructor = SVDReconstructor(
        rank=rank,
        adaptive_rank=adaptive_rank,
        energy_threshold=energy_threshold,
        mode=mode,
    )
    return reconstructor.restore_lora(
        aggregated_update.aggregated_A,
        aggregated_update.aggregated_B,
    )


def apply_restored_delta_to_model(
    model: torch.nn.Module,
    A_restored: LoRAState,
    B_restored: LoRAState,
    scale: float = 1.0,
) -> None:
    """Apply reconstructed LoRA deltas to a global model."""

    if scale <= 0 or scale > 1:
        raise ValueError("server LoRA update scale must be in the interval (0, 1]")
    state = model.state_dict()
    with torch.no_grad():
        for name, delta in {**A_restored, **B_restored}.items():
            if name in state:
                target = state[name].detach().cpu()
                aligned_delta = _align_delta_shape(delta.detach().cpu(), target.shape).to(
                    target.dtype
                )
                state[name] = target + aligned_delta * scale
    model.load_state_dict(state, strict=False)


def _align_delta_shape(delta: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    """Pad or crop a reconstructed delta to the configured adapter shape."""

    if delta.shape == target_shape:
        return delta
    aligned = torch.zeros(target_shape, dtype=delta.dtype)
    rows = min(delta.shape[0], target_shape[0])
    cols = min(delta.shape[1], target_shape[1])
    aligned[:rows, :cols] = delta[:rows, :cols]
    return aligned


def _reconstruction_error_curve(singular_values: torch.Tensor) -> list[float]:
    """Approximate error curve as remaining singular-value tail sum."""

    if singular_values.numel() == 0:
        return []
    total = torch.sum(singular_values)
    cumulative = torch.cumsum(singular_values, dim=0)
    return [float(value) for value in torch.clamp(total - cumulative, min=0.0).tolist()]
