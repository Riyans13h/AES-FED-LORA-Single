"""SVD low-rank reconstruction utilities for aggregated LoRA updates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import logging

import torch

from aes_fedlora.clients.updater import LoRAState
from aes_fedlora.server.rank_manager import RankManager
from aes_fedlora.server.reconstruction import (
    ReconstructionMode,
    ReconstructionStatistics,
    RestoredLoRAUpdate,
)


LOGGER = logging.getLogger(__name__)


@dataclass
class SVDReconstructor:
    """Restore rank-r LoRA factors from aggregated LoRA A/B deltas.

    The reconstruction follows:

    ``Delta W = Delta B @ Delta A``
    ``Delta W = U Sigma V^T``
    ``B_new = U_r sqrt(Sigma_r)``
    ``A_new = sqrt(Sigma_r) V_r^T``
    """

    rank: int
    adaptive_rank: bool = False
    energy_threshold: float = 0.95
    mode: ReconstructionMode | str = ReconstructionMode.FIXED_RANK_SVD

    def __post_init__(self) -> None:
        """Normalize mode and initialize rank management."""

        self.mode = ReconstructionMode.from_value(self.mode)
        self.rank_manager = RankManager(
            configured_rank=self.rank,
            adaptive_rank=self.adaptive_rank or self.mode == ReconstructionMode.ADAPTIVE_RANK_SVD,
            energy_threshold=self.energy_threshold,
        )
        self.last_statistics: dict[str, ReconstructionStatistics] = {}

    def compute_svd(self, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute SVD using ``torch.linalg.svd`` with ``torch.svd_lowrank`` fallback."""

        self._validate_matrix(matrix, name="delta_W")
        try:
            return torch.linalg.svd(matrix.float(), full_matrices=False)
        except RuntimeError as exc:
            LOGGER.warning("torch.linalg.svd failed; falling back to torch.svd_lowrank: %s", exc)
            q = min(max(self.rank, 1), min(matrix.shape))
            U, singular_values, V = torch.svd_lowrank(matrix.float(), q=q)
            return U, singular_values, V.transpose(-2, -1)

    def truncate_rank(
        self,
        U: torch.Tensor,
        singular_values: torch.Tensor,
        Vh: torch.Tensor,
        rank: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Keep top-r singular values and associated vectors."""

        selected_rank = self.rank_manager.get_rank(singular_values, requested_rank=rank)
        selected_rank = self.rank_manager.validate_rank(selected_rank, singular_values)
        return (
            U[:, :selected_rank],
            singular_values[:selected_rank],
            Vh[:selected_rank, :],
            selected_rank,
        )

    def reconstruct(
        self,
        aggregated_A: torch.Tensor,
        aggregated_B: torch.Tensor,
        tensor_name: str = "adapter",
    ) -> tuple[torch.Tensor, torch.Tensor, ReconstructionStatistics]:
        """Restore one pair of LoRA A/B tensors with truncated SVD."""

        self._validate_lora_pair(aggregated_A, aggregated_B)
        if self.mode == ReconstructionMode.NO_SVD:
            delta_W = aggregated_B.float() @ aggregated_A.float()
            singular_values = torch.linalg.svdvals(delta_W)
            effective_rank = self.rank_manager.compute_effective_rank(singular_values)
            statistics = ReconstructionStatistics.from_tensors(
                rank=aggregated_A.shape[0],
                effective_rank=effective_rank,
                original=delta_W,
                reconstructed=delta_W,
                singular_values=singular_values,
                retained_rank=min(aggregated_A.shape[0], singular_values.numel()),
            )
            return aggregated_A.detach().cpu().clone(), aggregated_B.detach().cpu().clone(), statistics

        delta_W = aggregated_B.float() @ aggregated_A.float()
        U, singular_values, Vh = self.compute_svd(delta_W)
        U_r, S_r, Vh_r, selected_rank = self.truncate_rank(U, singular_values, Vh)
        sqrt_S = torch.sqrt(torch.clamp(S_r, min=0.0))
        B_new = U_r * sqrt_S.unsqueeze(0)
        A_new = sqrt_S.unsqueeze(1) * Vh_r
        reconstructed = B_new @ A_new
        effective_rank = self.rank_manager.compute_effective_rank(singular_values)
        statistics = ReconstructionStatistics.from_tensors(
            rank=selected_rank,
            effective_rank=effective_rank,
            original=delta_W,
            reconstructed=reconstructed,
            singular_values=singular_values,
            retained_rank=selected_rank,
        )
        self.last_statistics[tensor_name] = statistics
        return A_new.detach().cpu(), B_new.detach().cpu(), statistics

    def restore_lora(
        self,
        aggregated_A: LoRAState,
        aggregated_B: LoRAState,
    ) -> RestoredLoRAUpdate:
        """Restore all aggregated LoRA adapter tensors."""

        self._validate_state_keys(aggregated_A, aggregated_B)
        A_restored: LoRAState = {}
        B_restored: LoRAState = {}
        statistics_by_tensor: dict[str, ReconstructionStatistics] = {}

        for A_name, A_tensor in aggregated_A.items():
            B_name = _matching_B_name(A_name, aggregated_B)
            A_new, B_new, statistics = self.reconstruct(A_tensor, aggregated_B[B_name], A_name)
            A_restored[A_name] = A_new
            B_restored[B_name] = B_new
            statistics_by_tensor[A_name] = statistics

        first_statistics = next(iter(statistics_by_tensor.values()))
        self.last_statistics = statistics_by_tensor
        return RestoredLoRAUpdate(
            A_restored=A_restored,
            B_restored=B_restored,
            rank=first_statistics.rank,
            effective_rank=first_statistics.effective_rank,
            error=first_statistics.reconstruction_error,
            energy_retained=first_statistics.energy_retained,
            statistics=statistics_by_tensor,
        )

    def save_statistics(
        self,
        output_path: str | Path = "aes_fedlora/results/reconstruction_stats.json",
    ) -> Path:
        """Save statistics from the latest restoration run."""

        if not self.last_statistics:
            raise ValueError("No reconstruction statistics are available yet")
        return ReconstructionStatistics.save_many(self.last_statistics, output_path)

    @staticmethod
    def _validate_matrix(matrix: torch.Tensor, name: str) -> None:
        """Validate numerical stability of a matrix."""

        if matrix.ndim != 2:
            raise ValueError(f"{name} must be a 2D tensor")
        if matrix.numel() == 0:
            raise ValueError(f"{name} cannot be empty")
        if not torch.isfinite(matrix).all():
            raise ValueError(f"{name} contains NaN or Inf values")

    def _validate_lora_pair(self, A: torch.Tensor, B: torch.Tensor) -> None:
        """Validate LoRA factor shape and numerical stability."""

        self._validate_matrix(A, "aggregated_A")
        self._validate_matrix(B, "aggregated_B")
        if B.shape[1] != A.shape[0]:
            raise ValueError(
                "LoRA shape mismatch: aggregated_B columns must equal aggregated_A rows"
            )

    @staticmethod
    def _validate_state_keys(aggregated_A: LoRAState, aggregated_B: LoRAState) -> None:
        """Validate LoRA state dictionaries."""

        if not aggregated_A or not aggregated_B:
            raise ValueError("aggregated_A and aggregated_B cannot be empty")
        for A_name in aggregated_A:
            _matching_B_name(A_name, aggregated_B)


def _matching_B_name(A_name: str, aggregated_B: LoRAState) -> str:
    """Find the matching LoRA B tensor name for a LoRA A tensor name."""

    candidate = A_name.replace("lora_A", "lora_B")
    if candidate in aggregated_B:
        return candidate
    if len(aggregated_B) == 1:
        return next(iter(aggregated_B))
    raise ValueError(f"No matching LoRA B tensor found for {A_name}")
