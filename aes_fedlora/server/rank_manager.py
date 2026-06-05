"""Rank selection and effective-rank utilities for SVD reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging

import torch


LOGGER = logging.getLogger(__name__)


@dataclass
class RankManager:
    """Track configured rank, effective rank, and singular-value spectrum."""

    configured_rank: int
    adaptive_rank: bool = False
    energy_threshold: float = 0.95
    near_zero_threshold: float = 1e-6
    effective_rank: int | None = None
    singular_value_spectrum: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate rank-manager configuration."""

        if self.configured_rank <= 0:
            raise ValueError("configured_rank must be greater than zero")
        if self.energy_threshold <= 0 or self.energy_threshold > 1:
            raise ValueError("energy_threshold must be in (0, 1]")
        if self.near_zero_threshold < 0:
            raise ValueError("near_zero_threshold cannot be negative")

    def get_rank(
        self,
        singular_values: torch.Tensor | None = None,
        requested_rank: int | None = None,
    ) -> int:
        """Return configured, requested, or adaptive rank."""

        if requested_rank is not None:
            return int(requested_rank)
        if self.adaptive_rank and singular_values is not None:
            return self._select_adaptive_rank(singular_values)
        return self.configured_rank

    def validate_rank(self, rank: int, singular_values: torch.Tensor) -> int:
        """Clamp rank to valid SVD dimensions and positive effective spectrum."""

        if rank <= 0:
            raise ValueError("rank must be greater than zero")
        max_rank = int(singular_values.numel())
        nonzero_rank = int((singular_values > self.near_zero_threshold).sum().item())
        valid_rank = min(rank, max_rank)
        if nonzero_rank > 0:
            valid_rank = min(valid_rank, nonzero_rank)
        LOGGER.debug("Validated rank requested=%d valid=%d", rank, valid_rank)
        return max(valid_rank, 1)

    def compute_effective_rank(self, singular_values: torch.Tensor) -> int:
        """Compute numerical rank based on near-zero singular values."""

        self.singular_value_spectrum = [float(value) for value in singular_values.detach().cpu()]
        self.effective_rank = int((singular_values > self.near_zero_threshold).sum().item())
        return self.effective_rank

    def _select_adaptive_rank(self, singular_values: torch.Tensor) -> int:
        """Select the smallest rank satisfying the energy-retention threshold."""

        values = torch.clamp(singular_values.detach().float().cpu(), min=0.0)
        total = float(values.sum().item())
        if total <= self.near_zero_threshold:
            return 1
        cumulative = torch.cumsum(values, dim=0) / total
        selected = int(torch.searchsorted(cumulative, torch.tensor(self.energy_threshold)).item()) + 1
        return self.validate_rank(selected, values)
