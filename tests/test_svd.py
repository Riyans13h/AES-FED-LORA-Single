"""Tests for SVD low-rank LoRA reconstruction."""

from __future__ import annotations

from pathlib import Path

import torch

from aes_fedlora.server.aggregation import AggregatedUpdate
from aes_fedlora.server.reconstruction import ReconstructionMode, ReconstructionStatistics, restore_global_adapters
from aes_fedlora.server.svd import SVDReconstructor


def _assert_raises(error_type: type[Exception], func: object, *args: object) -> None:
    """Small local replacement for pytest.raises."""

    try:
        func(*args)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def _low_rank_pair() -> tuple[torch.Tensor, torch.Tensor]:
    """Create compatible LoRA A/B factors."""

    A = torch.tensor(
        [
            [1.0, 0.0, 2.0],
            [0.0, 1.0, 1.0],
        ]
    )
    B = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ]
    )
    return A, B


def test_svd_computes_correctly() -> None:
    """SVD should decompose and reconstruct the original matrix."""

    A, B = _low_rank_pair()
    delta_W = B @ A
    reconstructor = SVDReconstructor(rank=2)
    U, S, Vh = reconstructor.compute_svd(delta_W)

    reconstructed = U @ torch.diag(S) @ Vh

    assert torch.allclose(reconstructed, delta_W, atol=1e-5)
    assert S.numel() == min(delta_W.shape)


def test_rank_truncation_works() -> None:
    """Rank truncation should keep only requested top components."""

    A, B = _low_rank_pair()
    reconstructor = SVDReconstructor(rank=1)
    U, S, Vh = reconstructor.compute_svd(B @ A)
    U_r, S_r, Vh_r, selected_rank = reconstructor.truncate_rank(U, S, Vh)

    assert selected_rank == 1
    assert U_r.shape[1] == 1
    assert S_r.numel() == 1
    assert Vh_r.shape[0] == 1


def test_reconstruction_works_and_shapes_match() -> None:
    """Reconstruction should return A_new and B_new with compatible rank."""

    A, B = _low_rank_pair()
    reconstructor = SVDReconstructor(rank=2)

    A_new, B_new, stats = reconstructor.reconstruct(A, B)

    assert A_new.shape == A.shape
    assert B_new.shape == B.shape
    assert stats.rank == 2
    assert stats.reconstruction_error < 1e-5
    assert stats.energy_retained > 99.0


def test_error_computed_correctly_for_rank_one() -> None:
    """Rank-1 reconstruction should have Frobenius error equal to residual norm."""

    A, B = _low_rank_pair()
    delta_W = B @ A
    reconstructor = SVDReconstructor(rank=1)

    A_new, B_new, stats = reconstructor.reconstruct(A, B)
    expected_error = torch.linalg.norm(delta_W - (B_new @ A_new), ord="fro").item()

    assert abs(stats.reconstruction_error - expected_error) < 1e-6
    assert stats.reconstruction_error > 0


def test_adaptive_rank_works() -> None:
    """Adaptive mode should select the smallest rank meeting energy threshold."""

    A = torch.eye(4)
    B = torch.diag(torch.tensor([10.0, 2.0, 1.0, 0.1]))
    reconstructor = SVDReconstructor(
        rank=4,
        adaptive_rank=True,
        energy_threshold=0.90,
        mode=ReconstructionMode.ADAPTIVE_RANK_SVD,
    )

    A_new, B_new, stats = reconstructor.reconstruct(A, B)

    assert stats.rank < 4
    assert stats.energy_retained >= 90.0
    assert A_new.shape[0] == stats.rank
    assert B_new.shape[1] == stats.rank


def test_numerical_stability_checks() -> None:
    """NaN, Inf, and incompatible shapes should be rejected."""

    reconstructor = SVDReconstructor(rank=2)
    A, B = _low_rank_pair()
    bad_A = A.clone()
    bad_A[0, 0] = float("nan")
    bad_B = torch.ones((3, 3))

    _assert_raises(ValueError, reconstructor.reconstruct, bad_A, B)
    _assert_raises(ValueError, reconstructor.reconstruct, A, bad_B)


def test_statistics_generated_and_plots_saved(tmp_path: Path) -> None:
    """Statistics JSON and reconstruction plots should be generated."""

    A, B = _low_rank_pair()
    reconstructor = SVDReconstructor(rank=2)
    reconstructor.restore_lora(
        {"layer.lora_A.default.weight": A},
        {"layer.lora_B.default.weight": B},
    )

    stats_path = reconstructor.save_statistics(tmp_path / "reconstruction_stats.json")
    plot_paths = ReconstructionStatistics.save_plots(
        reconstructor.last_statistics,
        tmp_path / "reconstruction",
    )

    assert stats_path.exists()
    assert len(plot_paths) == 4
    assert all(path.exists() for path in plot_paths)


def test_restore_global_adapters_interface() -> None:
    """Integration helper should return a RestoredLoRAUpdate without model mutation."""

    A, B = _low_rank_pair()
    aggregated = AggregatedUpdate(
        aggregated_A={"layer.lora_A.default.weight": A},
        aggregated_B={"layer.lora_B.default.weight": B},
        weights={1: 1.0},
        average_staleness=0.0,
        num_clients=1,
        round_number=1,
    )

    restored = restore_global_adapters(aggregated, rank=2, mode="MODE_B")

    assert restored.rank == 2
    assert restored.effective_rank == 2
    assert "layer.lora_A.default.weight" in restored.A_restored
    assert "layer.lora_B.default.weight" in restored.B_restored


def test_no_svd_mode_returns_original_factors() -> None:
    """MODE_A should return original aggregated factors unchanged."""

    A, B = _low_rank_pair()
    reconstructor = SVDReconstructor(rank=2, mode="MODE_A")

    A_new, B_new, stats = reconstructor.reconstruct(A, B)

    assert torch.equal(A_new, A)
    assert torch.equal(B_new, B)
    assert stats.reconstruction_error == 0.0
