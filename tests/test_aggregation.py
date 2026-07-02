"""Tests for asynchronous AES-FedLoRA aggregation."""

from __future__ import annotations

from pathlib import Path

import torch

from aes_fedlora.clients.updater import ClientUpdate
from aes_fedlora.server.aggregation import AsyncAggregator
from aes_fedlora.server.staleness import StalenessCalculator
from aes_fedlora.server.weighting import WeightCalculator, WeightingMode


def _assert_raises(error_type: type[Exception], func: object, *args: object) -> None:
    """Small local replacement for pytest.raises in this environment."""

    try:
        func(*args)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def _update(client_id: int, version: int, epochs: int, value: float) -> ClientUpdate:
    """Build a minimal LoRA-only client update."""

    return ClientUpdate(
        client_id=client_id,
        version=version,
        epochs=epochs,
        A_delta={"layer.lora_A.default.weight": torch.full((2, 2), value)},
        B_delta={"layer.lora_B.default.weight": torch.full((2, 2), value + 10.0)},
        train_loss=0.5,
        val_loss=0.4,
        accuracy=0.8,
        training_time=1.0,
    )


def test_staleness_computed_correctly() -> None:
    """Staleness should be current server version minus client version."""

    calculator = StalenessCalculator()

    assert calculator.compute_staleness(current_version=10, client_version=10) == 0
    assert calculator.compute_staleness(current_version=10, client_version=8) == 2
    assert calculator.compute_staleness(current_version=10, client_version=9) == 1
    assert calculator.compute_average_staleness([0, 2, 1]) == 1.0
    assert calculator.compute_max_staleness([0, 2, 1]) == 2
    assert calculator.compute_distribution([0, 2, 1, 2]) == {0: 1, 1: 1, 2: 2}


def test_weights_normalized() -> None:
    """Normalized weights must sum to one."""

    calculator = WeightCalculator(mode=WeightingMode.AES_FEDLORA)
    raw = [
        calculator.compute_weight(epochs=5, staleness=0),
        calculator.compute_weight(epochs=4, staleness=2),
        calculator.compute_weight(epochs=3, staleness=1),
    ]
    normalized = calculator.normalize_weights(raw)

    assert abs(sum(normalized) - 1.0) < 1e-8
    assert normalized[0] > normalized[2] > normalized[1]


def test_aes_fedlora_aggregation_correct() -> None:
    """AES-FedLoRA mode should aggregate with e_i / (1 + s_i)."""

    updates = [
        _update(client_id=1, version=10, epochs=5, value=1.0),
        _update(client_id=2, version=8, epochs=4, value=2.0),
        _update(client_id=3, version=9, epochs=3, value=3.0),
    ]
    aggregator = AsyncAggregator(
        current_version=10,
        buffer_size=3,
        mode=WeightingMode.AES_FEDLORA,
        reduction="weighted_mean",
        round_number=12,
    )

    aggregated = aggregator.aggregate(updates)
    raw_weights = torch.tensor([5.0, 4.0 / 3.0, 1.5])
    weights = raw_weights / raw_weights.sum()
    expected_A = float((weights * torch.tensor([1.0, 2.0, 3.0])).sum())
    expected_B = float((weights * torch.tensor([11.0, 12.0, 13.0])).sum())

    assert aggregated.round_number == 12
    assert aggregated.num_clients == 3
    assert aggregated.average_staleness == 1.0
    assert torch.allclose(
        aggregated.aggregated_A["layer.lora_A.default.weight"],
        torch.full((2, 2), expected_A),
    )
    assert torch.allclose(
        aggregated.aggregated_B["layer.lora_B.default.weight"],
        torch.full((2, 2), expected_B),
    )


def test_fedavg_mode_works() -> None:
    """FedAvg ablation should assign equal normalized weights."""

    updates = [
        _update(client_id=1, version=10, epochs=5, value=1.0),
        _update(client_id=2, version=8, epochs=1, value=3.0),
    ]
    aggregated = AsyncAggregator(
        current_version=10, buffer_size=2, mode="FedAvg", reduction="weighted_mean"
    ).aggregate(updates)

    assert aggregated.weights == {1: 0.5, 2: 0.5}
    assert torch.allclose(
        aggregated.aggregated_A["layer.lora_A.default.weight"],
        torch.full((2, 2), 2.0),
    )


def test_fedasync_mode_works() -> None:
    """FedAsync ablation should use a constant raw weight per update."""

    updates = [
        _update(client_id=1, version=10, epochs=5, value=2.0),
        _update(client_id=2, version=1, epochs=1, value=6.0),
    ]
    aggregated = AsyncAggregator(
        current_version=10, buffer_size=2, mode="MODE_B", reduction="weighted_mean"
    ).aggregate(updates)

    assert aggregated.weights == {1: 0.5, 2: 0.5}
    assert torch.allclose(
        aggregated.aggregated_A["layer.lora_A.default.weight"],
        torch.full((2, 2), 4.0),
    )


def test_first_k_updates_only_are_aggregated() -> None:
    """Aggregator should consume only the first K updates from a larger buffer."""

    updates = [
        _update(client_id=1, version=10, epochs=1, value=1.0),
        _update(client_id=2, version=10, epochs=1, value=3.0),
        _update(client_id=3, version=10, epochs=1, value=100.0),
    ]
    aggregated = AsyncAggregator(
        current_version=10, buffer_size=2, mode="MODE_A", reduction="weighted_mean"
    ).aggregate(updates)

    assert aggregated.num_clients == 2
    assert set(aggregated.weights) == {1, 2}
    assert torch.allclose(
        aggregated.aggregated_A["layer.lora_A.default.weight"],
        torch.full((2, 2), 2.0),
    )


def test_statistics_and_plots_generated(tmp_path: Path) -> None:
    """Aggregation statistics and visualizations should be generated."""

    updates = [
        _update(client_id=1, version=10, epochs=5, value=1.0),
        _update(client_id=2, version=8, epochs=4, value=2.0),
        _update(client_id=3, version=9, epochs=3, value=3.0),
    ]
    aggregator = AsyncAggregator(current_version=10, buffer_size=3, mode="MODE_C")
    aggregator.aggregate(updates)

    stats_path = aggregator.save_statistics(tmp_path / "aggregation_stats.json")
    plot_paths = aggregator.save_plots(tmp_path / "aggregation")

    assert stats_path.exists()
    assert len(plot_paths) == 4
    assert all(path.exists() for path in plot_paths)
    assert aggregator.last_statistics is not None
    assert aggregator.last_statistics.max_staleness == 2
    assert aggregator.last_statistics.min_staleness == 0


def test_coordinate_median_rejects_outlier() -> None:
    """Paper-default reduction should be robust to an extreme client update."""

    updates = [
        _update(client_id=1, version=1, epochs=1, value=1.0),
        _update(client_id=2, version=1, epochs=1, value=2.0),
        _update(client_id=3, version=1, epochs=1, value=1000.0),
    ]
    aggregated = AsyncAggregator(current_version=1, buffer_size=3).aggregate(updates)

    assert torch.allclose(
        aggregated.aggregated_A["layer.lora_A.default.weight"],
        torch.full((2, 2), 2.0),
    )
    assert aggregated.weights == {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}


def test_validation_rejects_invalid_updates() -> None:
    """Robustness checks should reject empty, duplicate, and non-finite updates."""

    aggregator = AsyncAggregator(current_version=1, buffer_size=2)

    _assert_raises(ValueError, aggregator.aggregate, [])

    duplicate_updates = [
        _update(client_id=1, version=1, epochs=1, value=1.0),
        _update(client_id=1, version=1, epochs=1, value=2.0),
    ]
    _assert_raises(ValueError, aggregator.aggregate, duplicate_updates)

    bad_update = _update(client_id=2, version=1, epochs=1, value=1.0)
    bad_update.A_delta["layer.lora_A.default.weight"][0, 0] = float("nan")
    _assert_raises(ValueError, aggregator.aggregate, [bad_update])
