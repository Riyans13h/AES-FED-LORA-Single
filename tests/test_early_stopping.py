"""Tests for adaptive early stopping."""

from __future__ import annotations

from pathlib import Path

import torch

from aes_fedlora.clients.early_stopping import (
    AdaptiveEarlyStopping,
    simulate_early_stopping,
    summarize_research_outputs,
)


class TinyLoRAModel(torch.nn.Module):
    """Tiny module with LoRA-named and base parameters for restoration tests."""

    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        self.lora_A = torch.nn.Parameter(torch.tensor([0.1, 0.2]))
        self.lora_B = torch.nn.Parameter(torch.tensor([0.3, 0.4]))


def test_stops_correctly_after_low_improvement_patience() -> None:
    """Stopping should trigger after patience consecutive small improvements."""

    stopper = AdaptiveEarlyStopping(epsilon=0.05, patience=2, min_epochs=1, max_epochs=6)

    assert stopper.update(1.0) is False
    assert stopper.update(0.96) is False
    assert stopper.update(0.93) is True
    assert stopper.should_stop() is True
    assert stopper.stopping_epoch == 3


def test_patience_resets_on_large_improvement() -> None:
    """A sufficient improvement should reset the patience counter."""

    stopper = AdaptiveEarlyStopping(epsilon=0.05, patience=2, min_epochs=1, max_epochs=6)

    stopper.update(1.0)
    stopper.update(0.98)
    assert stopper.counter == 1
    stopper.update(0.80)
    assert stopper.counter == 0
    assert stopper.should_stop() is False


def test_best_lora_weights_restored_without_base_weights() -> None:
    """Restoration should copy only LoRA parameters from the best epoch."""

    model = TinyLoRAModel()
    stopper = AdaptiveEarlyStopping(epsilon=0.01, patience=2, max_epochs=5, restore_best=True)

    stopper.update(1.0, model=model)
    best_a = model.lora_A.detach().clone()
    best_b = model.lora_B.detach().clone()
    model.base.data.add_(10.0)
    model.lora_A.data.add_(5.0)
    model.lora_B.data.add_(6.0)
    stopper.update(1.2, model=model)

    stopper.restore_best_weights(model)

    assert torch.equal(model.lora_A.detach(), best_a)
    assert torch.equal(model.lora_B.detach(), best_b)
    assert torch.equal(model.base.detach(), torch.tensor([11.0, 12.0]))


def test_epoch_savings_and_statistics_generated() -> None:
    """Reports should include savings and improvement statistics."""

    stopper = AdaptiveEarlyStopping(epsilon=0.05, patience=1, max_epochs=5)
    for loss in [1.0, 0.99]:
        if stopper.update(loss):
            break

    report = stopper.get_statistics()

    assert report.stopping_epoch == 2
    assert report.epochs_saved == 3
    assert report.best_loss == 0.99
    assert report.best_epoch == 2
    assert report.total_improvement > 0


def test_history_json_and_plot_are_saved(tmp_path: Path) -> None:
    """History JSON and early-stop visualization should be written to disk."""

    stopper = AdaptiveEarlyStopping(epsilon=0.05, patience=1, max_epochs=4)
    for loss in [1.0, 0.98]:
        stopper.update(loss)

    json_path = stopper.save_history(client_id=2, output_dir=tmp_path / "logs")
    plot_path = stopper.plot_history(client_id=2, output_dir=tmp_path / "plots")

    assert json_path.exists()
    assert plot_path.exists()


def test_simulation_and_research_outputs() -> None:
    """Simulation study should cover requested epsilon values and aggregate reports."""

    results = simulate_early_stopping(patience_values=(2,))
    epsilons = {result["epsilon"] for result in results}
    reports = [
        AdaptiveEarlyStopping(epsilon=0.05, patience=1, max_epochs=4).get_statistics()
        for _ in range(2)
    ]
    summary = summarize_research_outputs(reports)

    assert epsilons == {0.1, 0.05, 0.01, 0.001}
    assert "average_epochs_saved" in summary
    assert "average_stop_epoch" in summary
    assert "average_validation_improvement" in summary
