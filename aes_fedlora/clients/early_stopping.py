"""Adaptive early stopping for local AES-FedLoRA client training.

The module is intentionally standalone. It does not depend on the federated
server, aggregation, SVD, dashboard, evaluation, or client training loop. It can
be called by a future trainer after each validation epoch to decide whether
additional local epochs are still useful.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import copy
import json
import logging
import os

import numpy as np
import torch


LOGGER = logging.getLogger(__name__)
LoRAState = dict[str, torch.Tensor]


@dataclass(frozen=True)
class EarlyStoppingReport:
    """Summary statistics produced by adaptive early stopping.

    Attributes:
        best_loss: Lowest validation loss observed.
        best_epoch: Epoch where ``best_loss`` occurred.
        stopping_epoch: Epoch where stopping was triggered, if any.
        epochs_saved: ``max_epochs - actual_epochs``.
        total_improvement: Total validation-loss reduction across history.
        average_improvement: Mean epoch-to-epoch improvement.
    """

    best_loss: float | None
    best_epoch: int | None
    stopping_epoch: int | None
    epochs_saved: int
    total_improvement: float
    average_improvement: float


@dataclass(frozen=True)
class EarlyStoppingEvent:
    """One validation-loss observation recorded by early stopping."""

    epoch: int
    loss: float
    improvement: float | None
    counter: int
    best_loss: float
    stop_triggered: bool


class AdaptiveEarlyStopping:
    """Adaptive early stopping using validation-loss improvement.

    A client stops when ``L(t-1) - L(t) < epsilon`` for ``patience`` consecutive
    epochs, after ``min_epochs`` has been reached. If ``restore_best=True`` and a
    model is supplied to ``update``, the best LoRA adapter state is saved and can
    be restored before update generation.

    Args:
        epsilon: Minimum validation-loss improvement required per epoch.
        patience: Number of consecutive low-improvement epochs before stopping.
        min_epochs: Earliest epoch where stopping may trigger.
        max_epochs: Maximum intended local epochs, used to compute epochs saved.
        restore_best: Whether to store and restore best LoRA adapter weights.
    """

    def __init__(
        self,
        epsilon: float = 0.01,
        patience: int = 2,
        min_epochs: int = 1,
        max_epochs: int = 10,
        restore_best: bool = True,
    ) -> None:
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if patience <= 0:
            raise ValueError("patience must be greater than zero")
        if min_epochs <= 0:
            raise ValueError("min_epochs must be greater than zero")
        if max_epochs <= 0:
            raise ValueError("max_epochs must be greater than zero")
        if min_epochs > max_epochs:
            raise ValueError("min_epochs cannot exceed max_epochs")

        self.epsilon = float(epsilon)
        self.patience = int(patience)
        self.min_epochs = int(min_epochs)
        self.max_epochs = int(max_epochs)
        self.restore_best = bool(restore_best)
        self.reset()

    def update(self, validation_loss: float, model: torch.nn.Module | None = None) -> bool:
        """Record a validation loss and return whether training should stop.

        Args:
            validation_loss: Current epoch validation loss.
            model: Optional local model. When ``restore_best=True``, only LoRA
                adapter parameters from the best epoch are cloned.

        Returns:
            ``True`` if early stopping has been triggered.
        """

        loss = float(validation_loss)
        epoch = len(self.history) + 1
        previous_loss = self.history[-1].loss if self.history else None
        improvement = None if previous_loss is None else previous_loss - loss

        if improvement is None:
            self.counter = 0
        elif improvement < self.epsilon:
            self.counter += 1
        else:
            self.counter = 0

        if self.best_loss is None or loss < self.best_loss:
            self.best_loss = loss
            self.best_epoch = epoch
            if self.restore_best and model is not None:
                self.best_weights = extract_lora_state(model)

        if epoch >= self.min_epochs and self.counter >= self.patience:
            self.stop_flag = True
            self.stopping_epoch = epoch

        event = EarlyStoppingEvent(
            epoch=epoch,
            loss=loss,
            improvement=improvement,
            counter=self.counter,
            best_loss=float(self.best_loss),
            stop_triggered=self.stop_flag,
        )
        self.history.append(event)
        LOGGER.info(
            "Early stopping epoch=%d loss=%.6f improvement=%s counter=%d stop=%s",
            epoch,
            loss,
            improvement,
            self.counter,
            self.stop_flag,
        )
        return self.stop_flag

    def should_stop(self) -> bool:
        """Return whether early stopping has been triggered."""

        return self.stop_flag

    def restore_best_weights(self, model: torch.nn.Module) -> None:
        """Restore only the best LoRA adapter weights into ``model``.

        Frozen base-model parameters are never restored or modified by this
        method.
        """

        if not self.restore_best:
            return
        if not self.best_weights:
            raise ValueError("No best LoRA weights are available for restoration")

        with torch.no_grad():
            named_parameters = dict(model.named_parameters())
            for name, best_tensor in self.best_weights.items():
                if name in named_parameters and "lora_" in name:
                    named_parameters[name].copy_(best_tensor.to(named_parameters[name].device))
        LOGGER.info("Restored best LoRA weights from epoch %s", self.best_epoch)

    def reset(self) -> None:
        """Reset internal state for a fresh local-training run."""

        self.best_loss: float | None = None
        self.counter: int = 0
        self.best_epoch: int | None = None
        self.best_weights: LoRAState | None = None
        self.stop_flag: bool = False
        self.history: list[EarlyStoppingEvent] = []
        self.stopping_epoch: int | None = None

    def get_statistics(self) -> EarlyStoppingReport:
        """Return early-stopping statistics for the observed history."""

        actual_epochs = len(self.history)
        improvements = [
            event.improvement for event in self.history if event.improvement is not None
        ]
        total_improvement = (
            self.history[0].loss - self.history[-1].loss if len(self.history) >= 2 else 0.0
        )
        average_improvement = float(np.mean(improvements)) if improvements else 0.0
        epochs_saved = max(self.max_epochs - actual_epochs, 0)
        return EarlyStoppingReport(
            best_loss=self.best_loss,
            best_epoch=self.best_epoch,
            stopping_epoch=self.stopping_epoch,
            epochs_saved=epochs_saved,
            total_improvement=float(total_improvement),
            average_improvement=average_improvement,
        )

    def save_history(self, client_id: int, output_dir: str | Path = "aes_fedlora/logs/early_stopping") -> Path:
        """Save epoch-by-epoch early-stopping logs as JSON."""

        output_path = Path(output_dir) / f"client_{client_id}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "client_id": int(client_id),
            "config": {
                "epsilon": self.epsilon,
                "patience": self.patience,
                "min_epochs": self.min_epochs,
                "max_epochs": self.max_epochs,
                "restore_best": self.restore_best,
            },
            "history": [asdict(event) for event in self.history],
            "report": asdict(self.get_statistics()),
        }
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        LOGGER.info("Saved early-stopping history to %s", output_path)
        return output_path

    def plot_history(
        self,
        client_id: int,
        output_dir: str | Path = "aes_fedlora/results/early_stopping",
    ) -> Path:
        """Plot validation loss, improvement, and the early-stop point."""

        if not self.history:
            raise ValueError("Cannot plot early stopping history before any updates")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(output_path / ".matplotlib"))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [event.epoch for event in self.history]
        losses = [event.loss for event in self.history]
        improvements = [
            0.0 if event.improvement is None else event.improvement for event in self.history
        ]

        figure, loss_axis = plt.subplots(figsize=(9, 5))
        loss_axis.plot(epochs, losses, marker="o", label="Validation Loss", color="#2563EB")
        loss_axis.set_xlabel("Epoch")
        loss_axis.set_ylabel("Validation Loss")

        improvement_axis = loss_axis.twinx()
        improvement_axis.plot(
            epochs,
            improvements,
            marker="x",
            linestyle="--",
            label="Improvement",
            color="#16A34A",
        )
        improvement_axis.axhline(self.epsilon, color="#DC2626", linestyle=":", label="epsilon")
        improvement_axis.set_ylabel("Improvement")

        if self.stopping_epoch is not None:
            loss_axis.axvline(
                self.stopping_epoch,
                color="#B45309",
                linestyle="-.",
                label="Early Stop",
            )

        lines, labels = loss_axis.get_legend_handles_labels()
        extra_lines, extra_labels = improvement_axis.get_legend_handles_labels()
        loss_axis.legend(lines + extra_lines, labels + extra_labels, loc="best")
        loss_axis.set_title(f"Client {client_id} Adaptive Early Stopping")
        figure.tight_layout()

        file_path = output_path / f"client_{client_id}_early_stop.png"
        figure.savefig(file_path)
        plt.close(figure)
        LOGGER.info("Saved early-stopping plot to %s", file_path)
        return file_path


def extract_lora_state(model: torch.nn.Module) -> LoRAState:
    """Clone only LoRA parameters from a model."""

    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }


def simulate_early_stopping(
    loss_curve: Iterable[float] | None = None,
    epsilons: Iterable[float] = (0.1, 0.05, 0.01, 0.001),
    patience_values: Iterable[int] = (1, 2, 3),
    min_epochs: int = 1,
    max_epochs: int | None = None,
) -> list[dict[str, Any]]:
    """Run early-stopping simulations across epsilon and patience values."""

    losses = list(loss_curve) if loss_curve is not None else [
        1.0,
        0.82,
        0.72,
        0.68,
        0.665,
        0.659,
        0.656,
        0.655,
    ]
    effective_max_epochs = max_epochs if max_epochs is not None else len(losses)
    results: list[dict[str, Any]] = []

    for epsilon in epsilons:
        for patience in patience_values:
            stopper = AdaptiveEarlyStopping(
                epsilon=epsilon,
                patience=patience,
                min_epochs=min_epochs,
                max_epochs=effective_max_epochs,
                restore_best=False,
            )
            for loss in losses:
                if stopper.update(loss):
                    break
            report = stopper.get_statistics()
            results.append(
                {
                    "epsilon": float(epsilon),
                    "patience": int(patience),
                    "report": asdict(report),
                    "history": [asdict(event) for event in stopper.history],
                }
            )
    return results


def summarize_research_outputs(reports: Iterable[EarlyStoppingReport]) -> dict[str, float]:
    """Aggregate early-stopping reports for thesis/research outputs."""

    report_list = list(reports)
    if not report_list:
        return {
            "average_epochs_saved": 0.0,
            "average_stop_epoch": 0.0,
            "average_validation_improvement": 0.0,
        }

    stop_epochs = [
        report.stopping_epoch for report in report_list if report.stopping_epoch is not None
    ]
    return {
        "average_epochs_saved": float(np.mean([report.epochs_saved for report in report_list])),
        "average_stop_epoch": float(np.mean(stop_epochs)) if stop_epochs else 0.0,
        "average_validation_improvement": float(
            np.mean([report.average_improvement for report in report_list])
        ),
    }


def save_simulation_study(
    output_path: str | Path = "aes_fedlora/results/early_stopping/simulation_study.json",
) -> Path:
    """Generate and save the default early-stopping simulation study."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = simulate_early_stopping()
    with path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)
    LOGGER.info("Saved early-stopping simulation study to %s", path)
    return path
