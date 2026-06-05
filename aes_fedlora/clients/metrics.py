"""Client-side metric tracking, persistence, and visualization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
import json
import logging
import os


LOGGER = logging.getLogger(__name__)


@dataclass
class ClientMetrics:
    """Track metrics produced by a single federated client.

    Attributes:
        client_id: Integer federated client identifier.
        loss_history: Training loss values recorded after local epochs.
        validation_loss_history: Validation loss values recorded after epochs.
        accuracy_history: Validation accuracy values recorded after epochs.
        epoch_history: Local epoch indices.
        training_time: Total local training time in seconds.
        best_validation_loss: Lowest validation loss observed by this client.
    """

    client_id: int
    loss_history: list[float] = field(default_factory=list)
    validation_loss_history: list[float] = field(default_factory=list)
    accuracy_history: list[float] = field(default_factory=list)
    epoch_history: list[int] = field(default_factory=list)
    epoch_time_history: list[float] = field(default_factory=list)
    samples_per_second_history: list[float] = field(default_factory=list)
    memory_usage_mb_history: list[float] = field(default_factory=list)
    estimated_energy_kwh_history: list[float] = field(default_factory=list)
    training_time: float = 0.0
    best_validation_loss: float | None = None

    def update(
        self,
        epoch: int,
        train_loss: float,
        validation_loss: float | None,
        accuracy: float | None,
        training_time: float,
        epoch_time: float | None = None,
        samples_per_second: float | None = None,
        memory_usage_mb: float | None = None,
        estimated_energy_kwh: float | None = None,
    ) -> None:
        """Append one epoch of local metrics."""

        self.epoch_history.append(int(epoch))
        self.loss_history.append(float(train_loss))
        if validation_loss is not None:
            validation_loss = float(validation_loss)
            self.validation_loss_history.append(validation_loss)
            if self.best_validation_loss is None or validation_loss < self.best_validation_loss:
                self.best_validation_loss = validation_loss
        if accuracy is not None:
            self.accuracy_history.append(float(accuracy))
        self.training_time += float(training_time)
        self.epoch_time_history.append(float(epoch_time if epoch_time is not None else training_time))
        if samples_per_second is not None:
            self.samples_per_second_history.append(float(samples_per_second))
        if memory_usage_mb is not None:
            self.memory_usage_mb_history.append(float(memory_usage_mb))
        if estimated_energy_kwh is not None:
            self.estimated_energy_kwh_history.append(float(estimated_energy_kwh))

    def latest(self) -> dict[str, float | int | None]:
        """Return the latest scalar metrics as a plain dictionary."""

        return {
            "client_id": self.client_id,
            "train_loss": self.loss_history[-1] if self.loss_history else None,
            "validation_loss": (
                self.validation_loss_history[-1] if self.validation_loss_history else None
            ),
            "accuracy": self.accuracy_history[-1] if self.accuracy_history else None,
            "epochs": self.epoch_history[-1] if self.epoch_history else 0,
            "training_time": self.training_time,
            "best_validation_loss": self.best_validation_loss,
            "samples_per_second": (
                self.samples_per_second_history[-1] if self.samples_per_second_history else None
            ),
            "memory_usage_mb": (
                self.memory_usage_mb_history[-1] if self.memory_usage_mb_history else None
            ),
            "estimated_energy_kwh": (
                self.estimated_energy_kwh_history[-1] if self.estimated_energy_kwh_history else None
            ),
        }

    def save_json(self, output_dir: str | Path = "aes_fedlora/logs") -> Path:
        """Save metrics to ``logs/client_{id}.json`` by default."""

        output_path = Path(output_dir) / f"client_{self.client_id}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, sort_keys=True)
        LOGGER.info("Saved client metrics to %s", output_path)
        return output_path

    def plot_metrics(self, output_dir: str | Path = "aes_fedlora/results/client_metrics") -> list[Path]:
        """Generate loss, accuracy, and training-time plots for this client."""

        output_path = Path(output_dir) / f"client_{self.client_id}"
        output_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(output_path / ".matplotlib"))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        saved_paths: list[Path] = []

        loss_path = output_path / "loss_curve.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(self.epoch_history, self.loss_history, marker="o", label="train_loss")
        if self.validation_loss_history:
            axis.plot(
                self.epoch_history[: len(self.validation_loss_history)],
                self.validation_loss_history,
                marker="o",
                label="validation_loss",
            )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Loss")
        axis.set_title(f"Client {self.client_id} Loss")
        axis.legend()
        figure.tight_layout()
        figure.savefig(loss_path)
        plt.close(figure)
        saved_paths.append(loss_path)

        accuracy_path = output_path / "accuracy_curve.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(
            self.epoch_history[: len(self.accuracy_history)],
            self.accuracy_history,
            marker="o",
            color="#16A34A",
        )
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Accuracy")
        axis.set_title(f"Client {self.client_id} Accuracy")
        figure.tight_layout()
        figure.savefig(accuracy_path)
        plt.close(figure)
        saved_paths.append(accuracy_path)

        time_path = output_path / "training_time.png"
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.bar([str(self.client_id)], [self.training_time], color="#2563EB")
        axis.set_xlabel("Client")
        axis.set_ylabel("Seconds")
        axis.set_title(f"Client {self.client_id} Training Time")
        figure.tight_layout()
        figure.savefig(time_path)
        plt.close(figure)
        saved_paths.append(time_path)

        LOGGER.info("Saved client metric plots under %s", output_path)
        return saved_paths

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metric state."""

        return asdict(self)
