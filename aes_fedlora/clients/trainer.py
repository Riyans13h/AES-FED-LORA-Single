"""Local client fine-tuning and validation loops."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Literal
import logging
import os
import resource

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset as TorchDataset

from aes_fedlora.clients.early_stopping import AdaptiveEarlyStopping
from aes_fedlora.clients.metrics import ClientMetrics
from aes_fedlora.utils.config_loader import TrainingConfig


LOGGER = logging.getLogger(__name__)
TaskTypeName = Literal["classification", "instruction"]


@dataclass(frozen=True)
class EpochMetrics:
    """Metrics produced by one local epoch."""

    train_loss: float
    validation_loss: float | None
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    training_time: float
    epoch_time: float
    samples_per_second: float
    memory_usage_mb: float
    estimated_energy_kwh: float


@dataclass
class LocalTrainer:
    """Run local optimization for a single federated client.

    This class deliberately contains no federated-round, aggregation, server,
    or early-stopping behavior. It only optimizes the provided local model on
    local data and records local metrics.
    """

    model: torch.nn.Module
    train_dataset: TorchDataset
    training_config: TrainingConfig
    device: torch.device | str = "cpu"
    validation_dataset: TorchDataset | None = None
    task_type: TaskTypeName = "classification"
    metrics: ClientMetrics | None = None
    client_id: int | None = None

    def __post_init__(self) -> None:
        """Normalize the device and move the model to it."""

        self.device = torch.device(self.device)
        if self.device.type != "cpu" and not torch.cuda.is_available():
            LOGGER.warning("Requested device %s is unavailable; falling back to CPU", self.device)
            self.device = torch.device("cpu")
        if self.device.type == "cpu" and self.training_config.mixed_precision:
            LOGGER.info("Mixed precision is disabled for CPU execution")
        self.model.to(self.device)

    def train(self) -> list[EpochMetrics]:
        """Fine-tune the local model for ``local_epochs``."""

        trainable_parameters = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise ValueError("Local model has no trainable parameters")

        optimizer = AdamW(
            trainable_parameters,
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
        )
        batch_size = self._resolve_batch_size(len(self.train_dataset))
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self._collate_batch,
            num_workers=self._resolve_num_workers(),
            pin_memory=False,
        )
        history: list[EpochMetrics] = []
        early_stopper = self._create_early_stopper()

        for epoch in range(1, self.training_config.local_epochs + 1):
            started_at = perf_counter()
            train_loss = self._train_epoch(train_loader, optimizer)
            validation = self.validate()
            elapsed = perf_counter() - started_at
            samples_per_second = len(self.train_dataset) / elapsed if elapsed > 0 else 0.0
            energy_kwh = self._estimate_energy_kwh(elapsed)
            epoch_metrics = EpochMetrics(
                train_loss=train_loss,
                validation_loss=validation["validation_loss"],
                accuracy=validation["accuracy"],
                precision=validation["precision"],
                recall=validation["recall"],
                f1=validation["f1"],
                training_time=elapsed,
                epoch_time=elapsed,
                samples_per_second=samples_per_second,
                memory_usage_mb=self._memory_usage_mb(),
                estimated_energy_kwh=energy_kwh,
            )
            history.append(epoch_metrics)
            if self.metrics is not None:
                self.metrics.update(
                    epoch=epoch,
                    train_loss=train_loss,
                    validation_loss=epoch_metrics.validation_loss,
                    accuracy=epoch_metrics.accuracy,
                    training_time=elapsed,
                    epoch_time=epoch_metrics.epoch_time,
                    samples_per_second=epoch_metrics.samples_per_second,
                    memory_usage_mb=epoch_metrics.memory_usage_mb,
                    estimated_energy_kwh=epoch_metrics.estimated_energy_kwh,
                )
            LOGGER.info(
                "Finished local epoch %d: train_loss=%.6f val_loss=%s accuracy=%s samples/s=%.2f mem=%.1fMB energy=%.8fkWh",
                epoch,
                train_loss,
                epoch_metrics.validation_loss,
                epoch_metrics.accuracy,
                epoch_metrics.samples_per_second,
                epoch_metrics.memory_usage_mb,
                epoch_metrics.estimated_energy_kwh,
            )
            if early_stopper is not None and epoch_metrics.validation_loss is not None:
                if early_stopper.update(epoch_metrics.validation_loss, model=self.model):
                    if early_stopper.best_weights:
                        early_stopper.restore_best_weights(self.model)
                    report = early_stopper.get_statistics()
                    LOGGER.info(
                        "Adaptive early stopping triggered client=%s epoch=%d best_epoch=%s epochs_saved=%d",
                        self.client_id,
                        epoch,
                        report.best_epoch,
                        report.epochs_saved,
                    )
                    break

        if early_stopper is not None and early_stopper.history:
            if early_stopper.best_weights:
                early_stopper.restore_best_weights(self.model)
                LOGGER.info(
                    "Restored best LoRA weights before update generation client=%s best_epoch=%s",
                    self.client_id,
                    early_stopper.best_epoch,
                )
            self._persist_early_stopping(early_stopper)
        return history

    def _create_early_stopper(self) -> AdaptiveEarlyStopping | None:
        """Create an early stopper when validation can guide local training."""

        if self.validation_dataset is None:
            return None
        if self.training_config.local_epochs <= 1:
            return None
        return AdaptiveEarlyStopping(
            epsilon=self.training_config.early_stopping_epsilon,
            patience=self.training_config.early_stopping_patience,
            min_epochs=1,
            max_epochs=self.training_config.local_epochs,
            restore_best=True,
        )

    def _persist_early_stopping(self, early_stopper: AdaptiveEarlyStopping) -> None:
        """Save early-stopping JSON and plot artifacts for a client if possible."""

        if self.client_id is None:
            return
        try:
            early_stopper.save_history(client_id=self.client_id)
            early_stopper.plot_history(client_id=self.client_id)
        except Exception as exc:  # pragma: no cover - diagnostics must not fail training
            LOGGER.warning(
                "Failed to persist early-stopping artifacts for client %s: %s",
                self.client_id,
                exc,
            )

    def validate(self) -> dict[str, float | None]:
        """Run a local validation loop for classification or instruction data."""

        if self.validation_dataset is None:
            return {
                "validation_loss": None,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
            }

        validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=self._resolve_batch_size(len(self.validation_dataset)),
            shuffle=False,
            collate_fn=self._collate_batch,
            num_workers=self._resolve_num_workers(),
            pin_memory=False,
        )
        self.model.eval()
        losses: list[float] = []
        predictions: list[int] = []
        labels: list[int] = []

        with torch.no_grad():
            for batch in validation_loader:
                batch = self._move_batch_to_device(batch)
                outputs = self.model(**batch)
                loss = self._compute_loss(outputs, batch)
                if loss is not None:
                    losses.append(float(loss.detach().cpu()))
                batch_predictions, batch_labels = self._extract_predictions(outputs, batch)
                predictions.extend(batch_predictions)
                labels.extend(batch_labels)

        validation_loss = float(np.mean(losses)) if losses else None
        metric_values = self._classification_metrics(predictions, labels) if labels else {}
        return {
            "validation_loss": validation_loss,
            "accuracy": metric_values.get("accuracy"),
            "precision": metric_values.get("precision"),
            "recall": metric_values.get("recall"),
            "f1": metric_values.get("f1"),
        }

    def _train_epoch(self, train_loader: DataLoader, optimizer: AdamW) -> float:
        """Run one local training epoch."""

        self.model.train()
        losses: list[float] = []
        trainable_parameters = [
            parameter for parameter in self.model.parameters() if parameter.requires_grad
        ]
        accumulation_steps = max(1, int(self.training_config.gradient_accumulation_steps))
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(train_loader, start=1):
            batch = self._move_batch_to_device(batch)
            outputs = self.model(**batch)
            loss = self._compute_loss(outputs, batch)
            if loss is None:
                raise ValueError("Model output must provide loss or logits with labels")
            (loss / accumulation_steps).backward()
            if step % accumulation_steps == 0 or step == len(train_loader):
                clip_grad_norm_(trainable_parameters, self.training_config.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))

        return float(np.mean(losses)) if losses else 0.0

    @staticmethod
    def _compute_loss(outputs: Any, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """Return model-provided loss or compute CrossEntropyLoss from logits."""

        if getattr(outputs, "loss", None) is not None:
            return outputs.loss

        labels = batch.get("labels")
        logits = getattr(outputs, "logits", None)
        if labels is None or logits is None:
            return None

        loss_function = CrossEntropyLoss()
        if logits.ndim == 3:
            return loss_function(logits.view(-1, logits.size(-1)), labels.view(-1))
        return loss_function(logits, labels)

    def _extract_predictions(
        self,
        outputs: Any,
        batch: dict[str, torch.Tensor],
    ) -> tuple[list[int], list[int]]:
        """Extract predictions and labels from model outputs."""

        logits = outputs.logits.detach()
        labels = batch.get("labels")
        if labels is None:
            return [], []

        if self.task_type == "instruction" and logits.ndim == 3:
            predicted_tokens = logits.argmax(dim=-1).reshape(-1).detach().cpu()
            target_tokens = labels.reshape(-1).detach().cpu()
            mask = target_tokens != -100
            return predicted_tokens[mask].tolist(), target_tokens[mask].tolist()

        predicted_classes = logits.argmax(dim=-1).detach().cpu().reshape(-1)
        target_classes = labels.detach().cpu().reshape(-1)
        return predicted_classes.tolist(), target_classes.tolist()

    @staticmethod
    def _classification_metrics(
        predictions: list[int],
        labels: list[int],
    ) -> dict[str, float]:
        """Compute accuracy, macro precision, macro recall, and macro F1."""

        if not labels:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

        prediction_array = np.asarray(predictions)
        label_array = np.asarray(labels)
        accuracy = float((prediction_array == label_array).mean())
        classes = sorted(set(label_array.tolist()) | set(prediction_array.tolist()))
        precision_values: list[float] = []
        recall_values: list[float] = []
        f1_values: list[float] = []

        for class_id in classes:
            true_positive = int(((prediction_array == class_id) & (label_array == class_id)).sum())
            false_positive = int(((prediction_array == class_id) & (label_array != class_id)).sum())
            false_negative = int(((prediction_array != class_id) & (label_array == class_id)).sum())
            precision = (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive
                else 0.0
            )
            recall = (
                true_positive / (true_positive + false_negative)
                if true_positive + false_negative
                else 0.0
            )
            f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
            precision_values.append(precision)
            recall_values.append(recall)
            f1_values.append(f1)

        return {
            "accuracy": accuracy,
            "precision": float(np.mean(precision_values)),
            "recall": float(np.mean(recall_values)),
            "f1": float(np.mean(f1_values)),
        }

    @staticmethod
    def _collate_batch(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        """Collate mapping-style samples into tensor batches."""

        batch: dict[str, torch.Tensor] = {}
        for key in examples[0].keys():
            values = [example[key] for example in examples]
            if isinstance(values[0], str):
                continue
            if isinstance(values[0], torch.Tensor):
                batch[key] = torch.stack(values)
            else:
                batch[key] = torch.tensor(values)
        return batch

    def _move_batch_to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Move a tensor batch to the trainer device."""

        return {key: value.to(self.device) for key, value in batch.items()}

    def _resolve_batch_size(self, dataset_size: int) -> int:
        """Resolve a CPU-friendly batch size from config and dataset size."""

        configured = max(1, int(self.training_config.batch_size))
        if not self.training_config.dynamic_batch_size:
            return min(configured, max(dataset_size, 1))
        cpu_cap = 8 if self.device.type == "cpu" else configured
        return min(configured, cpu_cap, max(dataset_size, 1))

    def _resolve_num_workers(self) -> int:
        """Select DataLoader workers for single-machine CPU execution."""

        configured = int(self.training_config.dataloader_num_workers)
        if configured >= 0:
            return configured
        return 0 if self.device.type == "cpu" else min(2, os.cpu_count() or 1)

    def _estimate_energy_kwh(self, seconds: float) -> float:
        """Estimate CPU energy as ``CPU_Watts * seconds / 3_600_000``."""

        return float(self.training_config.cpu_power_watts * seconds / 3_600_000.0)

    @staticmethod
    def _memory_usage_mb() -> float:
        """Return current process peak resident memory in MB."""

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(usage / 1024.0)
