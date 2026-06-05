"""Checkpoint-backed model evaluation utilities for AES-FedLoRA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
import logging

import torch
from torch.utils.data import DataLoader

from aes_fedlora.evaluation.metrics import ClassificationMetrics, InstructionMetrics


LOGGER = logging.getLogger(__name__)


@dataclass
class ModelEvaluator:
    """Load checkpoints and run task-specific model evaluation.

    The evaluator does not train, aggregate, display dashboards, or mutate any
    server state. It only restores model weights, runs prediction, and computes
    metrics for classification or instruction-following outputs.
    """

    model: torch.nn.Module | None = None
    tokenizer: Any | None = None
    device: str | torch.device = "cpu"
    task_type: str = "classification"

    def __post_init__(self) -> None:
        """Normalize device and move the model when provided."""

        self.device = torch.device(self.device)
        if self.model is not None:
            self.model.to(self.device)

    def load_model(self, checkpoint_path: str | Path, model: torch.nn.Module | None = None) -> dict[str, Any]:
        """Load ``best_model.pt`` or ``checkpoint_round_X.pt`` into a model."""

        checkpoint = torch.load(Path(checkpoint_path), map_location="cpu")
        target_model = model or self.model
        if target_model is not None:
            state = checkpoint.get("global_model", checkpoint)
            target_model.load_state_dict(state, strict=False)
            target_model.to(self.device)
            self.model = target_model
        LOGGER.info("Loaded evaluation checkpoint from %s", checkpoint_path)
        return checkpoint

    def predict(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Run prediction for one tensor batch and return logits."""

        if self.model is None:
            raise ValueError("No model is available for prediction")
        self.model.eval()
        batch_on_device = {
            key: value.to(self.device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor) and key != "labels"
        }
        with torch.no_grad():
            outputs = self.model(**batch_on_device)
        return outputs.logits.detach().cpu()

    def batch_predict(self, dataloader: DataLoader) -> tuple[list[int], list[int], list[float]]:
        """Predict labels for a dataloader and return predictions, labels, losses."""

        if self.model is None:
            raise ValueError("No model is available for evaluation")
        predictions: list[int] = []
        labels: list[int] = []
        losses: list[float] = []
        self.model.eval()
        with torch.no_grad():
            for batch in dataloader:
                batch = self._move_batch(batch)
                outputs = self.model(**batch)
                if getattr(outputs, "loss", None) is not None:
                    losses.append(float(outputs.loss.detach().cpu()))
                logits = outputs.logits.detach().cpu()
                predictions.extend(logits.argmax(dim=-1).reshape(-1).tolist())
                if "labels" in batch:
                    labels.extend(batch["labels"].detach().cpu().reshape(-1).tolist())
        return predictions, labels, losses

    def evaluate(self, dataset: Any, batch_size: int = 16) -> dict[str, Any]:
        """Run evaluation on a dataset or dataloader."""

        if isinstance(dataset, DataLoader):
            dataloader = dataset
        else:
            dataloader = DataLoader(dataset, batch_size=batch_size, collate_fn=self._collate_batch)

        if self.task_type == "instruction":
            predictions, references = self._collect_text_predictions(dataloader)
            return InstructionMetrics().compute(predictions, references)

        predictions, labels, losses = self.batch_predict(dataloader)
        result = ClassificationMetrics().compute(labels, predictions)
        result["loss"] = sum(losses) / len(losses) if losses else None
        return result

    def _collect_text_predictions(self, dataloader: DataLoader) -> tuple[list[str], list[str]]:
        """Collect generated text predictions for instruction metrics."""

        predictions: list[str] = []
        references: list[str] = []
        for batch in dataloader:
            references.extend([str(item) for item in batch.get("references", batch.get("labels", []))])
            if "predictions" in batch:
                predictions.extend([str(item) for item in batch["predictions"]])
        return predictions, references

    def _move_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Move tensor values in a batch to the evaluator device."""

        return {
            key: value.to(self.device)
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }

    @staticmethod
    def _collate_batch(examples: list[dict[str, Any]]) -> dict[str, Any]:
        """Collate mapping-style examples into tensors when possible."""

        batch: dict[str, Any] = {}
        for key in examples[0]:
            values = [example[key] for example in examples]
            if isinstance(values[0], torch.Tensor):
                batch[key] = torch.stack(values)
            elif isinstance(values[0], (int, float, list)):
                batch[key] = torch.tensor(values)
            else:
                batch[key] = values
        return batch
