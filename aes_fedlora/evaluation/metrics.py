"""Evaluation metrics for classification and instruction-tuning tasks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import logging
import math
from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Compute binary or multiclass classification metrics."""

    average: str = "macro"

    def compute(
        self,
        labels: Iterable[int],
        predictions: Iterable[int],
        probabilities: Iterable[float] | Iterable[Iterable[float]] | None = None,
    ) -> dict[str, Any]:
        """Return accuracy, precision, recall, F1, confusion matrix, and ROC-AUC."""

        y_true = list(labels)
        y_pred = list(predictions)
        if not y_true:
            raise ValueError("labels cannot be empty")
        result: dict[str, Any] = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, average=self.average, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, average=self.average, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, average=self.average, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "roc_auc": None,
        }
        if probabilities is not None:
            try:
                result["roc_auc"] = float(roc_auc_score(y_true, probabilities, multi_class="ovr"))
            except ValueError:
                result["roc_auc"] = None
        return result

    @staticmethod
    def save(metrics: dict[str, Any], output_path: str | Path = "aes_fedlora/results/metrics/classification_metrics.json") -> Path:
        """Save metrics as JSON."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True)
        LOGGER.info("Saved classification metrics to %s", path)
        return path


@dataclass(frozen=True)
class InstructionMetrics:
    """Compute lightweight text-generation metrics for Alpaca/TinyLlama outputs."""

    def compute(self, predictions: Iterable[str], references: Iterable[str]) -> dict[str, Any]:
        """Return BLEU, ROUGE-1, exact match, and average response length."""

        preds = [str(item) for item in predictions]
        refs = [str(item) for item in references]
        if len(preds) != len(refs):
            raise ValueError("predictions and references must have the same length")
        if not preds:
            raise ValueError("predictions cannot be empty")
        return {
            "bleu": float(np.mean([_sentence_bleu(pred, ref) for pred, ref in zip(preds, refs)])),
            "rouge1": float(np.mean([_rouge1(pred, ref) for pred, ref in zip(preds, refs)])),
            "exact_match": float(np.mean([pred.strip() == ref.strip() for pred, ref in zip(preds, refs)])),
            "average_response_length": float(np.mean([len(pred.split()) for pred in preds])),
        }

    @staticmethod
    def save(metrics: dict[str, Any], output_path: str | Path = "aes_fedlora/results/metrics/instruction_metrics.json") -> Path:
        """Save instruction metrics as JSON."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=True)
        return path


def _sentence_bleu(prediction: str, reference: str) -> float:
    """Compute a simple unigram/bigram BLEU-like score with brevity penalty."""

    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    unigram = _ngram_precision(pred_tokens, ref_tokens, 1)
    bigram = _ngram_precision(pred_tokens, ref_tokens, 2)
    precision = math.sqrt(max(unigram, 1e-12) * max(bigram, 1e-12))
    brevity = min(1.0, math.exp(1.0 - len(ref_tokens) / len(pred_tokens)))
    return float(brevity * precision)


def _rouge1(prediction: str, reference: str) -> float:
    """Compute ROUGE-1 F1."""

    pred_counts = Counter(prediction.lower().split())
    ref_counts = Counter(reference.lower().split())
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / max(sum(pred_counts.values()), 1)
    recall = overlap / max(sum(ref_counts.values()), 1)
    return float(2 * precision * recall / (precision + recall))


def _ngram_precision(pred_tokens: list[str], ref_tokens: list[str], n: int) -> float:
    """Compute clipped n-gram precision."""

    pred_ngrams = Counter(tuple(pred_tokens[index : index + n]) for index in range(len(pred_tokens) - n + 1))
    ref_ngrams = Counter(tuple(ref_tokens[index : index + n]) for index in range(len(ref_tokens) - n + 1))
    if not pred_ngrams:
        return 0.0
    overlap = sum((pred_ngrams & ref_ngrams).values())
    return overlap / sum(pred_ngrams.values())
