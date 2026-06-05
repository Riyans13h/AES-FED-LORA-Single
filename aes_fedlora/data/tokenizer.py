"""Tokenizer construction and encoding utilities for AES-FedLoRA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence
import logging

from datasets import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from aes_fedlora.utils.config_loader import ModelConfig


LOGGER = logging.getLogger(__name__)


@dataclass
class TextTokenizer:
    """Load and apply a Hugging Face tokenizer.

    Args:
        model_config: Model configuration containing ``model_name`` and
            ``max_sequence_length``.
        tokenizer: Optional preconstructed tokenizer, useful for tests.
    """

    model_config: ModelConfig
    tokenizer: PreTrainedTokenizerBase | None = None

    def __post_init__(self) -> None:
        """Instantiate the configured tokenizer when one is not supplied."""

        if self.tokenizer is None:
            LOGGER.info("Loading tokenizer for %s", self.model_config.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_config.model_name,
                use_fast=True,
            )

        if self.tokenizer.pad_token is None:
            LOGGER.info("Tokenizer has no pad token; using EOS token as padding")
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def tokenize_classification(self, examples: Mapping[str, Any]) -> dict[str, Any]:
        """Tokenize classification examples and preserve labels.

        Args:
            examples: A single example or batched mapping containing ``text`` and
                either ``labels`` or ``label``.

        Returns:
            Tokenized fields suitable for PyTorch formatting.
        """

        texts = examples["text"]
        tokenized = self._tokenize_text(texts)
        labels = examples.get("labels", examples.get("label"))
        if labels is not None:
            tokenized["labels"] = labels
        return tokenized

    def tokenize_instruction(self, examples: Mapping[str, Any]) -> dict[str, Any]:
        """Tokenize instruction prompts for causal language modeling.

        Args:
            examples: A single example or batched mapping containing ``text``.

        Returns:
            Tokenized fields with ``labels`` mirroring ``input_ids``.
        """

        tokenized = self._tokenize_text(examples["text"])
        input_ids = tokenized["input_ids"]
        if input_ids and isinstance(input_ids[0], list):
            tokenized["labels"] = [ids.copy() for ids in input_ids]
        else:
            tokenized["labels"] = input_ids.copy()
        return tokenized

    def batch_tokenize(
        self,
        dataset: Dataset,
        task_type: str = "classification",
        remove_columns: Sequence[str] | None = None,
    ) -> Dataset:
        """Tokenize an entire Hugging Face dataset and set PyTorch format.

        Args:
            dataset: Dataset to tokenize.
            task_type: Either ``classification`` or ``instruction``.
            remove_columns: Optional raw columns to remove after tokenization.

        Returns:
            A tokenized dataset formatted for PyTorch consumers.
        """

        if task_type not in {"classification", "instruction"}:
            raise ValueError("task_type must be either 'classification' or 'instruction'")

        tokenize_fn = (
            self.tokenize_classification
            if task_type == "classification"
            else self.tokenize_instruction
        )
        columns_to_remove = list(remove_columns) if remove_columns is not None else list(dataset.column_names)
        tokenized = dataset.map(
            tokenize_fn,
            batched=True,
            remove_columns=columns_to_remove,
            desc=f"Tokenizing {task_type} dataset",
        )
        tokenized.set_format(type="torch")
        return tokenized

    def _tokenize_text(self, texts: str | Sequence[str]) -> dict[str, Any]:
        """Apply configured padding, truncation, and max-length settings."""

        assert self.tokenizer is not None
        return self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.model_config.max_sequence_length,
        )
