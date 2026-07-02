"""Dataset loading utilities for AES-FedLoRA.

This module owns only dataset acquisition. It loads supported Hugging Face
datasets, stores them in a local cache directory, and normalizes the returned
splits to a ``DatasetDict`` containing ``train``, ``validation``, and ``test``
where the source dataset makes that possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final
import logging

from datasets import Dataset, DatasetDict, load_dataset


LOGGER = logging.getLogger(__name__)


SUPPORTED_DATASETS: Final[set[str]] = {"imdb", "ag_news", "agnews", "emotion", "alpaca"}


@dataclass(frozen=True)
class DatasetLoader:
    """Load supported datasets from Hugging Face with local caching.

    Args:
        cache_dir: Directory used by Hugging Face Datasets for cache storage.
        validation_size: Fraction of the training split used to synthesize a
            validation split when a dataset does not provide one.
        seed: Random seed used for deterministic split creation.
    """

    cache_dir: str | Path = "aes_fedlora/.cache/datasets"
    validation_size: float = 0.1
    seed: int = 42
    dataset_fraction: float = 1.0

    def load_imdb(self) -> DatasetDict:
        """Load the IMDB sentiment classification dataset.

        IMDB provides ``train`` and ``test`` splits. This method creates a
        deterministic validation split from the original training data.
        """

        LOGGER.info("Loading IMDB dataset")
        dataset = load_dataset("stanfordnlp/imdb", cache_dir=str(self.cache_dir))
        return self._ensure_splits(dataset)

    def load_agnews(self) -> DatasetDict:
        """Load the AG News topic classification dataset."""

        LOGGER.info("Loading AG News dataset")
        try:
            dataset = load_dataset("fancyzhx/ag_news", cache_dir=str(self.cache_dir))
        except Exception as exc:
            LOGGER.warning(
                "Failed to load canonical AG News repository; falling back to short alias: %s",
                exc,
            )
            dataset = load_dataset("ag_news", cache_dir=str(self.cache_dir))
        return self._ensure_splits(dataset)

    def load_emotion(self) -> DatasetDict:
        """Load the Emotion classification dataset."""

        LOGGER.info("Loading Emotion dataset")
        dataset = load_dataset("emotion", cache_dir=str(self.cache_dir))
        return self._ensure_splits(dataset)

    def load_alpaca(self) -> DatasetDict:
        """Load the Alpaca instruction-following dataset.

        The commonly used Alpaca dataset exposes a single training split. This
        method creates deterministic validation and test splits from it.
        """

        LOGGER.info("Loading Alpaca instruction dataset")
        dataset = load_dataset("tatsu-lab/alpaca", cache_dir=str(self.cache_dir))
        return self._ensure_splits(dataset, create_test=True)

    def load_dataset_by_name(self, name: str) -> DatasetDict:
        """Load a supported dataset by name.

        Args:
            name: One of ``imdb``, ``ag_news``, ``agnews``, ``emotion``, or
                ``alpaca``. Matching is case-insensitive.

        Returns:
            A Hugging Face ``DatasetDict`` with normalized splits.

        Raises:
            ValueError: If the dataset name is unsupported.
        """

        normalized_name = name.strip().lower()
        if normalized_name == "imdb":
            return self.load_imdb()
        if normalized_name in {"ag_news", "agnews"}:
            return self.load_agnews()
        if normalized_name == "emotion":
            return self.load_emotion()
        if normalized_name == "alpaca":
            return self.load_alpaca()

        raise ValueError(
            f"Unsupported dataset '{name}'. Supported datasets: {sorted(SUPPORTED_DATASETS)}"
        )

    def _ensure_splits(self, dataset: DatasetDict, create_test: bool = False) -> DatasetDict:
        """Return train, validation, and test splits where possible."""

        if "train" not in dataset:
            raise ValueError("Loaded dataset must contain a train split")

        normalized = DatasetDict(dataset)

        if "validation" not in normalized:
            LOGGER.info("Creating validation split from train split")
            split = normalized["train"].train_test_split(
                test_size=self.validation_size,
                seed=self.seed,
                shuffle=True,
            )
            normalized["train"] = split["train"]
            normalized["validation"] = split["test"]

        if create_test and "test" not in normalized:
            LOGGER.info("Creating test split from train split")
            split = normalized["train"].train_test_split(
                test_size=self.validation_size,
                seed=self.seed,
                shuffle=True,
            )
            normalized["train"] = split["train"]
            normalized["test"] = split["test"]

        if "test" not in normalized:
            LOGGER.warning("Dataset does not provide a test split")

        return self._subsample_splits(normalized)

    def _subsample_splits(self, dataset: DatasetDict) -> DatasetDict:
        """Apply deterministic memory-efficient split subsampling."""

        if self.dataset_fraction <= 0 or self.dataset_fraction > 1:
            raise ValueError("dataset_fraction must be in the interval (0, 1]")
        if self.dataset_fraction == 1.0:
            return dataset

        sampled = DatasetDict()
        for split_name, split in dataset.items():
            sample_size = max(1, int(len(split) * self.dataset_fraction))
            sampled[split_name] = split.shuffle(seed=self.seed).select(range(sample_size))
            LOGGER.info(
                "Subsampled %s split from %d to %d rows",
                split_name,
                len(split),
                sample_size,
            )
        return sampled


def example_usage() -> None:
    """Show how to load a dataset without starting any training workflow."""

    loader = DatasetLoader()
    dataset = loader.load_dataset_by_name("imdb")
    LOGGER.info("Loaded splits: %s", list(dataset.keys()))
