"""Federated non-IID dataset partitioning and partition diagnostics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import logging
import os

from datasets import Dataset
import numpy as np
import pandas as pd


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DirichletPartitioner:
    """Create non-IID client datasets using class-wise Dirichlet sampling.

    Args:
        num_clients: Number of federated clients to create.
        alpha: Dirichlet concentration. Smaller values produce stronger
            non-IID label skew.
        min_samples_per_client: Minimum number of samples expected in each
            client dataset when the source dataset is large enough.
        label_column: Dataset column containing class labels.
        seed: Random seed for deterministic partitioning.
        max_retries: Number of attempts to satisfy the minimum sample constraint.
    """

    num_clients: int
    alpha: float = 0.5
    min_samples_per_client: int = 1
    label_column: str = "label"
    seed: int = 42
    max_retries: int = 100

    def partition(self, dataset: Dataset) -> dict[int, Dataset]:
        """Partition a labeled dataset into non-IID client datasets.

        Args:
            dataset: Hugging Face dataset with a label column.

        Returns:
            Mapping from integer client id to selected client dataset.

        Raises:
            ValueError: If inputs are invalid or partitioning cannot satisfy the
                minimum sample constraint.
        """

        self._validate_inputs(dataset)

        labels = np.asarray(dataset[self.label_column])
        rng = np.random.default_rng(self.seed)
        LOGGER.info(
            "Partitioning %d samples across %d clients with alpha=%s",
            len(dataset),
            self.num_clients,
            self.alpha,
        )

        for attempt in range(1, self.max_retries + 1):
            client_indices = self._sample_client_indices(labels, rng)
            if self._meets_minimum_samples(client_indices, len(dataset)):
                LOGGER.info("Created Dirichlet partition on attempt %d", attempt)
                return {
                    client_id: dataset.select(sorted(indices))
                    for client_id, indices in client_indices.items()
                }

        raise ValueError(
            "Unable to create a partition satisfying min_samples_per_client="
            f"{self.min_samples_per_client} after {self.max_retries} attempts"
        )

    def _sample_client_indices(
        self,
        labels: np.ndarray[Any, Any],
        rng: np.random.Generator,
    ) -> dict[int, list[int]]:
        """Sample client indices class by class using a Dirichlet prior."""

        client_indices: dict[int, list[int]] = {client_id: [] for client_id in range(self.num_clients)}
        unique_labels = np.unique(labels)

        for label in unique_labels:
            class_indices = np.flatnonzero(labels == label)
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.repeat(self.alpha, self.num_clients))
            split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            allocations = np.split(class_indices, split_points)

            for client_id, allocation in enumerate(allocations):
                client_indices[client_id].extend(int(index) for index in allocation)

        for indices in client_indices.values():
            rng.shuffle(indices)

        return client_indices

    def _meets_minimum_samples(self, client_indices: dict[int, list[int]], total_samples: int) -> bool:
        """Check whether the sampled partition satisfies the minimum size."""

        if total_samples < self.num_clients * self.min_samples_per_client:
            return all(len(indices) >= 0 for indices in client_indices.values())
        return all(len(indices) >= self.min_samples_per_client for indices in client_indices.values())

    def _validate_inputs(self, dataset: Dataset) -> None:
        """Validate partitioning inputs before sampling."""

        if self.num_clients <= 0:
            raise ValueError("num_clients must be greater than zero")
        if self.alpha <= 0:
            raise ValueError("alpha must be greater than zero")
        if self.min_samples_per_client < 0:
            raise ValueError("min_samples_per_client cannot be negative")
        if self.label_column not in dataset.column_names:
            raise ValueError(f"Dataset must contain label column '{self.label_column}'")
        if len(dataset) == 0:
            raise ValueError("Cannot partition an empty dataset")


@dataclass(frozen=True)
class PartitionStatistics:
    """Generate JSON statistics and plots for federated partitions.

    Args:
        output_dir: Directory where statistics and visualizations are saved.
        label_column: Dataset column containing class labels.
    """

    output_dir: str | Path = "aes_fedlora/results"
    label_column: str = "label"

    def generate(self, client_datasets: dict[int, Dataset]) -> dict[str, Any]:
        """Generate partition statistics as a JSON-serializable dictionary."""

        if not client_datasets:
            raise ValueError("client_datasets cannot be empty")

        label_distribution = self._label_distribution(client_datasets)
        sample_counts = {
            str(client_id): len(dataset)
            for client_id, dataset in sorted(client_datasets.items())
        }
        imbalance_score = self._imbalance_score(sample_counts)

        return {
            "num_clients": len(client_datasets),
            "total_samples": int(sum(sample_counts.values())),
            "client_sample_counts": sample_counts,
            "class_distribution": label_distribution,
            "imbalance_score": imbalance_score,
        }

    def save(self, client_datasets: dict[int, Dataset], filename: str = "partition_stats.json") -> Path:
        """Save partition statistics to JSON."""

        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stats = self.generate(client_datasets)
        output_path = output_dir / filename
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2, sort_keys=True)
        LOGGER.info("Saved partition statistics to %s", output_path)
        return output_path

    def save_plots(self, client_datasets: dict[int, Dataset]) -> list[Path]:
        """Save client-size, label-distribution, and imbalance heatmap plots."""

        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        distribution_frame = self._distribution_frame(client_datasets)
        sample_counts = distribution_frame.sum(axis=1)
        saved_paths: list[Path] = []

        size_path = output_dir / "client_dataset_size.png"
        figure, axis = plt.subplots(figsize=(10, 5))
        sample_counts.plot(kind="bar", ax=axis, color="#3B82F6")
        axis.set_title("Client Dataset Size")
        axis.set_xlabel("Client ID")
        axis.set_ylabel("Samples")
        figure.tight_layout()
        figure.savefig(size_path)
        plt.close(figure)
        saved_paths.append(size_path)

        label_path = output_dir / "label_distribution.png"
        figure, axis = plt.subplots(figsize=(10, 5))
        distribution_frame.plot(kind="bar", stacked=True, ax=axis)
        axis.set_title("Client Label Distribution")
        axis.set_xlabel("Client ID")
        axis.set_ylabel("Samples")
        figure.tight_layout()
        figure.savefig(label_path)
        plt.close(figure)
        saved_paths.append(label_path)

        heatmap_path = output_dir / "class_imbalance_heatmap.png"
        figure, axis = plt.subplots(figsize=(10, 5))
        image = axis.imshow(distribution_frame.to_numpy(), aspect="auto", cmap="viridis")
        axis.set_title("Class Imbalance Heatmap")
        axis.set_xlabel("Label")
        axis.set_ylabel("Client ID")
        axis.set_xticks(range(len(distribution_frame.columns)))
        axis.set_xticklabels(distribution_frame.columns)
        axis.set_yticks(range(len(distribution_frame.index)))
        axis.set_yticklabels(distribution_frame.index)
        figure.colorbar(image, ax=axis, label="Samples")
        figure.tight_layout()
        figure.savefig(heatmap_path)
        plt.close(figure)
        saved_paths.append(heatmap_path)

        LOGGER.info("Saved partition plots to %s", output_dir)
        return saved_paths

    def _label_distribution(self, client_datasets: dict[int, Dataset]) -> dict[str, dict[str, int]]:
        """Return label counts for each client."""

        distribution: dict[str, dict[str, int]] = {}
        for client_id, dataset in sorted(client_datasets.items()):
            labels = dataset[self.label_column] if self.label_column in dataset.column_names else []
            counts = Counter(int(label) for label in labels)
            distribution[str(client_id)] = {
                str(label): int(count)
                for label, count in sorted(counts.items())
            }
        return distribution

    def _distribution_frame(self, client_datasets: dict[int, Dataset]) -> pd.DataFrame:
        """Build a client-by-label count matrix."""

        distribution = self._label_distribution(client_datasets)
        frame = pd.DataFrame.from_dict(distribution, orient="index").fillna(0).astype(int)
        frame.index.name = "client_id"
        return frame.sort_index(axis=0).sort_index(axis=1)

    @staticmethod
    def _imbalance_score(sample_counts: dict[str, int]) -> float:
        """Compute coefficient of variation of client sample counts."""

        counts = np.asarray(list(sample_counts.values()), dtype=float)
        mean = float(counts.mean())
        if mean == 0:
            return 0.0
        return float(counts.std(ddof=0) / mean)


def example_usage(dataset: Dataset) -> dict[int, Dataset]:
    """Show how to create and inspect a federated partition."""

    partitioner = DirichletPartitioner(num_clients=10, alpha=0.5, seed=42)
    client_datasets = partitioner.partition(dataset)
    statistics = PartitionStatistics()
    statistics.save(client_datasets)
    statistics.save_plots(client_datasets)
    return client_datasets
