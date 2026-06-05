"""Tests for non-IID federated dataset partitioning."""

from __future__ import annotations

from datasets import Dataset

from aes_fedlora.data.partition import DirichletPartitioner


def _build_dataset(num_samples: int = 200) -> Dataset:
    """Create a deterministic labeled dataset for partitioning tests."""

    return Dataset.from_dict(
        {
            "id": list(range(num_samples)),
            "text": [f"sample {index}" for index in range(num_samples)],
            "label": [index % 4 for index in range(num_samples)],
        }
    )


def test_dirichlet_partitioning_creates_exactly_10_clients() -> None:
    """Partitioning should produce the requested number of clients."""

    dataset = _build_dataset()
    partitioner = DirichletPartitioner(num_clients=10, alpha=0.1, seed=7)

    client_datasets = partitioner.partition(dataset)

    assert len(client_datasets) == 10


def test_dirichlet_partitioning_has_no_sample_loss_or_duplicates() -> None:
    """Each source sample should appear in exactly one client dataset."""

    dataset = _build_dataset()
    partitioner = DirichletPartitioner(num_clients=10, alpha=0.1, seed=7)

    client_datasets = partitioner.partition(dataset)
    assigned_ids = [
        sample_id
        for client_dataset in client_datasets.values()
        for sample_id in client_dataset["id"]
    ]

    assert len(assigned_ids) == len(dataset)
    assert len(set(assigned_ids)) == len(dataset)
    assert set(assigned_ids) == set(dataset["id"])


def test_dirichlet_partitioning_creates_non_iid_distribution() -> None:
    """At least two clients should have different class distributions."""

    dataset = _build_dataset()
    partitioner = DirichletPartitioner(num_clients=10, alpha=0.1, seed=7)

    client_datasets = partitioner.partition(dataset)
    distributions = {
        client_id: tuple(client_dataset["label"].count(label) for label in range(4))
        for client_id, client_dataset in client_datasets.items()
    }

    assert len(set(distributions.values())) > 1
