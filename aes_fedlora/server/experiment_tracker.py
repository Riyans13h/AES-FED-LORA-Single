"""Experiment tracking, metric history, metadata, and comparison utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping
import csv
import json
import logging
import os
import platform

import pandas as pd
import torch


LOGGER = logging.getLogger(__name__)


@dataclass
class ExperimentTracker:
    """Track AES-FedLoRA experiment metadata, metrics, and results."""

    output_dir: str | Path = "aes_fedlora/results/experiments"
    experiment_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    metrics_history: list[dict[str, Any]] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)
    started_at: str | None = None
    ended_at: str | None = None

    def __post_init__(self) -> None:
        """Create the experiment output directory."""

        self.output_dir = Path(self.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def start_experiment(
        self,
        config: Any,
        experiment_id: str | None = None,
        aggregation_mode: str | None = None,
        svd_mode: str | None = None,
        random_seeds: Mapping[str, Any] | None = None,
    ) -> str:
        """Start an experiment and capture reproducibility metadata."""

        self.experiment_id = experiment_id or self._next_experiment_id()
        self.started_at = _now()
        self.metadata = create_experiment_metadata(
            config=config,
            aggregation_mode=aggregation_mode,
            svd_mode=svd_mode,
            random_seeds=random_seeds,
        )
        self.hyperparameters = self.metadata.get("hyperparameters", {})
        self.metrics_history = []
        self.results = {}
        self.ended_at = None
        metrics_path = self.output_dir / "metrics_history.csv"
        metrics_path.unlink(missing_ok=True)
        self.save_metadata()
        LOGGER.info("Started experiment %s", self.experiment_id)
        return self.experiment_id

    def log_metric(self, name: str, value: float, round_number: int | None = None) -> None:
        """Log a single scalar metric."""

        row = {"metric": name, "value": float(value), "timestamp": _now()}
        if round_number is not None:
            row["round"] = int(round_number)
        self.results.setdefault("metrics", []).append(row)

    def log_round(self, round_number: int, metrics: Mapping[str, Any]) -> None:
        """Record per-round metrics in memory and ``metrics_history.csv``.

        A round is a logical training step, so repeated calls for the same
        round replace the previous row. This keeps plots and exported tables
        tied to one actual measurement per round when a run is resumed or a
        reporting hook is retried.
        """

        row = {
            "round": int(round_number),
            "loss": metrics.get("loss"),
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1": metrics.get("f1"),
            "communication": metrics.get("communication"),
            "energy": metrics.get("energy"),
            "staleness": metrics.get("staleness"),
            "training_time": metrics.get("training_time"),
            "stale_updates": metrics.get("stale_updates"),
            "delayed_updates_queued": metrics.get("delayed_updates_queued"),
        }
        self.metrics_history = [
            existing
            for existing in self.metrics_history
            if int(existing.get("round", -1)) != int(round_number)
        ]
        self.metrics_history.append(row)
        self.metrics_history.sort(key=lambda item: int(item.get("round", 0)))
        self._write_metrics_history()

    def end_experiment(self, results: Mapping[str, Any] | None = None) -> Path:
        """End an experiment and export its JSON results."""

        self.ended_at = _now()
        if results:
            self.results.update(dict(results))
        return self.export_results()

    def export_results(self) -> Path:
        """Export experiment metadata, metrics, and results to JSON."""

        if self.experiment_id is None:
            raise ValueError("Experiment has not been started")
        payload = {
            "experiment_id": self.experiment_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "metadata": self.metadata,
            "hyperparameters": self.hyperparameters,
            "metrics_history": self.metrics_history,
            "results": self.results,
        }
        output_path = self.output_dir / f"{self.experiment_id}.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(_json_ready(payload), handle, indent=2, sort_keys=True)
        LOGGER.info("Exported experiment results to %s", output_path)
        return output_path

    def save_metadata(self) -> Path:
        """Save reproducibility metadata as ``experiment_metadata.json``."""

        output_path = self.output_dir / "experiment_metadata.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(_json_ready(self.metadata), handle, indent=2, sort_keys=True)
        return output_path

    def generate_plots(self, output_dir: str | Path = "aes_fedlora/results/plots") -> list[Path]:
        """Generate loss, accuracy, F1, energy, and communication plots."""

        if not self.metrics_history:
            raise ValueError("No metrics history available for plotting")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", str(output_path / ".matplotlib"))

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        frame = pd.DataFrame(self.metrics_history)
        saved: list[Path] = []
        for column, title in [
            ("loss", "Loss History"),
            ("accuracy", "Accuracy History"),
            ("f1", "F1 History"),
            ("energy", "Energy History"),
            ("communication", "Communication History"),
        ]:
            if column not in frame:
                continue
            plot_path = output_path / f"{column}_history.png"
            figure, axis = plt.subplots(figsize=(8, 4))
            axis.plot(frame["round"], frame[column], marker="o")
            axis.set_title(title)
            axis.set_xlabel("Round")
            axis.set_ylabel(column)
            figure.tight_layout()
            figure.savefig(plot_path)
            plt.close(figure)
            saved.append(plot_path)
        LOGGER.info("Saved experiment plots to %s", output_path)
        return saved

    def _write_metrics_history(self) -> Path:
        """Write the current per-round metrics history to CSV."""

        output_path = self.output_dir / "metrics_history.csv"
        if not self.metrics_history:
            output_path.unlink(missing_ok=True)
            return output_path

        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.metrics_history[0].keys()))
            writer.writeheader()
            writer.writerows(self.metrics_history)
        return output_path

    def _next_experiment_id(self) -> str:
        """Generate a stable sequential experiment id."""

        existing = sorted(self.output_dir.glob("experiment_*.json"))
        return f"experiment_{len(existing) + 1:03d}"


def create_experiment_metadata(
    config: Any,
    aggregation_mode: str | None = None,
    svd_mode: str | None = None,
    random_seeds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create reproducibility metadata and hyperparameter snapshot."""

    config_snapshot = _json_ready(config)
    hyperparameters = _extract_hyperparameters(config, aggregation_mode, svd_mode)
    return {
        "timestamp": _now(),
        "dataset": hyperparameters.get("dataset"),
        "model": hyperparameters.get("model"),
        "hyperparameters": hyperparameters,
        "config_snapshot": config_snapshot,
        "random_seeds": dict(random_seeds or {"python": None, "numpy": None, "torch": torch.initial_seed()}),
        "library_versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "pandas": pd.__version__,
        },
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
        },
    }


def compare_experiments(
    experiment_files: Iterable[str | Path],
    output_path: str | Path = "aes_fedlora/results/experiments/comparison.csv",
) -> Path:
    """Compare FedAvg, FedProx, FedAsync, and AES-FedLoRA experiment exports."""

    rows: list[dict[str, Any]] = []
    for file_path in experiment_files:
        path = Path(file_path)
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        history = payload.get("metrics_history", [])
        final_metrics = history[-1] if history else {}
        metadata = payload.get("metadata", {})
        hyperparameters = payload.get("hyperparameters", metadata.get("hyperparameters", {}))
        rows.append(
            {
                "experiment_id": payload.get("experiment_id", path.stem),
                "method": payload.get("results", {}).get(
                    "method",
                    hyperparameters.get("aggregation_mode", "unknown"),
                ),
                "loss": final_metrics.get("loss"),
                "accuracy": final_metrics.get("accuracy"),
                "f1": final_metrics.get("f1"),
                "energy": final_metrics.get("energy"),
                "communication": final_metrics.get("communication"),
                "training_time": final_metrics.get("training_time"),
            }
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    LOGGER.info("Saved experiment comparison to %s", output)
    return output


def _extract_hyperparameters(
    config: Any,
    aggregation_mode: str | None,
    svd_mode: str | None,
) -> dict[str, Any]:
    """Extract required experiment metadata fields from typed config."""

    return {
        "dataset": getattr(getattr(config, "model", None), "dataset_name", None),
        "model": getattr(getattr(config, "model", None), "model_name", None),
        "lora_rank": getattr(getattr(config, "lora", None), "lora_rank", None),
        "num_clients": getattr(getattr(config, "federated", None), "num_clients", None),
        "buffer_size": getattr(getattr(config, "federated", None), "buffer_size", None),
        "learning_rate": getattr(getattr(config, "training", None), "learning_rate", None),
        "rounds": getattr(getattr(config, "federated", None), "global_rounds", None),
        "early_stopping_epsilon": getattr(
            getattr(config, "training", None),
            "early_stopping_epsilon",
            None,
        ),
        "early_stopping_patience": getattr(
            getattr(config, "training", None),
            "early_stopping_patience",
            None,
        ),
        "aggregation_mode": aggregation_mode,
        "svd_mode": svd_mode,
    }


def _now() -> str:
    """Return an ISO-8601 UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def _json_ready(value: Any) -> Any:
    """Convert dataclasses, paths, tuples, and mappings for JSON output."""

    if is_dataclass(value):
        return _json_ready(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value
