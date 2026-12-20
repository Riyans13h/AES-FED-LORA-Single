"""Runnable AES-FedLoRA orchestration entry point.

The full project is built module-by-module. This entry point provides a safe
default simulation that exercises the implemented production components without
requiring model downloads, dataset downloads, GPU access, or long training.

It does not replace real training; it verifies the complete control path:
configuration, server buffering, asynchronous aggregation, SVD reconstruction,
checkpointing, experiment tracking, sustainability analysis, benchmarking, and
report generation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence
import argparse
import copy
import json
import logging
import random
import signal
import shutil

import numpy as np
import pandas as pd
import torch

from aes_fedlora.clients.client import FederatedClient
from aes_fedlora.clients.updater import ClientUpdate, LoRAState
from aes_fedlora.data.loader import DatasetLoader
from aes_fedlora.data.partition import DirichletPartitioner, PartitionStatistics
from aes_fedlora.data.preprocessing import Preprocessor
from aes_fedlora.data.tokenizer import TextTokenizer
from aes_fedlora.distributed.client import run_client
from aes_fedlora.distributed.server import ServerOptions, serve
from aes_fedlora.evaluation.benchmark import AblationRunner, BenchmarkRunner, save_comparison_plots
from aes_fedlora.evaluation.test import ModelEvaluator
from aes_fedlora.models.lora_model import ModelFactory
from aes_fedlora.evaluation.report_generator import ReportGenerator
from aes_fedlora.evaluation.sustainability import (
    SustainabilityAnalyzer,
)
from aes_fedlora.utils.codecarbon_tracker import (
    CodeCarbonMeasurement,
    CodeCarbonTracker,
    save_codecarbon_measurements,
)
from aes_fedlora.server.aggregation import AsyncAggregator
from aes_fedlora.server.checkpoint import CheckpointManager
from aes_fedlora.server.experiment_tracker import ExperimentTracker
from aes_fedlora.server.model_registry import ModelRegistry
from aes_fedlora.server.reconstruction import (
    ReconstructionStatistics,
    apply_restored_delta_to_model,
    restore_global_adapters,
)
from aes_fedlora.server.server import AESFedServer
from aes_fedlora.utils.config_loader import AESFedLoRAConfig, ConfigLoader


LOGGER = logging.getLogger(__name__)


class TrainingInterrupted(RuntimeError):
    """Raised when the user asks the training process to stop gracefully."""


@dataclass(frozen=True)
class RuntimeOptions:
    """Command-line runtime controls that are not persisted in YAML config."""

    aggregation_mode: str = "MODE_C"
    aggregation_reduction: str = "coordinate_median"
    reconstruction_mode: str = "MODE_B"
    adaptive_rank_svd: bool = False
    svd_energy_threshold: float = 0.95
    carbon_intensity: float = 0.45
    enable_codecarbon: bool = True
    codecarbon_project_name: str = "AES-FedLoRA"


def main() -> None:
    """Run AES-FedLoRA in the requested mode."""

    args = _parse_args()
    loader = ConfigLoader(args.config_dir)
    config = loader.load_profile(args.profile) if args.profile else loader.load()
    config = _apply_cli_config_overrides(config, args)
    runtime_options = _runtime_options_from_args(args)
    _configure_logging(config)
    _set_seed(config.seed)

    if args.mode == "server":
        serve(
            config,
            ServerOptions(
                bind_address=args.bind_address,
                aggregation_mode=runtime_options.aggregation_mode,
                aggregation_reduction=runtime_options.aggregation_reduction,
                reconstruction_mode=runtime_options.reconstruction_mode,
                adaptive_rank_svd=runtime_options.adaptive_rank_svd,
                svd_energy_threshold=runtime_options.svd_energy_threshold,
                tls_certificate=args.server_tls_certificate,
                tls_private_key=args.server_tls_private_key,
                client_ca_certificate=args.server_client_ca_certificate,
            ),
            max_workers=args.max_workers,
        )
        return
    if args.mode == "client":
        run_client(
            config,
            client_id=args.client_id,
            server_address=args.server_address,
            train_path=args.data_path,
            validation_path=args.validation_data_path,
            device=args.device,
            poll_interval=args.poll_interval,
            validation_fraction=args.validation_fraction,
            root_certificate=args.tls_ca,
            client_certificate=args.tls_client_certificate,
            client_private_key=args.tls_client_private_key,
        )
        return

    if args.mode == "simulation":
        summary = run_simulation(
            config=config,
            output_root=Path(args.output_root),
            runtime_options=runtime_options,
        )
    else:
        summary = run_training(
            config=config,
            output_root=Path(args.output_root),
            max_rounds=args.max_rounds,
            runtime_options=runtime_options,
        )

    print("AES-FedLoRA project started successfully.")
    print(f"Round: {summary['round_number']}")
    print(f"Global Version: {summary['global_version']}")
    print(f"Updates Received: {summary['updates_received']}")
    print(f"Buffer Full: {summary['buffer_full']}")
    print(f"Ready For Aggregation: {summary['ready_for_aggregation']}")
    print(f"Final Report: {summary['final_report']}")


def run_training(
    config: AESFedLoRAConfig,
    output_root: Path = Path("aes_fedlora"),
    max_rounds: int | None = None,
    runtime_options: RuntimeOptions | None = None,
) -> dict[str, Any]:
    """Run real sequential CPU transformer LoRA federated fine-tuning."""

    runtime_options = runtime_options or RuntimeOptions()

    results_dir = output_root / "results"
    checkpoints_dir = output_root / "checkpoints"
    logs_dir = output_root / "logs"
    for directory in (results_dir, checkpoints_dir, logs_dir):
        directory.mkdir(parents=True, exist_ok=True)
    _save_run_configuration(config, runtime_options, results_dir, mode="train")
    codecarbon_dir = results_dir / "codecarbon"
    codecarbon_dir.mkdir(parents=True, exist_ok=True)
    codecarbon_measurements: list[CodeCarbonMeasurement] = []

    LOGGER.info("Loading DistilBERT LoRA global model")
    bundle = ModelFactory(config).create_model()
    global_model = bundle.model.to("cpu")
    tokenizer = bundle.tokenizer

    LOGGER.info("Loading and tokenizing dataset: %s", config.model.dataset_name)
    dataset_bundle = _prepare_classification_datasets(config=config, tokenizer=tokenizer)
    client_datasets = DirichletPartitioner(
        num_clients=config.federated.num_clients,
        alpha=config.federated.partition_alpha,
        label_column="labels",
        seed=config.seed,
    ).partition(dataset_bundle["train"])
    PartitionStatistics(output_dir=results_dir, label_column="labels").save(client_datasets)
    PartitionStatistics(output_dir=results_dir, label_column="labels").save_plots(client_datasets)

    validation_dataset = dataset_bundle["validation"]
    server = AESFedServer(global_model=global_model, config=config)
    server.initialize()
    checkpoint_manager = CheckpointManager(checkpoint_dir=checkpoints_dir, best_metric="accuracy")
    tracker = ExperimentTracker(output_dir=results_dir / "experiments")
    experiment_id = tracker.start_experiment(
        config=config,
        experiment_id="experiment_training_cpu",
        aggregation_mode=runtime_options.aggregation_mode,
        svd_mode=runtime_options.reconstruction_mode,
        random_seeds={"python": config.seed, "numpy": config.seed, "torch": config.seed},
    )

    rounds_to_run = min(max_rounds or config.federated.global_rounds, config.federated.global_rounds)
    latest_metrics: dict[str, Any] = {}
    delayed_updates: list[ClientUpdate] = []
    all_client_records: list[dict[str, Any]] = []
    last_round_updates: list[ClientUpdate] = []
    interrupted = False
    active_server_codecarbon_tracker: CodeCarbonTracker | None = None
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_training_stop)
    signal.signal(signal.SIGTERM, _handle_training_stop)
    try:
        for _ in range(rounds_to_run):
            server.increment_round()
            if server.update_buffer is not None:
                server.clear_buffer()
            active_client_ids = list(range(min(config.federated.num_clients, len(client_datasets))))
            LOGGER.info("Starting round %d with sequential clients: %s", server.round_number, active_client_ids)

            round_updates: list[ClientUpdate] = []
            used_client_ids: set[int] = set()
            if config.federated.allow_stale_updates and delayed_updates:
                LOGGER.info(
                    "Submitting %d delayed/stale updates from previous server version(s)",
                    len(delayed_updates),
                )
                for update in delayed_updates:
                    round_updates.append(update)
                    used_client_ids.add(update.client_id)
                    server.receive_update(update)
            elif delayed_updates:
                LOGGER.info(
                    "Dropping %d delayed updates because allow_stale_updates=false",
                    len(delayed_updates),
                )

            delayed_updates = []
            round_base_model = copy.deepcopy(global_model).to("cpu")
            round_base_version = server.global_version

            for client_id in active_client_ids:
                if client_id in used_client_ids:
                    continue
                update, client_measurement = _train_client_update(
                    client_id=client_id,
                    model=global_model,
                    version=server.global_version,
                    client_dataset=client_datasets[client_id],
                    validation_dataset=validation_dataset,
                    tokenizer=tokenizer,
                    config=config,
                    round_number=server.round_number,
                    codecarbon_dir=codecarbon_dir,
                    codecarbon_project_name=runtime_options.codecarbon_project_name,
                    enable_codecarbon=runtime_options.enable_codecarbon,
                )
                round_updates.append(update)
                codecarbon_measurements.append(client_measurement)
                used_client_ids.add(client_id)
                server.receive_update(update)

                if server.ready_for_aggregation():
                    break

            if server.update_buffer is None or not server.update_buffer.get_updates():
                raise RuntimeError("No client updates were collected")

            server_codecarbon_tracker = CodeCarbonTracker(
                output_dir=codecarbon_dir / "server",
                project_name=f"{runtime_options.codecarbon_project_name}-server",
                output_file=f"round_{server.round_number}_server_emissions.csv",
                enabled=runtime_options.enable_codecarbon,
            )
            server_codecarbon_tracker.start()
            active_server_codecarbon_tracker = server_codecarbon_tracker
            aggregator = AsyncAggregator(
                current_version=server.global_version,
                buffer_size=config.federated.buffer_size,
                mode=runtime_options.aggregation_mode,
                reduction=runtime_options.aggregation_reduction,
                round_number=server.round_number,
            )
            aggregation_start = perf_counter()
            aggregated = aggregator.aggregate(server.update_buffer.get_updates())
            aggregation_end = perf_counter()
            aggregation_time = aggregation_end - aggregation_start
            aggregation_energy_watt_seconds = aggregation_time * config.training.cpu_power_watts
            aggregator.save_statistics(results_dir / "aggregation_stats.json")
            aggregator.save_plots(results_dir / "aggregation")
            restored = restore_global_adapters(
                aggregated,
                rank=config.lora.lora_rank,
                mode=runtime_options.reconstruction_mode,
                adaptive_rank=runtime_options.adaptive_rank_svd,
                energy_threshold=runtime_options.svd_energy_threshold,
            )
            ReconstructionStatistics.save_many(restored.statistics, results_dir / "reconstruction_stats.json")
            ReconstructionStatistics.save_plots(restored.statistics, results_dir / "reconstruction")
            apply_restored_delta_to_model(
                global_model,
                restored.A_restored,
                restored.B_restored,
                scale=config.federated.server_learning_rate,
            )
            server.global_model = global_model
            server.increment_version()
            if server.update_buffer is not None:
                server.clear_buffer()
            server_codecarbon_measurement = server_codecarbon_tracker.stop(
                scope=f"round_{server.round_number}_server"
            )
            codecarbon_measurements.append(server_codecarbon_measurement)
            active_server_codecarbon_tracker = None

            if config.federated.allow_stale_updates:
                delayed_client_ids = [
                    client_id for client_id in active_client_ids if client_id not in used_client_ids
                ]
                for client_id in delayed_client_ids:
                    delayed_update, delayed_measurement = _train_client_update(
                        client_id=client_id,
                        model=round_base_model,
                        version=round_base_version,
                        client_dataset=client_datasets[client_id],
                        validation_dataset=validation_dataset,
                        tokenizer=tokenizer,
                        config=config,
                        round_number=server.round_number,
                        codecarbon_dir=codecarbon_dir,
                        codecarbon_project_name=runtime_options.codecarbon_project_name,
                        enable_codecarbon=runtime_options.enable_codecarbon,
                    )
                    delayed_updates.append(delayed_update)
                    codecarbon_measurements.append(delayed_measurement)
                if delayed_updates:
                    LOGGER.info(
                        "Stalled clients queued for next round: %s with base version %d; current server version is %d",
                        [update.client_id for update in delayed_updates],
                        round_base_version,
                        server.global_version,
                    )
            else:
                skipped_client_ids = [
                    client_id for client_id in active_client_ids if client_id not in used_client_ids
                ]
                if skipped_client_ids:
                    LOGGER.info(
                        "Skipped clients after K=%d aggregation with stale updates disabled: %s",
                        config.federated.buffer_size,
                        skipped_client_ids,
                    )
            del round_base_model

            evaluator = ModelEvaluator(model=global_model, tokenizer=tokenizer, task_type="classification")
            eval_metrics = evaluator.evaluate(validation_dataset, batch_size=config.training.batch_size)
            stale_count = sum(update.version < server.global_version - 1 for update in round_updates)
            round_training_time = sum(update.training_time for update in round_updates)
            round_training_energy_kwh = sum(
                update.estimated_energy_kwh
                if update.estimated_energy_kwh is not None
                else update.training_time * config.training.cpu_power_watts / 3_600_000.0
                for update in round_updates
            )
            round_training_energy_watt_seconds = round_training_energy_kwh * 3_600_000.0
            round_total_energy_watt_seconds = round_training_energy_watt_seconds + aggregation_energy_watt_seconds
            round_total_energy_kwh = round_total_energy_watt_seconds / 3_600_000.0
            round_total_carbon_kg = round_total_energy_kwh * runtime_options.carbon_intensity
            round_communication_bytes = float(_estimate_lora_bytes(config, global_model) * len(round_updates))
            all_client_records.extend(
                {
                    "epochs": update.epochs,
                    "training_time": update.training_time,
                    "power": config.training.cpu_power_watts,
                    "estimated_energy_kwh": update.estimated_energy_kwh,
                }
                for update in round_updates
            )
            latest_metrics = {
                "loss": eval_metrics.get("loss") or 0.0,
                "accuracy": eval_metrics.get("accuracy") or 0.0,
                "precision": eval_metrics.get("precision") or 0.0,
                "recall": eval_metrics.get("recall") or 0.0,
                "f1": eval_metrics.get("f1") or 0.0,
                "communication": round_communication_bytes,
                "communication_mb": round_communication_bytes / (1024 * 1024),
                "energy": round_total_energy_watt_seconds,
                "estimated_energy_kwh": round_total_energy_kwh,
                "carbon_emission": round_total_carbon_kg,
                "staleness": aggregated.average_staleness,
                "training_time": round_training_time,
                "stale_updates": stale_count,
                "delayed_updates_queued": len(delayed_updates),
            }
            tracker.log_round(server.round_number, latest_metrics)
            checkpoint_manager.save_checkpoint(
                global_model=global_model,
                global_version=server.global_version,
                round_number=server.round_number,
                optimizer_state=None,
                metrics={
                    "loss": latest_metrics["loss"],
                    "accuracy": latest_metrics["accuracy"],
                    "f1": latest_metrics["f1"],
                },
                config=config,
            )
            last_round_updates = round_updates
            LOGGER.info("Completed round %d metrics=%s", server.round_number, latest_metrics)
    except TrainingInterrupted:
        interrupted = True
        LOGGER.warning(
            "Training interrupted by user; finalizing artifacts from last completed round %d",
            _last_completed_round(tracker.metrics_history),
        )
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
        if active_server_codecarbon_tracker is not None:
            codecarbon_measurements.append(
                active_server_codecarbon_tracker.stop(scope="server_interrupted")
            )

    codecarbon_measurement = _aggregate_codecarbon_measurements(
        codecarbon_measurements,
        scope="training_run",
    )
    save_codecarbon_measurements(
        codecarbon_measurements + [codecarbon_measurement],
        results_dir / "codecarbon_measurements.csv",
    )
    save_codecarbon_measurements(
        [
            measurement
            for measurement in codecarbon_measurements
            if "_client_" in measurement.scope
        ],
        codecarbon_dir / "client_measurements.csv",
    )
    save_codecarbon_measurements(
        [
            measurement
            for measurement in codecarbon_measurements
            if "_server" in measurement.scope
        ],
        codecarbon_dir / "server_measurements.csv",
    )

    if not tracker.metrics_history:
        LOGGER.warning("Training stopped before any round completed; no round plots can be generated yet")
        state_path = server.get_server_state().save(logs_dir / "server_state.json")
        return {
            "round_number": 0,
            "global_version": server.global_version,
            "updates_received": 0,
            "buffer_full": False,
            "ready_for_aggregation": False,
            "checkpoint": "",
            "experiment": "",
            "server_state": str(state_path),
            "final_report": "",
        }

    return _finalize_training_run(
        config=config,
        output_root=output_root,
        results_dir=results_dir,
        checkpoints_dir=checkpoints_dir,
        logs_dir=logs_dir,
        global_model=global_model,
        server=server,
        tracker=tracker,
        experiment_id=experiment_id,
        latest_metrics=latest_metrics,
        all_client_records=all_client_records,
        last_round_updates=last_round_updates,
        interrupted=interrupted,
        runtime_options=runtime_options,
        codecarbon_measurement=codecarbon_measurement,
    )

def _finalize_training_run(
    config: AESFedLoRAConfig,
    output_root: Path,
    results_dir: Path,
    checkpoints_dir: Path,
    logs_dir: Path,
    global_model: torch.nn.Module,
    server: AESFedServer,
    tracker: ExperimentTracker,
    experiment_id: str,
    latest_metrics: dict[str, Any],
    all_client_records: list[dict[str, Any]],
    last_round_updates: list[ClientUpdate],
    interrupted: bool,
    runtime_options: RuntimeOptions,
    codecarbon_measurement: CodeCarbonMeasurement | None = None,
) -> dict[str, Any]:
    """Finalize a full or manually interrupted training run."""

    final_status = "manual_stop" if interrupted else "completed"
    experiment_path = tracker.end_experiment(
        {"method": "AES-FedLoRA", "mode": "cpu_train", "status": final_status}
    )
    ModelRegistry(registry_path=results_dir / "model_registry.json").register_model(
        model_id="aes_fedlora_cpu_trained_best",
        path=checkpoints_dir / "best_model.pt",
        experiment_id=experiment_id,
        metrics={
            "accuracy": latest_metrics.get("accuracy"),
            "f1": latest_metrics.get("f1"),
            "loss": latest_metrics.get("loss"),
        },
        tags=["cpu", "distilbert", "lora"],
    )

    if not all_client_records:
        all_client_records = [{"epochs": 0, "training_time": 0.0, "power": config.training.cpu_power_watts}]
    sustainability_result = SustainabilityAnalyzer(
        carbon_intensity=runtime_options.carbon_intensity,
        server_energy=0.0,
        default_cpu_power_watts=config.training.cpu_power_watts,
    ).compute(
        client_records=all_client_records,
        rounds=server.round_number,
        lora_rank=config.lora.lora_rank,
        model_dimension=_infer_lora_dimension(global_model),
        codecarbon_measurement=codecarbon_measurement,
    )
    SustainabilityAnalyzer.save(sustainability_result, results_dir / "sustainability_results.csv")
    training_frame = _training_metrics_frame(tracker.metrics_history, config)
    benchmark_frame = training_frame.copy()
    benchmark_frame.to_csv(results_dir / "benchmark_results.csv", index=False)
    benchmark_frame.to_json(results_dir / "benchmark_results.json", orient="records", indent=2)
    ablation_frame = pd.DataFrame(
        [
            {
                "mode": "Full AES-FedLoRA",
                "status": "actual run",
                "accuracy": latest_metrics.get("accuracy"),
                "f1": latest_metrics.get("f1"),
                "loss": latest_metrics.get("loss"),
            }
        ]
    )
    ablation_frame.to_csv(results_dir / "ablation_results.csv", index=False)
    plot_paths = _save_actual_round_plots(training_frame, results_dir / "plots")
    plot_paths.extend(_save_research_support_plots(training_frame, results_dir / "plots"))
    if (results_dir / "experiments" / "metrics_history.csv").exists():
        plot_paths.extend(tracker.generate_plots(results_dir / "plots"))
    plot_paths.extend(_collect_all_result_figures(results_dir))

    report_outputs = ReportGenerator(output_dir=results_dir / "final_report").generate(
        benchmark_results=benchmark_frame,
        ablation_results=ablation_frame,
        sustainability_results=pd.DataFrame([asdict(sustainability_result)]),
        plot_paths=plot_paths,
    )
    state_path = server.get_server_state().save(logs_dir / "server_state.json")
    _write_cpu_feasibility_report(
        config=config,
        output_path=results_dir / "cpu_feasibility_report.md",
        model_dim=_infer_lora_dimension(global_model),
        sustainability_result=sustainability_result,
    )

    return {
        "round_number": _last_completed_round(tracker.metrics_history),
        "global_version": server.global_version,
        "updates_received": len(last_round_updates),
        "buffer_full": len(last_round_updates) >= config.federated.buffer_size,
        "ready_for_aggregation": len(last_round_updates) >= config.federated.buffer_size,
        "checkpoint": str(checkpoints_dir / f"checkpoint_round_{_last_completed_round(tracker.metrics_history)}.pt"),
        "experiment": str(experiment_path),
        "server_state": str(state_path),
        "final_report": str(report_outputs["markdown"]),
    }


def _handle_training_stop(signum: int, _frame: Any) -> None:
    """Convert terminal stop signals into a graceful training interruption."""

    raise TrainingInterrupted(f"Received stop signal {signum}")


def _last_completed_round(metrics_history: list[dict[str, Any]]) -> int:
    """Return the last round that has persisted metrics."""

    if not metrics_history:
        return 0
    return int(max(int(row.get("round", 0)) for row in metrics_history))


def _train_client_update(
    client_id: int,
    model: torch.nn.Module,
    version: int,
    client_dataset: Any,
    validation_dataset: Any,
    tokenizer: Any,
    config: AESFedLoRAConfig,
    round_number: int,
    codecarbon_dir: Path,
    codecarbon_project_name: str,
    enable_codecarbon: bool,
) -> tuple[ClientUpdate, CodeCarbonMeasurement]:
    """Train one sequential CPU client and return its LoRA-only update."""

    local_model = copy.deepcopy(model).to("cpu")
    client_codecarbon_tracker = CodeCarbonTracker(
        output_dir=codecarbon_dir / "clients",
        project_name=f"{codecarbon_project_name}-client-{client_id}",
        output_file=f"round_{round_number}_client_{client_id}_emissions.csv",
        enabled=enable_codecarbon,
    )
    client_codecarbon_tracker.start()
    try:
        client = FederatedClient(
            client_id=client_id,
            dataset=client_dataset,
            validation_dataset=validation_dataset,
            model=local_model,
            tokenizer=tokenizer,
            training_config=config.training,
            device="cpu",
            task_type="classification",
        )
        client.receive_global_model(model, version=version)
        client.train_local()
        update = client.generate_update()
    finally:
        del local_model
        measurement = client_codecarbon_tracker.stop(
            scope=f"round_{round_number}_client_{client_id}"
        )
    return update, measurement


def run_simulation(
    config: AESFedLoRAConfig,
    output_root: Path = Path("aes_fedlora"),
    runtime_options: RuntimeOptions | None = None,
) -> dict[str, Any]:
    """Run AES-FedLoRA training on real datasets rather than synthetic placeholders."""

    runtime_options = runtime_options or RuntimeOptions()
    return run_training(
        config=config,
        output_root=output_root,
        max_rounds=config.federated.global_rounds,
        runtime_options=runtime_options,
    )


def _create_global_lora_state(rank: int, model_dim: int) -> LoRAState:
    """Create a deterministic synthetic global LoRA adapter state."""

    return {
        "layer.lora_A.default.weight": torch.zeros((rank, model_dim), dtype=torch.float32),
        "layer.lora_B.default.weight": torch.zeros((model_dim, rank), dtype=torch.float32),
    }


def _prepare_classification_datasets(
    config: AESFedLoRAConfig,
    tokenizer: Any,
) -> dict[str, Any]:
    """Load, preprocess, tokenize, and format classification splits."""

    raw = DatasetLoader(
        validation_size=0.1,
        seed=config.seed,
        dataset_fraction=config.training.dataset_fraction,
    ).load_dataset_by_name(config.model.dataset_name)
    preprocessor = Preprocessor()
    text_tokenizer = TextTokenizer(config.model, tokenizer=tokenizer)

    prepared: dict[str, Any] = {}
    for split_name in ("train", "validation"):
        split = raw[split_name]
        normalized = split.map(
            preprocessor.preprocess_classification,
            remove_columns=split.column_names,
            desc=f"Preprocessing {split_name}",
        )
        tokenized = text_tokenizer.batch_tokenize(
            normalized,
            task_type="classification",
            remove_columns=normalized.column_names,
        )
        if split_name == "validation":
            max_validation_rows = min(len(tokenized), config.training.validation_sample_size)
            tokenized = tokenized.select(range(max_validation_rows))
        prepared[split_name] = tokenized
    return prepared


def _estimate_lora_bytes(config: AESFedLoRAConfig, model: torch.nn.Module) -> int:
    """Estimate LoRA upload bytes for the current model."""

    lora_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    )
    return int(lora_parameters * 4)


def _infer_lora_dimension(model: torch.nn.Module) -> int:
    """Infer adapter input/output dimension from LoRA tensors."""

    for name, parameter in model.named_parameters():
        if "lora_A" in name:
            return int(parameter.shape[-1])
    return 1


def _aggregate_codecarbon_measurements(
    measurements: list[CodeCarbonMeasurement],
    scope: str,
) -> CodeCarbonMeasurement:
    """Combine separate client/server measurements into one training summary."""

    tracked = [measurement for measurement in measurements if measurement.status == "tracked"]
    energy_values = [
        measurement.energy_kwh
        for measurement in tracked
        if measurement.energy_kwh is not None
    ]
    emissions_values = [
        measurement.emissions_kg
        for measurement in tracked
        if measurement.emissions_kg is not None
    ]
    duration_values = [
        measurement.duration_seconds
        for measurement in tracked
        if measurement.duration_seconds is not None
    ]
    return CodeCarbonMeasurement(
        scope=scope,
        energy_kwh=sum(energy_values) if energy_values else None,
        emissions_kg=sum(emissions_values) if emissions_values else None,
        duration_seconds=sum(duration_values) if duration_values else None,
        output_file="aes_fedlora/results/codecarbon",
        status="tracked" if tracked else "unavailable",
        error=None if tracked else "No tracked CodeCarbon scopes were available",
    )


def _create_synthetic_client_updates(
    num_updates: int,
    rank: int,
    model_dim: int,
    current_version: int,
) -> list[ClientUpdate]:
    """Create synthetic LoRA-only client updates for runnable simulation."""

    updates: list[ClientUpdate] = []
    for index in range(num_updates):
        client_id = index + 1
        epochs = 2 + (index % 4)
        client_version = max(current_version - (index % 3), 0)
        scale = 0.01 * client_id
        updates.append(
            ClientUpdate(
                client_id=client_id,
                version=client_version,
                epochs=epochs,
                A_delta={
                    "layer.lora_A.default.weight": torch.randn((rank, model_dim), dtype=torch.float32)
                    * scale
                },
                B_delta={
                    "layer.lora_B.default.weight": torch.randn((model_dim, rank), dtype=torch.float32)
                    * scale
                },
                train_loss=0.5 - index * 0.02,
                val_loss=0.45 - index * 0.015,
                accuracy=0.80 + index * 0.01,
                training_time=0.2 + index * 0.05,
            )
        )
    return updates


def _simulation_benchmark_metrics(dataset: str, method: str) -> dict[str, float]:
    """Deterministic benchmark values for runnable project simulation."""

    method_bonus = {
        "FedAvg": 0.00,
        "FedProx": 0.01,
        "FedAsync": 0.02,
        "AES-FedLoRA": 0.04,
    }[method]
    dataset_factor = len(dataset.replace(" ", "")) * 0.003
    accuracy = min(0.78 + dataset_factor + method_bonus, 0.95)
    return {
        "accuracy": accuracy,
        "f1": accuracy - 0.015,
        "loss": 1.0 - accuracy,
        "communication": 100.0 * (1.0 - method_bonus),
        "energy": 10.0 * (1.0 - method_bonus),
        "carbon": 4.5 * (1.0 - method_bonus),
    }


def _simulation_ablation_metrics(mode: str) -> dict[str, float]:
    """Deterministic ablation values for runnable project simulation."""

    penalties = {
        "Mode A - Full AES-FedLoRA": 0.00,
        "Mode B - No Early Stopping": 0.02,
        "Mode C - No Staleness Weighting": 0.03,
        "Mode D - No SVD Reconstruction": 0.04,
    }
    penalty = penalties[mode]
    return {
        "accuracy": 0.88 - penalty,
        "f1": 0.86 - penalty,
        "energy": 8.0 + penalty * 100.0,
    }


def _training_metrics_frame(
    metrics_history: list[dict[str, Any]],
    config: AESFedLoRAConfig,
) -> pd.DataFrame:
    """Build an actual per-round training metrics table with no fabricated values."""

    frame = pd.DataFrame(metrics_history)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "dataset",
                "method",
                "round",
                "loss",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "communication",
                "communication_mb",
                "energy",
                "estimated_energy_kwh",
                "carbon_emission",
                "staleness",
                "training_time",
                "stale_updates",
                "delayed_updates_queued",
            ]
        )
    frame = (
        frame.sort_values("round")
        .drop_duplicates(subset=["round"], keep="last")
        .reset_index(drop=True)
    )
    frame.insert(0, "method", "AES-FedLoRA")
    frame.insert(0, "dataset", config.model.dataset_name)
    return frame


def _save_actual_round_plots(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate actual round-vs-accuracy and round-vs-loss plots."""

    output_dir.mkdir(parents=True, exist_ok=True)
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[Path] = []
    for metric, filename, title, ylabel in [
        ("accuracy", "round_vs_accuracy.png", "Round vs Accuracy", "Accuracy"),
        ("loss", "round_vs_loss.png", "Round vs Loss", "Loss"),
    ]:
        plot_path = output_dir / filename
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(frame["round"], frame[metric], marker="o", linewidth=2)
        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(plot_path)
        plt.close(figure)
        _save_plot_source_csv(
            frame=frame,
            columns=["round", metric],
            output_path=plot_path.with_suffix(".csv"),
        )
        saved.append(plot_path)
    return saved


def _save_research_support_plots(frame: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Generate thesis-support plots from actual per-round training metrics."""

    if frame.empty or "round" not in frame:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(output_dir / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    saved: list[Path] = []

    single_metric_plots = [
        ("f1", "round_vs_f1.png", "Round vs F1 Score", "F1 Score"),
        ("training_time", "round_vs_training_time.png", "Round vs Training Time", "Seconds"),
        ("communication_mb", "round_vs_communication_mb.png", "Round vs Communication", "MB"),
        ("estimated_energy_kwh", "round_vs_energy_kwh.png", "Round vs Estimated Energy", "kWh"),
        ("carbon_emission", "round_vs_carbon_emission.png", "Round vs CO2 Emission", "kgCO2"),
        ("staleness", "round_vs_staleness.png", "Round vs Average Staleness", "Staleness"),
        ("stale_updates", "round_vs_stale_updates.png", "Round vs Stale Updates", "Count"),
    ]
    for metric, filename, title, ylabel in single_metric_plots:
        if metric not in frame:
            continue
        plot_path = output_dir / filename
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(frame["round"], frame[metric], marker="o", linewidth=2)
        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(plot_path)
        plt.close(figure)
        _save_plot_source_csv(
            frame=frame,
            columns=["round", metric],
            output_path=plot_path.with_suffix(".csv"),
        )
        saved.append(plot_path)

    cumulative_plots = [
        ("estimated_energy_kwh", "cumulative_energy_kwh.png", "Cumulative Estimated Energy", "kWh"),
        ("carbon_emission", "cumulative_carbon_emission.png", "Cumulative CO2 Emission", "kgCO2"),
        ("communication_mb", "cumulative_communication_mb.png", "Cumulative Communication", "MB"),
        ("training_time", "cumulative_training_time.png", "Cumulative Training Time", "Seconds"),
    ]
    for metric, filename, title, ylabel in cumulative_plots:
        if metric not in frame:
            continue
        plot_path = output_dir / filename
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.plot(frame["round"], frame[metric].cumsum(), marker="o", linewidth=2)
        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(plot_path)
        plt.close(figure)
        source = frame.loc[:, ["round", metric]].copy()
        source[f"cumulative_{metric}"] = source[metric].cumsum()
        _save_plot_source_csv(
            frame=source,
            columns=["round", metric, f"cumulative_{metric}"],
            output_path=plot_path.with_suffix(".csv"),
        )
        saved.append(plot_path)

    if {"accuracy", "estimated_energy_kwh"}.issubset(frame.columns):
        plot_path = output_dir / "accuracy_vs_energy.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.scatter(frame["estimated_energy_kwh"], frame["accuracy"], s=55)
        axis.plot(frame["estimated_energy_kwh"], frame["accuracy"], alpha=0.5)
        axis.set_title("Accuracy vs Estimated Energy")
        axis.set_xlabel("Estimated Energy per Round (kWh)")
        axis.set_ylabel("Accuracy")
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(plot_path)
        plt.close(figure)
        _save_plot_source_csv(
            frame=frame,
            columns=["round", "estimated_energy_kwh", "accuracy"],
            output_path=plot_path.with_suffix(".csv"),
        )
        saved.append(plot_path)

    if {"accuracy", "carbon_emission"}.issubset(frame.columns):
        plot_path = output_dir / "accuracy_vs_carbon_emission.png"
        figure, axis = plt.subplots(figsize=(8, 4))
        axis.scatter(frame["carbon_emission"], frame["accuracy"], s=55)
        axis.plot(frame["carbon_emission"], frame["accuracy"], alpha=0.5)
        axis.set_title("Accuracy vs CO2 Emission")
        axis.set_xlabel("CO2 Emission per Round (kgCO2)")
        axis.set_ylabel("Accuracy")
        axis.grid(True, alpha=0.25)
        figure.tight_layout()
        figure.savefig(plot_path)
        plt.close(figure)
        _save_plot_source_csv(
            frame=frame,
            columns=["round", "carbon_emission", "accuracy"],
            output_path=plot_path.with_suffix(".csv"),
        )
        saved.append(plot_path)

    return saved


def _save_plot_source_csv(frame: pd.DataFrame, columns: list[str], output_path: Path) -> Path:
    """Save the exact data points used by one generated plot."""

    available_columns = [column for column in columns if column in frame.columns]
    if not available_columns:
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.loc[:, available_columns].to_csv(output_path, index=False)
    return output_path


def _collect_all_result_figures(results_dir: Path) -> list[Path]:
    """Copy every generated result PNG into one indexed figure directory."""

    figure_dir = results_dir / "all_figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    rows: list[dict[str, str]] = []
    for source in sorted(results_dir.rglob("*.png")):
        if figure_dir in source.parents:
            continue
        relative = source.relative_to(results_dir)
        filename = "__".join(relative.parts)
        target = figure_dir / filename
        shutil.copy2(source, target)
        saved.append(target)
        rows.append({"figure": str(target), "source": str(source)})

    if rows:
        pd.DataFrame(rows).to_csv(figure_dir / "figure_index.csv", index=False)
    return saved


def _save_run_configuration(
    config: AESFedLoRAConfig,
    runtime_options: RuntimeOptions,
    results_dir: Path,
    mode: str,
) -> Path:
    """Persist resolved YAML and CLI settings for reports and dashboards."""

    path = results_dir / "run_configuration.json"
    payload = {
        "mode": mode,
        "project": config.project_name,
        "model": asdict(config.model),
        "training": asdict(config.training),
        "federated": asdict(config.federated),
        "lora": asdict(config.lora),
        "runtime": asdict(runtime_options),
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _write_cpu_feasibility_report(
    config: AESFedLoRAConfig,
    output_path: Path,
    model_dim: int,
    sustainability_result: Any,
) -> Path:
    """Write a CPU feasibility report for the selected profile."""

    estimated_steps = (
        config.federated.global_rounds
        * config.federated.num_clients
        * config.training.local_epochs
    )
    lora_parameters = 2 * model_dim * config.lora.lora_rank
    expected_storage_mb = (
        config.federated.global_rounds * lora_parameters * 4 / (1024 * 1024)
    )
    content = f"""# CPU Feasibility Report

## Configuration

- Model: `{config.model.model_name}`
- Dataset: `{config.model.dataset_name}`
- Dataset fraction: `{config.training.dataset_fraction}`
- Clients: `{config.federated.num_clients}`
- Buffer size: `{config.federated.buffer_size}`
- Global rounds: `{config.federated.global_rounds}`
- Local epochs: `{config.training.local_epochs}`
- Batch size: `{config.training.batch_size}`
- Gradient accumulation: `{config.training.gradient_accumulation_steps}`
- LoRA rank: `{config.lora.lora_rank}`
- Server learning rate: `{config.federated.server_learning_rate}`

## Estimated Runtime

- Sequential client steps: `{estimated_steps}`
- Recommended execution: sequential CPU clients, no multiprocessing
- Mixed precision: disabled

## Memory Requirements

- Recommended RAM: 16-32 GB
- DataLoader workers: `{config.training.dataloader_num_workers}`
- Dynamic batch sizing: `{config.training.dynamic_batch_size}`

## Communication Cost

- LoRA parameters per adapter pair: `{lora_parameters}`
- Estimated total communication bytes in simulation: `{sustainability_result.total_communication:.2f}`
- Communication reduction ratio `(2dr)/(d^2)`: `{sustainability_result.communication_reduction_ratio:.6f}`

## Energy and Carbon Estimate

- CPU power estimate: `{config.training.cpu_power_watts}` W
- Estimated energy: `{sustainability_result.estimated_energy_kwh:.10f}` kWh
- Estimated carbon: `{sustainability_result.carbon_emission:.10f}` kgCO2

## Storage Estimate

- Estimated checkpoint storage for LoRA deltas: `{expected_storage_mb:.4f}` MB
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    return output_path


def _configure_logging(config: AESFedLoRAConfig) -> None:
    """Configure console/file logging for project runs."""

    log_dir = Path(config.logging.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = []
    if config.logging.enable_console:
        handlers.append(logging.StreamHandler())
    if config.logging.enable_file:
        handlers.append(logging.FileHandler(log_dir / "aes_fedlora.log", encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, config.logging.level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers or None,
        force=True,
    )


def _set_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and Torch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _str_to_bool(value: str) -> bool:
    """Parse a command-line boolean value."""

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def _runtime_options_from_args(args: argparse.Namespace) -> RuntimeOptions:
    """Build runtime-only options from parsed command-line arguments."""

    if args.svd_energy_threshold <= 0 or args.svd_energy_threshold > 1:
        raise ValueError("--svd-energy-threshold must be in the interval (0, 1]")
    if args.carbon_intensity < 0:
        raise ValueError("--carbon-intensity cannot be negative")
    return RuntimeOptions(
        aggregation_mode=args.aggregation_mode,
        aggregation_reduction=args.aggregation_reduction,
        reconstruction_mode=args.reconstruction_mode,
        adaptive_rank_svd=args.adaptive_rank_svd,
        svd_energy_threshold=args.svd_energy_threshold,
        carbon_intensity=args.carbon_intensity,
        enable_codecarbon=args.enable_codecarbon,
        codecarbon_project_name=args.codecarbon_project_name,
    )


def _apply_cli_config_overrides(
    config: AESFedLoRAConfig,
    args: argparse.Namespace,
) -> AESFedLoRAConfig:
    """Apply explicit command-line overrides to the loaded YAML config."""

    project_overrides = _present_overrides(
        {
            "seed": args.seed,
            "project_name": args.project_name,
            "project_description": args.project_description,
        }
    )
    model_overrides = _present_overrides(
        {
            "model_name": args.model_name,
            "model_type": args.model_type,
            "dataset_name": args.dataset_name,
            "num_labels": args.num_labels,
            "max_sequence_length": args.max_sequence_length,
        }
    )
    training_overrides = _present_overrides(
        {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "local_epochs": args.local_epochs,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "early_stopping_epsilon": args.early_stopping_epsilon,
            "early_stopping_patience": args.early_stopping_patience,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "max_grad_norm": args.max_grad_norm,
            "dataset_fraction": args.dataset_fraction,
            "dynamic_batch_size": args.dynamic_batch_size,
            "dataloader_num_workers": args.dataloader_num_workers,
            "cpu_power_watts": args.cpu_power_watts,
            "mixed_precision": args.mixed_precision,
            "validation_sample_size": args.validation_sample_size,
        }
    )
    federated_overrides = _present_overrides(
        {
            "num_clients": args.num_clients,
            "buffer_size": args.buffer_size,
            "global_rounds": args.global_rounds,
            "client_fraction": args.client_fraction,
            "partition_alpha": args.partition_alpha,
            "server_learning_rate": args.server_learning_rate,
            "allow_stale_updates": args.allow_stale_updates,
        }
    )
    lora_overrides = _present_overrides(
        {
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_modules": _parse_target_modules(args.target_modules),
        }
    )

    if project_overrides:
        config = replace(config, **project_overrides)
    if model_overrides:
        config = replace(config, model=replace(config.model, **model_overrides))
    if training_overrides:
        config = replace(config, training=replace(config.training, **training_overrides))
    if federated_overrides:
        config = replace(config, federated=replace(config.federated, **federated_overrides))
    if lora_overrides:
        config = replace(config, lora=replace(config.lora, **lora_overrides))

    _validate_runtime_config(config)
    return config


def _present_overrides(values: dict[str, Any]) -> dict[str, Any]:
    """Return only values supplied by the command line."""

    return {key: value for key, value in values.items() if value is not None}


def _parse_target_modules(value: str | None) -> tuple[str, ...] | None:
    """Parse comma-separated LoRA target modules."""

    if value is None:
        return None
    modules = tuple(module.strip() for module in value.split(",") if module.strip())
    if not modules:
        raise ValueError("--target-modules must include at least one module name")
    return modules


def _validate_runtime_config(config: AESFedLoRAConfig) -> None:
    """Validate command-line overrides that bypass YAML loader validation."""

    if config.seed < 0:
        raise ValueError("--seed cannot be negative")
    positive_ints = {
        "--num-labels": config.model.num_labels,
        "--max-sequence-length": config.model.max_sequence_length,
        "--batch-size": config.training.batch_size,
        "--local-epochs": config.training.local_epochs,
        "--early-stopping-patience": config.training.early_stopping_patience,
        "--gradient-accumulation-steps": config.training.gradient_accumulation_steps,
        "--validation-sample-size": config.training.validation_sample_size,
        "--num-clients": config.federated.num_clients,
        "--buffer-size": config.federated.buffer_size,
        "--global-rounds": config.federated.global_rounds,
        "--lora-rank": config.lora.lora_rank,
        "--lora-alpha": config.lora.lora_alpha,
    }
    for name, value in positive_ints.items():
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero")
    positive_numbers = {
        "--learning-rate": config.training.learning_rate,
        "--max-grad-norm": config.training.max_grad_norm,
        "--cpu-power-watts": config.training.cpu_power_watts,
    }
    for name, value in positive_numbers.items():
        if value <= 0:
            raise ValueError(f"{name} must be greater than zero")
    fractions = {
        "--dataset-fraction": config.training.dataset_fraction,
        "--client-fraction": config.federated.client_fraction,
        "--server-learning-rate": config.federated.server_learning_rate,
    }
    for name, value in fractions.items():
        if value <= 0 or value > 1:
            raise ValueError(f"{name} must be in the interval (0, 1]")
    if config.training.warmup_ratio < 0 or config.training.warmup_ratio > 1:
        raise ValueError("--warmup-ratio must be in the interval [0, 1]")
    if config.training.weight_decay < 0:
        raise ValueError("--weight-decay cannot be negative")
    if config.training.early_stopping_epsilon < 0:
        raise ValueError("--early-stopping-epsilon cannot be negative")
    if config.training.dataloader_num_workers < 0:
        raise ValueError("--dataloader-num-workers cannot be negative")
    if config.lora.lora_dropout < 0 or config.lora.lora_dropout >= 1:
        raise ValueError("--lora-dropout must be in the interval [0, 1)")
    if config.federated.buffer_size > config.federated.num_clients:
        raise ValueError("--buffer-size cannot exceed --num-clients")
    if not config.lora.target_modules:
        raise ValueError("--target-modules must include at least one module name")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Run AES-FedLoRA")
    parser.add_argument(
        "--mode",
        choices=("simulation", "train", "server", "client"),
        default="simulation",
        help="Run mode: local simulation/training or distributed gRPC server/client.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=Path("aes_fedlora/configs"),
        help="Directory containing config.yaml, model.yaml, and training.yaml.",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        help="Optional profile override, e.g. cpu_research.yaml or debug.yaml.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("aes_fedlora"),
        help="Root directory for checkpoints, logs, and results.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=None,
        help="Optional cap for training rounds, useful for CPU smoke runs.",
    )
    distributed = parser.add_argument_group("distributed gRPC")
    distributed.add_argument("--bind-address", default="0.0.0.0:50051")
    distributed.add_argument("--max-workers", type=int, default=None)
    distributed.add_argument("--client-id", type=int, default=None)
    distributed.add_argument("--server-address", default=None, help="gRPC server host:port")
    distributed.add_argument("--data-path", type=Path, default=None, help="Client-local training CSV")
    distributed.add_argument("--validation-data-path", type=Path, default=None)
    distributed.add_argument("--validation-fraction", type=float, default=0.1)
    distributed.add_argument("--device", default="cpu", help="Client device, for example cpu or cuda:0")
    distributed.add_argument("--poll-interval", type=float, default=2.0)
    distributed.add_argument("--server-tls-certificate", type=Path, default=None)
    distributed.add_argument("--server-tls-private-key", type=Path, default=None)
    distributed.add_argument("--server-client-ca-certificate", type=Path, default=None)
    distributed.add_argument("--tls-ca", type=Path, default=None)
    distributed.add_argument("--tls-client-certificate", type=Path, default=None)
    distributed.add_argument("--tls-client-private-key", type=Path, default=None)
    project = parser.add_argument_group("project")
    project.add_argument("--project-name", default=None, help="Override project name.")
    project.add_argument("--project-description", default=None, help="Override project description.")
    project.add_argument("--seed", type=int, default=None, help="Override random seed.")

    model = parser.add_argument_group("model and dataset")
    model.add_argument("--model-name", default=None, help="Hugging Face model id or local model path.")
    model.add_argument("--model-type", default=None, help="Model family, e.g. distilbert.")
    model.add_argument("--dataset-name", default=None, help="Dataset name, e.g. imdb, ag_news, emotion.")
    model.add_argument("--num-labels", type=int, default=None, help="Number of classification labels.")
    model.add_argument("--max-sequence-length", type=int, default=None, help="Tokenizer max sequence length.")

    lora = parser.add_argument_group("lora")
    lora.add_argument("--lora-rank", type=int, default=None, help="LoRA adapter rank r.")
    lora.add_argument("--lora-alpha", type=int, default=None, help="LoRA alpha scaling value.")
    lora.add_argument("--lora-dropout", type=float, default=None, help="LoRA dropout probability.")
    lora.add_argument(
        "--target-modules",
        default=None,
        help="Comma-separated LoRA target modules, e.g. q_lin,v_lin.",
    )

    federated = parser.add_argument_group("federated learning")
    federated.add_argument("--num-clients", type=int, default=None, help="Number of federated clients N.")
    federated.add_argument("--buffer-size", type=int, default=None, help="Asynchronous aggregation buffer K.")
    federated.add_argument("--global-rounds", type=int, default=None, help="Number of communication rounds.")
    federated.add_argument("--client-fraction", type=float, default=None, help="Fraction of clients eligible per round.")
    federated.add_argument("--partition-alpha", type=float, default=None, help="Dirichlet partition alpha.")
    federated.add_argument(
        "--server-learning-rate",
        type=float,
        default=None,
        help="Server scale applied to aggregated LoRA deltas.",
    )
    federated.add_argument(
        "--allow-stale-updates",
        type=_str_to_bool,
        default=None,
        help="Carry delayed client updates into the next round: true or false.",
    )
    federated.add_argument(
        "--aggregation-mode",
        choices=("MODE_A", "MODE_B", "MODE_C", "FEDAVG", "FEDASYNC", "AES_FEDLORA"),
        default="MODE_C",
        help="Aggregation weighting mode. MODE_C is AES-FedLoRA.",
    )
    federated.add_argument(
        "--aggregation-reduction",
        choices=("coordinate_median", "weighted_mean"),
        default="coordinate_median",
        help="Tensor reduction; the paper's AES-FedLoRA method uses coordinate_median.",
    )

    training = parser.add_argument_group("training")
    training.add_argument("--learning-rate", type=float, default=None, help="Local optimizer learning rate.")
    training.add_argument("--batch-size", type=int, default=None, help="Local batch size.")
    training.add_argument("--local-epochs", type=int, default=None, help="Maximum local epochs per client.")
    training.add_argument("--weight-decay", type=float, default=None, help="Optimizer weight decay.")
    training.add_argument("--warmup-ratio", type=float, default=None, help="Scheduler warmup ratio.")
    training.add_argument(
        "--early-stopping-epsilon",
        type=float,
        default=None,
        help="Minimum validation-loss improvement epsilon.",
    )
    training.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Early-stopping patience in local epochs.",
    )
    training.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="Gradient accumulation steps.",
    )
    training.add_argument("--max-grad-norm", type=float, default=None, help="Gradient clipping norm.")
    training.add_argument("--dataset-fraction", type=float, default=None, help="Dataset fraction for CPU runs.")
    training.add_argument(
        "--dynamic-batch-size",
        type=_str_to_bool,
        default=None,
        help="Enable dynamic CPU batch sizing: true or false.",
    )
    training.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=None,
        help="PyTorch DataLoader worker count.",
    )
    training.add_argument("--cpu-power-watts", type=float, default=None, help="CPU power estimate in watts.")
    training.add_argument(
        "--mixed-precision",
        type=_str_to_bool,
        default=None,
        help="Enable mixed precision where supported: true or false.",
    )
    training.add_argument(
        "--validation-sample-size",
        type=int,
        default=None,
        help="Maximum validation rows evaluated per round.",
    )

    reconstruction = parser.add_argument_group("svd reconstruction and sustainability")
    reconstruction.add_argument(
        "--reconstruction-mode",
        choices=("MODE_A", "MODE_B", "MODE_C", "NO_SVD", "FIXED_RANK_SVD", "ADAPTIVE_RANK_SVD"),
        default="MODE_B",
        help="Post-aggregation SVD mode. MODE_B is fixed-rank SVD.",
    )
    reconstruction.add_argument(
        "--adaptive-rank-svd",
        action="store_true",
        help="Use adaptive rank selection inside SVD reconstruction.",
    )
    reconstruction.add_argument(
        "--svd-energy-threshold",
        type=float,
        default=0.95,
        help="Energy threshold for adaptive SVD rank selection.",
    )
    reconstruction.add_argument(
        "--carbon-intensity",
        type=float,
        default=0.45,
        help="Carbon intensity in kgCO2/kWh.",
    )
    reconstruction.add_argument(
        "--enable-codecarbon",
        type=_str_to_bool,
        default=True,
        help="Use CodeCarbon for measured energy/emissions tracking when installed: true or false.",
    )
    reconstruction.add_argument(
        "--codecarbon-project-name",
        default="AES-FedLoRA",
        help="Project name written into CodeCarbon emissions files.",
    )
    args = parser.parse_args(argv)
    if args.mode == "server":
        if args.max_workers is not None and args.max_workers <= 0:
            parser.error("--max-workers must be greater than zero")
        if args.server_tls_certificate is None and args.server_tls_private_key is not None:
            parser.error("--server-tls-certificate is required with --server-tls-private-key")
        if args.server_tls_private_key is None and args.server_tls_certificate is not None:
            parser.error("--server-tls-private-key is required with --server-tls-certificate")
    if args.mode == "client":
        if args.client_id is None:
            parser.error("--client-id is required in client mode")
        if args.server_address is None:
            parser.error("--server-address is required in client mode")
        if args.data_path is None:
            parser.error("--data-path is required in client mode")
        if not 0 < args.validation_fraction < 1:
            parser.error("--validation-fraction must be between zero and one")
        if args.poll_interval <= 0:
            parser.error("--poll-interval must be greater than zero")
        if args.tls_client_certificate is None and args.tls_client_private_key is not None:
            parser.error("--tls-client-certificate is required with --tls-client-private-key")
        if args.tls_client_private_key is None and args.tls_client_certificate is not None:
            parser.error("--tls-client-private-key is required with --tls-client-certificate")
    return args


if __name__ == "__main__":
    main()
