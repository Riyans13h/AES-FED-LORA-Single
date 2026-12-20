"""Tests for evaluation, benchmarking, sustainability, and reporting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from aes_fedlora.evaluation.benchmark import AblationRunner, BenchmarkRunner, save_comparison_plots
from aes_fedlora.evaluation.metrics import ClassificationMetrics, InstructionMetrics
from aes_fedlora.evaluation.report_generator import ReportGenerator
from aes_fedlora.evaluation.sustainability import SustainabilityAnalyzer
from aes_fedlora.evaluation.test import ModelEvaluator


class TinyClassifier(torch.nn.Module):
    """Tiny deterministic classifier for evaluator tests."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        logits = self.linear(input_ids.float())
        loss = torch.nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SimpleNamespace(logits=logits, loss=loss)


def test_model_loads_and_evaluates(tmp_path: Path) -> None:
    """ModelEvaluator should load checkpoint state and compute metrics."""

    tmp_path.mkdir(parents=True, exist_ok=True)
    model = TinyClassifier()
    checkpoint_path = tmp_path / "best_model.pt"
    torch.save({"global_model": model.state_dict(), "global_version": 1, "round_number": 1}, checkpoint_path)
    dataset = [
        {"input_ids": torch.tensor([1.0, 0.0]), "labels": 0},
        {"input_ids": torch.tensor([0.0, 1.0]), "labels": 1},
    ]
    evaluator = ModelEvaluator(model=TinyClassifier())

    checkpoint = evaluator.load_model(checkpoint_path)
    metrics = evaluator.evaluate(dataset, batch_size=2)

    assert checkpoint["global_version"] == 1
    assert "accuracy" in metrics
    assert "f1" in metrics
    assert "loss" in metrics


def test_metrics_correct() -> None:
    """Classification and instruction metrics should return expected values."""

    classification = ClassificationMetrics().compute([0, 1, 1, 0], [0, 1, 0, 0])
    instruction = InstructionMetrics().compute(["hello world", "answer"], ["hello world", "different"])

    assert classification["accuracy"] == 0.75
    assert classification["confusion_matrix"] == [[2, 0], [1, 1]]
    assert instruction["exact_match"] == 0.5
    assert instruction["average_response_length"] == 1.5


def test_benchmark_runner_and_ablation_work(tmp_path: Path) -> None:
    """Benchmark and ablation runners should create result tables."""

    benchmark = BenchmarkRunner(output_dir=tmp_path)
    benchmark_frame = benchmark.run(lambda dataset, method: {"accuracy": 0.9, "f1": 0.88, "loss": 0.2, "energy": 1.0, "communication": 2.0, "carbon": 0.4})
    benchmark_csv = benchmark.save(benchmark_frame)
    benchmark_json = benchmark.save_json(benchmark_frame)
    ablation = AblationRunner(output_dir=tmp_path)
    ablation_frame = ablation.run(lambda mode: {"accuracy": 0.85, "f1": 0.84, "energy": 1.2})
    ablation_csv = ablation.save(ablation_frame)
    plots = save_comparison_plots(benchmark_frame, ablation_frame, output_dir=tmp_path / "plots")

    assert len(benchmark_frame) == 16
    assert len(ablation_frame) == 4
    assert benchmark_csv.exists()
    assert benchmark_json.exists()
    assert ablation_csv.exists()
    assert len(plots) >= 6


def test_sustainability_calculations_correct(tmp_path: Path) -> None:
    """SustainabilityAnalyzer should compute energy, carbon, and communication."""

    analyzer = SustainabilityAnalyzer(carbon_intensity=0.45, server_energy=1.0)
    result = analyzer.compute(
        client_records=[
            {"epochs": 2, "training_time": 1.0, "power": 2.0},
            {"epochs": 4, "training_time": 3.0, "power": 1.0},
        ],
        rounds=2,
        lora_rank=2,
        model_dimension=4,
    )
    output_path = analyzer.save(result, tmp_path / "sustainability_results.csv")

    assert result.total_local_epochs == 6
    assert result.average_local_epochs == 3.0
    assert result.energy_consumption == 6.0
    assert result.estimated_energy_kwh == 6.0 / 3_600_000.0
    assert result.carbon_emission == 0.45 * (6.0 / 3_600_000.0)
    assert result.communication_reduction_ratio == 1.0
    assert output_path.exists()


def test_report_generator_exports_final_report(tmp_path: Path) -> None:
    """ReportGenerator should export CSV, JSON, and Markdown artifacts."""

    benchmark = pd.DataFrame([{"dataset": "IMDB", "method": "AES-FedLoRA", "accuracy": 0.9, "f1": 0.88}])
    ablation = pd.DataFrame([{"mode": "Mode A - Full AES-FedLoRA", "accuracy": 0.9, "f1": 0.88}])
    sustainability = pd.DataFrame([{"energy_consumption": 6.0, "carbon_emission": 2.7}])

    outputs = ReportGenerator(output_dir=tmp_path / "final_report").generate(
        benchmark,
        ablation,
        sustainability,
        plot_paths=[tmp_path / "plot.png"],
    )

    assert outputs["benchmark_csv"].exists()
    assert outputs["benchmark_json"].exists()
    assert outputs["ablation_csv"].exists()
    assert outputs["sustainability_csv"].exists()
    assert outputs["markdown"].exists()
    report = outputs["markdown"].read_text(encoding="utf-8")
    assert "Table 8.1" in report
    assert "operational-emission estimates" in report
    assert "10.5281/zenodo.4658424" in report
