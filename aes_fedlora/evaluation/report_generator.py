"""Thesis-ready report generation for AES-FedLoRA results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json
import logging

import pandas as pd


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReportGenerator:
    """Generate CSV, JSON, PNG references, and Markdown final reports."""

    output_dir: str | Path = "aes_fedlora/results/final_report"

    def generate(
        self,
        benchmark_results: pd.DataFrame,
        ablation_results: pd.DataFrame,
        sustainability_results: pd.DataFrame,
        plot_paths: list[Path] | None = None,
    ) -> dict[str, Path]:
        """Export benchmark, ablation, sustainability, and Markdown report files."""

        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        benchmark_csv = output_path / "benchmark_results.csv"
        benchmark_json = output_path / "benchmark_results.json"
        ablation_csv = output_path / "ablation_results.csv"
        sustainability_csv = output_path / "sustainability_results.csv"
        markdown_path = output_path / "final_report.md"

        benchmark_results.to_csv(benchmark_csv, index=False)
        benchmark_results.to_json(benchmark_json, orient="records", indent=2)
        ablation_results.to_csv(ablation_csv, index=False)
        sustainability_results.to_csv(sustainability_csv, index=False)
        markdown_path.write_text(
            self._markdown(benchmark_results, ablation_results, sustainability_results, plot_paths or []),
            encoding="utf-8",
        )
        LOGGER.info("Generated final report at %s", markdown_path)
        return {
            "benchmark_csv": benchmark_csv,
            "benchmark_json": benchmark_json,
            "ablation_csv": ablation_csv,
            "sustainability_csv": sustainability_csv,
            "markdown": markdown_path,
        }

    @staticmethod
    def _markdown(
        benchmark_results: pd.DataFrame,
        ablation_results: pd.DataFrame,
        sustainability_results: pd.DataFrame,
        plot_paths: list[Path],
    ) -> str:
        """Format thesis tables into Markdown."""

        plots = "\n".join(f"- {path}" for path in plot_paths)
        return (
            "# AES-FedLoRA Final Report\n\n"
            "## Table 8.1 Main Benchmark Results\n\n"
            f"{_to_markdown_table(benchmark_results)}\n\n"
            "## Table 8.2 Ablation Results\n\n"
            f"{_to_markdown_table(ablation_results)}\n\n"
            "## Table 9.1 Sustainability Results\n\n"
            f"{_to_markdown_table(sustainability_results)}\n\n"
            "## Sustainability Measurement Notes\n\n"
            "CodeCarbon outputs are operational-emission estimates; some hardware power values "
            "may be estimated rather than directly measured. These results are not a complete "
            "lifecycle assessment. Report the CodeCarbon version, hardware/software configuration, "
            "geographic region, grid-intensity source and reference year, repeated-run variability, "
            "and whether results use CodeCarbon or the CPU-power fallback. Keep hardware "
            "configurations identical in comparisons. Instrumented client/server scopes may omit "
            "loading, evaluation, and report-generation work, so their sum is not necessarily a "
            "whole-workflow total. The configured CPU-power fallback defaults to "
            "0.45 kgCO2/kWh and must not be presented as a sourced regional factor.\n\n"
            "## References\n\n"
            "1. CodeCarbon, *Measurement Methodology* and *Accuracy and Limitations*, "
            "[official documentation](https://docs.codecarbon.io/).\n"
            "2. CodeCarbon source repository: https://github.com/mlco2/codecarbon.\n"
            "3. CodeCarbon software citation DOI: "
            "[10.5281/zenodo.4658424](https://doi.org/10.5281/zenodo.4658424). "
            "Use the DOI/version appropriate to the release actually used.\n\n"
            "## Generated Figures\n\n"
            f"{plots}\n"
        )


def _to_markdown_table(frame: pd.DataFrame) -> str:
    """Format a DataFrame as a Markdown table without optional dependencies."""

    columns = [str(column) for column in frame.columns]
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])
