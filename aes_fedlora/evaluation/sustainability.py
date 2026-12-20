"""Sustainability and communication analysis for AES-FedLoRA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping
import json
import logging

import pandas as pd

from aes_fedlora.utils.codecarbon_tracker import (
    CodeCarbonMeasurement,
    CodeCarbonTracker,
    save_codecarbon_measurements,
)


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SustainabilityResult:
    """Sustainability and communication summary."""

    total_local_epochs: int
    average_local_epochs: float
    training_time: float
    communication_volume: float
    energy_consumption: float
    estimated_energy_kwh: float
    carbon_emission: float
    bytes_uploaded: float
    bytes_downloaded: float
    total_communication: float
    communication_per_round: float
    communication_reduction_ratio: float
    codecarbon_energy_kwh: float | None = None
    codecarbon_emissions_kg: float | None = None
    codecarbon_duration_seconds: float | None = None
    energy_source: str = "cpu_power_estimate"


@dataclass(frozen=True)
class SustainabilityAnalyzer:
    """Compute sustainability and communication metrics."""

    carbon_intensity: float = 0.45
    server_energy: float = 0.0
    default_cpu_power_watts: float = 65.0

    def compute(
        self,
        client_records: Iterable[Mapping[str, Any]],
        rounds: int,
        lora_rank: int,
        model_dimension: int,
        bytes_per_parameter: int = 4,
        codecarbon_measurement: CodeCarbonMeasurement | None = None,
    ) -> SustainabilityResult:
        """Compute energy, carbon, and communication statistics."""

        records = list(client_records)
        if not records:
            raise ValueError("client_records cannot be empty")
        total_epochs = int(sum(int(record.get("epochs", 0)) for record in records))
        training_time = float(sum(float(record.get("training_time", 0.0)) for record in records))
        energy_watt_seconds = sum(
            float(record.get("power", self.default_cpu_power_watts))
            * float(record.get("training_time", 0.0))
            for record in records
        )
        total_energy_watt_seconds = float(energy_watt_seconds + self.server_energy)
        estimated_energy_kwh = total_energy_watt_seconds / 3_600_000.0
        codecarbon_energy_kwh = (
            codecarbon_measurement.energy_kwh
            if codecarbon_measurement and codecarbon_measurement.energy_kwh is not None
            else None
        )
        codecarbon_emissions_kg = (
            codecarbon_measurement.emissions_kg
            if codecarbon_measurement and codecarbon_measurement.emissions_kg is not None
            else None
        )
        final_energy_kwh = codecarbon_energy_kwh if codecarbon_energy_kwh is not None else estimated_energy_kwh
        final_carbon_kg = (
            codecarbon_emissions_kg
            if codecarbon_emissions_kg is not None
            else self.carbon_intensity * final_energy_kwh
        )
        energy_source = "codecarbon" if codecarbon_energy_kwh is not None else "cpu_power_estimate"
        lora_parameters = 2 * int(model_dimension) * int(lora_rank)
        full_parameters = int(model_dimension) ** 2
        reduction_ratio = lora_parameters / full_parameters if full_parameters else 0.0
        bytes_uploaded = float(sum(lora_parameters * bytes_per_parameter for _ in records))
        bytes_downloaded = bytes_uploaded
        total_communication = bytes_uploaded + bytes_downloaded
        return SustainabilityResult(
            total_local_epochs=total_epochs,
            average_local_epochs=total_epochs / len(records),
            training_time=training_time,
            communication_volume=total_communication,
            energy_consumption=total_energy_watt_seconds,
            estimated_energy_kwh=final_energy_kwh,
            carbon_emission=final_carbon_kg,
            bytes_uploaded=bytes_uploaded,
            bytes_downloaded=bytes_downloaded,
            total_communication=total_communication,
            communication_per_round=total_communication / max(rounds, 1),
            communication_reduction_ratio=reduction_ratio,
            codecarbon_energy_kwh=codecarbon_energy_kwh,
            codecarbon_emissions_kg=codecarbon_emissions_kg,
            codecarbon_duration_seconds=(
                codecarbon_measurement.duration_seconds if codecarbon_measurement else None
            ),
            energy_source=energy_source,
        )

    @staticmethod
    def save(result: SustainabilityResult, output_path: str | Path = "aes_fedlora/results/sustainability_results.csv") -> Path:
        """Save sustainability results as CSV."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([asdict(result)]).to_csv(path, index=False)
        LOGGER.info("Saved sustainability results to %s", path)
        return path

    @staticmethod
    def save_json(result: SustainabilityResult, output_path: str | Path) -> Path:
        """Save sustainability results as JSON."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(result), handle, indent=2, sort_keys=True)
        return path
