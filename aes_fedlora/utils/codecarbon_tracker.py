"""CodeCarbon measurement helpers for client, server, and whole-run scopes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
import logging

import pandas as pd


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class CodeCarbonMeasurement:
    """Measured CodeCarbon output for one tracked scope."""

    scope: str
    energy_kwh: float | None
    emissions_kg: float | None
    duration_seconds: float | None
    output_file: str | None
    status: str
    error: str | None = None


class CodeCarbonTracker:
    """Small optional wrapper around CodeCarbon's emissions tracker."""

    def __init__(
        self,
        output_dir: str | Path,
        project_name: str = "AES-FedLoRA",
        output_file: str = "emissions.csv",
        enabled: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.project_name = project_name
        self.output_file = output_file
        self.enabled = enabled
        self._tracker: Any | None = None
        self._started = False
        self._start_error: str | None = None

    def start(self) -> None:
        """Start CodeCarbon measurement if the dependency is available."""

        if not self.enabled:
            self._start_error = "disabled"
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        try:
            from codecarbon import EmissionsTracker  # type: ignore

            self._tracker = EmissionsTracker(
                project_name=self.project_name,
                output_dir=str(self.output_dir),
                output_file=self.output_file,
                save_to_file=True,
                log_level="error",
            )
            self._tracker.start()
            self._started = True
            LOGGER.info("Started CodeCarbon tracking at %s", self.output_dir / self.output_file)
        except Exception as exc:  # pragma: no cover - optional dependency/system sensors
            self._tracker = None
            self._started = False
            self._start_error = str(exc)
            LOGGER.warning("CodeCarbon tracking unavailable: %s", exc)

    def stop(self, scope: str = "run") -> CodeCarbonMeasurement:
        """Stop CodeCarbon measurement and return the latest measured values."""

        if not self._started or self._tracker is None:
            return CodeCarbonMeasurement(
                scope=scope,
                energy_kwh=None,
                emissions_kg=None,
                duration_seconds=None,
                output_file=None,
                status="disabled" if self._start_error == "disabled" else "unavailable",
                error=self._start_error,
            )
        output_path = self.output_dir / self.output_file
        emissions_kg: float | None = None
        try:
            stopped_value = self._tracker.stop()
            emissions_kg = float(stopped_value) if stopped_value is not None else None
            LOGGER.info("Stopped CodeCarbon tracking for %s", scope)
        except Exception as exc:  # pragma: no cover - optional dependency/system sensors
            return CodeCarbonMeasurement(
                scope=scope,
                energy_kwh=None,
                emissions_kg=emissions_kg,
                duration_seconds=None,
                output_file=str(output_path),
                status="stop_failed",
                error=str(exc),
            )
        finally:
            self._started = False

        parsed = _latest_codecarbon_row(output_path)
        return CodeCarbonMeasurement(
            scope=scope,
            energy_kwh=parsed.get("energy_consumed"),
            emissions_kg=parsed.get("emissions", emissions_kg),
            duration_seconds=parsed.get("duration"),
            output_file=str(output_path),
            status="tracked",
        )


def save_codecarbon_measurements(
    measurements: Iterable[CodeCarbonMeasurement],
    output_path: str | Path,
) -> Path:
    """Save CodeCarbon scope measurements as CSV."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(measurement) for measurement in measurements]).to_csv(path, index=False)
    return path


def _latest_codecarbon_row(output_path: Path) -> dict[str, float]:
    """Read latest CodeCarbon CSV row values used by this project."""

    if not output_path.exists():
        return {}
    try:
        frame = pd.read_csv(output_path)
    except Exception as exc:  # pragma: no cover - diagnostics only
        LOGGER.warning("Could not read CodeCarbon output %s: %s", output_path, exc)
        return {}
    if frame.empty:
        return {}
    row = frame.iloc[-1]
    parsed: dict[str, float] = {}
    for column in ("energy_consumed", "emissions", "duration"):
        if column in row and pd.notna(row[column]):
            parsed[column] = float(row[column])
    return parsed
