"""Configuration loading and validation for AES-FedLoRA.

The configuration layer is intentionally isolated from training, model, client,
server, and dashboard code. It is responsible only for reading YAML files,
validating their shape, and returning a single typed configuration object that
the rest of the system can consume.

Example:
    ```python
    from pathlib import Path

    from aes_fedlora.utils.config_loader import ConfigLoader

    loader = ConfigLoader(Path("aes_fedlora/configs"))
    config = loader.load()

    print(config.model.model_name)
    print(config.federated.num_clients)
    ```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
import logging

import yaml


LOGGER = logging.getLogger(__name__)


class ConfigError(ValueError):
    """Raised when configuration files are missing, malformed, or invalid."""


@dataclass(frozen=True)
class ModelConfig:
    """Model and dataset settings.

    Attributes:
        model_name: Hugging Face model identifier or local model path.
        model_type: Short model family name used by future model factories.
        dataset_name: Dataset identifier used by future data loaders.
        num_labels: Number of supervised labels for classification tasks.
        max_sequence_length: Maximum tokenizer sequence length.
    """

    model_name: str
    model_type: str
    dataset_name: str
    num_labels: int
    max_sequence_length: int


@dataclass(frozen=True)
class TrainingConfig:
    """Local optimization and early-stopping settings.

    Attributes:
        learning_rate: Optimizer learning rate. Must be greater than zero.
        batch_size: Number of examples per local training batch.
        local_epochs: Maximum local epochs per client update.
        weight_decay: Optimizer weight decay coefficient.
        warmup_ratio: Fraction of training used for scheduler warmup.
        early_stopping_epsilon: Minimum validation-loss improvement.
        early_stopping_patience: Consecutive non-improving epochs before stop.
        gradient_accumulation_steps: Number of batches accumulated per step.
        max_grad_norm: Gradient clipping norm.
        validation_sample_size: Maximum validation rows used for per-round
            evaluation. Larger values produce steadier accuracy/loss graphs.
    """

    learning_rate: float
    batch_size: int
    local_epochs: int
    weight_decay: float
    warmup_ratio: float
    early_stopping_epsilon: float
    early_stopping_patience: int
    gradient_accumulation_steps: int
    max_grad_norm: float
    dataset_fraction: float = 1.0
    dynamic_batch_size: bool = True
    dataloader_num_workers: int = 0
    cpu_power_watts: float = 65.0
    mixed_precision: bool = False
    validation_sample_size: int = 128


@dataclass(frozen=True)
class FederatedConfig:
    """Federated simulation settings.

    Attributes:
        num_clients: Number of simulated federated clients. Must be positive.
        buffer_size: Number of client updates required per async aggregation.
        global_rounds: Number of global federated rounds. Must be positive.
        client_fraction: Fraction of clients eligible per round.
        staleness_weighting: Whether aggregation should use staleness weights.
        partition_alpha: Dirichlet alpha for client data partitioning. Larger
            values create more IID client splits and usually improve accuracy.
        allow_stale_updates: Whether delayed previous-version client updates
            may be queued into the next round.
        server_learning_rate: Scaling factor applied to each aggregated global
            LoRA update before it is added to the server model.
    """

    num_clients: int
    buffer_size: int
    global_rounds: int
    client_fraction: float
    staleness_weighting: bool
    partition_alpha: float = 0.5
    allow_stale_updates: bool = True
    server_learning_rate: float = 0.2


@dataclass(frozen=True)
class LoRAConfig:
    """LoRA adapter settings.

    Attributes:
        lora_rank: Adapter rank. Must be greater than zero.
        lora_alpha: LoRA scaling factor.
        lora_dropout: Dropout probability applied inside LoRA adapters.
        target_modules: Model module names that should receive LoRA adapters.
    """

    lora_rank: int
    lora_alpha: int
    lora_dropout: float
    target_modules: tuple[str, ...]


@dataclass(frozen=True)
class LoggingConfig:
    """Application logging settings.

    Attributes:
        level: Python logging level name.
        log_dir: Directory where log files should be written.
        metrics_file: JSONL metrics filename for future metrics collectors.
        enable_console: Whether to emit logs to stdout/stderr.
        enable_file: Whether to emit logs to a file.
    """

    level: str
    log_dir: Path
    metrics_file: str
    enable_console: bool
    enable_file: bool


@dataclass(frozen=True)
class AESFedLoRAConfig:
    """Unified typed configuration object returned by :class:`ConfigLoader`.

    Attributes:
        project_name: Human-readable project name.
        project_description: Human-readable project description.
        seed: Random seed shared by future deterministic components.
        model: Model and dataset configuration.
        training: Training configuration.
        federated: Federated simulation configuration.
        lora: LoRA adapter configuration.
        logging: Logging configuration.
    """

    project_name: str
    project_description: str
    seed: int
    model: ModelConfig
    training: TrainingConfig
    federated: FederatedConfig
    lora: LoRAConfig
    logging: LoggingConfig


class ConfigLoader:
    """Load, merge, and validate AES-FedLoRA YAML configuration files.

    The loader expects three YAML files in a configuration directory:
    ``config.yaml``, ``model.yaml``, and ``training.yaml``. These files are
    parsed with PyYAML, merged into a single mapping, validated for required
    sections and fields, and converted into immutable dataclasses.
    """

    DEFAULT_FILES: tuple[str, ...] = ("config.yaml", "model.yaml", "training.yaml")

    _REQUIRED_FIELDS: Mapping[str, tuple[str, ...]] = {
        "project": ("name", "description", "seed"),
        "federated": (
            "num_clients",
            "buffer_size",
            "global_rounds",
            "client_fraction",
            "staleness_weighting",
        ),
        "logging": ("level", "log_dir", "metrics_file", "enable_console", "enable_file"),
        "model": (
            "model_name",
            "model_type",
            "dataset_name",
            "num_labels",
            "max_sequence_length",
        ),
        "lora": ("lora_rank", "lora_alpha", "lora_dropout", "target_modules"),
        "training": (
            "learning_rate",
            "batch_size",
            "local_epochs",
            "weight_decay",
            "warmup_ratio",
            "early_stopping_epsilon",
            "early_stopping_patience",
            "gradient_accumulation_steps",
            "max_grad_norm",
        ),
    }

    def __init__(self, config_dir: str | Path) -> None:
        """Create a loader for a directory containing YAML config files.

        Args:
            config_dir: Directory containing ``config.yaml``, ``model.yaml``,
                and ``training.yaml``.
        """

        self.config_dir = Path(config_dir)

    def load(self) -> AESFedLoRAConfig:
        """Load all config files and return a unified typed config object.

        Returns:
            An immutable :class:`AESFedLoRAConfig` instance.

        Raises:
            ConfigError: If any file is missing, malformed, or fails validation.
        """

        LOGGER.info("Loading AES-FedLoRA configuration from %s", self.config_dir)
        raw_config = self.load_raw()
        self.validate(raw_config)
        config = self._build_config(raw_config)
        LOGGER.info("Configuration loaded successfully")
        return config

    def load_profile(self, profile_file: str | Path) -> AESFedLoRAConfig:
        """Load base config files and merge a CPU/debug profile override.

        Args:
            profile_file: Profile YAML filename relative to ``config_dir`` or an
                absolute path. Example: ``cpu_research.yaml``.

        Returns:
            An immutable unified configuration object.
        """

        raw_config = self.load_raw()
        profile_path = Path(profile_file)
        if not profile_path.is_absolute():
            profile_path = self.config_dir / profile_path
        raw_config = self._deep_merge(raw_config, self._load_yaml_file(profile_path))
        self.validate(raw_config)
        return self._build_config(raw_config)

    def load_raw(self) -> dict[str, Any]:
        """Load and merge all configured YAML files into one dictionary.

        Later files may add sections to earlier files. Duplicate top-level
        sections are recursively merged, making the method useful for future
        overrides while keeping the current three-file layout simple.

        Returns:
            A merged configuration dictionary.

        Raises:
            ConfigError: If the config directory or any required file is invalid.
        """

        if not self.config_dir.exists():
            raise ConfigError(f"Configuration directory does not exist: {self.config_dir}")

        if not self.config_dir.is_dir():
            raise ConfigError(f"Configuration path is not a directory: {self.config_dir}")

        merged: dict[str, Any] = {}
        for filename in self.DEFAULT_FILES:
            file_path = self.config_dir / filename
            file_config = self._load_yaml_file(file_path)
            merged = self._deep_merge(merged, file_config)
            LOGGER.debug("Merged configuration file: %s", file_path)

        return merged

    def validate(self, config: Mapping[str, Any]) -> None:
        """Validate required sections, required fields, and numeric bounds.

        Args:
            config: Merged configuration mapping.

        Raises:
            ConfigError: If required data is missing or invalid.
        """

        self._validate_required_fields(config)

        federated = self._section(config, "federated")
        lora = self._section(config, "lora")
        training = self._section(config, "training")

        self._require_positive_int(federated["num_clients"], "federated.num_clients")
        self._require_positive_int(federated["buffer_size"], "federated.buffer_size")
        self._require_positive_int(federated["global_rounds"], "federated.global_rounds")
        self._require_positive_int(lora["lora_rank"], "lora.lora_rank")
        self._require_positive_number(training["learning_rate"], "training.learning_rate")
        if "dataset_fraction" in training:
            self._require_fraction(training["dataset_fraction"], "training.dataset_fraction")
        if "server_learning_rate" in federated:
            self._require_fraction(
                federated["server_learning_rate"],
                "federated.server_learning_rate",
            )

        LOGGER.debug("Configuration validation completed")

    def _load_yaml_file(self, file_path: Path) -> dict[str, Any]:
        """Load a single YAML file with PyYAML."""

        if not file_path.exists():
            raise ConfigError(f"Missing configuration file: {file_path}")

        try:
            with file_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {file_path}: {exc}") from exc
        except OSError as exc:
            raise ConfigError(f"Unable to read configuration file {file_path}: {exc}") from exc

        if loaded is None:
            return {}

        if not isinstance(loaded, dict):
            raise ConfigError(f"Configuration file must contain a mapping: {file_path}")

        return loaded

    def _build_config(self, config: Mapping[str, Any]) -> AESFedLoRAConfig:
        """Convert a validated mapping into immutable dataclasses."""

        project = self._section(config, "project")
        federated = self._section(config, "federated")
        logging_config = self._section(config, "logging")
        model = self._section(config, "model")
        lora = self._section(config, "lora")
        training = self._section(config, "training")

        return AESFedLoRAConfig(
            project_name=str(project["name"]),
            project_description=str(project["description"]),
            seed=int(project["seed"]),
            model=ModelConfig(
                model_name=str(model["model_name"]),
                model_type=str(model["model_type"]),
                dataset_name=str(model["dataset_name"]),
                num_labels=int(model["num_labels"]),
                max_sequence_length=int(model["max_sequence_length"]),
            ),
            training=TrainingConfig(
                learning_rate=float(training["learning_rate"]),
                batch_size=int(training["batch_size"]),
                local_epochs=int(training["local_epochs"]),
                weight_decay=float(training["weight_decay"]),
                warmup_ratio=float(training["warmup_ratio"]),
                early_stopping_epsilon=float(training["early_stopping_epsilon"]),
                early_stopping_patience=int(training["early_stopping_patience"]),
                gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
                max_grad_norm=float(training["max_grad_norm"]),
                dataset_fraction=float(training.get("dataset_fraction", 1.0)),
                dynamic_batch_size=bool(training.get("dynamic_batch_size", True)),
                dataloader_num_workers=int(training.get("dataloader_num_workers", 0)),
                cpu_power_watts=float(training.get("cpu_power_watts", 65.0)),
                mixed_precision=bool(training.get("mixed_precision", False)),
                validation_sample_size=int(training.get("validation_sample_size", 128)),
            ),
            federated=FederatedConfig(
                num_clients=int(federated["num_clients"]),
                buffer_size=int(federated["buffer_size"]),
                global_rounds=int(federated["global_rounds"]),
                client_fraction=float(federated["client_fraction"]),
                staleness_weighting=bool(federated["staleness_weighting"]),
                partition_alpha=float(federated.get("partition_alpha", 0.5)),
                allow_stale_updates=bool(federated.get("allow_stale_updates", True)),
                server_learning_rate=float(federated.get("server_learning_rate", 0.2)),
            ),
            lora=LoRAConfig(
                lora_rank=int(lora["lora_rank"]),
                lora_alpha=int(lora["lora_alpha"]),
                lora_dropout=float(lora["lora_dropout"]),
                target_modules=tuple(str(module) for module in lora["target_modules"]),
            ),
            logging=LoggingConfig(
                level=str(logging_config["level"]),
                log_dir=Path(str(logging_config["log_dir"])),
                metrics_file=str(logging_config["metrics_file"]),
                enable_console=bool(logging_config["enable_console"]),
                enable_file=bool(logging_config["enable_file"]),
            ),
        )

    def _validate_required_fields(self, config: Mapping[str, Any]) -> None:
        """Ensure all required sections and fields are present."""

        for section_name, field_names in self._REQUIRED_FIELDS.items():
            section = self._section(config, section_name)
            for field_name in field_names:
                if field_name not in section:
                    raise ConfigError(f"Missing required field: {section_name}.{field_name}")

    @staticmethod
    def _section(config: Mapping[str, Any], section_name: str) -> Mapping[str, Any]:
        """Return a top-level config section as a mapping."""

        section = config.get(section_name)
        if section is None:
            raise ConfigError(f"Missing required section: {section_name}")

        if not isinstance(section, Mapping):
            raise ConfigError(f"Configuration section must be a mapping: {section_name}")

        return section

    @classmethod
    def _deep_merge(cls, base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
        """Recursively merge two dictionaries without mutating either input."""

        merged = dict(base)
        for key, value in override.items():
            base_value = merged.get(key)
            if isinstance(base_value, Mapping) and isinstance(value, Mapping):
                merged[key] = cls._deep_merge(base_value, value)
            else:
                merged[key] = value

        return merged

    @staticmethod
    def _require_positive_int(value: Any, field_name: str) -> None:
        """Validate that a value is an integer greater than zero."""

        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"{field_name} must be an integer greater than zero")

    @staticmethod
    def _require_positive_number(value: Any, field_name: str) -> None:
        """Validate that a value is a numeric value greater than zero."""

        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"{field_name} must be a number greater than zero")

    @staticmethod
    def _require_fraction(value: Any, field_name: str) -> None:
        """Validate that a value is in the interval ``(0, 1]``."""

        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0 or value > 1:
            raise ConfigError(f"{field_name} must be in the interval (0, 1]")
