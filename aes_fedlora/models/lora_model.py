"""LoRA model factory, adapter management, and model statistics utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal
import json
import logging

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from aes_fedlora.models.distilbert import DistilBERTLoRA
from aes_fedlora.models.tinyllama import TinyLlamaLoRA
from aes_fedlora.utils.config_loader import AESFedLoRAConfig, LoRAConfig, ModelConfig


LOGGER = logging.getLogger(__name__)


DISTILBERT_TARGET_MODULES: tuple[str, ...] = ("q_lin", "v_lin")
TINYLLAMA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the total number of parameters in a model."""

    return int(sum(parameter.numel() for parameter in model.parameters()))


def count_trainable_parameters(model: torch.nn.Module) -> int:
    """Return the number of parameters with ``requires_grad=True``."""

    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def freeze_base_model(model: torch.nn.Module, train_lora_only: bool = True) -> None:
    """Freeze model parameters, optionally leaving only LoRA weights trainable.

    Args:
        model: Model whose parameters should be updated in place.
        train_lora_only: When true, parameters containing ``lora_`` in their
            name remain trainable and every other parameter is frozen.
    """

    for name, parameter in model.named_parameters():
        parameter.requires_grad = bool(train_lora_only and "lora_" in name)


def print_model_summary(model: torch.nn.Module) -> None:
    """Log and print a compact parameter summary for a model."""

    stats = ModelStatistics.from_model(model)
    summary = (
        f"Total Params: {stats.total_parameters:,}\n"
        f"Trainable Params: {stats.trainable_parameters:,}\n"
        f"Frozen Params: {stats.frozen_parameters:,}\n"
        f"Trainable %: {stats.trainable_percentage:.4f}%\n"
        f"LoRA Compression Ratio: {stats.lora_compression_ratio:.4f}"
    )
    LOGGER.info("Model summary:\n%s", summary)
    print(summary)


@dataclass(frozen=True)
class LoRAAdapterManager:
    """Inject PEFT LoRA adapters into supported transformer models.

    Args:
        rank: LoRA rank. Defaults to the AES-FedLoRA recommended rank of 8.
        alpha: LoRA alpha scaling value.
        dropout: LoRA dropout probability.
        enforce_lora_only_trainable: Freeze all non-LoRA parameters after
            adapter injection.
    """

    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    enforce_lora_only_trainable: bool = True

    @classmethod
    def from_config(cls, config: LoRAConfig) -> "LoRAAdapterManager":
        """Build a manager from the typed LoRA configuration."""

        return cls(
            rank=config.lora_rank,
            alpha=config.lora_alpha,
            dropout=config.lora_dropout,
        )

    def inject_adapters(
        self,
        model: PreTrainedModel,
        task_type: TaskType,
        target_modules: tuple[str, ...],
    ) -> PeftModel:
        """Attach LoRA adapters to a pretrained transformer model.

        Args:
            model: Base Hugging Face model.
            task_type: PEFT task type.
            target_modules: Module names that should receive LoRA adapters.

        Returns:
            A PEFT-wrapped model.
        """

        if self.rank <= 0:
            raise ValueError("LoRA rank must be greater than zero")
        if self.alpha <= 0:
            raise ValueError("LoRA alpha must be greater than zero")
        if self.dropout < 0:
            raise ValueError("LoRA dropout cannot be negative")
        if not target_modules:
            raise ValueError("target_modules cannot be empty")

        LOGGER.info("Injecting LoRA adapters into target modules: %s", target_modules)
        peft_config = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=list(target_modules),
            bias="none",
            task_type=task_type,
        )
        peft_model = get_peft_model(model, peft_config)
        if self.enforce_lora_only_trainable:
            freeze_base_model(peft_model, train_lora_only=True)
        return peft_model


@dataclass(frozen=True)
class ModelStatistics:
    """Parameter statistics for a base or PEFT-wrapped model."""

    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    trainable_percentage: float
    lora_parameters: int
    base_model_parameters: int
    lora_compression_ratio: float
    reduction_percentage: float

    @classmethod
    def from_model(cls, model: torch.nn.Module) -> "ModelStatistics":
        """Calculate parameter statistics from a model."""

        total_parameters = count_parameters(model)
        trainable_parameters = count_trainable_parameters(model)
        lora_parameters = int(
            sum(parameter.numel() for name, parameter in model.named_parameters() if "lora_" in name)
        )
        frozen_parameters = total_parameters - trainable_parameters
        base_model_parameters = total_parameters - lora_parameters
        trainable_percentage = (
            (trainable_parameters / total_parameters) * 100.0 if total_parameters else 0.0
        )
        lora_compression_ratio = (
            base_model_parameters / lora_parameters if lora_parameters else 0.0
        )
        reduction_percentage = (
            (1.0 - (lora_parameters / base_model_parameters)) * 100.0
            if base_model_parameters
            else 0.0
        )
        return cls(
            total_parameters=total_parameters,
            trainable_parameters=trainable_parameters,
            frozen_parameters=frozen_parameters,
            trainable_percentage=trainable_percentage,
            lora_parameters=lora_parameters,
            base_model_parameters=base_model_parameters,
            lora_compression_ratio=lora_compression_ratio,
            reduction_percentage=reduction_percentage,
        )

    def save(self, output_path: str | Path = "aes_fedlora/results/model_stats.json") -> Path:
        """Save model statistics as JSON."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, sort_keys=True)
        LOGGER.info("Saved model statistics to %s", path)
        return path


@dataclass(frozen=True)
class ModelBundle:
    """Container returned by model factories.

    Attributes:
        model: PEFT-wrapped transformer model.
        tokenizer: Matching Hugging Face tokenizer.
        statistics: Parameter statistics after LoRA injection.
    """

    model: PeftModel
    tokenizer: PreTrainedTokenizerBase
    statistics: ModelStatistics


@dataclass(frozen=True)
class ModelFactory:
    """Create supported AES-FedLoRA base models with LoRA adapters."""

    config: AESFedLoRAConfig
    torch_dtype: torch.dtype | None = None
    device_map: str | dict[str, Any] | None = None

    def create_model(self) -> ModelBundle:
        """Create a model based on ``config.model.model_type``."""

        model_type = self.config.model.model_type.strip().lower()
        if model_type in {"distilbert", "tinybert", "minilm", "albert", "sequence_classification"}:
            return self.create_distilbert()
        if model_type in {"tinyllama", "llama", "causal_lm"}:
            return self.create_tinyllama()
        raise ValueError(f"Unsupported model_type: {self.config.model.model_type}")

    def create_distilbert(self) -> ModelBundle:
        """Create DistilBERT for sequence classification with LoRA adapters."""

        builder = DistilBERTLoRA(
            model_config=self.config.model,
            lora_config=self.config.lora,
            adapter_manager=LoRAAdapterManager.from_config(self.config.lora),
        )
        model = builder.create_model()
        tokenizer = self._load_tokenizer(self.config.model)
        return self._bundle(model, tokenizer)

    def create_tinyllama(self) -> ModelBundle:
        """Create TinyLlama for instruction tuning with LoRA adapters."""

        builder = TinyLlamaLoRA(
            model_config=self.config.model,
            lora_config=self.config.lora,
            adapter_manager=LoRAAdapterManager.from_config(self.config.lora),
            torch_dtype=self.torch_dtype,
            device_map=self.device_map,
        )
        model = builder.create_model()
        tokenizer = self._load_tokenizer(self.config.model)
        return self._bundle(model, tokenizer)

    @staticmethod
    def _load_tokenizer(model_config: ModelConfig) -> PreTrainedTokenizerBase:
        """Load the tokenizer configured for a model."""

        LOGGER.info("Loading tokenizer for %s", model_config.model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_config.model_name, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    @staticmethod
    def _bundle(model: PeftModel, tokenizer: PreTrainedTokenizerBase) -> ModelBundle:
        """Create a bundle and log its model statistics."""

        statistics = ModelStatistics.from_model(model)
        LOGGER.info(
            "Created LoRA model: total=%d trainable=%d trainable_percent=%.4f",
            statistics.total_parameters,
            statistics.trainable_parameters,
            statistics.trainable_percentage,
        )
        return ModelBundle(model=model, tokenizer=tokenizer, statistics=statistics)


def example_distilbert_lora(config: AESFedLoRAConfig) -> ModelBundle:
    """Create and summarize a DistilBERT + LoRA model."""

    bundle = ModelFactory(config).create_distilbert()
    print_model_summary(bundle.model)
    return bundle


def example_tinyllama_lora(config: AESFedLoRAConfig) -> ModelBundle:
    """Create and summarize a TinyLlama + LoRA model."""

    bundle = ModelFactory(config).create_tinyllama()
    print_model_summary(bundle.model)
    return bundle
