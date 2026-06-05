"""TinyLlama causal language model with LoRA adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import logging

import torch
from peft import PeftModel, TaskType
from transformers import AutoModelForCausalLM

from aes_fedlora.utils.config_loader import LoRAConfig, ModelConfig


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TinyLlamaLoRA:
    """Factory for TinyLlama instruction-tuning models with LoRA.

    Args:
        model_config: Typed model configuration.
        lora_config: Typed LoRA configuration.
        adapter_manager: Object responsible for PEFT adapter injection.
        torch_dtype: Optional dtype such as ``torch.float16`` or
            ``torch.bfloat16`` for memory-efficient loading.
        device_map: Optional Hugging Face device map.
        gradient_checkpointing: Whether to enable gradient checkpointing.
    """

    model_config: ModelConfig
    lora_config: LoRAConfig
    adapter_manager: object
    torch_dtype: torch.dtype | None = None
    device_map: str | dict[str, Any] | None = None
    gradient_checkpointing: bool = True

    def create_model(self) -> PeftModel:
        """Load TinyLlama and inject LoRA adapters.

        Returns:
            A PEFT model with only LoRA adapter parameters trainable.
        """

        LOGGER.info("Loading TinyLlama causal LM: %s", self.model_config.model_name)
        load_kwargs: dict[str, Any] = {}
        if self.torch_dtype is not None:
            load_kwargs["torch_dtype"] = self.torch_dtype
        if self.device_map is not None:
            load_kwargs["device_map"] = self.device_map

        model = AutoModelForCausalLM.from_pretrained(
            self.model_config.model_name,
            **load_kwargs,
        )
        if self.gradient_checkpointing:
            LOGGER.info("Enabling gradient checkpointing for TinyLlama")
            model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

        target_modules = tuple(self.lora_config.target_modules) or (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )
        return self.adapter_manager.inject_adapters(
            model=model,
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
        )
