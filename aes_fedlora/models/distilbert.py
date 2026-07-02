"""DistilBERT sequence-classification model with LoRA adapters."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from peft import PeftModel, TaskType
from transformers import AutoModelForSequenceClassification

from aes_fedlora.utils.config_loader import LoRAConfig, ModelConfig


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class DistilBERTLoRA:
    """Factory for DistilBERT sequence classification models with LoRA.

    Args:
        model_config: Typed model configuration.
        lora_config: Typed LoRA configuration.
        adapter_manager: Object responsible for PEFT adapter injection.
    """

    model_config: ModelConfig
    lora_config: LoRAConfig
    adapter_manager: object

    def create_model(self) -> PeftModel:
        """Load DistilBERT and inject LoRA adapters.

        Returns:
            A PEFT model with only LoRA adapter parameters trainable.
        """

        LOGGER.info("Loading transformer sequence classifier: %s", self.model_config.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_config.model_name,
            num_labels=self.model_config.num_labels,
        )
        target_modules = tuple(self.lora_config.target_modules) or ("q_lin", "v_lin")
        return self.adapter_manager.inject_adapters(
            model=model,
            task_type=TaskType.SEQ_CLS,
            target_modules=target_modules,
        )
