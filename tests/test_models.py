"""Tests for model loading, LoRA injection, and model statistics."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import torch
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
    LlamaConfig,
    LlamaForCausalLM,
)

from aes_fedlora.models.distilbert import DistilBERTLoRA
from aes_fedlora.models.lora_model import (
    LoRAAdapterManager,
    ModelStatistics,
    count_trainable_parameters,
)
from aes_fedlora.models.tinyllama import TinyLlamaLoRA
from aes_fedlora.utils.config_loader import LoRAConfig, ModelConfig


def _model_config(model_type: str = "distilbert") -> ModelConfig:
    """Create a small reusable model config for tests."""

    return ModelConfig(
        model_name="local-test-model",
        model_type=model_type,
        dataset_name="test",
        num_labels=2,
        max_sequence_length=16,
    )


def _distilbert_lora_config() -> LoRAConfig:
    """Create DistilBERT LoRA config for tests."""

    return LoRAConfig(
        lora_rank=2,
        lora_alpha=4,
        lora_dropout=0.0,
        target_modules=("q_lin", "v_lin"),
    )


def _tinyllama_lora_config() -> LoRAConfig:
    """Create TinyLlama LoRA config for tests."""

    return LoRAConfig(
        lora_rank=2,
        lora_alpha=4,
        lora_dropout=0.0,
        target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
    )


def _tiny_distilbert() -> DistilBertForSequenceClassification:
    """Build a tiny DistilBERT model without network access."""

    config = DistilBertConfig(
        vocab_size=64,
        n_layers=1,
        dim=32,
        hidden_dim=64,
        n_heads=4,
        num_labels=2,
    )
    return DistilBertForSequenceClassification(config)


def _tiny_llama() -> LlamaForCausalLM:
    """Build a tiny Llama model without network access."""

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
    )
    return LlamaForCausalLM(config)


def test_distilbert_lora_loads_and_forward_pass_works(monkeypatch: object) -> None:
    """DistilBERT factory should inject LoRA and support a forward pass."""

    from aes_fedlora.models import distilbert

    monkeypatch.setattr(
        distilbert.AutoModelForSequenceClassification,
        "from_pretrained",
        Mock(return_value=_tiny_distilbert()),
    )
    model = DistilBERTLoRA(
        model_config=_model_config(),
        lora_config=_distilbert_lora_config(),
        adapter_manager=LoRAAdapterManager(rank=2, alpha=4, dropout=0.0),
    ).create_model()

    assert count_trainable_parameters(model) > 0
    assert any("lora_" in name for name, _ in model.named_parameters())
    assert all(
        ("lora_" in name) == parameter.requires_grad
        for name, parameter in model.named_parameters()
    )

    outputs = model(
        input_ids=torch.randint(0, 64, (2, 8)),
        attention_mask=torch.ones((2, 8), dtype=torch.long),
        labels=torch.tensor([0, 1]),
    )
    assert outputs.logits.shape == (2, 2)
    assert outputs.loss is not None


def test_tinyllama_lora_loads_and_forward_pass_works(monkeypatch: object) -> None:
    """TinyLlama factory should inject LoRA and support a forward pass."""

    from aes_fedlora.models import tinyllama

    monkeypatch.setattr(
        tinyllama.AutoModelForCausalLM,
        "from_pretrained",
        Mock(return_value=_tiny_llama()),
    )
    model = TinyLlamaLoRA(
        model_config=_model_config(model_type="tinyllama"),
        lora_config=_tinyllama_lora_config(),
        adapter_manager=LoRAAdapterManager(rank=2, alpha=4, dropout=0.0),
        gradient_checkpointing=False,
    ).create_model()

    assert count_trainable_parameters(model) > 0
    assert any("lora_" in name for name, _ in model.named_parameters())
    assert all(
        ("lora_" in name) == parameter.requires_grad
        for name, parameter in model.named_parameters()
    )

    outputs = model(
        input_ids=torch.randint(0, 64, (2, 8)),
        attention_mask=torch.ones((2, 8), dtype=torch.long),
        labels=torch.randint(0, 64, (2, 8)),
    )
    assert outputs.logits.shape[:2] == (2, 8)
    assert outputs.loss is not None


def test_model_statistics_generated(tmp_path: Path, monkeypatch: object) -> None:
    """Model statistics should be generated and saved to JSON."""

    from aes_fedlora.models import distilbert

    monkeypatch.setattr(
        distilbert.AutoModelForSequenceClassification,
        "from_pretrained",
        Mock(return_value=_tiny_distilbert()),
    )
    model = DistilBERTLoRA(
        model_config=_model_config(),
        lora_config=_distilbert_lora_config(),
        adapter_manager=LoRAAdapterManager(rank=2, alpha=4, dropout=0.0),
    ).create_model()

    stats = ModelStatistics.from_model(model)
    output_path = stats.save(tmp_path / "model_stats.json")

    assert output_path.exists()
    assert stats.total_parameters > 0
    assert stats.trainable_parameters == stats.lora_parameters
    assert stats.frozen_parameters > 0
    assert stats.trainable_percentage > 0
