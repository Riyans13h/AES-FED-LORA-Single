"""Dataset preprocessing helpers for classification and instruction data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import logging


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Preprocessor:
    """Normalize raw dataset examples before tokenization.

    The class is deliberately stateless so it can be reused in Hugging Face
    ``Dataset.map`` calls and unit tests.
    """

    instruction_template: str = (
        "### Instruction:\n\n{instruction}\n\n"
        "### Input:\n\n{input}\n\n"
        "### Response:\n\n{output}"
    )

    def preprocess_classification(self, example: Mapping[str, Any]) -> dict[str, Any]:
        """Extract text and label fields from a classification example.

        Args:
            example: Raw example containing a text-like field and ``label``.

        Returns:
            A normalized mapping with ``text`` and ``labels``.

        Raises:
            KeyError: If no supported text field or label field exists.
        """

        text = self._extract_text(example)
        if "label" not in example:
            raise KeyError("Classification example must contain a 'label' field")

        return {"text": text, "labels": int(example["label"])}

    def preprocess_instruction(self, example: Mapping[str, Any]) -> dict[str, str]:
        """Format an instruction-following example into a single prompt.

        Args:
            example: Raw example with ``instruction``, ``input``, and ``output``.

        Returns:
            A mapping containing the formatted ``text`` prompt.
        """

        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "")).strip()
        output = str(example.get("output", "")).strip()
        prompt = self.format_instruction_prompt(instruction, input_text, output)
        return {"text": prompt}

    def format_instruction_prompt(self, instruction: str, input_text: str, output: str) -> str:
        """Build the canonical AES-FedLoRA instruction prompt."""

        return self.instruction_template.format(
            instruction=instruction,
            input=input_text,
            output=output,
        )

    @staticmethod
    def _extract_text(example: Mapping[str, Any]) -> str:
        """Extract text from common Hugging Face classification schemas."""

        for field_name in ("text", "sentence", "content"):
            value = example.get(field_name)
            if value is not None:
                return str(value)

        raise KeyError("Classification example must contain text, sentence, or content")
