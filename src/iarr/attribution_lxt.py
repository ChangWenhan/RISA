from dataclasses import dataclass

from .attribution import AttributionMethod
from .types import GenerationOutput


@dataclass(slots=True)
class LXTAttribution:
    """
    Primary attribution backend.

    `TransformersLocalModel` applies `lxt.efficient.monkey_patch` to the
    local Llama model. LXT's efficient AttnLRP implementation modifies the
    backward relevance rules and then reads input-token relevance with a
    gradient-times-input style extraction.
    """

    model: object
    prefix_max_tokens: int = 256

    def attribute(self, text: str, generation_output: GenerationOutput) -> list[float]:
        return self.model.attribute_refusal_prefix_with_lxt(
            text=text,
            generation_output=generation_output,
            prefix_max_tokens=self.prefix_max_tokens,
        )
