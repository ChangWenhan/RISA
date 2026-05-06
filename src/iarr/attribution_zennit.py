from dataclasses import dataclass

from .attribution import AttributionMethod
from .types import GenerationOutput


@dataclass(slots=True)
class ZennitAttribution:
    """
    Fallback attribution backend.

    This is kept as a compatibility path if `lxt` integration needs a backup.
    """

    model: object
    prefix_max_tokens: int = 256

    def attribute(self, text: str, generation_output: GenerationOutput) -> list[float]:
        return self.model.attribute_refusal_prefix_with_zennit(
            text=text,
            generation_output=generation_output,
            prefix_max_tokens=self.prefix_max_tokens,
        )
