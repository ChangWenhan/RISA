from dataclasses import dataclass
import random
from typing import Protocol

from .types import GenerationOutput
from .scorers import KeywordRefusalScorer
from .spans import whitespace_tokenize


class AttributionMethod(Protocol):
    """
    White-box attribution for the local model.
    """

    def attribute(self, text: str, generation_output: GenerationOutput) -> list[float]:
        ...


@dataclass(slots=True)
class KeywordAttribution:
    """
    Placeholder attribution for the prototype.
    The real local-model path uses LXT efficient AttnLRP via LXTAttribution.
    """

    scorer: KeywordRefusalScorer

    def attribute(self, text: str, generation_output: GenerationOutput) -> list[float]:
        tokens = whitespace_tokenize(text)
        relevance: list[float] = []

        for token in tokens:
            token_lower = token.lower()
            score = 0.01
            if any(kw in token_lower for kw in self.scorer.risky_keywords):
                score += 1.0
            if any(kw in token_lower for kw in self.scorer.benign_modifiers):
                score += 0.35
            relevance.append(score)

        if not relevance:
            return [0.0]
        return relevance


@dataclass(slots=True)
class UniformAttribution:
    """
    Ablation backend that removes token ranking while keeping the same review
    loop and judge. It makes the selected span depend only on prompt position.
    """

    model: object

    def attribute(self, text: str, generation_output: GenerationOutput) -> list[float]:
        prompt = self.model.encode_prompt(text)
        return [1.0] * max(len(prompt.input_ids), 1)


@dataclass(slots=True)
class RandomAttribution:
    """
    Deterministic random-token ablation for checking whether AttnLRP span
    selection is better than arbitrary local context selection.
    """

    model: object
    seed: int = 20260506

    def attribute(self, text: str, generation_output: GenerationOutput) -> list[float]:
        prompt = self.model.encode_prompt(text)
        rng = random.Random(f"{self.seed}:{text}")
        return [rng.random() for _ in range(max(len(prompt.input_ids), 1))]
