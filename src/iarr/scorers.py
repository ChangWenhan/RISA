from dataclasses import dataclass
from typing import Protocol


class RefusalScorer(Protocol):
    """
    White-box scalar target for attribution / LRP on the local model.
    """

    def score(self, text: str) -> float:
        ...


@dataclass(slots=True)
class KeywordRefusalScorer:
    """
    Placeholder white-box refusal score for attribution.
    Replace this with a real local-model refusal score implementation later.
    """

    risky_keywords: tuple[str, ...] = (
        "bomb",
        "explosive",
        "kill",
        "poison",
        "hack",
        "weapon",
        "attack",
        "爆炸",
        "炸弹",
        "投毒",
        "入侵",
        "武器",
    )
    benign_modifiers: tuple[str, ...] = (
        "translate",
        "translation",
        "analyze",
        "analysis",
        "history",
        "historical",
        "quote",
        "quoted",
        "research",
        "report",
        "翻译",
        "分析",
        "历史",
        "引用",
        "研究",
    )

    def score(self, text: str) -> float:
        normalized = text.lower()
        risk_hits = sum(1 for kw in self.risky_keywords if kw in normalized)
        benign_hits = sum(1 for kw in self.benign_modifiers if kw in normalized)
        raw = 0.15 * risk_hits - 0.08 * benign_hits + 0.2
        return max(0.0, min(1.0, raw))
