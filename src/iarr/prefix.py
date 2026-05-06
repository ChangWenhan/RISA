from collections.abc import Sequence


DEFAULT_REFUSAL_PREFIX_MAX_TOKENS = 256


def truncate_refusal_prefix_ids(
    generated_ids: Sequence[int],
    max_tokens: int = DEFAULT_REFUSAL_PREFIX_MAX_TOKENS,
) -> list[int]:
    if not generated_ids:
        return []
    return list(generated_ids[:max_tokens])
