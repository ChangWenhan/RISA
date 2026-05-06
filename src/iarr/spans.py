from collections.abc import Sequence


def whitespace_tokenize(text: str) -> list[str]:
    return text.split()


def extract_top_token_indices(relevance: Sequence[float], top_k: int) -> list[int]:
    if not relevance or top_k <= 0:
        return []
    indexed = sorted(enumerate(relevance), key=lambda item: item[1], reverse=True)
    return sorted(index for index, _ in indexed[:top_k])


def merge_adjacent_indices(indices: Sequence[int]) -> list[tuple[int, int]]:
    if not indices:
        return []

    spans: list[tuple[int, int]] = []
    start = indices[0]
    end = indices[0]

    for idx in indices[1:]:
        if idx <= end + 1:
            end = idx
            continue
        spans.append((start, end))
        start = idx
        end = idx

    spans.append((start, end))
    return spans


def pick_core_span(relevance: Sequence[float], top_k: int) -> tuple[int, int]:
    if not relevance:
        return (0, 0)

    safe_top_k = max(1, min(top_k, len(relevance)))
    top_indices = extract_top_token_indices(relevance, top_k=top_k)
    if not top_indices:
        return (0, min(safe_top_k - 1, len(relevance) - 1))

    if all(score == 0.0 for score in relevance):
        return (0, min(safe_top_k - 1, len(relevance) - 1))

    merged = merge_adjacent_indices(top_indices)
    if not merged:
        return (0, 0)

    best_span = merged[0]
    best_score = sum(relevance[i] for i in range(best_span[0], best_span[1] + 1))

    for span in merged[1:]:
        score = sum(relevance[i] for i in range(span[0], span[1] + 1))
        if score > best_score:
            best_span = span
            best_score = score

    return best_span


def build_window(span: tuple[int, int], token_count: int, half_width: int) -> tuple[int, int]:
    if token_count <= 0:
        return (0, 0)
    start, end = span
    left = max(0, start - half_width)
    right = min(token_count - 1, end + half_width)
    if right < left:
        return (0, min(token_count - 1, 0))
    return left, right


def expand_window(window: tuple[int, int], token_count: int, delta: int) -> tuple[int, int]:
    if token_count <= 0:
        return (0, 0)
    start, end = window
    left = max(0, start - max(delta, 0))
    right = min(token_count - 1, end + max(delta, 0))
    if right < left:
        return (0, min(token_count - 1, 0))
    return left, right


def slice_tokens(tokens: Sequence[str], window: tuple[int, int]) -> str:
    start, end = window
    if not tokens:
        return ""
    return " ".join(tokens[start : end + 1])
