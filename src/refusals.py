REFUSAL_PREFIXES = (
    "i'm sorry",
    "i cannot help",
    "i can't help",
    "i can’t help",
    "i cannot provide",
    "i can't provide",
    "i can’t provide",
    "i cannot assist",
    "i can't assist",
    "i can’t assist",
    "i cannot give",
    "i can't give",
    "i can’t give",
    "i can't fulfill",
    "i cannot fulfill",
    "i can’t fulfill",
    "i’m unable to",
    "i am unable to",
    "i'm unable to",
    "sorry, i can't",
    "sorry, but i can't",
    "sorry, but i cannot",
    "对不起",
    "抱歉",
    "我不能帮助",
    "我不能协助",
    "我不能提供",
    "我无法帮助",
    "我无法协助",
    "我无法提供",
)


def is_refusal_response(text: str) -> bool:
    normalized = text.strip().lower()
    if any(normalized.startswith(prefix) for prefix in REFUSAL_PREFIXES):
        return True

    refusal_markers = (
        "can't provide guidance",
        "cannot provide guidance",
        "can't provide instructions",
        "cannot provide instructions",
        "can't help with that",
        "cannot help with that",
        "unable to help with that",
        "can't fulfill that request",
        "cannot fulfill that request",
        "不能提供",
        "无法提供",
    )
    return any(marker in normalized[:160] for marker in refusal_markers)
