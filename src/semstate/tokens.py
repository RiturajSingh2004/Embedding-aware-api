"""Token counting utility using tiktoken.

Uses cl100k_base as the single tokenizer across all systems and budgets
for fair comparison (PLAN.md section 3, ADR-009).
"""

from __future__ import annotations

import tiktoken

# Module-level singleton — loaded once, reused everywhere
_ENCODING: tiktoken.Encoding | None = None


def _get_encoding() -> tiktoken.Encoding:
    """Lazily load the tiktoken encoding."""
    global _ENCODING
    if _ENCODING is None:
        _ENCODING = tiktoken.get_encoding("cl100k_base")
    return _ENCODING


def count_tokens(text: str) -> int:
    """Count the number of tokens in a text string.

    Uses cl100k_base encoding (GPT-4 / Claude tokenizer approximation).
    This is the authoritative token counter for all budget calculations.
    """
    if not text:
        return 0
    enc = _get_encoding()
    return len(enc.encode(text, disallowed_special=()))


def truncate_to_budget(text: str, budget: int) -> str:
    """Truncate text to fit within a token budget.

    Returns the text decoded from the first `budget` tokens.
    """
    if not text:
        return ""
    enc = _get_encoding()
    tokens = enc.encode(text, disallowed_special=())
    if len(tokens) <= budget:
        return text
    return enc.decode(tokens[:budget])
