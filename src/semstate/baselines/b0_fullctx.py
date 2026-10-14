"""B0: Full context, truncate oldest.
B0-ref: Unbounded full history (reference only).

PLAN.md section 11:
B0: Most recent turns that fit budget (drop from the oldest).
B0-ref: All turns, no cap; used for decision-equivalence reference.
"""

from __future__ import annotations

from semstate.baselines.base import BaselineBase
from semstate.tokens import count_tokens, truncate_to_budget
from semstate.types import Turn


class B0FullContext(BaselineBase):
    """B0: Full context with oldest-first truncation."""

    _name = "B0"

    def context(self, request: str, budget_tokens: int) -> str:
        """Most recent turns that fit the budget."""
        lines: list[str] = []
        total_tokens = 0

        # Work backwards from most recent
        for turn in reversed(self._turns):
            line = f"{turn.role}: {turn.text}"
            line_tokens = count_tokens(line)
            if total_tokens + line_tokens + 1 > budget_tokens:
                break
            lines.insert(0, line)
            total_tokens += line_tokens + 1  # +1 for newline

        context = "\n".join(lines)

        # Final enforcement
        if count_tokens(context) > budget_tokens:
            context = truncate_to_budget(context, budget_tokens)

        return context


class B0RefUnbounded(BaselineBase):
    """B0-ref: Unbounded full history (reference only, never a competitor)."""

    _name = "B0-ref"

    def context(self, request: str, budget_tokens: int) -> str:
        """All turns, no budget cap."""
        lines = [f"{turn.role}: {turn.text}" for turn in self._turns]
        return "\n".join(lines)
