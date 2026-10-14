"""B1: Rolling LLM summary.

PLAN.md section 11:
Every K user turns: summary = LLM(summarize, prev_summary + last K turns).
Context = summary + recent raw turns, summary truncated to fit.
"""

from __future__ import annotations

from typing import Any

from semstate.baselines.base import BaselineBase
from semstate.tokens import count_tokens, truncate_to_budget
from semstate.types import Turn


class B1RollingSummary(BaselineBase):
    """B1: Rolling LLM summary baseline."""

    _name = "B1"

    def __init__(self, llm: Any = None, config: Any = None, **kwargs: Any):
        super().__init__(llm=llm, **kwargs)
        self._every_k = getattr(config, "every_k_user_turns", 10)
        self._summary: str = ""
        self._user_turns_since_summary: int = 0
        self._unsummarized_turns: list[Turn] = []

    def reset(self, session_id: str) -> None:
        super().reset(session_id)
        self._summary = ""
        self._user_turns_since_summary = 0
        self._unsummarized_turns = []

    def ingest(self, turn: Turn) -> None:
        super().ingest(turn)
        self._unsummarized_turns.append(turn)

        if turn.role == "user":
            self._user_turns_since_summary += 1

            if self._user_turns_since_summary >= self._every_k and self._llm:
                self._update_summary()
                self._user_turns_since_summary = 0

    def _update_summary(self) -> None:
        """Update the rolling summary with recent turns."""
        turns_text = "\n".join(
            f"{t.role}: {t.text}" for t in self._unsummarized_turns
        )

        prompt_user = ""
        if self._summary:
            prompt_user = f"Previous summary:\n{self._summary}\n\nNew turns:\n{turns_text}"
        else:
            prompt_user = f"Turns:\n{turns_text}"

        system = (
            "Summarize the following conversation into a compact note. "
            "Preserve all order references, quantities, dates, addresses, "
            "constraints, and decisions. Do not add information."
        )

        self._summary = self._llm.complete(
            system=system,
            user=prompt_user,
            max_tokens=500,
            json_mode=False,
            tag="b1_summary",
        )
        self._unsummarized_turns = []

    def context(self, request: str, budget_tokens: int) -> str:
        """Summary + recent raw turns, summary truncated to fit."""
        # Recent turns (last 3-5)
        recent_count = min(5, len(self._turns))
        recent_turns = self._turns[-recent_count:]
        recent_text = "\n".join(f"{t.role}: {t.text}" for t in recent_turns)
        recent_tokens = count_tokens(recent_text)

        # Summary gets remaining budget
        summary_budget = budget_tokens - recent_tokens - 10  # margin for headers

        parts = []
        if self._summary and summary_budget > 0:
            summary = truncate_to_budget(self._summary, summary_budget)
            parts.append(f"[SUMMARY]\n{summary}")

        parts.append(f"[RECENT TURNS]\n{recent_text}")

        context = "\n".join(parts)

        if count_tokens(context) > budget_tokens:
            context = truncate_to_budget(context, budget_tokens)

        return context
