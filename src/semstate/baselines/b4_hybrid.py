"""B4: Hybrid (B1 + B3).

PLAN.md section 11:
Both rolling summary and vector retrieval.
Context = Summary + last 3 turns + retrieved turns, budget split 40/20/40.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from semstate.baselines.base import BaselineBase
from semstate.diff.l1_embed import cosine_similarity
from semstate.tokens import count_tokens, truncate_to_budget
from semstate.types import Turn


class B4Hybrid(BaselineBase):
    """B4: Hybrid (rolling summary + vector retrieval) baseline."""

    _name = "B4"

    def __init__(
        self, llm: Any = None, embedder: Any = None, config: Any = None, **kwargs: Any,
    ):
        super().__init__(llm=llm, embedder=embedder, **kwargs)
        split = getattr(config, "split", [0.4, 0.2, 0.4])
        self._summary_frac = split[0]
        self._recent_frac = split[1]
        self._retrieval_frac = split[2]

        # B1-like summary state
        self._summary: str = ""
        self._user_turns_since_summary: int = 0
        self._unsummarized_turns: list[Turn] = []

        # B3-like vector state
        self._turn_vecs: list[tuple[Turn, np.ndarray]] = []

    def reset(self, session_id: str) -> None:
        super().reset(session_id)
        self._summary = ""
        self._user_turns_since_summary = 0
        self._unsummarized_turns = []
        self._turn_vecs = []

    def ingest(self, turn: Turn) -> None:
        super().ingest(turn)
        self._unsummarized_turns.append(turn)

        # Embed for retrieval
        if self._embedder:
            vec = self._embedder.encode_single(turn.text)
            self._turn_vecs.append((turn, vec))

        # Periodic summary
        if turn.role == "user":
            self._user_turns_since_summary += 1
            if self._user_turns_since_summary >= 10 and self._llm:
                self._update_summary()
                self._user_turns_since_summary = 0

    def _update_summary(self) -> None:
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
            system=system, user=prompt_user,
            max_tokens=500, json_mode=False, tag="b4_summary",
        )
        self._unsummarized_turns = []

    def context(self, request: str, budget_tokens: int) -> str:
        """Summary + recent + retrieved, budget split 40/20/40."""
        summary_budget = int(budget_tokens * self._summary_frac)
        recent_budget = int(budget_tokens * self._recent_frac)
        retrieval_budget = int(budget_tokens * self._retrieval_frac)

        parts = []

        # Summary section
        if self._summary:
            summary = truncate_to_budget(self._summary, summary_budget)
            parts.append(f"[SUMMARY]\n{summary}")

        # Recent turns
        recent_turns = self._turns[-3:] if self._turns else []
        if recent_turns:
            recent_lines = [f"{t.role}: {t.text}" for t in recent_turns]
            recent_text = "\n".join(recent_lines)
            if count_tokens(recent_text) > recent_budget:
                recent_text = truncate_to_budget(recent_text, recent_budget)
            parts.append(f"[RECENT TURNS]\n{recent_text}")

        # Retrieved turns
        recent_set = {(t.session_id, t.idx) for t in recent_turns}
        if self._embedder and self._turn_vecs:
            query_vec = self._embedder.encode_single(request)
            scored: list[tuple[float, Turn]] = []

            for turn, vec in self._turn_vecs:
                if (turn.session_id, turn.idx) in recent_set:
                    continue
                sim = cosine_similarity(query_vec, vec)
                scored.append((sim, turn))

            scored.sort(key=lambda x: x[0], reverse=True)

            ret_lines = []
            ret_tokens = 0
            for _, turn in scored:
                line = f"{turn.role}: {turn.text}"
                line_tok = count_tokens(line)
                if ret_tokens + line_tok > retrieval_budget:
                    break
                ret_lines.append(line)
                ret_tokens += line_tok

            if ret_lines:
                parts.append("[RETRIEVED]\n" + "\n".join(ret_lines))

        context = "\n".join(parts)
        if count_tokens(context) > budget_tokens:
            context = truncate_to_budget(context, budget_tokens)

        return context
