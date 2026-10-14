"""B3: Vector memory (RAG-style).

PLAN.md section 11:
Embed each turn (chunk = turn).
Context = Last 3 turns + top-k turns by cosine to request until budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from semstate.baselines.base import BaselineBase
from semstate.diff.l1_embed import cosine_similarity
from semstate.tokens import count_tokens, truncate_to_budget
from semstate.types import Turn


class B3VectorMemory(BaselineBase):
    """B3: Vector memory (RAG-style) baseline."""

    _name = "B3"

    def __init__(self, embedder: Any = None, config: Any = None, **kwargs: Any):
        super().__init__(embedder=embedder, **kwargs)
        self._top_k = getattr(config, "top_k_turns", 8)
        self._always_recent = getattr(config, "always_recent", 3)
        self._turn_vecs: list[tuple[Turn, np.ndarray]] = []

    def reset(self, session_id: str) -> None:
        super().reset(session_id)
        self._turn_vecs = []

    def ingest(self, turn: Turn) -> None:
        super().ingest(turn)
        if self._embedder:
            vec = self._embedder.encode_single(turn.text)
            self._turn_vecs.append((turn, vec))

    def context(self, request: str, budget_tokens: int) -> str:
        """Last N turns + top-k turns by cosine to request."""
        if not self._turns:
            return ""

        # Always include recent turns
        recent = self._turns[-self._always_recent:]
        recent_set = {(t.session_id, t.idx) for t in recent}

        # Retrieve by cosine similarity
        retrieved: list[Turn] = []
        if self._embedder and self._turn_vecs:
            query_vec = self._embedder.encode_single(request)
            scored: list[tuple[float, Turn]] = []

            for turn, vec in self._turn_vecs:
                if (turn.session_id, turn.idx) in recent_set:
                    continue
                sim = cosine_similarity(query_vec, vec)
                scored.append((sim, turn))

            scored.sort(key=lambda x: x[0], reverse=True)
            retrieved = [t for _, t in scored[:self._top_k]]

        # Build context
        parts = []

        if recent:
            recent_lines = [f"{t.role}: {t.text}" for t in recent]
            parts.append("[RECENT TURNS]\n" + "\n".join(recent_lines))

        if retrieved:
            ret_lines = [f"{t.role}: {t.text}" for t in retrieved]
            parts.append("[RETRIEVED]\n" + "\n".join(ret_lines))

        context = "\n".join(parts)

        # Budget enforcement
        while count_tokens(context) > budget_tokens and retrieved:
            retrieved.pop()
            parts = []
            if recent:
                recent_lines = [f"{t.role}: {t.text}" for t in recent]
                parts.append("[RECENT TURNS]\n" + "\n".join(recent_lines))
            if retrieved:
                ret_lines = [f"{t.role}: {t.text}" for t in retrieved]
                parts.append("[RETRIEVED]\n" + "\n".join(ret_lines))
            context = "\n".join(parts)

        if count_tokens(context) > budget_tokens:
            context = truncate_to_budget(context, budget_tokens)

        return context
