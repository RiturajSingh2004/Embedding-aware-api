"""B2: Key-value slots.

PLAN.md section 11:
Same extractor as ours; kv[slot_key] = value (latest overwrites).
Slotless items appended to a list keyed by normalized text.
Context = JSON dump of kv + list, truncated to budget.
"""

from __future__ import annotations

import json
from typing import Any

from semstate.baselines.base import BaselineBase
from semstate.ingest.extractor import extract
from semstate.tokens import count_tokens, truncate_to_budget
from semstate.types import Turn


class B2KeyValue(BaselineBase):
    """B2: Key-value slot memory baseline."""

    _name = "B2"

    def __init__(self, llm: Any = None, **kwargs: Any):
        super().__init__(llm=llm, **kwargs)
        self._kv: dict[str, Any] = {}      # slot_key → value
        self._slotless: dict[str, str] = {}  # normalized_text → original_text
        self._items_list: list[str] = []     # ordered slotless items

    def reset(self, session_id: str) -> None:
        super().reset(session_id)
        self._kv = {}
        self._slotless = {}
        self._items_list = []

    def ingest(self, turn: Turn) -> None:
        super().ingest(turn)

        if turn.role != "user" or not self._llm:
            return

        # Same extractor as ours
        candidates = extract(turn.text, turn.idx, self._llm)

        for candidate in candidates:
            slots = candidate.slots
            if slots and slots.get("key"):
                # Slot-based: latest overwrites
                key = slots["key"]
                self._kv[key] = {
                    "value": slots.get("value", ""),
                    "type": candidate.item_type.value,
                    "text": candidate.text,
                    "polarity": candidate.polarity,
                }
            else:
                # Slotless: deduplicate by normalized text
                from semstate.diff.l0_slots import normalize_text
                norm = normalize_text(candidate.text)
                if norm not in self._slotless:
                    self._slotless[norm] = candidate.text
                    self._items_list.append(candidate.text)

    def context(self, request: str, budget_tokens: int) -> str:
        """JSON dump of kv + list, truncated to budget."""
        data = {
            "slots": self._kv,
            "items": self._items_list,
        }

        context = json.dumps(data, indent=2)

        if count_tokens(context) > budget_tokens:
            context = truncate_to_budget(context, budget_tokens)

        return context
