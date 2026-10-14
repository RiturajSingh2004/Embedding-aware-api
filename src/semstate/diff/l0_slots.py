"""L0: Slots and exact text comparison (free).

PLAN.md section 7.2 — L0 rules:
1. Normalize text: equal → redundant (conf 1.0)
2. Slot comparison when both have slots.key:
   - same key, same value, same polarity → redundant (0.97)
   - same key, same value, opposite polarity → contradicted (0.92)
   - same key, different value, same polarity → revised (0.95)
3. Otherwise pass (return None to escalate)
"""

from __future__ import annotations

import re
import unicodedata

from semstate.types import DiffResult, DiffType, Item, ItemCandidate


def normalize_text(text: str) -> str:
    """Normalize text: lowercase, strip punctuation, collapse whitespace."""
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def run(candidate: ItemCandidate, targets: list[Item]) -> DiffResult | None:
    """Run L0 comparison.

    Returns DiffResult if resolved, None to escalate.
    """
    c_norm = normalize_text(candidate.text)

    for target in targets:
        t_norm = normalize_text(target.text)

        # Rule 1: Exact normalized text match
        if c_norm == t_norm:
            return DiffResult(
                diff_type=DiffType.REDUNDANT,
                target_item_id=target.item_id,
                confidence=1.0,
                layer="L0",
            )

        # Rule 2: Slot comparison
        c_slots = candidate.slots
        t_slots = target.slots

        if c_slots and t_slots:
            c_key = c_slots.get("key")
            t_key = t_slots.get("key")

            if c_key and t_key and c_key == t_key:
                c_val = str(c_slots.get("value", "")).lower().strip()
                t_val = str(t_slots.get("value", "")).lower().strip()

                if c_val == t_val:
                    if candidate.polarity == target.polarity:
                        # Same key, same value, same polarity → redundant
                        return DiffResult(
                            diff_type=DiffType.REDUNDANT,
                            target_item_id=target.item_id,
                            confidence=0.97,
                            layer="L0",
                        )
                    else:
                        # Same key, same value, opposite polarity → contradicted
                        return DiffResult(
                            diff_type=DiffType.CONTRADICTED,
                            target_item_id=target.item_id,
                            confidence=0.92,
                            layer="L0",
                        )
                else:
                    if candidate.polarity == target.polarity:
                        # Same key, different value, same polarity → revised
                        return DiffResult(
                            diff_type=DiffType.REVISED,
                            target_item_id=target.item_id,
                            confidence=0.95,
                            layer="L0",
                        )

    # No resolution at L0
    return None
