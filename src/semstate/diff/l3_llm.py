"""L3: LLM judge (expensive, always terminal).

PLAN.md section 7.2 — L3:
- Prompt from section 15.2
- JSON output: {"type": ..., "target_id": ..., "confidence": ...}
- Always returns a result (terminal layer)
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from semstate.types import DiffResult, DiffType, Item, ItemCandidate

logger = logging.getLogger(__name__)

# System prompt from PLAN.md section 15.2
L3_SYSTEM_PROMPT = """You compare a NEW statement with EXISTING statements from one conversation.
Classify NEW relative to the single most related EXISTING statement:
- "redundant": same meaning and same polarity as an existing one (nothing new).
- "revised": updates or replaces a value/detail of an existing one.
- "contradicted": asserts the opposite of an existing one (including negation flips).
- "added": unrelated to all existing statements.
Return JSON: {"type": "...", "target_id": "<id or null>", "confidence": 0-1}.
Pay attention to negation ("don't", "never", "no longer") and to different entities
(ORD numbers, addresses). Similar wording does not imply the same meaning."""


def _build_user_prompt(candidate: ItemCandidate, targets: list[Item]) -> str:
    """Build the user prompt listing existing statements and the new one."""
    lines = ["EXISTING STATEMENTS:"]
    for t in targets:
        lines.append(f'  [{t.item_id}] ({t.item_type.value if hasattr(t.item_type, "value") else t.item_type}): "{t.text}" (polarity={t.polarity})')

    lines.append("")
    lines.append(f'NEW STATEMENT ({candidate.item_type.value if hasattr(candidate.item_type, "value") else candidate.item_type}): "{candidate.text}" (polarity={candidate.polarity})')
    return "\n".join(lines)


_DIFF_TYPE_MAP = {
    "redundant": DiffType.REDUNDANT,
    "revised": DiffType.REVISED,
    "contradicted": DiffType.CONTRADICTED,
    "added": DiffType.ADDED,
}


def run(
    candidate: ItemCandidate,
    targets: list[Item],
    llm: Any,  # LLMClient or CachedLLM
) -> DiffResult:
    """Run L3 LLM judge comparison.

    Always returns a result (terminal layer — never returns None).
    """
    if not targets:
        return DiffResult(
            diff_type=DiffType.ADDED,
            target_item_id=None,
            confidence=1.0,
            layer="L3",
            llm_calls=0,
        )

    user_prompt = _build_user_prompt(candidate, targets)

    t0 = time.time()
    response = llm.complete(
        system=L3_SYSTEM_PROMPT,
        user=user_prompt,
        max_tokens=256,
        json_mode=True,
        tag="diff_l3",
    )
    latency_ms = (time.time() - t0) * 1000

    # Parse response
    try:
        parsed = json.loads(response)
        diff_type_str = parsed.get("type", "added").lower()
        target_id = parsed.get("target_id")
        confidence = float(parsed.get("confidence", 0.5))

        diff_type = _DIFF_TYPE_MAP.get(diff_type_str, DiffType.ADDED)

        # Validate target_id exists
        if target_id and target_id != "null":
            valid_ids = {t.item_id for t in targets}
            if target_id not in valid_ids:
                target_id = None
        else:
            target_id = None

        return DiffResult(
            diff_type=diff_type,
            target_item_id=target_id,
            confidence=confidence,
            layer="L3",
            llm_calls=1,
            latency_ms=latency_ms,
        )

    except (json.JSONDecodeError, TypeError, ValueError) as e:
        logger.warning("L3 parse failure: %s, response: %s", e, response[:200])
        return DiffResult(
            diff_type=DiffType.ADDED,
            target_item_id=None,
            confidence=0.5,
            layer="L3",
            llm_calls=1,
            latency_ms=latency_ms,
        )
