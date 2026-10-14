"""LLM-based extraction of typed items from user turns.

PLAN.md section 6:
- Runs on user turns only
- One LLM call per user turn, JSON mode
- Returns list of ItemCandidate (possibly empty for small talk)
- Closed slot key vocabulary for mock domain
- Shared between Ours and B2
"""

from __future__ import annotations

import json
import logging
from typing import Any

from semstate.types import ItemCandidate, ItemType

logger = logging.getLogger(__name__)

# System prompt from PLAN.md section 15.1
EXTRACTION_SYSTEM_PROMPT = """You extract structured state from a customer's message to an order-management assistant.
Return JSON: {"items": [ {"type": "goal|constraint|fact|preference",
  "text": "<self-contained sentence, present tense>",
  "slots": {"key": "<one of: order.ref, order.item, order.qty, ship_to.address,
            ship_to.address_type, ship_date, budget.max_total, brand, action.cancel,
            signature.required, contact.method>", "value": "<string>"},
  "polarity": 1 or -1 } ] }
Rules:
- "constraint" = a hard rule ("never", "must", "always", "under no circumstances").
- "goal" = what the user currently wants done; at most one per message.
- polarity = -1 if the user negates the statement ("don't cancel", "no PO boxes").
- If the message has no state (greetings, chatter), return {"items": []}.
- Include order refs verbatim (e.g., ORD-1043). Do not invent information."""

# Valid slot keys (closed vocabulary for the mock domain)
VALID_SLOT_KEYS = {
    "order.ref", "order.item", "order.qty", "ship_to.address",
    "ship_to.address_type", "ship_date", "budget.max_total", "brand",
    "action.cancel", "signature.required", "contact.method",
}


def extract(
    turn_text: str,
    turn_idx: int,
    llm: Any,  # LLMClient or CachedLLM
) -> list[ItemCandidate]:
    """Extract typed items from a user turn.

    Args:
        turn_text: The user's message text.
        turn_idx: Turn index in the session.
        llm: LLM client to use for extraction.

    Returns:
        List of ItemCandidate objects (empty for small talk / chatter).
    """
    response = llm.complete(
        system=EXTRACTION_SYSTEM_PROMPT,
        user=turn_text,
        max_tokens=512,
        json_mode=True,
        tag="extraction",
    )

    return parse_extraction(response, turn_idx)


def parse_extraction(response: str, turn_idx: int) -> list[ItemCandidate]:
    """Parse the LLM extraction response into ItemCandidates."""
    try:
        data = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        logger.warning("Extraction parse failure: %s", response[:200])
        return []

    items_raw = data.get("items", [])
    if not isinstance(items_raw, list):
        return []

    candidates = []
    for raw in items_raw:
        try:
            item_type_str = raw.get("type", "fact")
            try:
                item_type = ItemType(item_type_str)
            except ValueError:
                logger.warning("Invalid item type: %s", item_type_str)
                continue

            text = raw.get("text", "").strip()
            if not text:
                continue

            slots = raw.get("slots", {})
            if isinstance(slots, dict):
                # Validate slot keys
                key = slots.get("key", "")
                if key and key not in VALID_SLOT_KEYS:
                    logger.debug("Non-standard slot key: %s", key)
            else:
                slots = {}

            polarity = raw.get("polarity", 1)
            if polarity not in (1, -1):
                polarity = 1

            candidates.append(
                ItemCandidate(
                    item_type=item_type,
                    text=text,
                    slots=slots,
                    polarity=polarity,
                    source_turn=turn_idx,
                )
            )
        except (KeyError, TypeError, ValueError) as e:
            logger.warning("Skipping malformed item: %s (%s)", raw, e)
            continue

    return candidates


def oracle_extract(gold_items: list[dict[str, Any]], turn_idx: int) -> list[ItemCandidate]:
    """Oracle extraction using gold items (bypasses LLM).

    For oracle_extraction ablation: directly converts gold items
    into ItemCandidates for the given turn.
    """
    candidates = []
    for g in gold_items:
        if g.get("source_turn", g.get("active_from")) == turn_idx:
            try:
                candidates.append(
                    ItemCandidate(
                        item_type=ItemType(g["type"]),
                        text=g["text"],
                        slots=g.get("slots", {}),
                        polarity=g.get("polarity", 1),
                        source_turn=turn_idx,
                    )
                )
            except (KeyError, ValueError):
                continue
    return candidates
