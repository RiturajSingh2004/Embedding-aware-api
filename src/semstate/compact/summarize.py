"""LLM-based summarization for compaction.

PLAN.md section 8, prompt from section 15.3:
- Summarize a cluster of items into a compact view_record
- Preserve identifiers, numbers, order refs verbatim
- Do not merge different entities
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from semstate.tokens import count_tokens
from semstate.types import Item, ViewRecord

logger = logging.getLogger(__name__)

# Summarizer system prompt from PLAN.md section 15.3
SUMMARIZER_SYSTEM_PROMPT = """Summarize the following conversation items into a compact note for later decision-making.
Preserve verbatim: order references, quantities, amounts, dates, addresses, and brands.
Preserve which entity each detail belongs to. Do not merge different orders.
Do not add information. Output plain text under {max_tokens} tokens."""


def summarize_cluster(
    items: list[Item],
    session_id: str,
    created_seq: int,
    llm: Any,
    max_tokens: int = 200,
    generation: int = 1,
) -> ViewRecord:
    """Summarize a cluster of items into a ViewRecord.

    Args:
        items: Cluster of items to summarize.
        session_id: Session ID for the view record.
        created_seq: Sequence number at creation time.
        llm: LLM client for summarization.
        max_tokens: Maximum tokens for the summary output.
        generation: Summary-of-summary depth.

    Returns:
        A ViewRecord containing the summary and lineage.
    """
    # Build the input text from items
    item_texts = []
    for item in items:
        type_str = item.item_type.value if hasattr(item.item_type, "value") else item.item_type
        item_texts.append(f"- [{type_str}] {item.text}")

    user_text = "Items to summarize:\n" + "\n".join(item_texts)

    # Call LLM
    system = SUMMARIZER_SYSTEM_PROMPT.replace("{max_tokens}", str(max_tokens))
    response = llm.complete(
        system=system,
        user=user_text,
        max_tokens=max_tokens,
        json_mode=False,
        tag="summarize",
    )

    # Build view record
    view_id = uuid.uuid4().hex
    lineage_seqs = [item.created_seq for item in items]

    return ViewRecord(
        view_id=view_id,
        session_id=session_id,
        created_seq=created_seq,
        text=response.strip(),
        n_tokens=count_tokens(response.strip()),
        kind="cluster_summary",
        generation=generation,
        fidelity_ok=True,  # Will be checked by fidelity.py
        lineage_event_seqs=lineage_seqs,
    )


def summarize_turns(
    turn_texts: list[str],
    session_id: str,
    created_seq: int,
    llm: Any,
    max_tokens: int = 200,
    lineage_seqs: list[int] | None = None,
) -> ViewRecord:
    """Summarize raw turns that produced no items.

    Args:
        turn_texts: List of turn texts to summarize.
        session_id: Session ID.
        created_seq: Sequence number.
        llm: LLM client.
        max_tokens: Max summary tokens.
        lineage_seqs: Source event sequence numbers.

    Returns:
        A ViewRecord with kind='turn_summary'.
    """
    user_text = "Conversation turns to summarize:\n" + "\n".join(
        f"  {t}" for t in turn_texts
    )

    system = SUMMARIZER_SYSTEM_PROMPT.replace("{max_tokens}", str(max_tokens))
    response = llm.complete(
        system=system,
        user=user_text,
        max_tokens=max_tokens,
        json_mode=False,
        tag="summarize_turns",
    )

    view_id = uuid.uuid4().hex
    return ViewRecord(
        view_id=view_id,
        session_id=session_id,
        created_seq=created_seq,
        text=response.strip(),
        n_tokens=count_tokens(response.strip()),
        kind="turn_summary",
        generation=1,
        fidelity_ok=True,
        lineage_event_seqs=lineage_seqs or [],
    )
