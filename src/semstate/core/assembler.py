"""Context assembler: builds context string under a token budget.

PLAN.md section 9:
1. PINNED: active constraints + active goal
2. UNRESOLVED CONFLICT: disputed items
3. RECENT: last recent_window raw turns
4. RETRIEVED: scored active non-pinned items and view records
5. Render with section headers

Invariant 4: assembled context never exceeds the token budget.
Invariant 6: context() is side-effect free.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from semstate.config import AssemblerWeights
from semstate.core.projection import (
    get_active_constraints,
    get_active_goal,
    get_active_items,
    get_disputed_items,
    get_pinned_items,
)
from semstate.core.store import EventStore
from semstate.index.vectors import VectorIndex
from semstate.tokens import count_tokens
from semstate.types import Item, ItemType, ViewRecord


def assemble(
    store: EventStore,
    session_id: str,
    request: str,
    budget_tokens: int,
    vector_index: VectorIndex | None = None,
    embedder: Any | None = None,
    recent_window: int = 8,
    weights: AssemblerWeights | None = None,
    recency_tau_turns: int = 30,
) -> str:
    """Assemble context under a hard token budget.

    Args:
        store: EventStore to read state from.
        session_id: Current session.
        request: The user's request (for retrieval scoring).
        budget_tokens: Hard token cap.
        vector_index: Optional vector index for retrieval scoring.
        embedder: Optional embedder for query encoding.
        recent_window: Number of recent turns to include.
        weights: Scoring weights for retrieval.
        recency_tau_turns: Recency decay parameter.

    Returns:
        Assembled context string under budget.
    """
    w = weights or AssemblerWeights()
    sections: list[str] = []
    used_tokens = 0

    # --- 1. PINNED CONSTRAINTS ---
    constraints = get_active_constraints(store, session_id)
    goal = get_active_goal(store, session_id)

    pinned_lines = []
    if constraints:
        pinned_lines.append("[PINNED CONSTRAINTS]")
        for c in constraints:
            pinned_lines.append(f"- {c.text}")

    if goal:
        pinned_lines.append("[ACTIVE GOAL]")
        pinned_lines.append(f"- {goal.text}")

    if pinned_lines:
        pinned_text = "\n".join(pinned_lines)
        pinned_tokens = count_tokens(pinned_text)
        if pinned_tokens <= budget_tokens:
            sections.append(pinned_text)
            used_tokens += pinned_tokens
        else:
            # Constraints always included; truncate goal if needed
            constraint_text = "\n".join(pinned_lines[:1 + len(constraints)])
            constraint_tokens = count_tokens(constraint_text)
            if constraint_tokens <= budget_tokens:
                sections.append(constraint_text)
                used_tokens += constraint_tokens
                # Log pinned_overflow warning
                import logging
                logging.getLogger(__name__).warning("pinned_overflow: goal truncated")

    # --- 2. UNRESOLVED CONFLICT ---
    disputed = get_disputed_items(store, session_id)
    if disputed:
        conflict_lines = ["[UNRESOLVED CONFLICT]"]
        for d in disputed:
            type_str = d.item_type.value if hasattr(d.item_type, "value") else d.item_type
            line = f"- {type_str}: {d.text}"
            line_tokens = count_tokens(line)
            if used_tokens + count_tokens("\n".join(conflict_lines)) + line_tokens + 2 <= budget_tokens:
                conflict_lines.append(line)
        if len(conflict_lines) > 1:
            conflict_text = "\n".join(conflict_lines)
            sections.append(conflict_text)
            used_tokens += count_tokens(conflict_text)

    # --- 3. RECENT TURNS ---
    latest_idx = store.get_latest_turn_idx(session_id)
    if latest_idx >= 0:
        from_idx = max(0, latest_idx - recent_window + 1)
        recent_turns = store.get_turns(session_id, from_idx=from_idx, to_idx=latest_idx)

        recent_lines = ["[RECENT TURNS]"]
        for turn in recent_turns:
            line = f"{turn.role}: {turn.text}"
            line_tokens = count_tokens(line)
            if used_tokens + count_tokens("\n".join(recent_lines)) + line_tokens + 2 <= budget_tokens:
                recent_lines.append(line)

        if len(recent_lines) > 1:
            recent_text = "\n".join(recent_lines)
            sections.append(recent_text)
            used_tokens += count_tokens(recent_text)

    # --- 4. RETRIEVED (scored items and views) ---
    remaining_budget = budget_tokens - used_tokens

    if remaining_budget > 20:
        retrieved = _retrieve_scored(
            store=store,
            session_id=session_id,
            request=request,
            vector_index=vector_index,
            embedder=embedder,
            weights=w,
            recency_tau_turns=recency_tau_turns,
            latest_turn=latest_idx,
        )

        if retrieved:
            retrieved_lines = ["[RELEVANT MEMORY]"]
            for text, score in retrieved:
                line_tokens = count_tokens(text)
                current_section_tokens = count_tokens("\n".join(retrieved_lines))
                if current_section_tokens + line_tokens + 2 <= remaining_budget:
                    retrieved_lines.append(text)
                else:
                    break

            if len(retrieved_lines) > 1:
                retrieved_text = "\n".join(retrieved_lines)
                sections.append(retrieved_text)

    # Final assembly
    context = "\n".join(sections)

    # Final budget enforcement (invariant 4)
    while count_tokens(context) > budget_tokens and sections:
        # Drop the last retrieved entry
        if "[RELEVANT MEMORY]" in sections[-1]:
            lines = sections[-1].split("\n")
            if len(lines) > 2:
                lines.pop()
                sections[-1] = "\n".join(lines)
            else:
                sections.pop()
        else:
            break
        context = "\n".join(sections)

    return context


def _retrieve_scored(
    store: EventStore,
    session_id: str,
    request: str,
    vector_index: VectorIndex | None,
    embedder: Any | None,
    weights: AssemblerWeights,
    recency_tau_turns: int,
    latest_turn: int,
) -> list[tuple[str, float]]:
    """Score and rank non-pinned active items and view records.

    Score = w_sim * cos(query, x) + w_rec * recency(x) + w_imp * importance(x)
    """
    # Get non-pinned active items
    all_items = get_active_items(store, session_id)
    non_pinned = [it for it in all_items if not it.pinned]

    # Get view records
    views = store.get_view_records(session_id)

    # Encode query if possible
    query_vec: np.ndarray | None = None
    if embedder is not None:
        query_vec = embedder.encode_single(request)

    scored: list[tuple[str, float]] = []

    # Importance weights by type
    type_importance = {
        "fact": 1.0,
        "preference": 0.6,
        "goal": 1.0,
        "constraint": 1.0,
    }

    for item in non_pinned:
        sim = 0.0
        if query_vec is not None and vector_index is not None:
            item_vec = vector_index.get_vec(session_id, item.item_id)
            if item_vec is not None:
                from semstate.diff.l1_embed import cosine_similarity
                sim = cosine_similarity(query_vec, item_vec)

        turns_ago = max(0, latest_turn - item.created_turn)
        recency = math.exp(-turns_ago / recency_tau_turns)

        type_str = item.item_type.value if hasattr(item.item_type, "value") else item.item_type
        importance = type_importance.get(type_str, 0.5)

        score = weights.sim * sim + weights.rec * recency + weights.imp * importance

        type_label = type_str
        text = f"- {type_label}: {item.text}"
        scored.append((text, score))

    for view in views:
        sim = 0.0
        if query_vec is not None and vector_index is not None:
            view_vec = vector_index.get_vec(session_id, view.view_id)
            if view_vec is not None:
                from semstate.diff.l1_embed import cosine_similarity
                sim = cosine_similarity(query_vec, view_vec)

        recency = 0.5  # Views get moderate recency
        importance = 0.8  # View importance weight

        score = weights.sim * sim + weights.rec * recency + weights.imp * importance
        text = f"- summary: {view.text}"
        scored.append((text, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
