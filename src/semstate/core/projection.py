"""Projection: fold events into items.

This module provides convenience functions to query the current
projected state from the EventStore. The actual fold rules are
implemented in log.py (replay and _apply_event).
"""

from __future__ import annotations

from semstate.core.store import EventStore
from semstate.types import Item, ItemStatus, ItemType


def get_active_items(
    store: EventStore,
    session_id: str,
    item_type: str | ItemType | None = None,
) -> list[Item]:
    """Get all active items for a session, optionally filtered by type."""
    type_str = item_type.value if isinstance(item_type, ItemType) else item_type
    return store.get_items(session_id, status=ItemStatus.ACTIVE.value, item_type=type_str)


def get_pinned_items(store: EventStore, session_id: str) -> list[Item]:
    """Get all pinned active items (constraints and goal)."""
    return store.get_items(session_id, status=ItemStatus.ACTIVE.value, pinned=True)


def get_disputed_items(store: EventStore, session_id: str) -> list[Item]:
    """Get all disputed items (unresolved conflicts)."""
    return store.get_items(session_id, status=ItemStatus.DISPUTED.value)


def get_active_goal(store: EventStore, session_id: str) -> Item | None:
    """Get the current active goal, if any."""
    goals = store.get_items(
        session_id, status=ItemStatus.ACTIVE.value, item_type=ItemType.GOAL.value
    )
    return goals[-1] if goals else None


def get_active_constraints(store: EventStore, session_id: str) -> list[Item]:
    """Get all active constraints."""
    return store.get_items(
        session_id, status=ItemStatus.ACTIVE.value, item_type=ItemType.CONSTRAINT.value
    )


def get_active_and_disputed(
    store: EventStore,
    session_id: str,
    item_type: str | ItemType | None = None,
) -> list[Item]:
    """Get all active and disputed items, for diff comparison."""
    type_str = item_type.value if isinstance(item_type, ItemType) else item_type
    active = store.get_items(session_id, status=ItemStatus.ACTIVE.value, item_type=type_str)
    disputed = store.get_items(session_id, status=ItemStatus.DISPUTED.value, item_type=type_str)
    return active + disputed


def count_active_tokens(store: EventStore, session_id: str) -> int:
    """Count total tokens of active non-pinned items."""
    from semstate.tokens import count_tokens

    items = store.get_items(session_id, status=ItemStatus.ACTIVE.value)
    total = 0
    for item in items:
        if not item.pinned:
            total += count_tokens(item.text)
    return total
