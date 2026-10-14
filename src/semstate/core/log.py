"""Event log operations: append, read, replay.

The event log is the source of truth (ADR-001). This module provides
the projection fold rules from PLAN.md section 4.2.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from semstate.core.store import EventStore
from semstate.types import (
    DiffResult,
    DiffType,
    Event,
    EventKind,
    Item,
    ItemCandidate,
    ItemStatus,
    ItemType,
)


def new_event_id() -> str:
    """Generate a new event id (uuid4 hex)."""
    return uuid.uuid4().hex


def append_item_added(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    candidate: ItemCandidate,
    item_id: str | None = None,
    diff_result: DiffResult | None = None,
) -> int:
    """Append an ITEM_ADDED event and update the item projection."""
    iid = item_id or new_event_id()
    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.ITEM_ADDED,
        item_id=iid,
        item_type=candidate.item_type.value,
        text=candidate.text,
        slots_json=json.dumps(candidate.slots),
        polarity=candidate.polarity,
        diff_conf=diff_result.confidence if diff_result else 1.0,
        diff_layer=diff_result.layer if diff_result else "L0",
    )
    seq = store.append_event(event)

    # Create item in projection
    is_pinned = candidate.item_type in (ItemType.GOAL, ItemType.CONSTRAINT)
    item = Item(
        item_id=iid,
        item_type=candidate.item_type,
        text=candidate.text,
        slots=candidate.slots,
        polarity=candidate.polarity,
        source_turn=turn_idx,
        status=ItemStatus.ACTIVE.value,
        pinned=is_pinned,
        created_seq=seq,
        created_turn=turn_idx,
    )
    # Attach session_id for storage
    item.__dict__["session_id"] = session_id
    store.upsert_item(item)
    return seq


def append_item_revised(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    candidate: ItemCandidate,
    target_item_id: str,
    diff_result: DiffResult,
    new_item_id: str | None = None,
) -> int:
    """Append an ITEM_REVISED event: new item replaces the old."""
    nid = new_item_id or new_event_id()
    old_item = store.get_item(target_item_id)

    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.ITEM_REVISED,
        item_id=nid,
        target_item_id=target_item_id,
        item_type=candidate.item_type.value,
        text=candidate.text,
        slots_json=json.dumps(candidate.slots),
        polarity=candidate.polarity,
        diff_conf=diff_result.confidence,
        diff_layer=diff_result.layer,
    )
    seq = store.append_event(event)

    # Supersede old item
    if old_item:
        old_item.status = ItemStatus.SUPERSEDED.value
        old_item.superseded_seq = seq
        old_item.superseded_by = nid
        old_item.supersede_kind = "revised"
        old_item.__dict__["session_id"] = session_id
        store.upsert_item(old_item)

    # Create new item inheriting pinned status
    is_pinned = old_item.pinned if old_item else (
        candidate.item_type in (ItemType.GOAL, ItemType.CONSTRAINT)
    )
    new_item = Item(
        item_id=nid,
        item_type=candidate.item_type,
        text=candidate.text,
        slots=candidate.slots,
        polarity=candidate.polarity,
        source_turn=turn_idx,
        status=ItemStatus.ACTIVE.value,
        pinned=is_pinned,
        created_seq=seq,
        created_turn=turn_idx,
    )
    new_item.__dict__["session_id"] = session_id
    store.upsert_item(new_item)
    return seq


def append_item_contradicted(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    candidate: ItemCandidate,
    target_item_id: str,
    diff_result: DiffResult,
    tau_conflict: float = 0.75,
    new_item_id: str | None = None,
) -> int:
    """Append an ITEM_CONTRADICTED event.

    If confidence >= tau_conflict: newest wins, old superseded.
    If confidence < tau_conflict: both become disputed.
    """
    nid = new_item_id or new_event_id()
    old_item = store.get_item(target_item_id)

    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.ITEM_CONTRADICTED,
        item_id=nid,
        target_item_id=target_item_id,
        item_type=candidate.item_type.value,
        text=candidate.text,
        slots_json=json.dumps(candidate.slots),
        polarity=candidate.polarity,
        diff_conf=diff_result.confidence,
        diff_layer=diff_result.layer,
    )
    seq = store.append_event(event)

    if diff_result.confidence >= tau_conflict:
        # Newest wins
        if old_item:
            old_item.status = ItemStatus.SUPERSEDED.value
            old_item.superseded_seq = seq
            old_item.superseded_by = nid
            old_item.supersede_kind = "contradicted"
            old_item.__dict__["session_id"] = session_id
            store.upsert_item(old_item)

        new_item = Item(
            item_id=nid,
            item_type=candidate.item_type,
            text=candidate.text,
            slots=candidate.slots,
            polarity=candidate.polarity,
            source_turn=turn_idx,
            status=ItemStatus.ACTIVE.value,
            pinned=candidate.item_type in (ItemType.GOAL, ItemType.CONSTRAINT),
            created_seq=seq,
            created_turn=turn_idx,
        )
        new_item.__dict__["session_id"] = session_id
        store.upsert_item(new_item)
    else:
        # Both become disputed
        if old_item:
            old_item.status = ItemStatus.DISPUTED.value
            old_item.__dict__["session_id"] = session_id
            store.upsert_item(old_item)

        new_item = Item(
            item_id=nid,
            item_type=candidate.item_type,
            text=candidate.text,
            slots=candidate.slots,
            polarity=candidate.polarity,
            source_turn=turn_idx,
            status=ItemStatus.DISPUTED.value,
            pinned=False,
            created_seq=seq,
            created_turn=turn_idx,
        )
        new_item.__dict__["session_id"] = session_id
        store.upsert_item(new_item)

    return seq


def append_item_redundant(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    candidate: ItemCandidate,
    target_item_id: str,
    diff_result: DiffResult,
) -> int:
    """Append an ITEM_REDUNDANT event (log-only, no item change)."""
    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.ITEM_REDUNDANT,
        item_id=new_event_id(),  # placeholder, not inserted into items
        target_item_id=target_item_id,
        item_type=candidate.item_type.value,
        text=candidate.text,
        slots_json=json.dumps(candidate.slots),
        polarity=candidate.polarity,
        diff_conf=diff_result.confidence,
        diff_layer=diff_result.layer,
    )
    return store.append_event(event)


def append_goal_shifted(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    candidate: ItemCandidate,
    old_goal_id: str,
    diff_result: DiffResult,
    new_goal_id: str | None = None,
) -> int:
    """Append a GOAL_SHIFTED event: new goal replaces old."""
    nid = new_goal_id or new_event_id()
    old_item = store.get_item(old_goal_id)

    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.GOAL_SHIFTED,
        item_id=nid,
        target_item_id=old_goal_id,
        item_type=ItemType.GOAL.value,
        text=candidate.text,
        slots_json=json.dumps(candidate.slots),
        polarity=candidate.polarity,
        diff_conf=diff_result.confidence,
        diff_layer=diff_result.layer,
    )
    seq = store.append_event(event)

    # Supersede old goal
    if old_item:
        old_item.status = ItemStatus.SUPERSEDED.value
        old_item.superseded_seq = seq
        old_item.superseded_by = nid
        old_item.supersede_kind = "revised"
        old_item.__dict__["session_id"] = session_id
        store.upsert_item(old_item)

    # Create new goal
    new_item = Item(
        item_id=nid,
        item_type=ItemType.GOAL,
        text=candidate.text,
        slots=candidate.slots,
        polarity=candidate.polarity,
        source_turn=turn_idx,
        status=ItemStatus.ACTIVE.value,
        pinned=True,
        created_seq=seq,
        created_turn=turn_idx,
    )
    new_item.__dict__["session_id"] = session_id
    store.upsert_item(new_item)
    return seq


def append_compacted(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    view_id: str,
    source_item_ids: list[str],
) -> int:
    """Append a COMPACTED event, marking source items as compacted."""
    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.COMPACTED,
        view_id=view_id,
        payload_json=json.dumps({"source_items": source_item_ids}),
    )
    seq = store.append_event(event)

    # Mark non-pinned source items as compacted
    for item_id in source_item_ids:
        item = store.get_item(item_id)
        if item and not item.pinned:
            item.status = ItemStatus.COMPACTED.value
            item.__dict__["session_id"] = session_id
            store.upsert_item(item)

    return seq


def append_pin_set(
    store: EventStore,
    session_id: str,
    turn_idx: int,
    ts: str,
    item_id: str,
    pinned: bool,
) -> int:
    """Append a PIN_SET event."""
    event = Event(
        event_id=new_event_id(),
        session_id=session_id,
        turn_idx=turn_idx,
        ts=ts,
        kind=EventKind.PIN_SET,
        item_id=item_id,
        payload_json=json.dumps({"pinned": 1 if pinned else 0}),
    )
    seq = store.append_event(event)

    item = store.get_item(item_id)
    if item:
        item.pinned = pinned
        item.__dict__["session_id"] = session_id
        store.upsert_item(item)

    return seq


def replay(
    store: EventStore,
    session_id: str,
    upto_seq: int | None = None,
) -> list[Item]:
    """Rebuild the item projection by replaying events.

    Folds events in seq order using the rules from PLAN.md section 4.2.
    Returns the list of items after replay.
    """
    # Clear existing projection
    store.clear_items(session_id)

    events = store.get_events(session_id, upto_seq=upto_seq)

    for event in events:
        _apply_event(store, session_id, event)

    return store.get_items(session_id)


def _apply_event(store: EventStore, session_id: str, event: Event) -> None:
    """Apply a single event to the item projection (fold rule)."""
    kind = event.kind if isinstance(event.kind, EventKind) else EventKind(event.kind)

    if kind == EventKind.ITEM_ADDED:
        item_type = ItemType(event.item_type) if event.item_type else ItemType.FACT
        is_pinned = item_type in (ItemType.GOAL, ItemType.CONSTRAINT)
        item = Item(
            item_id=event.item_id or "",
            item_type=item_type,
            text=event.text or "",
            slots=event.slots,
            polarity=event.polarity or 1,
            source_turn=event.turn_idx,
            status=ItemStatus.ACTIVE.value,
            pinned=is_pinned,
            created_seq=event.seq or 0,
            created_turn=event.turn_idx,
        )
        item.__dict__["session_id"] = session_id
        store.upsert_item(item)

    elif kind == EventKind.ITEM_REVISED:
        # Supersede old item
        old_item = store.get_item(event.target_item_id or "")
        if old_item:
            old_item.status = ItemStatus.SUPERSEDED.value
            old_item.superseded_seq = event.seq
            old_item.superseded_by = event.item_id
            old_item.supersede_kind = "revised"
            old_item.__dict__["session_id"] = session_id
            store.upsert_item(old_item)

        item_type = ItemType(event.item_type) if event.item_type else ItemType.FACT
        is_pinned = old_item.pinned if old_item else (
            item_type in (ItemType.GOAL, ItemType.CONSTRAINT)
        )
        new_item = Item(
            item_id=event.item_id or "",
            item_type=item_type,
            text=event.text or "",
            slots=event.slots,
            polarity=event.polarity or 1,
            source_turn=event.turn_idx,
            status=ItemStatus.ACTIVE.value,
            pinned=is_pinned,
            created_seq=event.seq or 0,
            created_turn=event.turn_idx,
        )
        new_item.__dict__["session_id"] = session_id
        store.upsert_item(new_item)

    elif kind == EventKind.ITEM_CONTRADICTED:
        conf = event.diff_conf or 0.0
        old_item = store.get_item(event.target_item_id or "")
        item_type = ItemType(event.item_type) if event.item_type else ItemType.FACT

        if conf >= 0.75:  # tau_conflict default
            if old_item:
                old_item.status = ItemStatus.SUPERSEDED.value
                old_item.superseded_seq = event.seq
                old_item.superseded_by = event.item_id
                old_item.supersede_kind = "contradicted"
                old_item.__dict__["session_id"] = session_id
                store.upsert_item(old_item)

            new_item = Item(
                item_id=event.item_id or "",
                item_type=item_type,
                text=event.text or "",
                slots=event.slots,
                polarity=event.polarity or 1,
                source_turn=event.turn_idx,
                status=ItemStatus.ACTIVE.value,
                pinned=item_type in (ItemType.GOAL, ItemType.CONSTRAINT),
                created_seq=event.seq or 0,
                created_turn=event.turn_idx,
            )
            new_item.__dict__["session_id"] = session_id
            store.upsert_item(new_item)
        else:
            if old_item:
                old_item.status = ItemStatus.DISPUTED.value
                old_item.__dict__["session_id"] = session_id
                store.upsert_item(old_item)

            new_item = Item(
                item_id=event.item_id or "",
                item_type=item_type,
                text=event.text or "",
                slots=event.slots,
                polarity=event.polarity or 1,
                source_turn=event.turn_idx,
                status=ItemStatus.DISPUTED.value,
                pinned=False,
                created_seq=event.seq or 0,
                created_turn=event.turn_idx,
            )
            new_item.__dict__["session_id"] = session_id
            store.upsert_item(new_item)

    elif kind == EventKind.ITEM_REDUNDANT:
        pass  # Log only, no item change

    elif kind == EventKind.GOAL_SHIFTED:
        old_item = store.get_item(event.target_item_id or "")
        if old_item:
            old_item.status = ItemStatus.SUPERSEDED.value
            old_item.superseded_seq = event.seq
            old_item.superseded_by = event.item_id
            old_item.supersede_kind = "revised"
            old_item.__dict__["session_id"] = session_id
            store.upsert_item(old_item)

        new_item = Item(
            item_id=event.item_id or "",
            item_type=ItemType.GOAL,
            text=event.text or "",
            slots=event.slots,
            polarity=event.polarity or 1,
            source_turn=event.turn_idx,
            status=ItemStatus.ACTIVE.value,
            pinned=True,
            created_seq=event.seq or 0,
            created_turn=event.turn_idx,
        )
        new_item.__dict__["session_id"] = session_id
        store.upsert_item(new_item)

    elif kind == EventKind.COMPACTED:
        payload = event.payload
        source_items = payload.get("source_items", [])
        for item_id in source_items:
            item = store.get_item(item_id)
            if item and not item.pinned:
                item.status = ItemStatus.COMPACTED.value
                item.__dict__["session_id"] = session_id
                store.upsert_item(item)

    elif kind == EventKind.PIN_SET:
        payload = event.payload
        item = store.get_item(event.item_id or "")
        if item:
            item.pinned = bool(payload.get("pinned", 0))
            item.__dict__["session_id"] = session_id
            store.upsert_item(item)
