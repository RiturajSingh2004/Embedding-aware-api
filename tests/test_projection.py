"""Tests for event projection fold rules.

PLAN.md section 16:
- Each event kind's fold rule from table 4.2
"""

import pytest

from semstate.core.log import (
    append_compacted,
    append_goal_shifted,
    append_item_added,
    append_item_contradicted,
    append_item_redundant,
    append_item_revised,
    append_pin_set,
    replay,
)
from semstate.core.store import EventStore
from semstate.types import DiffResult, DiffType, ItemCandidate, ItemStatus, ItemType


@pytest.fixture
def store():
    s = EventStore(":memory:")
    s.create_session("test_session")
    return s


def _make_candidate(text="Test item", item_type=ItemType.FACT, polarity=1, slots=None):
    return ItemCandidate(
        item_type=item_type,
        text=text,
        slots=slots or {},
        polarity=polarity,
        source_turn=0,
    )


def _make_diff(diff_type=DiffType.ADDED, target=None, conf=0.9, layer="L0"):
    return DiffResult(diff_type=diff_type, target_item_id=target, confidence=conf, layer=layer)


class TestItemAdded:
    def test_creates_active_item(self, store):
        c = _make_candidate("My home address is 12 Elm St.")
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c)
        items = store.get_items("test_session", status="active")
        assert len(items) == 1
        assert items[0].text == "My home address is 12 Elm St."
        assert items[0].status == "active"

    def test_constraint_is_pinned(self, store):
        c = _make_candidate("Never ship to PO boxes.", ItemType.CONSTRAINT)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c)
        items = store.get_items("test_session", pinned=True)
        assert len(items) == 1
        assert items[0].pinned is True

    def test_goal_is_pinned(self, store):
        c = _make_candidate("Order 2x desk lamp.", ItemType.GOAL)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c)
        items = store.get_items("test_session", pinned=True)
        assert len(items) == 1

    def test_fact_is_not_pinned(self, store):
        c = _make_candidate("Home is at 12 Elm St.", ItemType.FACT)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c)
        items = store.get_items("test_session")
        assert items[0].pinned is False


class TestItemRevised:
    def test_supersedes_old_item(self, store):
        c1 = _make_candidate("Ship date is Oct 5.")
        seq1 = append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="item_1")

        c2 = _make_candidate("Ship date is Oct 9.")
        diff = _make_diff(DiffType.REVISED, "item_1")
        append_item_revised(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, "item_1", diff)

        old = store.get_item("item_1")
        assert old.status == "superseded"
        assert old.supersede_kind == "revised"

        active = store.get_items("test_session", status="active")
        assert len(active) == 1
        assert active[0].text == "Ship date is Oct 9."

    def test_inherits_pinned(self, store):
        c1 = _make_candidate("Never cancel ORD-1043.", ItemType.CONSTRAINT)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="item_1")

        c2 = _make_candidate("Never cancel ORD-1043 or ORD-1044.", ItemType.CONSTRAINT)
        diff = _make_diff(DiffType.REVISED, "item_1")
        append_item_revised(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, "item_1", diff)

        active = store.get_items("test_session", status="active")
        assert active[0].pinned is True


class TestItemContradicted:
    def test_high_conf_supersedes(self, store):
        c1 = _make_candidate("Cancel ORD-1043.")
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="item_1")

        c2 = _make_candidate("Don't cancel ORD-1043.", polarity=-1)
        diff = _make_diff(DiffType.CONTRADICTED, "item_1", conf=0.9)
        append_item_contradicted(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, "item_1", diff)

        old = store.get_item("item_1")
        assert old.status == "superseded"
        assert old.supersede_kind == "contradicted"

    def test_low_conf_disputes(self, store):
        c1 = _make_candidate("Cancel ORD-1043.")
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="item_1")

        c2 = _make_candidate("Don't cancel ORD-1043.", polarity=-1)
        diff = _make_diff(DiffType.CONTRADICTED, "item_1", conf=0.5)
        append_item_contradicted(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, "item_1", diff, tau_conflict=0.75)

        old = store.get_item("item_1")
        assert old.status == "disputed"

        disputed = store.get_items("test_session", status="disputed")
        assert len(disputed) == 2


class TestItemRedundant:
    def test_no_item_change(self, store):
        c1 = _make_candidate("Never ship to PO boxes.", ItemType.CONSTRAINT)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="item_1")

        c2 = _make_candidate("Remember, no PO boxes.", ItemType.CONSTRAINT)
        diff = _make_diff(DiffType.REDUNDANT, "item_1")
        append_item_redundant(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, "item_1", diff)

        items = store.get_items("test_session", status="active")
        assert len(items) == 1
        assert items[0].item_id == "item_1"


class TestGoalShifted:
    def test_old_goal_superseded(self, store):
        c1 = _make_candidate("Order desk lamp.", ItemType.GOAL)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="goal_1")

        c2 = _make_candidate("Order monitor stand instead.", ItemType.GOAL)
        diff = _make_diff(DiffType.REVISED, "goal_1")
        append_goal_shifted(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, "goal_1", diff)

        old = store.get_item("goal_1")
        assert old.status == "superseded"

        active_goals = store.get_items("test_session", status="active", item_type="goal")
        assert len(active_goals) == 1
        assert "monitor" in active_goals[0].text.lower()


class TestReplay:
    def test_replay_reproduces_state(self, store):
        c1 = _make_candidate("Fact 1.", ItemType.FACT)
        append_item_added(store, "test_session", 0, "2026-01-01T00:00:00Z", c1, item_id="i1")

        c2 = _make_candidate("Constraint 1.", ItemType.CONSTRAINT)
        append_item_added(store, "test_session", 1, "2026-01-01T00:01:00Z", c2, item_id="i2")

        c3 = _make_candidate("Fact 1 updated.", ItemType.FACT)
        diff = _make_diff(DiffType.REVISED, "i1")
        append_item_revised(store, "test_session", 2, "2026-01-01T00:02:00Z", c3, "i1", diff, new_item_id="i3")

        # Replay should reproduce the same state
        items = replay(store, "test_session")
        active = [it for it in items if it.status == "active"]
        assert len(active) == 2  # constraint + revised fact

        superseded = [it for it in items if it.status == "superseded"]
        assert len(superseded) == 1
        assert superseded[0].item_id == "i1"
