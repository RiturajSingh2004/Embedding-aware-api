"""Tests for L0 slots diff layer."""

from semstate.diff.l0_slots import normalize_text, run
from semstate.types import DiffType, Item, ItemCandidate, ItemType


def _item(text, item_id="t1", slots=None, polarity=1):
    return Item(
        item_id=item_id,
        item_type=ItemType.CONSTRAINT,
        text=text,
        slots=slots or {},
        polarity=polarity,
        source_turn=0,
        status="active",
        pinned=True,
        created_seq=1,
        created_turn=0,
    )


def _candidate(text, slots=None, polarity=1):
    return ItemCandidate(
        item_type=ItemType.CONSTRAINT,
        text=text,
        slots=slots or {},
        polarity=polarity,
        source_turn=1,
    )


class TestNormalize:
    def test_lowercase(self):
        assert normalize_text("HELLO World") == "hello world"

    def test_strip_punctuation(self):
        assert normalize_text("Hello, world!") == "hello world"

    def test_collapse_whitespace(self):
        assert normalize_text("hello   world") == "hello world"


class TestL0:
    def test_exact_match_redundant(self):
        target = _item("Never ship to PO boxes.")
        candidate = _candidate("never ship to po boxes")
        result = run(candidate, [target])
        assert result is not None
        assert result.diff_type == DiffType.REDUNDANT
        assert result.confidence == 1.0

    def test_same_slot_same_value_same_polarity_redundant(self):
        target = _item("No PO boxes.", slots={"key": "ship_to.address_type", "value": "PO_BOX"})
        candidate = _candidate("No PO box.", slots={"key": "ship_to.address_type", "value": "PO_BOX"})
        result = run(candidate, [target])
        assert result is not None
        assert result.diff_type == DiffType.REDUNDANT
        assert result.confidence == 0.97

    def test_same_slot_same_value_opposite_polarity_contradicted(self):
        target = _item("No PO boxes.", slots={"key": "ship_to.address_type", "value": "PO_BOX"}, polarity=-1)
        candidate = _candidate("PO boxes are fine.", slots={"key": "ship_to.address_type", "value": "PO_BOX"}, polarity=1)
        result = run(candidate, [target])
        assert result is not None
        assert result.diff_type == DiffType.CONTRADICTED
        assert result.confidence == 0.92

    def test_same_slot_different_value_revised(self):
        target = _item("Ship by Oct 5.", slots={"key": "ship_date", "value": "2026-10-05"})
        candidate = _candidate("Ship by Oct 9.", slots={"key": "ship_date", "value": "2026-10-09"})
        result = run(candidate, [target])
        assert result is not None
        assert result.diff_type == DiffType.REVISED
        assert result.confidence == 0.95

    def test_no_match_returns_none(self):
        target = _item("Never ship to PO boxes.")
        candidate = _candidate("I want to order a desk lamp.")
        result = run(candidate, [target])
        assert result is None
