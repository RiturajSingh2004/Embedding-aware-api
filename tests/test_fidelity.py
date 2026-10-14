"""Tests for fidelity checking."""

from semstate.compact.fidelity import check_fidelity, extract_identifiers
from semstate.types import Item, ItemType


def _item(text):
    return Item(
        item_id="test", item_type=ItemType.FACT, text=text,
        polarity=1, source_turn=0, status="active",
        pinned=False, created_seq=1, created_turn=0,
    )


class TestExtractIdentifiers:
    def test_order_ref(self):
        ids = extract_identifiers("Order ORD-1043 shipped.")
        assert any("ORD-1043" in i for i in ids)

    def test_date(self):
        ids = extract_identifiers("Ship by 2026-10-15.")
        assert any("2026-10-15" in i for i in ids)

    def test_address(self):
        ids = extract_identifiers("Send to 12 Elm St.")
        assert any("12 Elm St" in i for i in ids)

    def test_no_identifiers(self):
        ids = extract_identifiers("Hello, how are you?")
        assert len(ids) == 0


class TestCheckFidelity:
    def test_all_preserved(self):
        source = [_item("Order ORD-1043, 2x desk lamp, ship to 12 Elm St.")]
        summary = "ORD-1043: 2x desk lamp to 12 Elm St."
        ok, text, missing = check_fidelity(summary, source_items=source)
        assert ok is True
        assert len(missing) == 0

    def test_missing_order_ref(self):
        source = [_item("Order ORD-1043, ship to 12 Elm St.")]
        summary = "An order will be shipped to 12 Elm St."
        ok, text, missing = check_fidelity(summary, source_items=source)
        assert ok is False
        assert any("ORD-1043" in m for m in missing)
        assert "Keep:" in text

    def test_missing_date(self):
        source = [_item("Ship by 2026-10-15.")]
        summary = "Will ship soon."
        ok, text, missing = check_fidelity(summary, source_items=source)
        assert ok is False
        assert any("2026-10-15" in m for m in missing)
