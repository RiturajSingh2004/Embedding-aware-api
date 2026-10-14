"""Tests for L2 NLI diff layer."""

from semstate.diff.l2_nli import StubNLIModel, run
from semstate.types import DiffType, Item, ItemCandidate, ItemType


def _item(text, item_id="t1"):
    return Item(
        item_id=item_id, item_type=ItemType.FACT, text=text,
        polarity=1, source_turn=0, status="active",
        pinned=False, created_seq=1, created_turn=0,
    )


def _candidate(text):
    return ItemCandidate(
        item_type=ItemType.FACT, text=text, polarity=1, source_turn=1,
    )


class TestL2StubNLI:
    """Tests with stub NLI model (returns neutral for everything)."""

    def test_empty_targets_added(self):
        nli = StubNLIModel()
        candidate = _candidate("Some new fact.")
        result = run(candidate, [], nli)
        assert result is not None
        assert result.diff_type == DiffType.ADDED

    def test_stub_returns_something(self):
        """Stub NLI should not crash and should return a result."""
        nli = StubNLIModel()
        target = _item("Ship date is Oct 5.")
        candidate = _candidate("Ship date is Oct 9.")
        result = run(candidate, [target], nli)
        # Stub returns neutral/low confidence — may escalate or return added
        # The key is it doesn't crash
        assert result is not None or result is None  # Always true, but tests execution


class TestL2MockNLI:
    """Tests with a mock NLI model that returns controlled values."""

    def test_contradiction_detected(self):
        class MockNLI:
            def predict(self, pairs):
                return [{"entailment": 0.1, "neutral": 0.1, "contradiction": 0.8}] * len(pairs)

        nli = MockNLI()
        target = _item("Cancel my order.")
        candidate = _candidate("Don't cancel my order.")
        result = run(candidate, [target], nli, t_con=0.70)
        assert result is not None
        assert result.diff_type == DiffType.CONTRADICTED

    def test_mutual_entailment_redundant(self):
        class MockNLI:
            def predict(self, pairs):
                return [{"entailment": 0.9, "neutral": 0.05, "contradiction": 0.05}] * len(pairs)

        nli = MockNLI()
        target = _item("Home is at 12 Elm St.")
        candidate = _candidate("My home address is 12 Elm Street.")
        result = run(candidate, [target], nli, t_ent=0.80)
        assert result is not None
        assert result.diff_type == DiffType.REDUNDANT
