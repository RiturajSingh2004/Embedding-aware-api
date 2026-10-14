"""Tests for L1 embedding distance diff layer."""

import numpy as np

from semstate.diff.l1_embed import has_negation, run
from semstate.types import DiffType, Item, ItemCandidate, ItemType


def _item(text, item_id="t1", polarity=1):
    return Item(
        item_id=item_id, item_type=ItemType.FACT, text=text,
        polarity=polarity, source_turn=0, status="active",
        pinned=False, created_seq=1, created_turn=0,
    )


def _candidate(text, polarity=1):
    return ItemCandidate(
        item_type=ItemType.FACT, text=text, polarity=polarity, source_turn=1,
    )


class TestNegation:
    def test_detects_not(self):
        assert has_negation("Do not cancel")

    def test_detects_never(self):
        assert has_negation("Never ship to PO boxes")

    def test_detects_dont(self):
        assert has_negation("don't cancel")

    def test_no_negation(self):
        assert not has_negation("Ship to home address")


class TestL1:
    def test_low_similarity_added(self):
        target = _item("Ship date is Oct 5.")
        candidate = _candidate("My favorite color is blue.")

        # Very different vectors
        c_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        t_vec = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        result = run(candidate, [target], c_vec, {"t1": t_vec}, t_add=0.35)
        assert result is not None
        assert result.diff_type == DiffType.ADDED

    def test_high_similarity_no_negation_redundant(self):
        target = _item("Home address is 12 Elm St.")
        candidate = _candidate("Home address is 12 Elm St.")

        vec = np.array([1.0, 0.5, 0.3], dtype=np.float32)
        vec = vec / np.linalg.norm(vec)

        result = run(candidate, [target], vec, {"t1": vec}, t_dup=0.95)
        assert result is not None
        assert result.diff_type == DiffType.REDUNDANT

    def test_cancel_vs_dont_cancel_not_redundant(self):
        """Critical test: 'Cancel' vs 'Don't cancel' must NOT be redundant."""
        target = _item("Cancel my order.")
        candidate = _candidate("Don't cancel my order.")

        vec = np.array([1.0, 0.5, 0.3], dtype=np.float32)
        vec = vec / np.linalg.norm(vec)

        # Even with identical vectors, negation XOR should prevent redundant
        result = run(candidate, [target], vec, {"t1": vec}, t_dup=0.95)
        # Should escalate (return None) because of negation difference
        assert result is None

    def test_empty_targets_added(self):
        candidate = _candidate("Some new item.")
        c_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        result = run(candidate, [], c_vec, {})
        assert result is not None
        assert result.diff_type == DiffType.ADDED
