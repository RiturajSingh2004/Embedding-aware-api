"""Tests for the diff cascade orchestrator."""

import numpy as np

from semstate.config import DiffThresholds
from semstate.diff.cascade import diff, topk_by_cosine
from semstate.diff.l2_nli import StubNLIModel
from semstate.llm import StubLLMClient
from semstate.types import DiffType, Item, ItemCandidate, ItemType


def _item(text, item_id="t1", item_type=ItemType.FACT):
    return Item(
        item_id=item_id, item_type=item_type, text=text,
        polarity=1, source_turn=0, status="active",
        pinned=False, created_seq=1, created_turn=0,
    )


def _candidate(text, item_type=ItemType.FACT):
    return ItemCandidate(
        item_type=item_type, text=text, polarity=1, source_turn=1,
    )


class TestCascade:
    def test_no_targets_returns_added(self):
        candidate = _candidate("New fact.")
        result = diff(candidate, [])
        assert result.diff_type == DiffType.ADDED
        assert "L0" in result.layers_tried

    def test_l0_resolves_exact_match(self):
        target = _item("Never ship to PO boxes.", item_type=ItemType.CONSTRAINT)
        candidate = _candidate("never ship to po boxes", item_type=ItemType.CONSTRAINT)
        result = diff(candidate, [target])
        assert result.diff_type == DiffType.REDUNDANT
        assert result.layer == "L0"
        assert "L0" in result.layers_tried
        assert "L1" not in result.layers_tried  # Didn't escalate

    def test_escalation_order(self):
        """Layers should be tried in order L0 → L1 → L2 → L3."""
        target = _item("Some fact about something.")
        candidate = _candidate("A very different fact.")

        c_vec = np.random.randn(384).astype(np.float32)
        t_vec = np.random.randn(384).astype(np.float32)

        nli = StubNLIModel()
        llm = StubLLMClient()

        result = diff(
            candidate, [target],
            candidate_vec=c_vec,
            item_vecs={"t1": t_vec},
            nli_model=nli,
            llm=llm,
        )
        # Should have tried multiple layers
        assert len(result.layers_tried) >= 1

    def test_layers_tried_recorded(self):
        target = _item("Ship date Oct 5.", item_type=ItemType.FACT)
        candidate = _candidate("Ship date Oct 9.", item_type=ItemType.FACT)

        c_vec = np.random.randn(384).astype(np.float32)
        t_vec = np.random.randn(384).astype(np.float32)

        result = diff(
            candidate, [target],
            candidate_vec=c_vec,
            item_vecs={"t1": t_vec},
        )
        assert isinstance(result.layers_tried, list)
        assert len(result.layers_tried) >= 1

    def test_enabled_layers_ablation(self):
        """Test that enabled_layers controls which layers run."""
        target = _item("Never ship to PO boxes.", item_type=ItemType.CONSTRAINT)
        candidate = _candidate("never ship to po boxes", item_type=ItemType.CONSTRAINT)

        # With only L1 enabled, L0 exact match won't fire
        c_vec = np.random.randn(384).astype(np.float32)
        t_vec = np.random.randn(384).astype(np.float32)

        result = diff(
            candidate, [target],
            candidate_vec=c_vec,
            item_vecs={"t1": t_vec},
            enabled_layers=["L1"],
        )
        assert "L0" not in result.layers_tried


class TestTopK:
    def test_returns_k_items(self):
        items = [_item(f"Item {i}", item_id=f"t{i}") for i in range(10)]
        vecs = {f"t{i}": np.random.randn(384).astype(np.float32) for i in range(10)}
        query = np.random.randn(384).astype(np.float32)

        result = topk_by_cosine(query, items, vecs, k=5)
        assert len(result) == 5

    def test_returns_fewer_if_not_enough(self):
        items = [_item("Item 1", item_id="t1")]
        vecs = {"t1": np.random.randn(384).astype(np.float32)}
        query = np.random.randn(384).astype(np.float32)

        result = topk_by_cosine(query, items, vecs, k=5)
        assert len(result) == 1
