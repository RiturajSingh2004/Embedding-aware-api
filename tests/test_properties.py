"""Property tests using Hypothesis.

PLAN.md section 16 — Property tests:
- Replay determinism
- Pinned always present in context
- Budget invariant
- Lineage invariant
"""

import pytest

try:
    from hypothesis import given, settings, strategies as st
    HAS_HYPOTHESIS = True
except ImportError:
    HAS_HYPOTHESIS = False
    # Skip all tests if hypothesis not installed
    pytestmark = pytest.mark.skip("hypothesis not installed")

from semstate.core.log import append_item_added, replay
from semstate.core.store import EventStore
from semstate.tokens import count_tokens
from semstate.types import DiffResult, DiffType, ItemCandidate, ItemType


if HAS_HYPOTHESIS:

    class TestReplayDeterminism:
        @given(
            n_items=st.integers(min_value=1, max_value=20),
            seed=st.integers(min_value=0, max_value=10000),
        )
        @settings(max_examples=30, deadline=5000)
        def test_replay_equals_live_projection(self, n_items, seed):
            """replay(all events) should equal the live projection."""
            import random
            rng = random.Random(seed)

            store = EventStore(":memory:")
            store.create_session("prop_test")

            item_types = list(ItemType)
            for i in range(n_items):
                c = ItemCandidate(
                    item_type=rng.choice(item_types),
                    text=f"Item {i}: {rng.random()}",
                    polarity=rng.choice([1, -1]),
                    source_turn=i,
                )
                append_item_added(store, "prop_test", i, f"2026-01-01T{i:02d}:00:00Z", c)

            # Get live projection
            live_items = store.get_items("prop_test")
            live_texts = sorted(it.text for it in live_items)

            # Replay
            replayed = replay(store, "prop_test")
            replay_texts = sorted(it.text for it in replayed)

            assert live_texts == replay_texts

    class TestBudgetInvariant:
        @given(
            budget=st.integers(min_value=10, max_value=5000),
        )
        @settings(max_examples=20, deadline=5000)
        def test_context_within_budget(self, budget):
            """count_tokens(context) must be <= budget."""
            from semstate.baselines.base import build_system
            from semstate.config import Config
            from semstate.llm import CachedLLM, StubLLMClient
            from semstate.index.embedder import StubEmbedder
            from semstate.types import Turn

            cfg = Config()
            llm = CachedLLM(StubLLMClient())
            embedder = StubEmbedder()
            system = build_system("Ours", cfg, llm=llm, embedder=embedder)
            system.reset("budget_test")

            # Add some turns
            for i in range(5):
                turn = Turn(
                    session_id="budget_test", idx=i, role="user",
                    text=f"Turn {i}: some content here.", ts=f"2026-01-01T0{i}:00:00Z",
                )
                system.ingest(turn)

            ctx = system.context("test query", budget)
            assert count_tokens(ctx) <= budget
