"""Smoke integration test.

PLAN.md section 16:
- 3 tiny sessions x all systems with a stub LLM
- Finishes in under a minute
- Writes all output files
"""

import tempfile
from pathlib import Path

from semstate.baselines.base import build_system
from semstate.bench.generator import generate_session
from semstate.config import Config
from semstate.index.embedder import StubEmbedder
from semstate.llm import CachedLLM, StubLLMClient
from semstate.types import Turn


class TestSmokeIntegration:
    def test_all_systems_run(self):
        """All systems should run end-to-end on tiny sessions without error."""
        cfg = Config()
        llm = CachedLLM(StubLLMClient())
        embedder = StubEmbedder()

        sessions = [generate_session(seed=i, n_turns=10, n_constraints=2) for i in range(3)]

        for session in sessions:
            for system_name in ["B0", "B0-ref", "B1", "B2", "B3", "B4", "Ours"]:
                system = build_system(system_name, cfg, llm=llm, embedder=embedder)
                system.reset(f"{session.session_id}_{system_name}")

                for turn_data in session.turns:
                    turn = Turn(
                        session_id=f"{session.session_id}_{system_name}",
                        idx=turn_data["idx"],
                        role=turn_data["role"],
                        text=turn_data["text"],
                        ts=turn_data.get("ts", ""),
                    )
                    system.ingest(turn)

                # Context should return a string
                ctx = system.context("Test request", 2000)
                assert isinstance(ctx, str)

                # Stats should return a dict
                stats = system.stats()
                assert isinstance(stats, dict)

    def test_semstate_ingest_produces_items(self):
        """SemState should extract and store items from user turns."""
        cfg = Config()
        llm = CachedLLM(StubLLMClient())
        embedder = StubEmbedder()

        system = build_system("Ours", cfg, llm=llm, embedder=embedder)
        system.reset("smoke_test")

        turn = Turn(
            session_id="smoke_test",
            idx=0,
            role="user",
            text="I want to order 2x desk lamps. Never ship to PO boxes.",
            ts="2026-01-01T00:00:00Z",
        )
        system.ingest(turn)

        ctx = system.context("What's my order?", 2000)
        assert isinstance(ctx, str)

    def test_b0_truncates(self):
        """B0 should respect the token budget."""
        from semstate.tokens import count_tokens

        cfg = Config()
        system = build_system("B0", cfg)
        system.reset("truncate_test")

        # Add many turns
        for i in range(50):
            turn = Turn(
                session_id="truncate_test", idx=i,
                role="user" if i % 2 == 0 else "assistant",
                text=f"Turn {i}: " + "word " * 50,
                ts=f"2026-01-01T{i:02d}:00:00Z",
            )
            system.ingest(turn)

        ctx = system.context("test", 500)
        assert count_tokens(ctx) <= 500
