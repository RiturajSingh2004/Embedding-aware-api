"""Base class and factory for baseline memory systems.

PLAN.md section 11:
All baselines implement MemorySystem, use the same tokenizer,
same budget, same agent LLM and prompt, same seeds.
"""

from __future__ import annotations

import logging
from typing import Any

from semstate.config import BaselinesConfig, Config
from semstate.types import Turn

logger = logging.getLogger(__name__)


class BaselineBase:
    """Base class for all baseline memory systems.

    Provides common infrastructure: turn storage, stats counters.
    """

    _name: str = "Base"

    def __init__(self, llm: Any = None, embedder: Any = None, config: Any = None):
        self._llm = llm
        self._embedder = embedder
        self._config = config
        self._session_id: str = ""
        self._turns: list[Turn] = []
        self._stats_counters: dict[str, float] = {
            "llm_calls_billed": 0.0,
            "compactions": 0.0,
        }

    @property
    def name(self) -> str:
        return self._name

    def reset(self, session_id: str) -> None:
        self._session_id = session_id
        self._turns = []
        self._stats_counters = {
            "llm_calls_billed": 0.0,
            "compactions": 0.0,
        }

    def ingest(self, turn: Turn) -> None:
        self._turns.append(turn)

    def context(self, request: str, budget_tokens: int) -> str:
        raise NotImplementedError

    def stats(self) -> dict[str, float]:
        llm_stats = {}
        if hasattr(self._llm, "stats"):
            llm_stats = self._llm.stats()
        return {**self._stats_counters, **llm_stats}


def build_system(system_name: str, cfg: Config, llm: Any = None, embedder: Any = None) -> Any:
    """Factory function to build a memory system by name."""
    from semstate.baselines.b0_fullctx import B0FullContext, B0RefUnbounded
    from semstate.baselines.b1_summary import B1RollingSummary
    from semstate.baselines.b2_kv import B2KeyValue
    from semstate.baselines.b3_vector import B3VectorMemory
    from semstate.baselines.b4_hybrid import B4Hybrid
    from semstate.core.state import SemState

    builders = {
        "B0": lambda: B0FullContext(),
        "B0-ref": lambda: B0RefUnbounded(),
        "B1": lambda: B1RollingSummary(llm=llm, config=cfg.baselines.b1),
        "B2": lambda: B2KeyValue(llm=llm),
        "B3": lambda: B3VectorMemory(embedder=embedder, config=cfg.baselines.b3),
        "B4": lambda: B4Hybrid(llm=llm, embedder=embedder, config=cfg.baselines.b4),
        "Ours": lambda: SemState(
            cfg=cfg.semstate,
            llm=llm,
            embedder=embedder,
            full_config=cfg,
        ),
    }

    # Ablation variants
    ablation_builders = {
        "no_pin": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg, use_pinning=False,
        ),
        "diff_cosine_only": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg, enabled_layers=["L0", "L1"],
        ),
        "diff_no_llm": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg, enabled_layers=["L0", "L1", "L2"],
        ),
        "diff_llm_only": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg, enabled_layers=["L3"],
        ),
        "no_lineage_check": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg, use_fidelity=False,
        ),
        "no_compaction": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg, use_compaction=False,
        ),
        "oracle_extraction": lambda: SemState(
            cfg=cfg.semstate, llm=llm, embedder=embedder,
            full_config=cfg,
            # oracle_items will be set per session by the runner
        ),
    }

    all_builders = {**builders, **ablation_builders}

    if system_name not in all_builders:
        raise ValueError(f"Unknown system: {system_name}")

    return all_builders[system_name]()
