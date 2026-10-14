"""Semantic diff cascade orchestrator.

PLAN.md section 7.3 — Cascade pseudocode:
1. Select top-k candidates by cosine similarity from same item_type
2. Run layers L0 → L1 → L2 → L3 in order, escalating on None
3. L3 is always terminal (never returns None)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from semstate.config import DiffThresholds
from semstate.diff import l0_slots, l1_embed, l2_nli, l3_llm
from semstate.diff.l1_embed import cosine_similarity
from semstate.types import DiffResult, DiffType, Item, ItemCandidate


def topk_by_cosine(
    candidate_vec: np.ndarray,
    items: list[Item],
    item_vecs: dict[str, np.ndarray],
    k: int = 5,
) -> list[Item]:
    """Select top-k items by cosine similarity to the candidate."""
    scored: list[tuple[float, Item]] = []
    for item in items:
        vec = item_vecs.get(item.item_id)
        if vec is not None:
            sim = cosine_similarity(candidate_vec, vec)
            scored.append((sim, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:k]]


def diff(
    candidate: ItemCandidate,
    active_items: list[Item],
    candidate_vec: np.ndarray | None = None,
    item_vecs: dict[str, np.ndarray] | None = None,
    nli_model: Any | None = None,
    llm: Any | None = None,
    thresholds: DiffThresholds | None = None,
    k: int = 5,
    enabled_layers: list[str] | None = None,
) -> DiffResult:
    """Run the full semantic diff cascade.

    Args:
        candidate: New item candidate to diff.
        active_items: Current active/disputed items of the same type.
        candidate_vec: Embedding of the candidate (needed for L1+).
        item_vecs: Embeddings of active items keyed by item_id.
        nli_model: NLI model for L2.
        llm: LLM client for L3.
        thresholds: Diff thresholds (uses defaults if None).
        k: Top-k candidates to compare.
        enabled_layers: Which layers to enable (default: all). For ablations.

    Returns:
        DiffResult with the diff outcome.
    """
    t0 = time.time()
    th = thresholds or DiffThresholds()
    layers = enabled_layers or ["L0", "L1", "L2", "L3"]
    tried: list[str] = []
    item_vecs = item_vecs or {}

    # Filter to same item_type
    same_type = [
        it for it in active_items
        if (it.item_type.value if hasattr(it.item_type, "value") else it.item_type)
        == (candidate.item_type.value if hasattr(candidate.item_type, "value") else candidate.item_type)
    ]

    # Candidate selection: top-k by cosine
    if candidate_vec is not None and same_type:
        cands = topk_by_cosine(candidate_vec, same_type, item_vecs, k=k)
    else:
        cands = same_type[:k]

    if not cands:
        return DiffResult(
            diff_type=DiffType.ADDED,
            target_item_id=None,
            confidence=1.0,
            layer="L0",
            layers_tried=["L0"],
            llm_calls=0,
            latency_ms=(time.time() - t0) * 1000,
        )

    total_llm_calls = 0

    # L0: Slots and exact
    if "L0" in layers:
        tried.append("L0")
        res = l0_slots.run(candidate, cands)
        if res is not None:
            res.layers_tried = list(tried)
            res.latency_ms = (time.time() - t0) * 1000
            return res

    # L1: Embedding distance
    if "L1" in layers and candidate_vec is not None:
        tried.append("L1")
        res = l1_embed.run(
            candidate, cands, candidate_vec, item_vecs,
            t_add=th.t_add, t_dup=th.t_dup,
        )
        if res is not None:
            res.layers_tried = list(tried)
            res.latency_ms = (time.time() - t0) * 1000
            return res

    # L2: NLI
    if "L2" in layers and nli_model is not None:
        tried.append("L2")
        res = l2_nli.run(
            candidate, cands, nli_model,
            candidate_vec=candidate_vec,
            target_vecs=item_vecs,
            t_con=th.t_con, t_ent=th.t_ent,
            t_low=th.t_low, t_rev=th.t_rev,
        )
        if res is not None:
            res.layers_tried = list(tried)
            res.latency_ms = (time.time() - t0) * 1000
            return res

    # L3: LLM judge (terminal)
    if "L3" in layers and llm is not None:
        tried.append("L3")
        res = l3_llm.run(candidate, cands, llm)
        res.layers_tried = list(tried)
        res.latency_ms = (time.time() - t0) * 1000
        total_llm_calls += res.llm_calls
        res.llm_calls = total_llm_calls
        return res

    # Fallback: if no layers resolved (e.g., missing models), default to added
    return DiffResult(
        diff_type=DiffType.ADDED,
        target_item_id=None,
        confidence=0.5,
        layer=tried[-1] if tried else "L0",
        layers_tried=tried or ["L0"],
        llm_calls=total_llm_calls,
        latency_ms=(time.time() - t0) * 1000,
    )
