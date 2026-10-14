"""Isolated diff evaluation.

PLAN.md section 13.2:
- Run diff in isolation with oracle state
- Feed gold current items and gold-extracted candidates
- Report: 4-class accuracy, macro-F1, contradiction P/R/F1
- Per-layer resolution share, mean cost, mean latency
"""

from __future__ import annotations

from typing import Any

import numpy as np

from semstate.bench.metrics import compute_diff_metrics
from semstate.diff.cascade import diff as cascade_diff
from semstate.types import DiffResult, Item, ItemCandidate, ItemType


def evaluate_diff(
    gold_items: list[dict[str, Any]],
    gold_diffs: list[dict[str, Any]],
    embedder: Any | None = None,
    nli_model: Any | None = None,
    llm: Any | None = None,
    thresholds: Any | None = None,
    enabled_layers: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate diff cascade in isolation using gold data.

    Args:
        gold_items: List of gold items (current state).
        gold_diffs: List of gold diffs with candidate and expected type.
        embedder: Embedder for encoding.
        nli_model: NLI model for L2.
        llm: LLM for L3.
        thresholds: Diff thresholds.
        enabled_layers: Which layers to enable.

    Returns:
        Dict with metrics and per-layer statistics.
    """
    # Build oracle state from gold items
    oracle_items: list[Item] = []
    for g in gold_items:
        oracle_items.append(Item(
            item_id=g.get("item_id", ""),
            item_type=ItemType(g.get("type", "fact")),
            text=g.get("text", ""),
            slots=g.get("slots", {}),
            polarity=g.get("polarity", 1),
            source_turn=g.get("active_from", 0),
            status="active",
            pinned=g.get("type") in ("goal", "constraint"),
            created_seq=0,
            created_turn=g.get("active_from", 0),
        ))

    # Embed oracle items
    item_vecs: dict[str, np.ndarray] = {}
    if embedder and oracle_items:
        texts = [it.text for it in oracle_items]
        vecs = embedder.encode(texts)
        for it, vec in zip(oracle_items, vecs):
            item_vecs[it.item_id] = vec

    predicted: list[str] = []
    gold_labels: list[str] = []
    layer_counts: dict[str, int] = {"L0": 0, "L1": 0, "L2": 0, "L3": 0}
    total_latency = 0.0
    total_llm_calls = 0

    for gd in gold_diffs:
        if not gd.get("type"):
            continue

        # Build candidate from gold diff
        candidate = ItemCandidate(
            item_type=ItemType(gd.get("item_type", "fact")),
            text=gd.get("text", ""),
            slots=gd.get("slots", {}),
            polarity=gd.get("polarity", 1),
            source_turn=gd.get("turn_idx", 0),
        )

        # Embed candidate
        candidate_vec = None
        if embedder:
            candidate_vec = embedder.encode_single(candidate.text)

        # Run cascade
        result = cascade_diff(
            candidate=candidate,
            active_items=oracle_items,
            candidate_vec=candidate_vec,
            item_vecs=item_vecs,
            nli_model=nli_model,
            llm=llm,
            thresholds=thresholds,
            enabled_layers=enabled_layers,
        )

        predicted.append(result.diff_type.value)
        gold_labels.append(gd["type"])
        layer_counts[result.layer] = layer_counts.get(result.layer, 0) + 1
        total_latency += result.latency_ms
        total_llm_calls += result.llm_calls

    # Compute metrics
    metrics = compute_diff_metrics(predicted, gold_labels)

    # Per-layer stats
    total = len(predicted) or 1
    layer_stats = {
        f"share_{layer}": count / total
        for layer, count in layer_counts.items()
    }

    return {
        **metrics,
        **layer_stats,
        "total_diffs": total,
        "mean_latency_ms": total_latency / total if total else 0.0,
        "total_llm_calls": total_llm_calls,
    }
