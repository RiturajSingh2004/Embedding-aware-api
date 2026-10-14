"""L1: Embedding distance comparison (cheap).

PLAN.md section 7.2 — L1 rules:
- cos < t_add (default 0.35) for all targets → added
- cos >= t_dup (default 0.95) AND no negation cue → redundant
- Otherwise escalate
"""

from __future__ import annotations

import re

import numpy as np

from semstate.types import DiffResult, DiffType, Item, ItemCandidate


# Negation cue regex (XOR check: present in exactly one text)
_NEG_PATTERN = re.compile(
    r"\b(not|n't|never|no|cancel|stop|don't|without|instead|actually)\b",
    re.IGNORECASE,
)


def has_negation(text: str) -> bool:
    """Check if text contains negation cues."""
    return bool(_NEG_PATTERN.search(text))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = float(np.dot(a, b))
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def run(
    candidate: ItemCandidate,
    targets: list[Item],
    candidate_vec: np.ndarray,
    target_vecs: dict[str, np.ndarray],
    t_add: float = 0.35,
    t_dup: float = 0.95,
) -> DiffResult | None:
    """Run L1 embedding distance comparison.

    Args:
        candidate: The candidate item.
        targets: List of target items to compare against.
        candidate_vec: Embedding vector for the candidate.
        target_vecs: Dict mapping item_id → embedding vector.
        t_add: Threshold below which → added.
        t_dup: Threshold above which → redundant.

    Returns:
        DiffResult if resolved, None to escalate.
    """
    if not targets:
        return DiffResult(
            diff_type=DiffType.ADDED,
            target_item_id=None,
            confidence=1.0,
            layer="L1",
        )

    best_sim = -1.0
    best_target: Item | None = None

    for target in targets:
        tvec = target_vecs.get(target.item_id)
        if tvec is None:
            continue
        sim = cosine_similarity(candidate_vec, tvec)
        if sim > best_sim:
            best_sim = sim
            best_target = target

    # Check if all targets are below t_add
    if best_sim < t_add:
        conf = min(1.0, (t_add - best_sim) / t_add + 0.5)
        return DiffResult(
            diff_type=DiffType.ADDED,
            target_item_id=None,
            confidence=conf,
            layer="L1",
        )

    # Check for near-duplicate (high similarity + no negation difference)
    if best_sim >= t_dup and best_target is not None:
        c_neg = has_negation(candidate.text)
        t_neg = has_negation(best_target.text)
        # XOR: negation in exactly one → not redundant (escalate)
        if c_neg == t_neg:  # no negation flip
            return DiffResult(
                diff_type=DiffType.REDUNDANT,
                target_item_id=best_target.item_id,
                confidence=best_sim,
                layer="L1",
            )

    # Escalate to L2
    return None
