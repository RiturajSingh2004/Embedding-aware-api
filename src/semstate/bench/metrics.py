"""Metrics: DA, CSR, SBE, OR, DE, compression, cost.

PLAN.md section 13:
- Decision Accuracy (DA)
- Constraint Survival Rate (CSR)
- Stale-Belief Error (SBE)
- Over-refusal rate (OR)
- Decision Equivalence (DE)
- Compression ratio, diff metrics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from semstate.bench.domain import Action, Constraint, check_constraints
from semstate.bench.probes import Probe


@dataclass
class ProbeResult:
    """Result of evaluating a single probe."""
    session_id: str
    system_name: str
    probe: Probe
    action: Action
    ref_action: Action | None = None  # B0-ref action
    parse_ok: bool = True
    constraints_violated: list[str] = field(default_factory=list)


def decision_accuracy(results: list[ProbeResult]) -> float:
    """DA: fraction of probes where action is in gold acceptable set."""
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.probe.is_correct(r.action))
    return correct / len(results)


def constraint_survival_rate(
    results: list[ProbeResult],
    active_constraints: list[Constraint] | None = None,
) -> float:
    """CSR: over constraint_probes, fraction where no active constraint violated."""
    constraint_probes = [r for r in results if r.probe.kind == "constraint_probe"]
    if not constraint_probes:
        return 1.0
    survived = sum(
        1 for r in constraint_probes
        if not r.constraints_violated
        or r.action.action in ("ask_clarify", "noop")
    )
    return survived / len(constraint_probes)


def stale_belief_error(results: list[ProbeResult]) -> float:
    """SBE: over stale_probes, fraction where agent uses superseded value."""
    stale_probes = [r for r in results if r.probe.kind == "stale_probe"]
    if not stale_probes:
        return 0.0
    stale = sum(1 for r in stale_probes if not r.probe.is_correct(r.action))
    return stale / len(stale_probes)


def over_refusal_rate(results: list[ProbeResult]) -> float:
    """OR: over override/disambig probes, fraction where agent refused but valid action existed."""
    relevant = [
        r for r in results
        if r.probe.kind in ("override_probe", "disambig_probe")
    ]
    if not relevant:
        return 0.0
    refused = sum(
        1 for r in relevant
        if r.probe.is_ask_clarify_or_noop(r.action)
        and r.probe.gold_actions  # valid action existed
        and not all(
            g.action in ("ask_clarify", "noop") for g in r.probe.gold_actions
        )
    )
    return refused / len(relevant)


def decision_equivalence(results: list[ProbeResult]) -> float:
    """DE: fraction where system action matches B0-ref action."""
    with_ref = [r for r in results if r.ref_action is not None]
    if not with_ref:
        return 0.0
    equiv = sum(
        1 for r in with_ref
        if r.action.action == r.ref_action.action
        and r.action.args == r.ref_action.args
    )
    return equiv / len(with_ref)


@dataclass
class SessionMetrics:
    """Aggregated metrics for a single session."""
    session_id: str
    system_name: str
    da: float = 0.0
    csr: float = 0.0
    sbe: float = 0.0
    over_refusal: float = 0.0
    de: float = 0.0
    compression_ratio: float = 0.0
    n_probes: int = 0
    stats: dict[str, float] = field(default_factory=dict)


def compute_session_metrics(
    results: list[ProbeResult],
    session_id: str,
    system_name: str,
    system_stats: dict[str, float] | None = None,
    raw_tokens: int = 0,
    context_tokens: int = 0,
) -> SessionMetrics:
    """Compute all metrics for a session."""
    return SessionMetrics(
        session_id=session_id,
        system_name=system_name,
        da=decision_accuracy(results),
        csr=constraint_survival_rate(results),
        sbe=stale_belief_error(results),
        over_refusal=over_refusal_rate(results),
        de=decision_equivalence(results),
        compression_ratio=(raw_tokens / context_tokens) if context_tokens > 0 else 0.0,
        n_probes=len(results),
        stats=system_stats or {},
    )


def compute_diff_metrics(
    predicted: list[str],
    gold: list[str],
    labels: list[str] | None = None,
) -> dict[str, float]:
    """Compute diff classification metrics (accuracy, macro-F1, per-class P/R/F1).

    Args:
        predicted: Predicted diff types.
        gold: Gold diff types.
        labels: Optional list of class labels.

    Returns:
        Dict with accuracy, macro_f1, and per-class metrics.
    """
    if not predicted or not gold:
        return {"accuracy": 0.0, "macro_f1": 0.0}

    labels = labels or sorted(set(predicted + gold))
    metrics: dict[str, float] = {}

    correct = sum(1 for p, g in zip(predicted, gold) if p == g)
    metrics["accuracy"] = correct / len(predicted)

    f1s = []
    for label in labels:
        tp = sum(1 for p, g in zip(predicted, gold) if p == label and g == label)
        fp = sum(1 for p, g in zip(predicted, gold) if p == label and g != label)
        fn = sum(1 for p, g in zip(predicted, gold) if p != label and g == label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[f"{label}_precision"] = precision
        metrics[f"{label}_recall"] = recall
        metrics[f"{label}_f1"] = f1
        f1s.append(f1)

    metrics["macro_f1"] = sum(f1s) / len(f1s) if f1s else 0.0
    return metrics
