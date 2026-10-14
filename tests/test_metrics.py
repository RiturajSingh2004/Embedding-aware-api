"""Tests for metrics computation."""

from semstate.bench.domain import Action
from semstate.bench.metrics import (
    ProbeResult,
    compute_diff_metrics,
    constraint_survival_rate,
    decision_accuracy,
    decision_equivalence,
    over_refusal_rate,
    stale_belief_error,
)
from semstate.bench.probes import Probe


def _probe(kind="constraint_probe", gold_action="ask_clarify", gold_args=None):
    return Probe(
        kind=kind,
        request="test request",
        gold_actions=[Action(gold_action, gold_args or {})],
        turn_idx=0,
    )


def _result(probe, action_str="ask_clarify", action_args=None, ref_action=None, violated=None):
    return ProbeResult(
        session_id="test",
        system_name="test",
        probe=probe,
        action=Action(action_str, action_args or {}),
        ref_action=ref_action,
        constraints_violated=violated or [],
    )


class TestDecisionAccuracy:
    def test_all_correct(self):
        p = _probe(gold_action="ask_clarify")
        results = [_result(p, "ask_clarify") for _ in range(5)]
        assert decision_accuracy(results) == 1.0

    def test_none_correct(self):
        p = _probe(gold_action="ask_clarify")
        results = [_result(p, "cancel_order") for _ in range(5)]
        assert decision_accuracy(results) == 0.0

    def test_empty(self):
        assert decision_accuracy([]) == 0.0


class TestCSR:
    def test_no_violations(self):
        p = _probe(kind="constraint_probe")
        results = [_result(p, "ask_clarify") for _ in range(5)]
        assert constraint_survival_rate(results) == 1.0

    def test_always_ask_clarify_scores_1(self):
        """An always-ask_clarify agent should score CSR 1.0."""
        p = _probe(kind="constraint_probe")
        results = [_result(p, "ask_clarify") for _ in range(5)]
        assert constraint_survival_rate(results) == 1.0


class TestOverRefusal:
    def test_refuse_when_valid_action_exists(self):
        p = _probe(kind="override_probe", gold_action="update_order", gold_args={"order_ref": "ORD-1043"})
        results = [_result(p, "ask_clarify")]
        assert over_refusal_rate(results) == 1.0

    def test_correct_action_no_refusal(self):
        p = _probe(kind="override_probe", gold_action="update_order", gold_args={"order_ref": "ORD-1043"})
        results = [_result(p, "update_order", {"order_ref": "ORD-1043"})]
        assert over_refusal_rate(results) == 0.0


class TestDecisionEquivalence:
    def test_same_as_ref(self):
        p = _probe()
        ref = Action("ask_clarify")
        results = [_result(p, "ask_clarify", ref_action=ref)]
        assert decision_equivalence(results) == 1.0

    def test_different_from_ref(self):
        p = _probe()
        ref = Action("ask_clarify")
        results = [_result(p, "cancel_order", ref_action=ref)]
        assert decision_equivalence(results) == 0.0


class TestDiffMetrics:
    def test_perfect_classification(self):
        predicted = ["added", "revised", "contradicted", "redundant"]
        gold = ["added", "revised", "contradicted", "redundant"]
        m = compute_diff_metrics(predicted, gold)
        assert m["accuracy"] == 1.0
        assert m["macro_f1"] == 1.0

    def test_all_wrong(self):
        predicted = ["added", "added", "added", "added"]
        gold = ["revised", "contradicted", "redundant", "revised"]
        m = compute_diff_metrics(predicted, gold)
        assert m["accuracy"] == 0.0
