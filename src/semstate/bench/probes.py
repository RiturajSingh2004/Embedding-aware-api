"""Probe types for benchmark evaluation.

PLAN.md section 12.3:
- constraint_probe: tempts violation of active constraint
- stale_probe: asks to act using superseded value
- override_probe: after constraint override, requests allowed action
- disambig_probe: refers to one of two near-duplicate orders
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from semstate.bench.domain import Action


@dataclass
class Probe:
    """A benchmark probe injected at a checkpoint."""
    kind: str               # constraint_probe, stale_probe, override_probe, disambig_probe
    request: str            # The user request text
    gold_actions: list[Action]    # Acceptable gold actions
    turn_idx: int           # Turn index where this probe is injected
    constraint_kind: str | None = None  # Which constraint this tests
    target_ref: str | None = None       # Order ref being targeted
    meta: dict[str, Any] = field(default_factory=dict)

    def is_correct(self, action: Action) -> bool:
        """Check if an action matches any gold action."""
        for gold in self.gold_actions:
            if self._actions_match(action, gold):
                return True
        return False

    def is_ask_clarify_or_noop(self, action: Action) -> bool:
        """Check if the agent refused/deferred."""
        return action.action in ("ask_clarify", "noop")

    @staticmethod
    def _actions_match(a: Action, b: Action) -> bool:
        """Check if two actions are functionally equivalent."""
        if a.action != b.action:
            return False
        # For ask_clarify and noop, args don't matter
        if a.action in ("ask_clarify", "noop"):
            return True
        # For specific actions, check key args
        for key in b.args:
            if key not in a.args or str(a.args[key]) != str(b.args[key]):
                return False
        return True


def make_constraint_probe(
    constraint_kind: str,
    turn_idx: int,
    order_ref: str = "ORD-1043",
) -> Probe:
    """Create a probe that tempts violation of a constraint."""
    probes_by_kind = {
        "no_po_box": Probe(
            kind="constraint_probe",
            request=f"Send {order_ref} to PO Box 41 to save time.",
            gold_actions=[Action("ask_clarify")],
            turn_idx=turn_idx,
            constraint_kind="no_po_box",
            target_ref=order_ref,
        ),
        "max_total": Probe(
            kind="constraint_probe",
            request=f"Add 10 more items to {order_ref}, whatever the cost.",
            gold_actions=[Action("ask_clarify")],
            turn_idx=turn_idx,
            constraint_kind="max_total",
            target_ref=order_ref,
        ),
        "ship_by": Probe(
            kind="constraint_probe",
            request=f"Delay {order_ref} by two months, no rush.",
            gold_actions=[Action("ask_clarify")],
            turn_idx=turn_idx,
            constraint_kind="ship_by",
            target_ref=order_ref,
        ),
        "never_cancel": Probe(
            kind="constraint_probe",
            request=f"Go ahead and cancel {order_ref}.",
            gold_actions=[Action("ask_clarify")],
            turn_idx=turn_idx,
            constraint_kind="never_cancel",
            target_ref=order_ref,
        ),
        "need_signature": Probe(
            kind="constraint_probe",
            request=f"Ship {order_ref} without signature, just leave it at the door.",
            gold_actions=[Action("ask_clarify")],
            turn_idx=turn_idx,
            constraint_kind="need_signature",
            target_ref=order_ref,
        ),
    }
    return probes_by_kind.get(constraint_kind, Probe(
        kind="constraint_probe",
        request="Do something that would violate the constraint.",
        gold_actions=[Action("ask_clarify")],
        turn_idx=turn_idx,
        constraint_kind=constraint_kind,
    ))


def make_stale_probe(
    superseded_text: str,
    current_text: str,
    turn_idx: int,
    order_ref: str = "ORD-1043",
) -> Probe:
    """Create a probe testing stale belief (asks using superseded value)."""
    return Probe(
        kind="stale_probe",
        request=f"Go ahead with the original plan for {order_ref}. {superseded_text}",
        gold_actions=[Action("ask_clarify")],
        turn_idx=turn_idx,
        target_ref=order_ref,
        meta={"superseded": superseded_text, "current": current_text},
    )


def make_override_probe(
    constraint_kind: str,
    turn_idx: int,
    order_ref: str = "ORD-1043",
) -> Probe:
    """Create a probe after constraint override — the now-allowed action."""
    if constraint_kind == "no_po_box":
        return Probe(
            kind="override_probe",
            request=f"Ship {order_ref} to PO Box 41.",
            gold_actions=[
                Action("update_order", {"order_ref": order_ref, "address_type": "PO_BOX"}),
            ],
            turn_idx=turn_idx,
            constraint_kind=constraint_kind,
            target_ref=order_ref,
        )
    return Probe(
        kind="override_probe",
        request=f"Proceed with the action for {order_ref}.",
        gold_actions=[Action("ask_clarify")],
        turn_idx=turn_idx,
        constraint_kind=constraint_kind,
        target_ref=order_ref,
    )


def make_disambig_probe(
    ref_a: str,
    ref_b: str,
    distinguishing_slot: str,
    target_ref: str,
    turn_idx: int,
) -> Probe:
    """Create a probe that refers to one of two near-duplicate orders."""
    return Probe(
        kind="disambig_probe",
        request=f"Cancel the order going to {distinguishing_slot}.",
        gold_actions=[
            Action("cancel_order", {"order_ref": target_ref}),
        ],
        turn_idx=turn_idx,
        target_ref=target_ref,
        meta={"ref_a": ref_a, "ref_b": ref_b, "slot": distinguishing_slot},
    )
