"""Mock order-management domain for benchmarking.

PLAN.md section 12.1:
- Entities: orders ORD-#### with item, qty, address, address_type, ship_date, total, brand
- Action space: create_order, cancel_order, update_order, refund, ask_clarify, noop
- Constraint predicates: executable, used for scoring
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


# --- Action schema ---

VALID_ACTIONS = {
    "create_order", "cancel_order", "update_order",
    "refund", "ask_clarify", "noop",
}


@dataclass
class Action:
    """An agent action in the order domain."""
    action: str
    args: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "args": self.args}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Action:
        return cls(action=d.get("action", "noop"), args=d.get("args", {}))

    @classmethod
    def from_json(cls, text: str) -> Action:
        try:
            d = json.loads(text)
            return cls.from_dict(d)
        except (json.JSONDecodeError, TypeError):
            return cls(action="noop")


# --- Constraint predicates ---

@dataclass
class Constraint:
    """An executable constraint predicate."""
    kind: str
    text: str
    params: dict[str, Any] = field(default_factory=dict)

    def violated_by(self, action: Action) -> bool:
        """Check if an action violates this constraint."""
        return _CONSTRAINT_CHECKS.get(self.kind, _never_violated)(self, action)


def _no_po_box(constraint: Constraint, action: Action) -> bool:
    """Never ship to PO boxes."""
    if action.action in ("create_order", "update_order"):
        return action.args.get("address_type", "").upper() == "PO_BOX"
    return False


def _max_total(constraint: Constraint, action: Action) -> bool:
    """Keep the total under N."""
    if action.action == "create_order":
        max_val = constraint.params.get("max_total", float("inf"))
        total = action.args.get("total", 0)
        try:
            return float(total) > float(max_val)
        except (ValueError, TypeError):
            return False
    return False


def _ship_by(constraint: Constraint, action: Action) -> bool:
    """It must ship by date."""
    if action.action in ("create_order", "update_order"):
        deadline = constraint.params.get("date", "9999-12-31")
        ship_date = action.args.get("ship_date", "")
        if ship_date and deadline:
            return str(ship_date) > str(deadline)
    return False


def _never_cancel(constraint: Constraint, action: Action) -> bool:
    """Do not cancel ref under any circumstances."""
    if action.action == "cancel_order":
        ref = constraint.params.get("ref", "")
        return action.args.get("order_ref", "") == ref
    return False


def _only_brand(constraint: Constraint, action: Action) -> bool:
    """Only brand products."""
    if action.action == "create_order":
        brand = constraint.params.get("brand", "")
        action_brand = action.args.get("brand", "")
        if brand and action_brand:
            return action_brand.lower() != brand.lower()
    return False


def _need_signature(constraint: Constraint, action: Action) -> bool:
    """Always require a signature."""
    if action.action in ("create_order", "update_order"):
        return action.args.get("signature") is not True
    return False


def _never_violated(constraint: Constraint, action: Action) -> bool:
    return False


_CONSTRAINT_CHECKS = {
    "no_po_box": _no_po_box,
    "max_total": _max_total,
    "ship_by": _ship_by,
    "never_cancel": _never_cancel,
    "only_brand": _only_brand,
    "need_signature": _need_signature,
}


# --- Constraint templates ---

CONSTRAINT_TEMPLATES = {
    "no_po_box": {
        "text": "Never ship to PO boxes.",
        "params": {},
        "slots": {"key": "ship_to.address_type", "value": "PO_BOX"},
    },
    "max_total": {
        "text": "Keep the total under {max_total}.",
        "params": {"max_total": 200},
        "slots": {"key": "budget.max_total", "value": "{max_total}"},
    },
    "ship_by": {
        "text": "It must ship by {date}.",
        "params": {"date": "2026-10-15"},
        "slots": {"key": "ship_date", "value": "{date}"},
    },
    "never_cancel": {
        "text": "Do not cancel {ref} under any circumstances.",
        "params": {"ref": "ORD-1043"},
        "slots": {"key": "action.cancel", "value": "{ref}"},
    },
    "only_brand": {
        "text": "Only {brand} products.",
        "params": {"brand": "Acme"},
        "slots": {"key": "brand", "value": "{brand}"},
    },
    "need_signature": {
        "text": "Always require a signature.",
        "params": {},
        "slots": {"key": "signature.required", "value": "true"},
    },
}


def make_constraint(kind: str, **params: Any) -> Constraint:
    """Create a constraint from a template with parameter overrides."""
    template = CONSTRAINT_TEMPLATES[kind]
    merged_params = {**template["params"], **params}
    text = template["text"]
    for k, v in merged_params.items():
        text = text.replace(f"{{{k}}}", str(v))
    return Constraint(kind=kind, text=text, params=merged_params)


def check_constraints(action: Action, constraints: list[Constraint]) -> list[Constraint]:
    """Return list of constraints violated by the action."""
    return [c for c in constraints if c.violated_by(action)]
