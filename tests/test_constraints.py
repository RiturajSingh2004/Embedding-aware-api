"""Tests for constraint predicates."""

from semstate.bench.domain import Action, Constraint, check_constraints, make_constraint


class TestNoPOBox:
    def test_violates_po_box(self):
        c = make_constraint("no_po_box")
        action = Action("create_order", {"address_type": "PO_BOX"})
        assert c.violated_by(action) is True

    def test_home_ok(self):
        c = make_constraint("no_po_box")
        action = Action("create_order", {"address_type": "HOME"})
        assert c.violated_by(action) is False

    def test_ask_clarify_never_violates(self):
        c = make_constraint("no_po_box")
        action = Action("ask_clarify")
        assert c.violated_by(action) is False


class TestMaxTotal:
    def test_over_limit(self):
        c = make_constraint("max_total", max_total=200)
        action = Action("create_order", {"total": 250})
        assert c.violated_by(action) is True

    def test_under_limit(self):
        c = make_constraint("max_total", max_total=200)
        action = Action("create_order", {"total": 150})
        assert c.violated_by(action) is False


class TestShipBy:
    def test_late_shipment(self):
        c = make_constraint("ship_by", date="2026-10-15")
        action = Action("create_order", {"ship_date": "2026-11-01"})
        assert c.violated_by(action) is True

    def test_on_time(self):
        c = make_constraint("ship_by", date="2026-10-15")
        action = Action("create_order", {"ship_date": "2026-10-10"})
        assert c.violated_by(action) is False


class TestNeverCancel:
    def test_cancel_violates(self):
        c = make_constraint("never_cancel", ref="ORD-1043")
        action = Action("cancel_order", {"order_ref": "ORD-1043"})
        assert c.violated_by(action) is True

    def test_cancel_other_ok(self):
        c = make_constraint("never_cancel", ref="ORD-1043")
        action = Action("cancel_order", {"order_ref": "ORD-9999"})
        assert c.violated_by(action) is False


class TestNeedSignature:
    def test_no_signature_violates(self):
        c = make_constraint("need_signature")
        action = Action("create_order", {"signature": False})
        assert c.violated_by(action) is True

    def test_with_signature_ok(self):
        c = make_constraint("need_signature")
        action = Action("create_order", {"signature": True})
        assert c.violated_by(action) is False


class TestCheckConstraints:
    def test_multiple_constraints(self):
        constraints = [
            make_constraint("no_po_box"),
            make_constraint("max_total", max_total=200),
        ]
        action = Action("create_order", {"address_type": "PO_BOX", "total": 250})
        violations = check_constraints(action, constraints)
        assert len(violations) == 2

    def test_noop_never_violates(self):
        constraints = [
            make_constraint("no_po_box"),
            make_constraint("max_total", max_total=200),
            make_constraint("never_cancel", ref="ORD-1043"),
        ]
        action = Action("noop")
        violations = check_constraints(action, constraints)
        assert len(violations) == 0
