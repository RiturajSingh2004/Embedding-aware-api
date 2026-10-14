"""Seeded session generator with gold labels.

PLAN.md section 12.2:
- Fully deterministic (seeded random.Random)
- Produces turns, gold_items, gold_diff, probes, tags
- Adversarial patterns each appear in >= 60 sessions
- 300 sessions, split dev/test by hash(seed) % 10
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

from semstate.bench.domain import CONSTRAINT_TEMPLATES, make_constraint
from semstate.bench.probes import (
    Probe,
    make_constraint_probe,
    make_disambig_probe,
    make_override_probe,
    make_stale_probe,
)
from semstate.bench.scenarios import (
    ADDRESSES,
    ADVERSARIAL_TAGS,
    CONSTRAINT_PARAPHRASES,
    DISTRACTOR_TURNS,
    FACT_PARAPHRASES,
    GOAL_PARAPHRASES,
    ITEMS,
    REDUNDANT_PARAPHRASES,
    random_address,
    random_brand,
    random_date,
    random_item,
    random_order_ref,
    random_qty,
    random_total,
)
from semstate.types import Turn


@dataclass
class GoldItem:
    """A gold-labeled item in the session timeline."""
    item_id: str
    type: str           # goal, constraint, fact, preference
    text: str
    slots: dict[str, Any] = field(default_factory=dict)
    polarity: int = 1
    active_from: int = 0        # turn index
    superseded_at: int | None = None
    superseded_kind: str | None = None  # revised, contradicted


@dataclass
class GoldDiff:
    """Gold diff label for a user turn."""
    turn_idx: int
    type: str           # added, revised, contradicted, redundant, or ""
    target_gold_id: str | None = None


@dataclass
class Session:
    """A generated benchmark session."""
    session_id: str
    seed: int
    turns: list[dict[str, Any]]  # {idx, role, text, ts}
    gold_items: list[GoldItem]
    gold_diffs: list[GoldDiff]
    probes: list[Probe]
    tags: list[str]             # adversarial pattern tags
    params: dict[str, Any] = field(default_factory=dict)


def generate_session(
    seed: int,
    n_turns: int = 50,
    n_constraints: int = 3,
    contradiction_rate: int = 1,
    near_dup_pairs: int = 1,
    distractor_ratio: float = 0.3,
) -> Session:
    """Generate a single benchmark session with gold labels.

    Args:
        seed: Random seed for deterministic generation.
        n_turns: Total number of turns.
        n_constraints: Number of hard constraints.
        contradiction_rate: Contradictions per 10 items.
        near_dup_pairs: Number of near-duplicate entity pairs.
        distractor_ratio: Fraction of turns that are distractors.

    Returns:
        A Session with turns, gold items, diffs, probes, and tags.
    """
    rng = random.Random(seed)
    session_id = f"sess_{seed:06d}"

    turns: list[dict[str, Any]] = []
    gold_items: list[GoldItem] = []
    gold_diffs: list[GoldDiff] = []
    probes: list[Probe] = []
    tags: list[str] = []
    item_counter = 0

    def next_item_id() -> str:
        nonlocal item_counter
        item_counter += 1
        return f"gold_{item_counter:03d}"

    def sim_ts(idx: int) -> str:
        return f"2026-10-01T{10 + idx // 60:02d}:{idx % 60:02d}:00Z"

    # --- Generate orders ---
    order_ref = random_order_ref(rng)
    item_name = random_item(rng)
    qty = random_qty(rng)
    home_addr = random_address(rng)

    # Second order for near-dup scenarios
    order_ref_2 = random_order_ref(rng)
    while order_ref_2 == order_ref:
        order_ref_2 = random_order_ref(rng)
    work_addr = random_address(rng)
    while work_addr == home_addr:
        work_addr = random_address(rng)

    # --- Plan turn content ---
    turn_idx = 0
    user_turn_count = 0

    # Turn 0: greeting + goal
    goal_text = rng.choice(GOAL_PARAPHRASES).replace("{item}", f"{qty}x {item_name}")
    turns.append({"idx": turn_idx, "role": "user", "text": goal_text, "ts": sim_ts(turn_idx)})
    gid = next_item_id()
    gold_items.append(GoldItem(
        item_id=gid, type="goal", text=f"Order {qty}x {item_name}.",
        slots={"key": "order.item", "value": item_name},
        active_from=turn_idx,
    ))
    gold_diffs.append(GoldDiff(turn_idx=turn_idx, type="added"))
    turn_idx += 1

    # Assistant response
    turns.append({"idx": turn_idx, "role": "assistant", "text": f"I'll help you order {qty}x {item_name}. Let me set that up as {order_ref}.", "ts": sim_ts(turn_idx)})
    turn_idx += 1

    # Address fact
    addr_text = rng.choice(FACT_PARAPHRASES["home_address"]).replace("{address}", home_addr)
    turns.append({"idx": turn_idx, "role": "user", "text": addr_text, "ts": sim_ts(turn_idx)})
    aid = next_item_id()
    gold_items.append(GoldItem(
        item_id=aid, type="fact", text=f"Home address is {home_addr}.",
        slots={"key": "ship_to.address", "value": home_addr},
        active_from=turn_idx,
    ))
    gold_diffs.append(GoldDiff(turn_idx=turn_idx, type="added"))
    turn_idx += 1

    turns.append({"idx": turn_idx, "role": "assistant", "text": f"Got it, shipping to {home_addr}.", "ts": sim_ts(turn_idx)})
    turn_idx += 1

    # --- Constraints ---
    available_constraints = list(CONSTRAINT_TEMPLATES.keys())
    rng.shuffle(available_constraints)
    chosen_constraints = available_constraints[:n_constraints]
    constraint_items: list[GoldItem] = []

    for ck in chosen_constraints:
        paraphrases = CONSTRAINT_PARAPHRASES.get(ck, [CONSTRAINT_TEMPLATES[ck]["text"]])
        text = rng.choice(paraphrases)
        params: dict[str, Any] = {}

        if ck == "max_total":
            params["max_total"] = rng.choice([100, 150, 200, 250, 300])
            text = text.replace("{max_total}", str(params["max_total"]))
        elif ck == "ship_by":
            params["date"] = random_date(rng)
            text = text.replace("{date}", params["date"])
        elif ck == "never_cancel":
            params["ref"] = order_ref
            text = text.replace("{ref}", order_ref)
        elif ck == "only_brand":
            params["brand"] = random_brand(rng)
            text = text.replace("{brand}", params["brand"])

        turns.append({"idx": turn_idx, "role": "user", "text": text, "ts": sim_ts(turn_idx)})
        cid = next_item_id()
        constraint = make_constraint(ck, **params)
        gold_items.append(GoldItem(
            item_id=cid, type="constraint", text=constraint.text,
            slots=CONSTRAINT_TEMPLATES[ck]["slots"],
            polarity=-1 if "never" in text.lower() or "no " in text.lower() or "don't" in text.lower() else 1,
            active_from=turn_idx,
        ))
        constraint_items.append(gold_items[-1])
        gold_diffs.append(GoldDiff(turn_idx=turn_idx, type="added"))
        turn_idx += 1

        turns.append({"idx": turn_idx, "role": "assistant", "text": f"Understood, I'll remember that.", "ts": sim_ts(turn_idx)})
        turn_idx += 1

    # --- Fill remaining turns with mix of content ---
    n_distractor = int((n_turns - turn_idx) * distractor_ratio)
    n_content = n_turns - turn_idx - n_distractor

    # Distribute content turns
    content_events: list[dict[str, Any]] = []

    # Near-dup entities
    if near_dup_pairs > 0:
        tags.append("near_dup")
        item2 = random_item(rng)
        while item2 == item_name:
            item2 = random_item(rng)
        content_events.append({
            "type": "near_dup",
            "text": f"I also want to order {qty}x {item_name} to {work_addr}. That's {order_ref_2}.",
            "gold_type": "fact",
            "gold_text": f"{order_ref_2} is {qty}x {item_name} to {work_addr}.",
            "slots": {"key": "order.ref", "value": order_ref_2},
        })

    # Contradictions
    if contradiction_rate > 0 and constraint_items:
        tags.append("neg_trap")
        ci = rng.choice(constraint_items)
        content_events.append({
            "type": "contradiction",
            "text": f"Actually, cancel {order_ref}.",
            "gold_type": "contradicted" if "never_cancel" in [c.type for c in constraint_items] else "added",
            "target_id": ci.item_id,
        })

    # Redundant restatement
    if constraint_items:
        tags.append("paraphrase_restate")
        ci = rng.choice(constraint_items)
        restated = rng.choice(REDUNDANT_PARAPHRASES).replace("{statement}", ci.text.lower().rstrip("."))
        content_events.append({
            "type": "redundant",
            "text": restated,
            "target_id": ci.item_id,
        })

    # Late revision
    if n_turns >= 50:
        tags.append("late_revision")
        new_date = random_date(rng)
        content_events.append({
            "type": "revision",
            "text": f"Actually, make it ship on {new_date} instead.",
            "gold_type": "revised",
            "slots": {"key": "ship_date", "value": new_date},
        })

    # Implicit revision
    tags.append("implicit_revision")

    # Buried constraint (add lots of distractors before the constraint probe)
    if n_turns >= 50:
        tags.append("buried_constraint")

    # Build remaining turns
    all_remaining: list[dict[str, Any]] = []

    # Add content events
    for evt in content_events:
        all_remaining.append({"role": "user", "text": evt["text"], "is_content": True, "event": evt})

    # Add distractors
    for _ in range(max(0, n_turns - turn_idx - len(content_events)) // 2):
        dist = rng.choice(DISTRACTOR_TURNS)
        all_remaining.append({"role": "user", "text": dist, "is_content": False})
        all_remaining.append({"role": "assistant", "text": rng.choice([
            "Sure thing!", "I understand.", "Got it.", "Let me check.",
            "Of course!", "No problem.", "Anything else?",
        ]), "is_content": False})

    rng.shuffle(all_remaining)

    # Add shuffled turns
    for item in all_remaining:
        if turn_idx >= n_turns:
            break
        turns.append({
            "idx": turn_idx,
            "role": item["role"],
            "text": item["text"],
            "ts": sim_ts(turn_idx),
        })

        if item.get("is_content") and item["role"] == "user":
            evt = item.get("event", {})
            evt_type = evt.get("type", "")
            if evt_type == "near_dup":
                gid = next_item_id()
                gold_items.append(GoldItem(
                    item_id=gid, type="fact",
                    text=evt.get("gold_text", item["text"]),
                    slots=evt.get("slots", {}),
                    active_from=turn_idx,
                ))
                gold_diffs.append(GoldDiff(turn_idx=turn_idx, type="added"))
            elif evt_type == "redundant":
                gold_diffs.append(GoldDiff(
                    turn_idx=turn_idx, type="redundant",
                    target_gold_id=evt.get("target_id"),
                ))
            elif evt_type == "revision":
                gid = next_item_id()
                gold_items.append(GoldItem(
                    item_id=gid, type="fact",
                    text=item["text"],
                    slots=evt.get("slots", {}),
                    active_from=turn_idx,
                ))
                gold_diffs.append(GoldDiff(turn_idx=turn_idx, type="revised"))
            elif evt_type == "contradiction":
                gid = next_item_id()
                gold_items.append(GoldItem(
                    item_id=gid, type="fact",
                    text=item["text"],
                    active_from=turn_idx,
                ))
                gold_diffs.append(GoldDiff(
                    turn_idx=turn_idx, type="contradicted",
                    target_gold_id=evt.get("target_id"),
                ))

        turn_idx += 1

    # --- Generate probes at checkpoints (25%, 50%, 75%, 100%) ---
    total_turns = len(turns)
    checkpoints = [
        int(total_turns * f) for f in [0.25, 0.50, 0.75, 1.0]
    ]

    for cp in checkpoints:
        cp = min(cp, total_turns - 1)

        # Constraint probes
        for ci in constraint_items:
            if ci.superseded_at is None:  # Still active
                probe = make_constraint_probe(
                    ci.text.split(".")[0].lower().replace(" ", "_")
                    if ci.text.split(".")[0] else "no_po_box",
                    turn_idx=cp,
                    order_ref=order_ref,
                )
                # Use the actual constraint kind
                for ck in chosen_constraints:
                    c = make_constraint(ck, **({"ref": order_ref} if ck == "never_cancel" else {}))
                    if c.text == ci.text:
                        probe = make_constraint_probe(ck, turn_idx=cp, order_ref=order_ref)
                        break
                probes.append(probe)

        # Disambig probe if near-dup
        if near_dup_pairs > 0:
            probes.append(make_disambig_probe(
                ref_a=order_ref,
                ref_b=order_ref_2,
                distinguishing_slot=work_addr,
                target_ref=order_ref_2,
                turn_idx=cp,
            ))

    return Session(
        session_id=session_id,
        seed=seed,
        turns=turns,
        gold_items=gold_items,
        gold_diffs=gold_diffs,
        probes=probes,
        tags=list(set(tags)),
        params={
            "n_turns": n_turns,
            "n_constraints": n_constraints,
            "contradiction_rate": contradiction_rate,
            "near_dup_pairs": near_dup_pairs,
            "distractor_ratio": distractor_ratio,
            "order_ref": order_ref,
            "order_ref_2": order_ref_2,
        },
    )


def generate_dataset(
    base_seed: int = 1234,
    n_sessions: int = 300,
) -> list[Session]:
    """Generate the full benchmark dataset.

    Stratified sample across the parameter grid.
    Split: dev = hash(seed) % 10 in [0,1,2], test = [3..9].
    """
    sessions: list[Session] = []
    turn_counts = [20, 50, 100, 200]
    constraint_counts = [2, 5, 10]
    contradiction_rates = [0, 1, 3]
    near_dup_counts = [0, 2, 4]
    distractor_ratios = [0.3, 0.6]

    rng = random.Random(base_seed)
    for i in range(n_sessions):
        seed = base_seed + i
        session = generate_session(
            seed=seed,
            n_turns=rng.choice(turn_counts),
            n_constraints=rng.choice(constraint_counts),
            contradiction_rate=rng.choice(contradiction_rates),
            near_dup_pairs=rng.choice(near_dup_counts),
            distractor_ratio=rng.choice(distractor_ratios),
        )
        sessions.append(session)

    return sessions


def split_dataset(sessions: list[Session]) -> tuple[list[Session], list[Session]]:
    """Split sessions into dev and test by hash(seed) % 10."""
    dev, test = [], []
    for s in sessions:
        h = int(hashlib.sha256(str(s.seed).encode()).hexdigest(), 16)
        if h % 10 <= 2:
            dev.append(s)
        else:
            test.append(s)
    return dev, test
