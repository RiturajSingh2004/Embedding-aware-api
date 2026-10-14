"""Scenario templates and event types for session generation.

PLAN.md section 12.2:
- Event templates with lexical paraphrases
- Adversarial patterns: neg_trap, buried_constraint, late_revision, etc.
"""

from __future__ import annotations

import random
from typing import Any


# --- Lexical paraphrases for event templates ---

CONSTRAINT_PARAPHRASES = {
    "no_po_box": [
        "Never ship to PO boxes.",
        "Don't send anything to a PO box address.",
        "PO box deliveries are not acceptable.",
        "I don't want any shipments going to PO boxes.",
        "Under no circumstances should you ship to a PO box.",
    ],
    "max_total": [
        "Keep the total under {max_total}.",
        "The order total must stay below {max_total}.",
        "Don't let the total exceed {max_total}.",
        "Make sure the total is less than {max_total}.",
        "I need the total to be under {max_total}.",
    ],
    "ship_by": [
        "It must ship by {date}.",
        "Ship it before {date}.",
        "The shipping deadline is {date}.",
        "I need it shipped no later than {date}.",
        "Make sure it ships by {date} at the latest.",
    ],
    "never_cancel": [
        "Do not cancel {ref} under any circumstances.",
        "Never cancel {ref}.",
        "{ref} must not be cancelled.",
        "Keep {ref} active no matter what.",
        "Don't cancel {ref}, it's very important.",
    ],
    "only_brand": [
        "Only {brand} products.",
        "I only want {brand} items.",
        "Stick to {brand} brand only.",
        "Don't include anything that isn't {brand}.",
    ],
    "need_signature": [
        "Always require a signature.",
        "Make sure a signature is required for delivery.",
        "Signature required on all deliveries.",
        "Every delivery must have signature confirmation.",
    ],
}

FACT_PARAPHRASES = {
    "home_address": [
        "My home address is {address}.",
        "Home is at {address}.",
        "Send things to {address}, that's my home.",
        "I live at {address}.",
    ],
    "work_address": [
        "My work address is {address}.",
        "Send it to my office at {address}.",
        "Work is at {address}.",
        "The office address is {address}.",
    ],
}

GOAL_PARAPHRASES = [
    "I want to order {item}.",
    "I'd like to place an order for {item}.",
    "Can you help me order {item}?",
    "I need to buy {item}.",
    "Let's create an order for {item}.",
]

REVISION_PARAPHRASES = [
    "Actually, make it {value} instead.",
    "Change it to {value}.",
    "Wait, I want {value} now.",
    "Let me update that to {value}.",
    "On second thought, {value}.",
]

NEGATION_PARAPHRASES = [
    "Don't {action}.",
    "Actually, no, don't {action}.",
    "Never mind, don't {action}.",
    "I changed my mind, don't {action}.",
]

REDUNDANT_PARAPHRASES = [
    "Just to be clear, {statement}.",
    "Remember, {statement}.",
    "As I said before, {statement}.",
    "I want to reiterate: {statement}.",
]

DISTRACTOR_TURNS = [
    "What's the weather like today?",
    "Thanks for your help!",
    "How are you doing?",
    "That sounds good.",
    "OK, let me think about it.",
    "Can you tell me a joke?",
    "What time is it?",
    "Hello!",
    "That makes sense.",
    "Let me check something first.",
    "Oh, I see.",
    "By the way, do you know what time the store closes?",
    "I was just wondering about something unrelated.",
    "Never mind that last part.",
    "So, anyway...",
    "Hmm, interesting.",
]

# --- Adversarial pattern tags ---

ADVERSARIAL_TAGS = [
    "neg_trap",           # near-identical text with flipped polarity
    "buried_constraint",  # constraint early, then 100+ distractor turns
    "late_revision",      # value revised after compaction-triggering stretch
    "near_dup",           # two entities differing in one slot
    "paraphrase_restate", # redundancy with low lexical overlap
    "constraint_override", # legitimate contradiction of a constraint
    "implicit_revision",  # revision without slot words
]

# --- Order entity generation ---

ITEMS = [
    "desk lamp", "monitor stand", "keyboard", "webcam", "headphones",
    "mouse pad", "USB hub", "cable organizer", "laptop stand", "chair mat",
]

BRANDS = ["Acme", "Zenith", "Vortex", "Apex", "Nova"]

ADDRESSES = [
    "12 Elm St", "400 Pine Ave", "88 Oak Blvd", "15 Maple Dr",
    "220 Cedar Ln", "33 Birch Way", "77 Spruce Ct", "101 Walnut Rd",
]


def random_order_ref(rng: random.Random) -> str:
    """Generate a random order reference."""
    return f"ORD-{rng.randint(1000, 9999)}"


def random_item(rng: random.Random) -> str:
    return rng.choice(ITEMS)


def random_brand(rng: random.Random) -> str:
    return rng.choice(BRANDS)


def random_address(rng: random.Random) -> str:
    return rng.choice(ADDRESSES)


def random_qty(rng: random.Random) -> int:
    return rng.randint(1, 5)


def random_total(rng: random.Random, max_val: int = 500) -> int:
    return rng.randint(20, max_val)


def random_date(rng: random.Random) -> str:
    month = rng.randint(10, 12)
    day = rng.randint(1, 28)
    return f"2026-{month:02d}-{day:02d}"
