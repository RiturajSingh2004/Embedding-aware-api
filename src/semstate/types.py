"""Core types, enums, and dataclasses for SemState.

Defines the domain model: item types, diff types, turns, items, candidates,
diff results, and the MemorySystem / LLMClient protocols.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ItemType(str, Enum):
    """Semantic item types extracted from user turns."""
    GOAL = "goal"
    CONSTRAINT = "constraint"
    FACT = "fact"
    PREFERENCE = "preference"


class DiffType(str, Enum):
    """Outcome of comparing a candidate item against the current state."""
    ADDED = "added"
    REVISED = "revised"
    CONTRADICTED = "contradicted"
    REDUNDANT = "redundant"


class EventKind(str, Enum):
    """Event kinds stored in the append-only log."""
    ITEM_ADDED = "ITEM_ADDED"
    ITEM_REVISED = "ITEM_REVISED"
    ITEM_CONTRADICTED = "ITEM_CONTRADICTED"
    ITEM_REDUNDANT = "ITEM_REDUNDANT"
    GOAL_SHIFTED = "GOAL_SHIFTED"
    COMPACTED = "COMPACTED"
    PIN_SET = "PIN_SET"


class ItemStatus(str, Enum):
    """Status of an item in the projection."""
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DISPUTED = "disputed"
    COMPACTED = "compacted"


class DiffLayer(str, Enum):
    """Layers in the semantic diff cascade, ordered by cost."""
    L0 = "L0"
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Turn:
    """A single conversation turn."""
    session_id: str
    idx: int
    role: str           # "user" | "assistant"
    text: str
    ts: str             # ISO 8601 UTC


@dataclass
class ItemCandidate:
    """Output of the extractor: a candidate item not yet diffed or stored."""
    item_type: ItemType
    text: str           # canonical, self-contained, present tense
    slots: dict[str, Any] = field(default_factory=dict)
    polarity: int = 1   # +1 affirm, -1 negate
    source_turn: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_type": self.item_type.value,
            "text": self.text,
            "slots": self.slots,
            "polarity": self.polarity,
            "source_turn": self.source_turn,
        }


@dataclass
class Item(ItemCandidate):
    """A stored item in the projection, with identity and status."""
    item_id: str = ""
    status: str = "active"
    pinned: bool = False
    created_seq: int = 0
    created_turn: int = 0
    superseded_seq: int | None = None
    superseded_by: str | None = None
    supersede_kind: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d.update({
            "item_id": self.item_id,
            "status": self.status,
            "pinned": self.pinned,
            "created_seq": self.created_seq,
            "created_turn": self.created_turn,
            "superseded_seq": self.superseded_seq,
            "superseded_by": self.superseded_by,
            "supersede_kind": self.supersede_kind,
        })
        return d


@dataclass
class DiffResult:
    """Outcome of the semantic diff cascade for one candidate."""
    diff_type: DiffType
    target_item_id: str | None = None
    confidence: float = 1.0     # [0, 1]
    layer: str = "L0"           # "L0".."L3"
    layers_tried: list[str] = field(default_factory=list)
    llm_calls: int = 0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class Event:
    """An immutable event in the append-only log."""
    event_id: str
    session_id: str
    turn_idx: int
    ts: str
    kind: EventKind
    item_id: str | None = None
    target_item_id: str | None = None
    item_type: str | None = None
    text: str | None = None
    slots_json: str = "{}"
    polarity: int | None = None
    diff_conf: float | None = None
    diff_layer: str | None = None
    view_id: str | None = None
    payload_json: str = "{}"
    seq: int | None = None  # set by the store after insert

    @property
    def slots(self) -> dict[str, Any]:
        return json.loads(self.slots_json) if self.slots_json else {}

    @property
    def payload(self) -> dict[str, Any]:
        return json.loads(self.payload_json) if self.payload_json else {}


@dataclass
class ViewRecord:
    """A compressed view produced by the compactor."""
    view_id: str
    session_id: str
    created_seq: int
    text: str
    n_tokens: int
    kind: str           # "cluster_summary" | "turn_summary"
    generation: int = 1
    fidelity_ok: bool = True
    lineage_event_seqs: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------

@runtime_checkable
class MemorySystem(Protocol):
    """Every system under test (ours and all baselines) implements this."""

    @property
    def name(self) -> str:
        """System name (e.g., 'B0', 'B1', 'Ours')."""
        ...

    def reset(self, session_id: str) -> None:
        """Reset state for a new session."""
        ...

    def ingest(self, turn: Turn) -> None:
        """Process a conversation turn, mutating internal state."""
        ...

    def context(self, request: str, budget_tokens: int) -> str:
        """Assemble context under token budget. MUST be pure (no side effects)."""
        ...

    def stats(self) -> dict[str, float]:
        """Return counters: llm_calls, tokens, compactions, ms, etc."""
        ...


@runtime_checkable
class LLMClient(Protocol):
    """Protocol for LLM API calls."""

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 512,
        json_mode: bool = False,
        tag: str = "",
    ) -> str:
        """Send a completion request and return the text response."""
        ...
