"""SQLite EventStore: database initialization, migrations, and CRUD.

The store manages the SQLite database that backs the event log, projections,
views, embeddings, and diff logs. All writes to projections go through
event application — the item table is never written directly.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from semstate.tokens import count_tokens
from semstate.types import Event, EventKind, Item, ItemType, Turn, ViewRecord


_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class EventStore:
    """SQLite-backed store for the SemState event log and projections.

    Owns the database connection and provides methods for:
    - Session management
    - Turn storage
    - Event append (append-only, never update/delete)
    - Item projection (fold events → items)
    - View record and lineage storage
    - Embedding storage
    - Diff log
    """

    def __init__(self, db_path: str | Path = ":memory:"):
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize the database schema from schema.sql."""
        schema_sql = _SCHEMA_PATH.read_text()
        # Split by statement and execute individually (PRAGMA must be separate)
        for stmt in schema_sql.split(";"):
            stmt = stmt.strip()
            if stmt:
                try:
                    self._conn.execute(stmt)
                except sqlite3.OperationalError:
                    pass  # Table/index already exists
        self._conn.commit()

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def close(self) -> None:
        self._conn.close()

    # -------------------------------------------------------------------
    # Session
    # -------------------------------------------------------------------

    def create_session(
        self, session_id: str, config_hash: str = "", meta: dict[str, Any] | None = None
    ) -> None:
        """Create a new session."""
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT OR IGNORE INTO session (session_id, created_at, config_hash, meta_json) "
            "VALUES (?, ?, ?, ?)",
            (session_id, now, config_hash, json.dumps(meta or {})),
        )
        self._conn.commit()

    def session_exists(self, session_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM session WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row is not None

    # -------------------------------------------------------------------
    # Turns
    # -------------------------------------------------------------------

    def store_turn(self, turn: Turn) -> None:
        """Store a conversation turn."""
        n_tokens = count_tokens(turn.text)
        self._conn.execute(
            "INSERT OR IGNORE INTO turn (session_id, turn_idx, role, text, ts, n_tokens) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (turn.session_id, turn.idx, turn.role, turn.text, turn.ts, n_tokens),
        )
        self._conn.commit()

    def get_turns(
        self, session_id: str, from_idx: int = 0, to_idx: int | None = None
    ) -> list[Turn]:
        """Retrieve turns for a session, optionally within an index range."""
        if to_idx is not None:
            rows = self._conn.execute(
                "SELECT * FROM turn WHERE session_id = ? AND turn_idx >= ? AND turn_idx <= ? "
                "ORDER BY turn_idx",
                (session_id, from_idx, to_idx),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM turn WHERE session_id = ? AND turn_idx >= ? ORDER BY turn_idx",
                (session_id, from_idx),
            ).fetchall()
        return [
            Turn(
                session_id=row["session_id"],
                idx=row["turn_idx"],
                role=row["role"],
                text=row["text"],
                ts=row["ts"],
            )
            for row in rows
        ]

    def get_latest_turn_idx(self, session_id: str) -> int:
        """Return the highest turn_idx for a session, or -1 if none."""
        row = self._conn.execute(
            "SELECT MAX(turn_idx) as m FROM turn WHERE session_id = ?", (session_id,)
        ).fetchone()
        return row["m"] if row and row["m"] is not None else -1

    # -------------------------------------------------------------------
    # Events (append-only)
    # -------------------------------------------------------------------

    def append_event(self, event: Event) -> int:
        """Append an event to the log. Returns the assigned seq number."""
        cur = self._conn.execute(
            "INSERT INTO event "
            "(event_id, session_id, turn_idx, ts, kind, item_id, target_item_id, "
            "item_type, text, slots_json, polarity, diff_conf, diff_layer, view_id, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.event_id,
                event.session_id,
                event.turn_idx,
                event.ts,
                event.kind.value if isinstance(event.kind, EventKind) else event.kind,
                event.item_id,
                event.target_item_id,
                event.item_type,
                event.text,
                event.slots_json,
                event.polarity,
                event.diff_conf,
                event.diff_layer,
                event.view_id,
                event.payload_json,
            ),
        )
        self._conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def get_events(
        self,
        session_id: str,
        upto_seq: int | None = None,
        kind: str | None = None,
    ) -> list[Event]:
        """Retrieve events for a session, ordered by seq."""
        query = "SELECT * FROM event WHERE session_id = ?"
        params: list[Any] = [session_id]
        if upto_seq is not None:
            query += " AND seq <= ?"
            params.append(upto_seq)
        if kind is not None:
            query += " AND kind = ?"
            params.append(kind)
        query += " ORDER BY seq"
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_event(row) for row in rows]

    def get_event_by_id(self, event_id: str) -> Event | None:
        row = self._conn.execute(
            "SELECT * FROM event WHERE event_id = ?", (event_id,)
        ).fetchone()
        return self._row_to_event(row) if row else None

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            seq=row["seq"],
            event_id=row["event_id"],
            session_id=row["session_id"],
            turn_idx=row["turn_idx"],
            ts=row["ts"],
            kind=EventKind(row["kind"]),
            item_id=row["item_id"],
            target_item_id=row["target_item_id"],
            item_type=row["item_type"],
            text=row["text"],
            slots_json=row["slots_json"] or "{}",
            polarity=row["polarity"],
            diff_conf=row["diff_conf"],
            diff_layer=row["diff_layer"],
            view_id=row["view_id"],
            payload_json=row["payload_json"] or "{}",
        )

    # -------------------------------------------------------------------
    # Items (projection — written only through apply_event)
    # -------------------------------------------------------------------

    def upsert_item(self, item: Item) -> None:
        """Insert or update an item in the projection."""
        self._conn.execute(
            "INSERT OR REPLACE INTO item "
            "(item_id, session_id, item_type, text, slots_json, polarity, status, "
            "pinned, created_seq, created_turn, superseded_seq, superseded_by, supersede_kind) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                item.item_id,
                item.session_id if hasattr(item, "session_id") else "",
                item.item_type.value if isinstance(item.item_type, ItemType) else item.item_type,
                item.text,
                json.dumps(item.slots) if isinstance(item.slots, dict) else item.slots,
                item.polarity,
                item.status,
                1 if item.pinned else 0,
                item.created_seq,
                item.created_turn,
                item.superseded_seq,
                item.superseded_by,
                item.supersede_kind,
            ),
        )
        self._conn.commit()

    def get_items(
        self,
        session_id: str,
        status: str | None = None,
        pinned: bool | None = None,
        item_type: str | None = None,
    ) -> list[Item]:
        """Retrieve items with optional filters."""
        query = "SELECT * FROM item WHERE session_id = ?"
        params: list[Any] = [session_id]
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if pinned is not None:
            query += " AND pinned = ?"
            params.append(1 if pinned else 0)
        if item_type is not None:
            query += " AND item_type = ?"
            params.append(item_type)
        query += " ORDER BY created_seq"
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_item(row) for row in rows]

    def get_item(self, item_id: str) -> Item | None:
        row = self._conn.execute(
            "SELECT * FROM item WHERE item_id = ?", (item_id,)
        ).fetchone()
        return self._row_to_item(row) if row else None

    def clear_items(self, session_id: str) -> None:
        """Clear all items for a session (used by replay)."""
        self._conn.execute("DELETE FROM item WHERE session_id = ?", (session_id,))
        self._conn.commit()

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> Item:
        slots = json.loads(row["slots_json"]) if row["slots_json"] else {}
        return Item(
            item_id=row["item_id"],
            item_type=ItemType(row["item_type"]),
            text=row["text"],
            slots=slots,
            polarity=row["polarity"],
            status=row["status"],
            pinned=bool(row["pinned"]),
            created_seq=row["created_seq"],
            created_turn=row["created_turn"],
            superseded_seq=row["superseded_seq"],
            superseded_by=row["superseded_by"],
            supersede_kind=row["supersede_kind"],
            source_turn=row["created_turn"],
        )

    # -------------------------------------------------------------------
    # View records and lineage
    # -------------------------------------------------------------------

    def store_view_record(self, vr: ViewRecord) -> None:
        """Store a compressed view record and its lineage."""
        self._conn.execute(
            "INSERT OR REPLACE INTO view_record "
            "(view_id, session_id, created_seq, text, n_tokens, kind, generation, fidelity_ok) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                vr.view_id,
                vr.session_id,
                vr.created_seq,
                vr.text,
                vr.n_tokens,
                vr.kind,
                vr.generation,
                1 if vr.fidelity_ok else 0,
            ),
        )
        for event_seq in vr.lineage_event_seqs:
            self._conn.execute(
                "INSERT OR IGNORE INTO view_lineage (view_id, event_seq) VALUES (?, ?)",
                (vr.view_id, event_seq),
            )
        self._conn.commit()

    def get_view_records(self, session_id: str) -> list[ViewRecord]:
        """Retrieve all view records for a session."""
        rows = self._conn.execute(
            "SELECT * FROM view_record WHERE session_id = ? ORDER BY created_seq",
            (session_id,),
        ).fetchall()
        result = []
        for row in rows:
            lineage = self._conn.execute(
                "SELECT event_seq FROM view_lineage WHERE view_id = ? ORDER BY event_seq",
                (row["view_id"],),
            ).fetchall()
            result.append(
                ViewRecord(
                    view_id=row["view_id"],
                    session_id=row["session_id"],
                    created_seq=row["created_seq"],
                    text=row["text"],
                    n_tokens=row["n_tokens"],
                    kind=row["kind"],
                    generation=row["generation"],
                    fidelity_ok=bool(row["fidelity_ok"]),
                    lineage_event_seqs=[r["event_seq"] for r in lineage],
                )
            )
        return result

    # -------------------------------------------------------------------
    # Embeddings
    # -------------------------------------------------------------------

    def store_embedding(
        self,
        owner_id: str,
        owner_kind: str,
        session_id: str,
        model_id: str,
        model_version: str,
        dim: int,
        vec_blob: bytes,
        created_seq: int,
    ) -> None:
        """Store an embedding vector."""
        self._conn.execute(
            "INSERT OR REPLACE INTO embedding "
            "(owner_id, owner_kind, session_id, model_id, model_version, dim, vec, created_seq) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (owner_id, owner_kind, session_id, model_id, model_version, dim, vec_blob, created_seq),
        )
        self._conn.commit()

    def get_embeddings(
        self,
        session_id: str,
        model_id: str,
        model_version: str,
        owner_kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve embeddings filtered by session and model version."""
        query = (
            "SELECT * FROM embedding WHERE session_id = ? "
            "AND model_id = ? AND model_version = ?"
        )
        params: list[Any] = [session_id, model_id, model_version]
        if owner_kind is not None:
            query += " AND owner_kind = ?"
            params.append(owner_kind)
        rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    # -------------------------------------------------------------------
    # Diff log
    # -------------------------------------------------------------------

    def log_diff(
        self,
        session_id: str,
        turn_idx: int,
        new_text: str,
        target_item_id: str | None,
        diff_type: str,
        confidence: float,
        layer: str,
        layers_tried: str,
        latency_ms: float,
        llm_calls: int = 0,
    ) -> None:
        """Log a diff result for audit and analysis."""
        self._conn.execute(
            "INSERT INTO diff_log "
            "(session_id, turn_idx, new_text, target_item_id, diff_type, confidence, "
            "layer, layers_tried, latency_ms, llm_calls) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id, turn_idx, new_text, target_item_id,
                diff_type, confidence, layer, layers_tried,
                latency_ms, llm_calls,
            ),
        )
        self._conn.commit()

    # -------------------------------------------------------------------
    # Utilities
    # -------------------------------------------------------------------

    def table_hash(self, table: str, session_id: str) -> str:
        """Hash all rows of a table for purity checks (invariant 6)."""
        import hashlib
        rows = self._conn.execute(
            f"SELECT * FROM {table} WHERE session_id = ? ORDER BY rowid",  # noqa: S608
            (session_id,),
        ).fetchall()
        h = hashlib.sha256()
        for row in rows:
            h.update(str(dict(row)).encode())
        return h.hexdigest()
