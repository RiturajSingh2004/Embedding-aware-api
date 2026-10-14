"""Vector index: in-memory NumPy matrix with version isolation.

PLAN.md section 10:
- VectorIndex: add, search, filter by model_id/version
- Per-session in-memory NumPy matrix
- Queries never mix model versions (invariant 5)
- FAISS flat index can be swapped in behind the same interface
"""

from __future__ import annotations

from typing import Any

import numpy as np

from semstate.core.store import EventStore
from semstate.diff.l1_embed import cosine_similarity


class VectorIndex:
    """In-memory vector index backed by NumPy.

    Brute-force exact search (sessions have at most a few hundred vectors).
    Backed by the embedding table in EventStore for persistence.
    """

    def __init__(self, store: EventStore | None = None):
        self._store = store
        # In-memory index: {session_id: {owner_id: vec}}
        self._index: dict[str, dict[str, np.ndarray]] = {}
        self._meta: dict[str, dict[str, dict[str, Any]]] = {}  # {session_id: {owner_id: meta}}
        self._model_id: str = ""
        self._model_version: str = ""

    def set_model_info(self, model_id: str, model_version: str) -> None:
        """Set the current model id and version for new entries."""
        self._model_id = model_id
        self._model_version = model_version

    def add(
        self,
        owner_id: str,
        owner_kind: str,
        session_id: str,
        vec: np.ndarray,
        created_seq: int = 0,
    ) -> None:
        """Add a vector to the index.

        Args:
            owner_id: ID of the item/view/turn that owns this vector.
            owner_kind: 'item', 'view', or 'turn'.
            session_id: Session this vector belongs to.
            vec: The embedding vector (float32, L2-normalized).
            created_seq: Sequence number when this vector was created.
        """
        if session_id not in self._index:
            self._index[session_id] = {}
            self._meta[session_id] = {}

        self._index[session_id][owner_id] = vec.astype(np.float32)
        self._meta[session_id][owner_id] = {
            "owner_kind": owner_kind,
            "model_id": self._model_id,
            "model_version": self._model_version,
            "created_seq": created_seq,
        }

        # Persist to store if available
        if self._store:
            self._store.store_embedding(
                owner_id=owner_id,
                owner_kind=owner_kind,
                session_id=session_id,
                model_id=self._model_id,
                model_version=self._model_version,
                dim=len(vec),
                vec_blob=vec.astype(np.float32).tobytes(),
                created_seq=created_seq,
            )

    def get_vec(self, session_id: str, owner_id: str) -> np.ndarray | None:
        """Get the vector for a specific owner."""
        session_vecs = self._index.get(session_id, {})
        return session_vecs.get(owner_id)

    def get_vecs(self, session_id: str, owner_ids: list[str]) -> dict[str, np.ndarray]:
        """Get vectors for multiple owners."""
        session_vecs = self._index.get(session_id, {})
        return {oid: session_vecs[oid] for oid in owner_ids if oid in session_vecs}

    def search(
        self,
        session_id: str,
        query_vec: np.ndarray,
        k: int = 5,
        kinds: list[str] | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        exclude_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Search for the k most similar vectors in a session.

        Args:
            session_id: Session to search within.
            query_vec: Query vector.
            k: Number of results to return.
            kinds: Filter by owner_kind (e.g., ['item', 'view']).
            model_id: Filter by model_id (invariant 5).
            model_version: Filter by model_version (invariant 5).
            exclude_ids: Owner IDs to exclude from results.

        Returns:
            List of (owner_id, cosine_similarity) tuples, sorted descending.
        """
        session_vecs = self._index.get(session_id, {})
        session_meta = self._meta.get(session_id, {})
        exclude = exclude_ids or set()

        scored: list[tuple[str, float]] = []
        for owner_id, vec in session_vecs.items():
            if owner_id in exclude:
                continue

            meta = session_meta.get(owner_id, {})

            # Filter by kind
            if kinds and meta.get("owner_kind") not in kinds:
                continue

            # Filter by model version (invariant 5)
            if model_id and meta.get("model_id") != model_id:
                continue
            if model_version and meta.get("model_version") != model_version:
                continue

            sim = cosine_similarity(query_vec, vec)
            scored.append((owner_id, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def load_from_store(
        self,
        session_id: str,
        model_id: str,
        model_version: str,
    ) -> None:
        """Load vectors from the persistent store into memory."""
        if not self._store:
            return

        rows = self._store.get_embeddings(session_id, model_id, model_version)
        for row in rows:
            vec = np.frombuffer(row["vec"], dtype=np.float32)
            if session_id not in self._index:
                self._index[session_id] = {}
                self._meta[session_id] = {}

            self._index[session_id][row["owner_id"]] = vec
            self._meta[session_id][row["owner_id"]] = {
                "owner_kind": row["owner_kind"],
                "model_id": model_id,
                "model_version": model_version,
                "created_seq": row["created_seq"],
            }

    def clear_session(self, session_id: str) -> None:
        """Clear all vectors for a session."""
        self._index.pop(session_id, None)
        self._meta.pop(session_id, None)
