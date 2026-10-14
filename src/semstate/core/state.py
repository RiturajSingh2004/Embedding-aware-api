"""SemState facade: the main MemorySystem implementation.

PLAN.md section 5 — SDK facade:
- ingest(turn) → extract → diff → append events → maybe compact
- context(request, budget) → assembler (pure)
- replay(upto_seq) → rebuild projection
- rebuild_index(model_id, model_version)
- diff(text) → dry-run diff (no writes)
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any

import numpy as np

from semstate.compact.cluster import cluster_items
from semstate.compact.fidelity import apply_fidelity_check
from semstate.compact.summarize import summarize_cluster
from semstate.config import Config, DiffThresholds, SemStateConfig
from semstate.core.assembler import assemble
from semstate.core.log import (
    append_compacted,
    append_goal_shifted,
    append_item_added,
    append_item_contradicted,
    append_item_redundant,
    append_item_revised,
    replay,
)
from semstate.core.projection import (
    count_active_tokens,
    get_active_and_disputed,
    get_active_goal,
    get_active_items,
)
from semstate.core.store import EventStore
from semstate.diff.cascade import diff as cascade_diff
from semstate.index.embedder import Embedder
from semstate.index.vectors import VectorIndex
from semstate.ingest.extractor import extract, oracle_extract
from semstate.tokens import count_tokens
from semstate.types import (
    DiffResult,
    DiffType,
    Item,
    ItemCandidate,
    ItemType,
    Turn,
)

logger = logging.getLogger(__name__)


class SemState:
    """Event-sourced semantic state — the full SemState MemorySystem.

    Orchestrates extraction, diff cascade, event logging, compaction,
    and context assembly.
    """

    def __init__(
        self,
        cfg: SemStateConfig | None = None,
        store: EventStore | None = None,
        llm: Any = None,
        embedder: Embedder | None = None,
        nli: Any = None,
        full_config: Config | None = None,
        oracle_items: dict[int, list[dict[str, Any]]] | None = None,
        enabled_layers: list[str] | None = None,
        use_pinning: bool = True,
        use_compaction: bool = True,
        use_fidelity: bool = True,
    ):
        self._cfg = cfg or SemStateConfig()
        self._store = store or EventStore()
        self._llm = llm
        self._embedder = embedder or Embedder()
        self._nli = nli
        self._full_config = full_config

        self._vector_index = VectorIndex(self._store)
        if embedder:
            self._vector_index.set_model_info(embedder.model_id, embedder.model_version)

        # Ablation controls
        self._oracle_items = oracle_items  # For oracle_extraction ablation
        self._enabled_layers = enabled_layers  # For diff ablations
        self._use_pinning = use_pinning  # For no_pin ablation
        self._use_compaction = use_compaction  # For no_compaction ablation
        self._use_fidelity = use_fidelity  # For no_lineage_check ablation

        # Session state
        self._session_id: str = ""
        self._current_turn_idx: int = -1

        # Counters
        self._compactions = 0
        self._ingest_times: list[float] = []
        self._context_times: list[float] = []

    @property
    def name(self) -> str:
        return "Ours"

    def reset(self, session_id: str) -> None:
        """Reset state for a new session."""
        self._session_id = session_id
        self._current_turn_idx = -1
        self._compactions = 0
        self._ingest_times = []
        self._context_times = []

        if not self._store.session_exists(session_id):
            cfg_hash = ""
            if self._full_config:
                import hashlib
                cfg_hash = hashlib.sha256(
                    self._full_config.model_dump_json().encode()
                ).hexdigest()[:16]
            self._store.create_session(session_id, config_hash=cfg_hash)

        self._vector_index.clear_session(session_id)

    def ingest(self, turn: Turn) -> list[DiffResult]:
        """Process a conversation turn: extract → diff → append events → maybe compact."""
        t0 = time.time()
        self._current_turn_idx = turn.idx

        # Store the turn
        self._store.store_turn(turn)

        results: list[DiffResult] = []

        # Only extract from user turns
        if turn.role != "user":
            self._ingest_times.append((time.time() - t0) * 1000)
            return results

        # Extract candidates
        if self._oracle_items and turn.idx in self._oracle_items:
            candidates = oracle_extract(self._oracle_items[turn.idx], turn.idx)
        elif self._llm:
            candidates = extract(turn.text, turn.idx, self._llm)
        else:
            candidates = []

        # Embed candidates
        if candidates:
            texts = [c.text for c in candidates]
            vecs = self._embedder.encode(texts)

        # Process each candidate through diff cascade
        for i, candidate in enumerate(candidates):
            # Get current active + disputed items
            active = get_active_and_disputed(self._store, self._session_id)

            # Get embeddings for active items
            item_vecs = self._vector_index.get_vecs(
                self._session_id,
                [it.item_id for it in active],
            )

            candidate_vec = vecs[i] if candidates else None

            # Run diff cascade
            diff_result = cascade_diff(
                candidate=candidate,
                active_items=active,
                candidate_vec=candidate_vec,
                item_vecs=item_vecs,
                nli_model=self._nli,
                llm=self._llm,
                thresholds=self._cfg.diff,
                k=self._cfg.k,
                enabled_layers=self._enabled_layers,
            )

            # Log diff
            self._store.log_diff(
                session_id=self._session_id,
                turn_idx=turn.idx,
                new_text=candidate.text,
                target_item_id=diff_result.target_item_id,
                diff_type=diff_result.diff_type.value,
                confidence=diff_result.confidence,
                layer=diff_result.layer,
                layers_tried=",".join(diff_result.layers_tried),
                latency_ms=diff_result.latency_ms,
                llm_calls=diff_result.llm_calls,
            )

            # Apply the diff result → event
            self._apply_diff(candidate, diff_result, turn)

            # Embed and index the new item if it was added/revised/contradicted
            if diff_result.diff_type != DiffType.REDUNDANT and candidate_vec is not None:
                # Find the item we just created
                items = self._store.get_items(self._session_id, status="active")
                for it in reversed(items):
                    if it.text == candidate.text and it.created_turn == turn.idx:
                        self._vector_index.add(
                            it.item_id, "item", self._session_id,
                            candidate_vec, it.created_seq,
                        )
                        break

            results.append(diff_result)

        # Check if compaction is needed
        if self._use_compaction and self._llm:
            self._maybe_compact(turn)

        self._ingest_times.append((time.time() - t0) * 1000)
        return results

    def _apply_diff(
        self, candidate: ItemCandidate, diff_result: DiffResult, turn: Turn
    ) -> None:
        """Apply a diff result by appending the appropriate event."""
        # Handle goal shifts
        if candidate.item_type == ItemType.GOAL and diff_result.diff_type in (
            DiffType.REVISED, DiffType.CONTRADICTED
        ):
            active_goal = get_active_goal(self._store, self._session_id)
            if active_goal:
                append_goal_shifted(
                    self._store, self._session_id, turn.idx, turn.ts,
                    candidate, active_goal.item_id, diff_result,
                )
                return

        if diff_result.diff_type == DiffType.ADDED:
            # Adjust pinning based on ablation
            if not self._use_pinning:
                # no_pin ablation: don't pin constraints
                original_type = candidate.item_type
                # Still add, but pinning will be handled by the log function
                # We override by not pinning in this case
                pass
            append_item_added(
                self._store, self._session_id, turn.idx, turn.ts,
                candidate, diff_result=diff_result,
            )
            # Handle no_pin ablation
            if not self._use_pinning and candidate.item_type == ItemType.CONSTRAINT:
                items = self._store.get_items(self._session_id, status="active")
                for it in reversed(items):
                    if it.text == candidate.text and it.created_turn == turn.idx:
                        it.pinned = False
                        it.__dict__["session_id"] = self._session_id
                        self._store.upsert_item(it)
                        break

        elif diff_result.diff_type == DiffType.REVISED:
            append_item_revised(
                self._store, self._session_id, turn.idx, turn.ts,
                candidate, diff_result.target_item_id or "", diff_result,
            )

        elif diff_result.diff_type == DiffType.CONTRADICTED:
            append_item_contradicted(
                self._store, self._session_id, turn.idx, turn.ts,
                candidate, diff_result.target_item_id or "", diff_result,
                tau_conflict=self._cfg.diff.tau_conflict,
            )

        elif diff_result.diff_type == DiffType.REDUNDANT:
            append_item_redundant(
                self._store, self._session_id, turn.idx, turn.ts,
                candidate, diff_result.target_item_id or "", diff_result,
            )

    def _maybe_compact(self, turn: Turn) -> None:
        """Trigger compaction if non-pinned token count exceeds threshold."""
        non_pinned_tokens = count_active_tokens(self._store, self._session_id)

        # Also count non-recent raw turns
        latest_idx = self._store.get_latest_turn_idx(self._session_id)
        threshold = int(self._cfg.compact_trigger_frac * 2000)  # Use default budget

        if non_pinned_tokens <= threshold:
            return

        # Select compaction set
        active_items = get_active_items(self._store, self._session_id)
        non_pinned = [
            it for it in active_items
            if not it.pinned
            and it.created_turn < latest_idx - self._cfg.recent_window
        ]

        if len(non_pinned) < 2:
            return

        # Get embeddings
        item_vecs = self._vector_index.get_vecs(
            self._session_id,
            [it.item_id for it in non_pinned],
        )

        # Cluster
        clusters = cluster_items(
            non_pinned, item_vecs,
            cosine_threshold=self._cfg.cluster_cosine,
        )

        # Summarize each cluster
        for cluster in clusters:
            if not cluster:
                continue

            view = summarize_cluster(
                cluster, self._session_id,
                created_seq=0,  # Will be set by event
                llm=self._llm,
            )

            # Fidelity check
            if self._use_fidelity:
                view = apply_fidelity_check(view, cluster)

            # Store view record
            self._store.store_view_record(view)

            # Embed the view
            view_vec = self._embedder.encode_single(view.text)
            self._vector_index.add(
                view.view_id, "view", self._session_id, view_vec,
            )

            # Append compacted event
            source_ids = [it.item_id for it in cluster]
            append_compacted(
                self._store, self._session_id, turn.idx, turn.ts,
                view.view_id, source_ids,
            )

        self._compactions += 1

    def context(self, request: str, budget_tokens: int) -> str:
        """Assemble context under token budget. MUST be pure (no side effects)."""
        t0 = time.time()
        ctx = assemble(
            store=self._store,
            session_id=self._session_id,
            request=request,
            budget_tokens=budget_tokens,
            vector_index=self._vector_index,
            embedder=self._embedder,
            recent_window=self._cfg.recent_window,
            weights=self._cfg.assembler_weights,
            recency_tau_turns=self._cfg.recency_tau_turns,
        )
        self._context_times.append((time.time() - t0) * 1000)
        return ctx

    def replay_state(self, upto_seq: int | None = None) -> list[Item]:
        """Rebuild the item projection from the event log."""
        return replay(self._store, self._session_id, upto_seq)

    def rebuild_index(self, model_id: str, model_version: str) -> None:
        """Re-embed all items and views from the log."""
        self._vector_index.clear_session(self._session_id)
        self._vector_index.set_model_info(model_id, model_version)

        items = self._store.get_items(self._session_id)
        if items:
            texts = [it.text for it in items]
            vecs = self._embedder.encode(texts)
            for item, vec in zip(items, vecs):
                self._vector_index.add(
                    item.item_id, "item", self._session_id,
                    vec, item.created_seq,
                )

        views = self._store.get_view_records(self._session_id)
        if views:
            texts = [v.text for v in views]
            vecs = self._embedder.encode(texts)
            for view, vec in zip(views, vecs):
                self._vector_index.add(
                    view.view_id, "view", self._session_id,
                    vec, view.created_seq,
                )

    def diff_dryrun(self, text: str) -> list[DiffResult]:
        """Dry-run diff of text vs current state (no writes)."""
        candidates = [
            ItemCandidate(
                item_type=ItemType.FACT,
                text=text,
                source_turn=self._current_turn_idx,
            )
        ]

        active = get_active_and_disputed(self._store, self._session_id)
        item_vecs = self._vector_index.get_vecs(
            self._session_id,
            [it.item_id for it in active],
        )

        vecs = self._embedder.encode([text])
        candidate_vec = vecs[0]

        result = cascade_diff(
            candidate=candidates[0],
            active_items=active,
            candidate_vec=candidate_vec,
            item_vecs=item_vecs,
            nli_model=self._nli,
            llm=self._llm,
            thresholds=self._cfg.diff,
            k=self._cfg.k,
            enabled_layers=self._enabled_layers,
        )
        return [result]

    def stats(self) -> dict[str, float]:
        """Return counters for benchmarking."""
        import statistics

        llm_stats = {}
        if hasattr(self._llm, "stats"):
            llm_stats = self._llm.stats()

        return {
            "compactions": float(self._compactions),
            "ingest_ms_p50": float(statistics.median(self._ingest_times)) if self._ingest_times else 0.0,
            "ingest_ms_p95": float(sorted(self._ingest_times)[int(len(self._ingest_times) * 0.95)] if self._ingest_times else 0.0),
            "context_ms_p50": float(statistics.median(self._context_times)) if self._context_times else 0.0,
            "context_ms_p95": float(sorted(self._context_times)[int(len(self._context_times) * 0.95)] if self._context_times else 0.0),
            **llm_stats,
        }
