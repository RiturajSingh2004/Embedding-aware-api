# Architecture Decision Records: SemState

Status values: Proposed, Accepted, Superseded. All records below are **Accepted** for the MVP unless noted. Revisit after the week-3 checkpoint.

---

## ADR-001: Append-only event log as source of truth

**Context.** Lossy compression and clean diffs conflict: once state is summarized, diffing against the pre-compression state is ill-defined, and information is unrecoverable.

**Decision.** All state changes are typed, immutable events in an append-only log. Views (pinned store, compressed summaries, vector index) are rebuildable projections.

**Alternatives.**
- Mutable state object updated in place: simple, but loses history and makes diff and rollback impossible.
- Summary-only memory: cheapest, but drift compounds and errors are irreversible.

**Consequences.** (+) Replay, audit, rollback, and fair diffing across compaction. (+) Indexes can be rebuilt when embedding models change. (−) Storage grows; projections cost compute. (−) Extra design work for projections and lineage.

---

## ADR-002: Typed diff via a cost-ordered cascade

**Context.** Cosine distance conflates topical similarity with semantic difference ("cancel" vs "don't cancel" are near neighbors). An LLM judge is accurate but slow and costly per turn.

**Decision.** Classify each new item against the current view as `added | revised | contradicted | redundant` with a confidence, using layers ordered by cost: L0 exact/normalized hash, L1 embedding distance, L2 NLI entailment/contradiction, L3 LLM judge. Escalate only when confidence is below a per-layer threshold.

**Alternatives.**
- Embedding distance only: cheap, fails on negation and goal shifts.
- LLM-only: strong baseline, high cost and latency.
- Wasserstein or other set-level distances: deferred; needs a demonstrated win over centroid or Chamfer on small state sizes.

**Consequences.** (+) Cost scales with difficulty; each layer is independently measurable and ablatable. (−) Thresholds must be tuned on a dev split; more moving parts. Embedding distance is a signal, not the definition of meaning.

---

## ADR-003: Pinned store exempt from lossy compaction

**Context.** The most damaging compaction failure is silently dropping a user's hard constraint ("never ship to PO boxes").

**Decision.** Items typed as hard constraints (and the active goal) are projected into a pinned store that is always included in the assembled prompt and never summarized. Changes to pinned items go through the diff cascade and require an explicit `revised` or `contradicted` event.

**Alternatives.**
- Rely on summarizer to keep important items: unreliable and unmeasurable.
- Pin everything: defeats compression.

**Consequences.** (+) Directly measurable via constraint survival rate. (+) Small, bounded token cost. (−) Depends on extraction correctly typing constraints; misclassified constraints are unprotected. Mitigation: evaluate extraction separately and run an oracle-extraction ablation.

---

## ADR-004: Lineage on every derived record

**Context.** Diff across a compression boundary and disambiguating near-duplicates require knowing what a summary came from.

**Decision.** Every compressed view record stores the event ids it derives from. Diff and retrieval operate on views but can resolve to source events for verification.

**Alternatives.** Summaries without provenance (simpler, but diff and debugging become guesswork).

**Consequences.** (+) Verify-before-act, auditability, and a clean "no lineage" ablation. (−) Extra storage and bookkeeping in the compactor.

---

## ADR-005: Vector index is derived, versioned, and never authoritative

**Context.** Embeddings go stale when the model changes and can lag writes.

**Decision.** The index is built only from the log. Each vector stores the embedding model id and version; queries never mix versions. A recent-events exact lookup layer covers the async-embedding gap.

**Alternatives.** Treat vectors as primary storage (fast, but unrecoverable on model change and not auditable).

**Consequences.** (+) Safe model migration by re-embedding from the log. (−) Rebuild cost; a small freshness layer to maintain.

---

## ADR-006: SQLite for log and pinned store; FAISS (or sqlite-vec) for vectors

**Context.** This is a small, reproducible research project. Operational complexity would distract from the design claims.

**Decision.** SQLite for the event log and projections; FAISS flat index (or sqlite-vec) for retrieval. Storage sits behind narrow interfaces (`EventStore`, `VectorIndex`) so it can be swapped.

**Alternatives.** Postgres + pgvector, Qdrant: better for scale and filtered ANN, unnecessary for hundreds of sessions.

**Consequences.** (+) Zero-ops, portable, deterministic. (−) Does not demonstrate scale claims; explicitly out of scope and stated as a limitation.

---

## ADR-007: Decision equivalence as the primary metric

**Context.** "Semantic retention" judged by an LLM rewards fluent summaries that hallucinate plausible detail, and inherits judge bias.

**Decision.** Primary metrics are observable: constraint survival rate, decision equivalence (same action from compressed state as from full history or gold), and stale-belief error. LLM judging is secondary, with a human-checked subsample to estimate agreement.

**Alternatives.** Reconstruction similarity or judge-scored retention only.

**Consequences.** (+) Ties evaluation to behavior and safety. (−) Requires scenarios with well-defined gold actions, which limits realism; mitigated by the small human-labeled set.

---

## ADR-008: Synthetic generator with gold intent, plus a small realistic set

**Context.** Real sessions lack ground-truth goals, so drift and retention cannot be measured on them alone.

**Decision.** A seeded scenario generator injects constraints, contradictions, goal shifts, redundancy, near-duplicates, and distractors with a known state timeline. A 30 to 50 session realistic set with human labels validates that results transfer.

**Alternatives.** Public memory benchmarks only (LoCoMo, LongMemEval): they test conversational recall, not typed diff or constraint survival.

**Consequences.** (+) Controlled, reproducible, sweepable difficulty. (−) Risk of designing to the benchmark. Mitigation: adversarial templates written before tuning, threshold tuning on a dev split only, and reporting losses.

---

## ADR-009: Equal token budgets and fixed models across systems

**Context.** Comparisons are meaningless if baselines get less context or a weaker model.

**Decision.** All systems, including ours, assemble prompts under the same token budget and use the same pinned LLM (temperature 0), embedding model, and seeds. Baselines B1 and B3 are tuned on the dev split like ours, and a hybrid B4 is included as a strong "typical stack".

**Alternatives.** Compare each system at its natural default configuration (easier, but invites strawman criticism).

**Consequences.** (+) Credible, paired comparisons. (−) Tuning effort for baselines; extra runs.

---

## ADR-010: Deferred decisions

Recorded so they are conscious omissions, not oversights.

- **Wasserstein/OT diff:** deferred until a case shows it beating centroid or Chamfer distance at realistic state sizes.
- **Learned resolver / feedback updates:** out of scope for MVP.
- **Multi-tenant isolation, deletion guarantees, adversarial (prompt-injection) records:** important, not evaluated here; listed as future work.
- **Custom or fine-tuned embedding model:** off-the-shelf only.

**Consequence.** The MVP tests one claim well (typed, event-sourced state vs. common patterns) instead of several claims weakly.