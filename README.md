# SemState: Event-Sourced Semantic State for NLP-Driven Backends

**One-line claim:** An append-only event log as ground truth, plus a pinned constraint store, plus a typed semantic diff cascade, plus compressed views with lineage, preserves user constraints and agent decisions better than rolling summaries or vector retrieval at the same token budget.

## Quick Start

```bash
# Setup
make setup

# Run tests
make test

# Generate benchmark data
make gen

# Tune thresholds on dev split
make tune

# Run full benchmark on test split
make run

# Generate tables and figures
make report
```

## Architecture

![System Architecture](system_architecture_diagram.png)

```
user turn ──► SDK facade: append_turn / view / replay
                │
    Ingest: extract typed items (goal, constraint, fact, preference)
                │ candidate items
    Semantic diff cascade vs. active items
    L0 slots/exact → L1 embedding → L2 NLI → L3 LLM
    output: added | revised | contradicted | redundant
                │ typed event
    EVENT LOG (append-only, source of truth)
           │                    │
    item projection      view_record + lineage
    (+ pinned subset)    (summaries → event ids)
           └──────┬─────────────┘
           embedding table (derived, keyed by model id)
                  │
    Assembler → context string under token budget
```

## Design Invariants

1. Every projection is rebuildable from the event log alone.
2. Pinned items are always present in assembled context.
3. Every view record has at least one lineage row.
4. Assembled context never exceeds the token budget.
5. A query never mixes embedding model ids.
6. `context()` is side-effect free with respect to state.

## Research Questions

| RQ | Question |
|---|---|
| RQ1 | Does a typed diff cascade detect contradictions better than embedding distance alone? |
| RQ2 | Does event sourcing plus pinning keep more hard constraints alive? |
| RQ3 | At equal token budget, does the agent decide as well from our context as from full history? |
| RQ4 | What does it cost? |

See [PLAN.md](PLAN.md) for the full build plan and [ADR.md](ADR.md) for architecture decisions.

## License

MIT
