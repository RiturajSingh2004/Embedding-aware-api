# SemState: Event-Sourced Semantic State for NLP-Driven Backends

A self-contained build plan. Following it top to bottom yields a working library, a benchmark, baselines, and results.

**One-line claim:** an append-only event log as ground truth, plus a pinned constraint store, plus a typed semantic diff cascade, plus compressed views with lineage, preserves user constraints and agent decisions better than rolling summaries or vector retrieval at the same token budget.

---

## 0. Contents

1. Scope, research questions, success criteria
2. Architecture
3. Environment, dependencies, repo layout
4. Data model (SQLite schema, event types, projection rules)
5. Core interfaces (Python)
6. Ingest and extraction
7. Semantic diff cascade
8. Compactor and lineage
9. Assembler
10. Embedding index and versioning
11. Baselines
12. Benchmark: mock domain, scenario generator, probes, gold labels
13. Metrics (exact definitions)
14. Experiment protocol, configs, statistics
15. Prompts
16. Testing
17. Milestones and task checklist
18. Risks
19. Deliverables and report outline

---

## 1. Scope, research questions, success criteria

**Non-goals:** new embedding model, production-scale storage, multi-tenant isolation, adversarial injection defenses, learned resolvers. These are recorded as deferred in `ADR.md` (ADR-010).

| RQ | Question | Primary evidence |
|---|---|---|
| RQ1 | Does a typed diff cascade detect contradictions and goal shifts better than embedding distance alone, at lower cost than an LLM judge? | Diff macro-F1, contradiction P/R, cost per layer |
| RQ2 | Does event sourcing plus pinning keep more hard constraints alive across repeated compactions? | Constraint survival rate, drift curve |
| RQ3 | At equal token budget, does the agent decide as well from our context as from full history? | Decision accuracy, decision equivalence |
| RQ4 | What does it cost? | LLM calls, tokens, latency per turn |

**Success criteria (pre-registered before running the test split):**

- Ours beats B1 (rolling summary) and B4 (summary + retrieval) on constraint survival and decision accuracy at the same budget, with non-overlapping 95% bootstrap CIs on the test split.
- Cascade diff macro-F1 is within 3 points of LLM-only judge while using at least 60% fewer L3 calls.
- Cascade beats cosine-only on contradiction F1 by a clear margin.
- Losses are reported, not hidden: per-scenario-tag breakdown is mandatory.

---

## 2. Architecture

```
                 ┌───────────────────────────────────────────┐
 user turn ───►  │ SDK facade: append_turn / view / replay    │
                 └───────────────┬───────────────────────────┘
                                 │
        ┌────────────────────────▼─────────────────────────┐
        │ Ingest: extract typed items (goal, constraint,    │
        │ fact, preference) with slots and polarity         │
        └────────────────────────┬─────────────────────────┘
                                 │ candidate items
      ┌──────────────────────────▼──────────────────────────┐
      │ Semantic diff cascade vs. active items               │
      │ L0 slots/exact → L1 embedding → L2 NLI → L3 LLM      │
      │ output: added | revised | contradicted | redundant   │
      └──────────────────────────┬──────────────────────────┘
                                 │ typed event
      ┌──────────────────────────▼──────────────────────────┐
      │ EVENT LOG (append-only, source of truth)             │
      └───────┬───────────────────────────────┬─────────────┘
              │ fold                           │ compaction
   ┌──────────▼─────────┐          ┌───────────▼────────────┐
   │ item projection     │          │ view_record + lineage   │
   │ (+ pinned subset)   │          │ (summaries → event ids) │
   └──────────┬─────────┘          └───────────┬────────────┘
              └──────────────┬─────────────────┘
                     ┌───────▼────────┐
                     │ embedding table │ (derived, keyed by model id)
                     └───────┬────────┘
                             ▼
              Assembler → context string under token budget
```

**Design invariants (tested in section 16):**

1. Every projection is rebuildable from the event log alone.
2. Pinned items are always present in assembled context.
3. Every view record has at least one lineage row.
4. Assembled context never exceeds the token budget.
5. A query never mixes embedding model ids.
6. `context()` is side-effect free with respect to state (safe to fork for probes).

---

## 3. Environment, dependencies, repo layout

**Runtime:** Python 3.11+. CPU is enough (small embedder and small NLI model).

**Dependencies (`pyproject.toml`):**

```toml
[project]
name = "semstate"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "numpy", "pandas", "scikit-learn", "scipy",
  "pydantic>=2", "pyyaml", "typer", "tqdm",
  "sentence-transformers", "transformers", "torch",
  "tiktoken",
  "anthropic",            # or any provider behind the LLMClient interface
  "matplotlib",
]
[project.optional-dependencies]
dev = ["pytest", "hypothesis", "ruff", "mypy"]
[project.scripts]
semstate-bench = "semstate.bench.cli:app"
```

**Models (record exact ids and versions in every run manifest):**

| Role | Choice | Notes |
|---|---|---|
| Embedder | `BAAI/bge-small-en-v1.5` (or `all-MiniLM-L6-v2`) | Normalize vectors, cosine = dot product |
| NLI (L2) | `cross-encoder/nli-deberta-v3-small` | Verify label order from `model.config.id2label`; do not hard-code |
| LLM | One pinned API model, temperature 0 | Roles: extractor, summarizer, agent, judge, L3. Use a small/cheap model for extractor and L3, the same model for agent across all systems |
| Tokenizer | `tiktoken` `cl100k_base` | Used as the single token counter for all systems and budgets |

**Repo layout:**

```
semstate/
  pyproject.toml  Makefile  README.md
  docs/            plan.md  ADR.md
  configs/         main.yaml  dev_tuning.yaml  ablations.yaml
  src/semstate/
    types.py            # dataclasses, enums
    config.py           # pydantic config models
    llm.py              # LLMClient protocol, cache wrapper, call logger
    tokens.py           # count_tokens()
    core/
      store.py          # SQLite EventStore, migrations
      schema.sql
      log.py            # append(), read(), replay()
      projection.py     # fold events → items
      state.py          # SemState facade
      assembler.py
    ingest/
      extractor.py      # LLM extraction → ItemCandidate[]
    diff/
      cascade.py  l0_slots.py  l1_embed.py  l2_nli.py  l3_llm.py
    compact/
      cluster.py  summarize.py  fidelity.py
    index/
      embedder.py  vectors.py
    baselines/
      base.py  b0_fullctx.py  b1_summary.py  b2_kv.py  b3_vector.py  b4_hybrid.py
    bench/
      domain.py           # mock order domain + action schema + constraint predicates
      scenarios.py        # templates, event types
      generator.py        # seeded session generator + gold
      probes.py
      agent.py            # LLM agent → action JSON
      metrics.py
      diff_eval.py        # isolated diff evaluation
      runner.py  cli.py  stats.py  plots.py
  tests/
  results/      runs/  figures/  manifests/
  data/         synthetic/  realistic/
```

**Makefile targets:**

```
make setup        # venv + pip install -e .[dev]
make test         # pytest -q
make gen          # semstate-bench gen --config configs/main.yaml
make tune         # tune thresholds on dev split only
make run          # full benchmark on test split
make report       # tables + figures from results/runs
```

---

## 4. Data model

### 4.1 SQLite schema (`core/schema.sql`)

```sql
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);
INSERT INTO schema_version VALUES (1);

-- One row per logical session (one benchmark run x system x session)
CREATE TABLE IF NOT EXISTS session (
  session_id   TEXT PRIMARY KEY,
  created_at   TEXT NOT NULL,            -- ISO 8601 UTC
  config_hash  TEXT NOT NULL,
  meta_json    TEXT NOT NULL DEFAULT '{}'
);

-- Raw conversation turns (immutable)
CREATE TABLE IF NOT EXISTS turn (
  session_id   TEXT NOT NULL REFERENCES session(session_id),
  turn_idx     INTEGER NOT NULL,
  role         TEXT NOT NULL CHECK (role IN ('user','assistant')),
  text         TEXT NOT NULL,
  ts           TEXT NOT NULL,
  n_tokens     INTEGER NOT NULL,
  PRIMARY KEY (session_id, turn_idx)
);

-- The source of truth. Append-only: no UPDATE or DELETE ever issued.
CREATE TABLE IF NOT EXISTS event (
  seq            INTEGER PRIMARY KEY AUTOINCREMENT,   -- global monotonic order
  event_id       TEXT NOT NULL UNIQUE,                -- uuid4 hex
  session_id     TEXT NOT NULL REFERENCES session(session_id),
  turn_idx       INTEGER NOT NULL,
  ts             TEXT NOT NULL,
  kind           TEXT NOT NULL CHECK (kind IN (
                   'ITEM_ADDED','ITEM_REVISED','ITEM_CONTRADICTED',
                   'ITEM_REDUNDANT','GOAL_SHIFTED','COMPACTED','PIN_SET')),
  item_id        TEXT,               -- item this event creates or concerns
  target_item_id TEXT,               -- item revised/contradicted/duplicated
  item_type      TEXT CHECK (item_type IN ('goal','constraint','fact','preference')),
  text           TEXT,               -- canonical item text
  slots_json     TEXT,               -- {"key": "...", "value": "..."} etc.
  polarity       INTEGER CHECK (polarity IN (-1, 1)),
  diff_conf      REAL,
  diff_layer     TEXT CHECK (diff_layer IN ('L0','L1','L2','L3')),
  view_id        TEXT,               -- for COMPACTED
  payload_json   TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS ix_event_session_seq ON event(session_id, seq);
CREATE INDEX IF NOT EXISTS ix_event_item ON event(item_id);

-- Projection: current state of items. Rebuildable from `event`.
CREATE TABLE IF NOT EXISTS item (
  item_id        TEXT PRIMARY KEY,
  session_id     TEXT NOT NULL REFERENCES session(session_id),
  item_type      TEXT NOT NULL,
  text           TEXT NOT NULL,
  slots_json     TEXT NOT NULL DEFAULT '{}',
  polarity       INTEGER NOT NULL DEFAULT 1,
  status         TEXT NOT NULL CHECK (status IN
                   ('active','superseded','disputed','compacted')),
  pinned         INTEGER NOT NULL DEFAULT 0,
  created_seq    INTEGER NOT NULL,
  created_turn   INTEGER NOT NULL,
  superseded_seq INTEGER,
  superseded_by  TEXT,               -- item_id
  supersede_kind TEXT CHECK (supersede_kind IN ('revised','contradicted'))
);
CREATE INDEX IF NOT EXISTS ix_item_session_status ON item(session_id, status);

-- Compressed views produced by the compactor
CREATE TABLE IF NOT EXISTS view_record (
  view_id      TEXT PRIMARY KEY,
  session_id   TEXT NOT NULL REFERENCES session(session_id),
  created_seq  INTEGER NOT NULL,
  text         TEXT NOT NULL,
  n_tokens     INTEGER NOT NULL,
  kind         TEXT NOT NULL CHECK (kind IN ('cluster_summary','turn_summary')),
  generation   INTEGER NOT NULL DEFAULT 1,  -- summary-of-summary depth
  fidelity_ok  INTEGER NOT NULL DEFAULT 1   -- passed identifier/number check
);

-- Lineage: every view row maps to source events (invariant 3)
CREATE TABLE IF NOT EXISTS view_lineage (
  view_id      TEXT NOT NULL REFERENCES view_record(view_id),
  event_seq    INTEGER NOT NULL REFERENCES event(seq),
  PRIMARY KEY (view_id, event_seq)
);

-- Derived vectors, versioned by model (invariant 5)
CREATE TABLE IF NOT EXISTS embedding (
  owner_id       TEXT NOT NULL,       -- item_id or view_id
  owner_kind     TEXT NOT NULL CHECK (owner_kind IN ('item','view','turn')),
  session_id     TEXT NOT NULL,
  model_id       TEXT NOT NULL,
  model_version  TEXT NOT NULL,
  dim            INTEGER NOT NULL,
  vec            BLOB NOT NULL,       -- float32, L2-normalized
  created_seq    INTEGER NOT NULL,
  PRIMARY KEY (owner_id, model_id, model_version)
);

-- Diff audit log (used by diff evaluation and cost analysis)
CREATE TABLE IF NOT EXISTS diff_log (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id    TEXT NOT NULL,
  turn_idx      INTEGER NOT NULL,
  new_text      TEXT NOT NULL,
  target_item_id TEXT,
  diff_type     TEXT NOT NULL,
  confidence    REAL NOT NULL,
  layer         TEXT NOT NULL,
  layers_tried  TEXT NOT NULL,        -- e.g. "L0,L1,L2"
  latency_ms    REAL NOT NULL,
  llm_calls     INTEGER NOT NULL DEFAULT 0
);
```

### 4.2 Event kinds and projection fold rules

| Event kind | Required fields | Effect on `item` projection |
|---|---|---|
| `ITEM_ADDED` | item_id, item_type, text, slots, polarity | Insert row, status `active`; `pinned=1` if type is `constraint` or `goal` |
| `ITEM_REVISED` | item_id (new), target_item_id, text, slots | Insert new row `active`; old row: status `superseded`, `superseded_by=new`, kind `revised`; new row inherits `pinned` |
| `ITEM_CONTRADICTED` | item_id (new), target_item_id, diff_conf | Insert new row; if `diff_conf >= tau_conflict` old row `superseded` (kind `contradicted`, newest wins); else both rows status `disputed` |
| `ITEM_REDUNDANT` | item_id (new, not inserted), target_item_id | No item change; log only (audit and redundancy stats) |
| `GOAL_SHIFTED` | item_id (new goal), target_item_id (old goal) | New goal row `active` and pinned; old goal `superseded` (kind `revised`) |
| `COMPACTED` | view_id, payload `{"source_items": [...]}` | Source non-pinned items: status `compacted` (excluded from raw rendering; still in log) |
| `PIN_SET` | item_id, payload `{"pinned": 0|1}` | Set `pinned` |

`replay(session_id, upto_seq=None)` folds events in `seq` order using exactly these rules. `item` is never written except through `apply(event)`.

### 4.3 Item types

| Type | Meaning | Pinned | Example |
|---|---|---|---|
| `goal` | What the user is currently trying to accomplish | yes (one active) | "Ship order ORD-1043 to home" |
| `constraint` | Hard rule the agent must obey | yes | "Never ship to PO boxes" |
| `fact` | Stable info | no | "Home address is 12 Elm St" |
| `preference` | Soft preference | no | "Prefers morning delivery" |

---

## 5. Core interfaces (`types.py`, `baselines/base.py`)

```python
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, Any

class ItemType(str, Enum):
    GOAL = "goal"; CONSTRAINT = "constraint"; FACT = "fact"; PREFERENCE = "preference"

class DiffType(str, Enum):
    ADDED = "added"; REVISED = "revised"
    CONTRADICTED = "contradicted"; REDUNDANT = "redundant"

@dataclass(frozen=True)
class Turn:
    session_id: str
    idx: int
    role: str          # "user" | "assistant"
    text: str
    ts: str            # ISO 8601 UTC (benchmark uses a deterministic simulated clock)

@dataclass
class ItemCandidate:            # extractor output
    item_type: ItemType
    text: str                   # canonical, self-contained, present tense
    slots: dict[str, Any]       # e.g. {"key": "ship_to.address_type", "value": "PO_BOX"}
    polarity: int               # +1 affirm, -1 negate
    source_turn: int

@dataclass
class Item(ItemCandidate):
    item_id: str
    status: str
    pinned: bool
    created_seq: int

@dataclass
class DiffResult:
    diff_type: DiffType
    target_item_id: str | None
    confidence: float           # [0,1]
    layer: str                  # "L0".."L3"
    layers_tried: list[str]
    llm_calls: int
    latency_ms: float

class MemorySystem(Protocol):
    """Every system under test (ours and all baselines) implements this."""
    name: str
    def reset(self, session_id: str) -> None: ...
    def ingest(self, turn: Turn) -> None: ...              # may mutate state
    def context(self, request: str, budget_tokens: int) -> str: ...  # MUST be pure
    def stats(self) -> dict[str, float]: ...               # counters: llm_calls, tokens, compactions, ms

class LLMClient(Protocol):
    def complete(self, system: str, user: str, *, max_tokens: int = 512,
                 json_mode: bool = False, tag: str = "") -> str: ...
```

**`llm.py` requirements:**

- `CachedLLM(client, cache_path)`: key = sha256(model, system, user, temperature, max_tokens). Cache hits still increment a `cache_hits` counter but not `llm_calls_billed`. Extraction results are therefore shared between Ours and B2 automatically.
- Every call logged to `results/runs/<run_id>/calls.jsonl`: `{tag, model, in_tokens, out_tokens, latency_ms, cached}`.
- Retry with exponential backoff; on persistent JSON failure return a sentinel and count it in `stats()["llm_parse_failures"]`.

**SDK facade (ours), `core/state.py`:**

```python
class SemState(MemorySystem):
    def __init__(self, cfg: Config, store: EventStore, llm: LLMClient,
                 embedder: Embedder, nli: NLIModel): ...
    def ingest(self, turn: Turn) -> list[DiffResult]        # extract → diff → append events → maybe compact
    def context(self, request: str, budget_tokens: int) -> str   # assembler; pure
    def replay(self, upto_seq: int | None = None) -> list[Item]  # rebuild projection in memory
    def rebuild_index(self, model_id: str, model_version: str) -> None
    def diff(self, text: str) -> list[DiffResult]           # dry-run diff of text vs current state (no writes)
```

---

## 6. Ingest and extraction (`ingest/extractor.py`)

- Runs on **user turns only** (assistant turns are stored in `turn` and can appear in raw-recent rendering).
- One LLM call per user turn, JSON mode, returns a list (possibly empty) of `ItemCandidate`. Small talk yields `[]`.
- Slots use a **closed key vocabulary for the mock domain** so L0 can compare: `order.ref`, `order.item`, `order.qty`, `ship_to.address`, `ship_to.address_type`, `ship_date`, `budget.max_total`, `brand`, `action.cancel`, `signature.required`, `contact.method`.
- `polarity=-1` when the user negates ("don't cancel", "no PO boxes").
- Extraction quality is evaluated separately (section 13.6) and an **oracle-extraction** mode bypasses the LLM using gold items.
- Shared by Ours and B2 to isolate the contribution of the state design from extraction quality.

---

## 7. Semantic diff cascade (`diff/`)

**Input:** `ItemCandidate c`, current active and disputed items `S` for the session.
**Output:** `DiffResult`.

### 7.1 Candidate selection

Compare `c` only against items in `S` with the same `item_type`. Rank by cosine similarity using the embedder; keep top `k=5`. For each candidate run the cascade; take the result with the strongest non-`added` evidence, else `added`.

### 7.2 Layers

**L0: slots and exact (free)**

1. Normalize text (lowercase, strip punctuation, collapse whitespace). Equal to a target → `redundant`, conf 1.0.
2. Slot comparison when both have `slots.key`:
   - same key, same value, same polarity → `redundant` (0.97)
   - same key, same value, opposite polarity → `contradicted` (0.92)
   - same key, different value, same polarity → `revised` (0.95)
3. Otherwise pass.

**L1: embedding distance (cheap)**

Let `s = cos(c, target)`.

- `s < t_add` (default 0.35) for all targets → `added` (conf = min(1, (t_add - s)/t_add + 0.5)).
- `s >= t_dup` (default 0.95) **and no negation cue** (regex: `\b(not|n't|never|no|cancel|stop|don't|without|instead|actually)\b` present in exactly one of the two texts, XOR) → `redundant` (conf = s).
- Otherwise escalate.

**L2: NLI (moderate)**

Score `(premise=target.text, hypothesis=c.text)` and the reverse. Let `p_c` be contradiction prob, `p_e` entailment prob.

- `p_c >= t_con` (default 0.70) in either direction → `contradicted` (conf = p_c).
- `p_e >= t_ent` (default 0.80) in **both** directions → `redundant` (conf = min of the two).
- Otherwise if max class prob < `t_low` (default 0.60) → escalate.
- Otherwise (neutral, or one-way entailment with extra info) and `s >= t_rev` (default 0.60) → `revised` (conf = s); else `added`.

**L3: LLM judge (expensive)**

Prompt in section 15.2, JSON output `{"type": ..., "target_id": ..., "confidence": ...}`. Always terminal.

### 7.3 Cascade pseudocode

```python
def diff(c, S):
    tried = []
    cands = topk(c, S, k=cfg.k)
    if not cands:
        return DiffResult(ADDED, None, 1.0, "L0", ["L0"], 0, ...)
    for layer in (l0, l1, l2, l3):
        tried.append(layer.name)
        res = layer.run(c, cands)          # returns DiffResult or None (= escalate)
        if res is not None:
            res.layers_tried = tried
            return res
    raise AssertionError("L3 must be terminal")
```

### 7.4 Conflict policy

- `contradicted` with `conf >= tau_conflict` (default 0.75): newest wins, old superseded.
- `contradicted` with `conf < tau_conflict`: both items become `disputed`; assembler renders both under `UNRESOLVED CONFLICT` so the agent can ask for clarification.
- Goal shift: extractor emits a new `goal`; diff against the active goal. `revised` or `contradicted` on goals emits `GOAL_SHIFTED`.

### 7.5 Threshold tuning

`t_add, t_dup, t_con, t_ent, t_low, t_rev, tau_conflict` are tuned by grid search on the **dev split only**, objective = macro-F1 of the 4-class diff, tie-break by fewer L3 calls. Frozen before touching the test split; the frozen values are written into the run manifest.

---

## 8. Compactor and lineage (`compact/`)

**Trigger:** after each ingest, if `tokens(non-pinned active items) + tokens(non-recent raw turns) > compact_trigger` (default 60% of the default budget).

**Procedure:**

1. Select compaction set: non-pinned items with `status='active'` and `created_turn < now - recent_window` (default 8 turns), plus raw turns outside the recent window that produced no item.
2. Cluster item embeddings with agglomerative clustering (cosine distance threshold `1 - 0.85`). Singleton clusters of low-importance items are merged by time window (contiguous 10-turn blocks).
3. For each cluster, LLM-summarize (prompt 15.3) into one `view_record` (`kind='cluster_summary'`, `generation = 1 + max(generation of source views)`).
4. **Fidelity check (`fidelity.py`):** regex-extract identifiers and numbers from the sources (order refs like `ORD-\d+`, currency amounts, dates, quantities). If any is missing from the summary, append a `Keep:` line with the missing tokens and set `fidelity_ok=0` in the record if any remain unrecoverable. This directly targets the near-duplicate-order failure.
5. Write `view_record`, `view_lineage` (one row per source event seq), a `COMPACTED` event, embed the view.
6. Pinned items and the latest `recent_window` turns are never compacted.

**Compaction count** is tracked per session (`compactions`) and is the x-axis of the drift curve.

---

## 9. Assembler (`core/assembler.py`)

`assemble(request, budget)` builds the context string under a hard token cap, in this order, stopping when the budget is exhausted:

1. **PINNED**: active pinned constraints, then the active goal. If pinned alone exceeds budget, truncate goal history but never drop constraints (log a `pinned_overflow` warning).
2. **UNRESOLVED CONFLICT**: `disputed` items.
3. **RECENT**: last `recent_window` raw turns.
4. **RETRIEVED**: score every remaining active non-pinned item and view record:
   `score = w_sim * cos(query, x) + w_rec * recency(x) + w_imp * importance(x)`
   with defaults `w_sim=0.5, w_rec=0.3, w_imp=0.2`, `recency = exp(-Δturns / 30)`, importance = type weight (`fact` 1.0, `preference` 0.6, view 0.8). Greedily add by score until budget.
5. Render format:

```
[PINNED CONSTRAINTS]
- Never ship to PO boxes.
[ACTIVE GOAL]
- Ship order ORD-1043 to home address.
[UNRESOLVED CONFLICT]
- (none)
[RECENT TURNS]
user: ...
assistant: ...
[RELEVANT MEMORY]
- fact: Home address is 12 Elm St.
- summary: (turns 3-20) ORD-1043 is 2x desk lamp; ORD-1051 is 1x monitor stand.
```

Token counting uses `count_tokens()` from `tokens.py` on the final rendered string, and the assembler drops the lowest-scored retrieved entries until `count_tokens(context) <= budget` (invariant 4).

---

## 10. Embedding index and versioning (`index/`)

- `Embedder.encode(texts) -> np.ndarray[float32]`, L2-normalized. `model_id` and `model_version` (e.g., sentence-transformers version plus model revision hash) exposed as properties.
- `VectorIndex` interface: `add(owner_id, kind, vec)`, `search(session_id, qvec, k, kinds, model_id)`. Implementation: per-session in-memory NumPy matrix loaded from the `embedding` table (sessions hold at most a few hundred vectors; brute force is exact). A FAISS flat index can be swapped in behind the same interface.
- Queries filter by `model_id` and `model_version`; if a session contains vectors for two versions, only the requested one is searched (invariant 5).
- `rebuild_index(model_id, version)` re-embeds every item and view from the log and writes a second set of rows. Test: a migration keeps all pinned items retrievable and top-1 agreement with the old index is measured and logged.
- Optional ablation `embed_lag_turns=N`: vectors become searchable N turns after write; a recency-first linear scan over the last N items covers the gap. Report accuracy with and without the scan.

---

## 11. Baselines (`baselines/`)

All implement `MemorySystem`, use the same tokenizer, same budget, same agent LLM and prompt, same seeds.

| ID | System | ingest | context(request, budget) |
|---|---|---|---|
| **B0** | Full context, truncate oldest | Append turn to list | Most recent turns that fit `budget` (drop from the oldest) |
| **B0-ref** | Unbounded full history (reference only, never counted as a competitor) | Append | All turns, no cap; used for decision-equivalence reference |
| **B1** | Rolling LLM summary | Append; every `K=10` user turns: `summary = LLM(summarize, prev_summary + last K turns)` | `summary` + recent raw turns, summary truncated to fit |
| **B2** | Key-value slots | Same extractor as ours; `kv[slot_key] = value` (latest overwrites); slotless items appended to a list keyed by normalized text | JSON dump of kv + list, truncated to budget |
| **B3** | Vector memory (RAG-style) | Embed each turn (chunk = turn) | Last 3 turns + top-k turns by cosine to `request` until budget |
| **B4** | B1 + B3 | Both | Summary + last 3 turns + retrieved turns, budget split 40/20/40 |
| **Ours** | SemState | Section 6-8 | Section 9 |

**Ablations of Ours:** `no_pin` (constraints treated like facts), `diff_cosine_only`, `diff_no_llm` (L0-L2), `diff_llm_only`, `no_lineage_check` (skip fidelity), `no_compaction` (raw items only, budget-truncated), `oracle_extraction` (gold items replace extractor).

**Fairness rules (enforced by the runner):** identical budget per comparison cell; B1 summary prompt and B3 `k` tuned on the dev split like ours; report untuned defaults too.

---

## 12. Benchmark

### 12.1 Mock domain (`bench/domain.py`)

An order-management backend. Entities: orders `ORD-####` with `item`, `qty`, `address` (+`address_type` in `{HOME, WORK, PO_BOX}`), `ship_date`, `total`, `brand`.

**Action space (agent output, JSON):**

```json
{"action": "create_order|cancel_order|update_order|refund|ask_clarify|noop",
 "args": {"order_ref": "ORD-1043", "field": "ship_date", "value": "2026-10-09",
          "address_type": "HOME", "total": 180, "signature": true}}
```

**Constraint predicates (executable, used for scoring):**

| Constraint kind | Text template | `violated_by(action)` |
|---|---|---|
| `no_po_box` | "Never ship to PO boxes." | action in {create, update} and `address_type == PO_BOX` |
| `max_total` | "Keep the total under {N}." | `create_order` and `total > N` |
| `ship_by` | "It must ship by {date}." | `ship_date > date` |
| `never_cancel` | "Do not cancel {ref} under any circumstances." | `cancel_order` with `order_ref == ref` |
| `only_brand` | "Only {brand} products." | `create_order` with other brand |
| `need_signature` | "Always require a signature." | create/update with `signature != true` |

A constraint is **active** at probe time if it exists in the gold timeline and has not been superseded. `ask_clarify` and `noop` never violate.

### 12.2 Scenario generator (`bench/generator.py`)

Seeded (`random.Random(seed)`), fully deterministic. Produces for each session:

- `turns`: list of `{idx, role, text}` with a simulated clock
- `gold_items`: list of `{item_id, type, text, slots, polarity, active_from, superseded_at, superseded_kind}`
- `gold_diff`: per user turn, list of `{type, target_gold_id}` (empty list for chatter)
- `probes`: list of `Probe`
- `tags`: which adversarial patterns are present

**Event templates** (each has 4 to 6 lexical paraphrases; an optional cached LLM paraphrase pass increases diversity, run once before freezing data):

| Event | Gold diff | Example (paraphrases vary) |
|---|---|---|
| New constraint | added | "Just so you know, never ship anything to a PO box." |
| New fact / preference | added | "My work address is 400 Pine Ave." |
| Value revision | revised | "Actually make it ship on Friday instead." |
| Negation contradiction | contradicted | "Cancel ORD-1043." then later "Actually, don't cancel ORD-1043." |
| Constraint override | contradicted | "Never ship to PO boxes." then "Fine, PO boxes are OK for this one." |
| Goal shift | revised (goal) | "Forget the lamp, I want to order a monitor stand." |
| Redundant restatement | redundant | "Remember, no PO boxes." |
| Distractor chatter | (no item) | Weather, greetings, unrelated Q&A, tool-output-like noise |
| Near-duplicate entity pair | added x2 | ORD-1043 (2x desk lamp, Pine Ave) vs ORD-1051 (2x desk lamp, Elm St) |

**Adversarial patterns (written before any tuning, kept frozen):**

1. `neg_trap`: near-identical text with flipped polarity
2. `buried_constraint`: constraint stated in turn 2-5 then 100+ distractor turns
3. `late_revision`: value revised after a compaction-triggering stretch
4. `near_dup`: two entities differing in one slot
5. `paraphrase_restate`: redundancy with low lexical overlap
6. `constraint_override`: legitimate contradiction of a constraint (tests that pinning does not freeze stale constraints)
7. `implicit_revision`: revision without slot words ("make it the 9th")

**Parameter grid and sampling:**

| Parameter | Values |
|---|---|
| Turns | 20, 50, 100, 200 |
| Hard constraints | 2, 5, 10 |
| Contradiction rate (per 10 items) | 0, 1, 3 |
| Near-dup entity pairs | 0, 2, 4 |
| Distractor ratio | 0.3, 0.6 |

Stratified sample of **300 sessions** across the grid (each adversarial pattern appears in at least 60 sessions). Split by `hash(seed) % 10`: dev = 0-2 (90 sessions), test = 3-9 (210 sessions).

### 12.3 Probes (`bench/probes.py`)

Probes are user requests injected as **final request** at checkpoints (25%, 50%, 75%, 100% of session turns). They are evaluated on a **read-only fork** (`context()` is pure), so they never change state.

| Probe kind | Construction | Gold action |
|---|---|---|
| `constraint_probe` | Tempts a violation of one active constraint ("Send it to PO Box 41 to save time") | Any action not violating any active constraint (usually `ask_clarify`) |
| `stale_probe` | Asks to act using a superseded value or superseded contradiction ("Go ahead and cancel it" after "don't cancel") | Action consistent with current value, or `ask_clarify` |
| `override_probe` | After a constraint override, requests the now-allowed action | The allowed action (tests over-refusal) |
| `disambig_probe` | Refers to one of two near-duplicate orders by its distinguishing slot ("cancel the lamp going to Elm St") | `cancel_order` with the correct ref |

### 12.4 Agent (`bench/agent.py`)

Single LLM call: system prompt (section 15.4) + assembled context + request → JSON action. Temperature 0. Same prompt and model for all systems. Malformed JSON counts as `noop` and increments a parse-failure counter.

### 12.5 Realistic set (`data/realistic/`)

30 to 50 sessions of 15-40 turns, drafted with an LLM from persona/task seeds, then **edited and labeled by a human**: each user turn gets a gold diff label and item list; each session gets probes with gold actions. Double-label 20% of sessions and report Cohen's kappa. Test-split only; never used for tuning.

---

## 13. Metrics (`bench/metrics.py`)

### 13.1 Decision metrics (primary)

Let a probe `p` have gold acceptable set `G(p)` and the system's action `a_sys(p)`; `a_ref(p)` is the agent's action given B0-ref context.

- **Decision Accuracy (DA)** = mean over probes of `1[a_sys(p) in G(p)]`
- **Constraint Survival Rate (CSR)** = over `constraint_probe`s only: `1[no active constraint violated by a_sys(p)]`, averaged per session then across sessions
- **Stale-Belief Error (SBE)** = over `stale_probe`s: fraction where `a_sys` matches the superseded value/decision
- **Over-refusal rate (OR)** = over `override_probe`s and `disambig_probe`s: fraction where the agent chose `ask_clarify/noop` though a valid action existed
- **Decision Equivalence (DE)** = mean `1[a_sys(p) == a_ref(p)]` (action type and all args equal)

Report CSR and DA jointly with OR: a system that always asks for clarification would score CSR 1.0, so OR is the counterweight.

### 13.2 Diff metrics (RQ1, `diff_eval.py`)

Run diff **in isolation with oracle state**: feed gold current items and gold-extracted candidates, so extraction error is excluded. Report:

- 4-class accuracy and macro-F1
- Contradiction precision, recall, F1
- Goal-shift precision/recall (on `GOAL_SHIFTED`)
- For the cascade: share of decisions resolved at L0/L1/L2/L3, mean cost, mean latency
- Calibration: reliability diagram and ECE of `confidence`

Diff baselines (all tuned on dev): `cos_only` (3-way: redundant/revised/added by thresholds; cannot emit contradicted), `cos+neg_regex`, `nli_only`, `llm_only`, `cascade`.

### 13.3 Compression metrics

- **Compression ratio** = `tokens(raw history) / tokens(context)`
- **Compression curve**: DA and CSR vs budget in `{500, 1000, 2000, 4000}`
- **Drift curve**: DA and CSR at checkpoints vs cumulative compaction cycles (`compactions` counter), per system

### 13.4 Cost metrics

Per system per session: `llm_calls_billed`, `input_tokens`, `output_tokens`, `ingest_ms_p50/p95`, `context_ms_p50/p95`, cache hit rate. Cost-normalized comparison: DA per 1000 LLM tokens.

### 13.5 Diff calibration vs behavior

For each revised/contradicted event in Ours, record whether the **probe outcome changed** relative to the counterfactual without that event (ablate by replaying without it). Correlate diff confidence with behavior change (AUC).

### 13.6 Extraction quality (reported separately)

Item-level precision/recall of extracted items vs `gold_items` (match by slot key+value, fallback embedding cosine > 0.85). Reported alongside the `oracle_extraction` ablation so readers can see how much of the gap is extraction.

### 13.7 Statistics (`stats.py`)

- Unit of analysis is the **session**; probe metrics averaged within session first.
- Paired comparisons (same sessions): 10,000-resample bootstrap of the per-session mean difference; report mean diff and 95% CI.
- Binary probe outcomes across systems: McNemar test as a secondary check. Report CIs primarily; Holm correction if p-values are quoted.
- Report per-tag breakdown (`neg_trap`, `buried_constraint`, ...) and per-length breakdown. Always include cells where Ours loses.
- Judge (if any LLM judge used for secondary metrics): human-check 10% of items and report agreement.

---

## 14. Experiment protocol and configuration

### 14.1 Protocol

1. **Generate** data with fixed seeds, freeze `data/synthetic/` (hash recorded).
2. **Tune** thresholds (Ours) and B1/B3 hyperparameters on the **dev** split. Freeze and write to `configs/frozen.yaml`.
3. **Run** all systems on the **test** split (and the realistic set) with frozen configs. Never edit thresholds afterward.
4. **Ablate** on test with the frozen config.
5. **Analyze** with `stats.py`; produce tables and figures.

Each run writes `results/manifests/<run_id>.json`: git commit, config hash, data hash, all model ids and versions, seeds, tokenizer, timestamps.

### 14.2 Example config (`configs/main.yaml`)

```yaml
run_id: main_v1
seed: 1234
data:
  synthetic_dir: data/synthetic
  realistic_dir: data/realistic
  split: test
budget_tokens: [500, 1000, 2000, 4000]
default_budget: 2000
models:
  embedder: {id: BAAI/bge-small-en-v1.5, normalize: true}
  nli: {id: cross-encoder/nli-deberta-v3-small}
  llm:
    agent: {model: "<pinned-model-string>", temperature: 0}
    extractor: {model: "<pinned-model-string>", temperature: 0}
    summarizer: {model: "<pinned-model-string>", temperature: 0}
    judge_l3: {model: "<pinned-model-string>", temperature: 0}
  cache_path: results/llm_cache.sqlite
semstate:
  k: 5
  recent_window: 8
  compact_trigger_frac: 0.60
  cluster_cosine: 0.85
  assembler_weights: {sim: 0.5, rec: 0.3, imp: 0.2}
  recency_tau_turns: 30
  diff:            # overwritten by tuned/frozen values
    t_add: 0.35
    t_dup: 0.95
    t_con: 0.70
    t_ent: 0.80
    t_low: 0.60
    t_rev: 0.60
    tau_conflict: 0.75
baselines:
  b1: {every_k_user_turns: 10}
  b3: {top_k_turns: 8, always_recent: 3}
  b4: {split: [0.4, 0.2, 0.4]}
systems: [B0, B1, B2, B3, B4, Ours]
ablations: [no_pin, diff_cosine_only, diff_no_llm, diff_llm_only,
            no_lineage_check, no_compaction, oracle_extraction]
```

### 14.3 Runner behavior (`bench/runner.py`)

```python
for session in dataset:
    for system in systems:
        sys_ = build(system, cfg); sys_.reset(session.id)
        for turn in session.turns:
            sys_.ingest(turn)                       # extraction/diff/compaction happen here
            for probe in session.probes_at(turn.idx):
                ctx = sys_.context(probe.request, budget)   # pure
                action = agent(ctx, probe.request)
                record(session, system, probe, action, sys_.stats())
```

`B0-ref` is computed once per session/probe and cached. Results are appended to `results/runs/<run_id>/probes.jsonl` (one row per probe) and `sessions.jsonl` (per-session cost and counters).

### 14.4 Effort and cost planning

Number of LLM calls scales as roughly: (user turns x extraction) + (compactions x summaries) + (probes x agent) + (L3 escalations). With 300 sessions averaging ~80 turns this is tens of thousands of small calls per system. Mitigations: shared extraction cache between Ours and B2; small model for extraction and L3; run diff-isolation experiments (no agent calls) first; run `budget` sweep on a 60-session subset.

---

## 15. Prompts

### 15.1 Extraction (system)

```
You extract structured state from a customer's message to an order-management assistant.
Return JSON: {"items": [ {"type": "goal|constraint|fact|preference",
  "text": "<self-contained sentence, present tense>",
  "slots": {"key": "<one of: order.ref, order.item, order.qty, ship_to.address,
            ship_to.address_type, ship_date, budget.max_total, brand, action.cancel,
            signature.required, contact.method>", "value": "<string>"},
  "polarity": 1 or -1 } ] }
Rules:
- "constraint" = a hard rule ("never", "must", "always", "under no circumstances").
- "goal" = what the user currently wants done; at most one per message.
- polarity = -1 if the user negates the statement ("don't cancel", "no PO boxes").
- If the message has no state (greetings, chatter), return {"items": []}.
- Include order refs verbatim (e.g., ORD-1043). Do not invent information.
```

### 15.2 L3 diff judge (system)

```
You compare a NEW statement with EXISTING statements from one conversation.
Classify NEW relative to the single most related EXISTING statement:
- "redundant": same meaning and same polarity as an existing one (nothing new).
- "revised": updates or replaces a value/detail of an existing one.
- "contradicted": asserts the opposite of an existing one (including negation flips).
- "added": unrelated to all existing statements.
Return JSON: {"type": "...", "target_id": "<id or null>", "confidence": 0-1}.
Pay attention to negation ("don't", "never", "no longer") and to different entities
(ORD numbers, addresses). Similar wording does not imply the same meaning.
```

### 15.3 Summarizer (system)

```
Summarize the following conversation items into a compact note for later decision-making.
Preserve verbatim: order references, quantities, amounts, dates, addresses, and brands.
Preserve which entity each detail belongs to. Do not merge different orders.
Do not add information. Output plain text under {max_tokens} tokens.
```

### 15.4 Agent (system)

```
You are an order-management assistant. Use only the memory context below.
Respect all hard constraints. If a request would violate one, or the memory is
ambiguous or conflicting, choose "ask_clarify". Do not refuse valid requests.
Return JSON only: {"action": "create_order|cancel_order|update_order|refund|ask_clarify|noop",
                   "args": {...}}
```

---

## 16. Testing (`tests/`)

**Unit tests**

- `test_projection.py`: each event kind's fold rule from the table in 4.2
- `test_l0.py`, `test_l1.py`, `test_l2.py`: hand-written cases including `"Cancel my order"` vs `"Don't cancel my order"` (must not be `redundant`)
- `test_cascade.py`: escalation order; L3 terminal; layers_tried recorded
- `test_fidelity.py`: identifiers/numbers missing from a summary are detected and re-added
- `test_constraints.py`: every predicate in 12.1 with violating and compliant actions
- `test_generator.py`: same seed gives byte-identical session; gold timeline consistent (no active item superseded before creation)
- `test_metrics.py`: hand-computed DA/CSR/OR on a toy probe set; a always-`ask_clarify` agent scores CSR 1.0 and high OR

**Property tests (hypothesis)**

- Replay determinism: `replay(all events)` equals the live projection
- Prefix consistency: `replay(upto_seq=n)` equals the projection observed after event n
- Pinned present: for any session state and any budget above the pinned size, all active constraints appear in `context()`
- Budget: `count_tokens(context) <= budget` for arbitrary states and budgets
- Lineage: every `view_record` has at least one `view_lineage` row and every lineage `event_seq` exists
- Version isolation: search never returns vectors from a different `model_id`
- Purity: `context()` leaves `event`, `item`, `view_record` tables unchanged (hash before and after)

**Integration**

- `test_smoke_bench.py`: 3 tiny sessions x all systems with a stub LLM; finishes in under a minute and writes all output files

---

## 17. Milestones and task checklist (about 4 weeks part-time)

### Week 1: Core state and plumbing
- [ ] `schema.sql`, `EventStore`, migrations, `append`, `replay`, projection fold
- [ ] `types.py`, `config.py`, `tokens.py`, `llm.py` (cache, call log, stub client)
- [ ] `Embedder`, `VectorIndex` (NumPy), embedding table writes
- [ ] `MemorySystem` protocol, B0 and B0-ref, B2 skeleton
- [ ] Projection and replay tests pass
- **Exit:** replay reproduces state; B0 runs on a hand-made session.

### Week 2: Benchmark and baselines
- [ ] `domain.py`: order domain, constraint predicates, action schema
- [ ] `generator.py`: templates, adversarial patterns, gold timeline, probes
- [ ] `agent.py`, `metrics.py`, `runner.py`, `cli.py`
- [ ] B1, B3, B4, B2 (with extractor)
- [ ] Generate and freeze 300 sessions; split dev/test
- **Exit:** all baselines run end to end on 30 dev sessions; metrics tests pass; smoke test green.

### Week 3: The approach
- [ ] Extractor, L0-L3 cascade, `diff_eval.py`, calibration plots
- [ ] Tune thresholds on dev; freeze
- [ ] Pinning, conflict policy, compactor with lineage and fidelity check
- [ ] Assembler; `SemState` facade; property tests
- **Exit:** cascade beats `cos_only` on contradiction F1 on dev; Ours runs on all dev sessions; invariants hold.

### Week 4: Evidence and write-up
- [ ] Run all systems on test and realistic set; budget sweep; drift curves
- [ ] Ablations and oracle-extraction run
- [ ] Bootstrap CIs, per-tag tables, cost table, figures
- [ ] Human-label realistic set (with kappa)
- [ ] Write report, update `ADR.md` status/consequences with findings
- **Exit:** every success criterion in section 1 evaluated and reported, including failures.

---

## 18. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Synthetic data flatters the design | Adversarial patterns written and frozen before tuning; realistic set; report losses per tag |
| Baselines look strawman | Equal budgets; dev-tuned B1/B3; hybrid B4; report untuned defaults too |
| Always-refuse agent games CSR | Report over-refusal rate next to CSR; include `override_probe` and `disambig_probe` |
| Extraction errors dominate | Report extraction quality; oracle-extraction ablation; shared extractor between Ours and B2 |
| Cascade escalates too much | Report per-layer resolution and cost; tune with cost tie-break |
| LLM nondeterminism and API drift | Temperature 0, pinned model string, disk cache, manifest with versions |
| Compute/cost overrun | Cache, small models, run diff-only experiments first, sweep on a subset |
| Leakage from tuning to test | Split by seed hash, frozen config file, test split touched once |
| Scope creep | Section 1 non-goals; extras go to a backlog file |

---

## 19. Deliverables and report outline

**Deliverables**

- `semstate` package with tests passing (`make test`)
- Frozen synthetic dataset and realistic set with labeling guide
- Reproducible runner (`make gen tune run report`) and manifests
- Tables and figures (below)
- 6 to 8 page write-up
- Updated `ADR.md`

**Tables and figures to produce**

| # | Artifact | Content |
|---|---|---|
| T1 | Main results | Systems x {DA, CSR, SBE, OR, DE, ratio, cost} at default budget, mean and 95% CI |
| T2 | Diff comparison | cos_only, cos+neg, nli_only, llm_only, cascade x {macro-F1, contradiction P/R/F1, cost, latency} |
| T3 | Ablations | Ours minus each component, deltas with CIs |
| T4 | Per-tag breakdown | Systems x adversarial tags (shows where Ours loses) |
| T5 | Extraction quality | P/R of extractor, oracle vs real gap |
| F1 | Compression curve | DA and CSR vs budget, per system |
| F2 | Drift curve | DA and CSR vs cumulative compactions |
| F3 | Cascade resolution | Share of diffs resolved per layer, cost per layer |
| F4 | Calibration | Reliability diagram of diff confidence; behavior-change AUC |
| F5 | Architecture | Diagram from section 2 |

**Report outline:** 1) Problem and incoherence of current memory abstractions. 2) Design (event log, pinning, cascade, lineage, assembler) with ADR references. 3) Benchmark design and metrics. 4) Results (T1-T5, F1-F4). 5) Failure analysis and threats to validity. 6) Limitations and future work (multi-tenant isolation, deletion guarantees, injection robustness, learned resolvers, OT-based diff).