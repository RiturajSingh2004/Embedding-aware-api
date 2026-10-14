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
