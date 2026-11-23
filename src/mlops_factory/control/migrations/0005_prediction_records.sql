-- S02: online prediction records (docs/adr/0025-prediction-records.md).
-- One row per Idempotency-Key: reserved before inference (key, input digest, release, route
-- generation, assignment), completed durably before a 200, replayed on resend.
CREATE TABLE prediction_requests (
  idempotency_key TEXT PRIMARY KEY,
  input_digest TEXT NOT NULL,
  n_records INTEGER NOT NULL CHECK (n_records > 0),
  case_id TEXT NOT NULL,
  release_id TEXT NOT NULL,
  candidate TEXT NOT NULL,
  bundle TEXT,
  model_name TEXT NOT NULL,
  model_version INTEGER NOT NULL,
  artifact_digest TEXT NOT NULL,
  route_generation INTEGER NOT NULL CHECK (route_generation >= 0),
  assignment_json TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('reserved','ok','failed','expired')),
  version INTEGER NOT NULL DEFAULT 0,
  attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
  attempt_id TEXT NOT NULL UNIQUE,
  request_id TEXT NOT NULL,
  owner_token TEXT NOT NULL,
  owner_pid INTEGER NOT NULL,
  owner_create_time REAL NOT NULL,
  lease_expires_at REAL NOT NULL,
  last_status TEXT CHECK (last_status IN ('ok','error','rejected')),
  last_error TEXT,
  latency_ms REAL,
  response_body BLOB,
  reserved_at TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  touched_epoch REAL NOT NULL,
  completed_at TEXT,
  CHECK ((state = 'ok') = (response_body IS NOT NULL))
);
CREATE INDEX prediction_requests_state ON prediction_requests(state);
-- One PredictionEvent per record of every answered attempt (ok, error, rejected). `seq` is the
-- export order; an attempt's events are written in the same transaction as its outcome.
CREATE TABLE prediction_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  prediction_id TEXT NOT NULL UNIQUE,
  idempotency_key TEXT NOT NULL REFERENCES prediction_requests(idempotency_key),
  attempt INTEGER NOT NULL,
  record_index INTEGER NOT NULL CHECK (record_index >= 0),
  status TEXT NOT NULL CHECK (status IN ('ok','error','rejected')),
  event_json TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  UNIQUE (idempotency_key, attempt, record_index)
);
CREATE TRIGGER prediction_events_no_update BEFORE UPDATE ON prediction_events
BEGIN
  SELECT RAISE(ABORT, 'prediction events are append-only');
END;
-- High-water mark of the JSONL export (serving/events.py): events with seq <= last_seq are in
-- .factory/events/predictions/.
CREATE TABLE prediction_exports (
  name TEXT PRIMARY KEY,
  last_seq INTEGER NOT NULL CHECK (last_seq >= 0),
  updated_at TEXT NOT NULL
);
