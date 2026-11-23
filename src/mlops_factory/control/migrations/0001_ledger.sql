-- W01: jobs, trials, improvement requests, append-only events, outbox, idempotency.
CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY,
  operation TEXT NOT NULL,
  case_id TEXT,
  request_id TEXT,
  trial_key TEXT,
  state TEXT NOT NULL CHECK (state IN ('planned','reserved','running','succeeded','failed','cancelled','lost')),
  version INTEGER NOT NULL DEFAULT 0,
  idempotency_key TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  payload_digest TEXT NOT NULL,
  attempt INTEGER NOT NULL DEFAULT 1,
  reservation_id TEXT,
  job_token TEXT,
  pid INTEGER,
  pid_create_time REAL,
  heartbeat_at TEXT,
  exit_code INTEGER,
  failure_class TEXT,
  result_json TEXT,
  external_run_id TEXT,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  ended_at TEXT,
  UNIQUE (operation, idempotency_key)
);
CREATE INDEX jobs_state ON jobs(state);
CREATE TABLE trials (
  trial_key TEXT PRIMARY KEY,
  request_id TEXT NOT NULL,
  case_id TEXT NOT NULL,
  spec_json TEXT NOT NULL,
  spec_digest TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE requests (
  request_id TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('Contracted','Exploring','Frozen','Evaluating','Rejected','Inconclusive',
                                       'WaitingHuman','Deploying','Operating','Restored','Stopped')),
  version INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  entity TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  from_state TEXT,
  to_state TEXT,
  actor TEXT NOT NULL,
  detail_json TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  hash TEXT NOT NULL
);
CREATE INDEX events_entity ON events(entity, entity_id);
CREATE TRIGGER events_no_update BEFORE UPDATE ON events
BEGIN
  SELECT RAISE(ABORT, 'events are append-only');
END;
CREATE TRIGGER events_no_delete BEFORE DELETE ON events
BEGIN
  SELECT RAISE(ABORT, 'events are append-only');
END;
CREATE TABLE outbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'pending' CHECK (state IN ('pending','done','failed')),
  attempts INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (kind, entity_id)
);
CREATE TABLE idempotency (
  operation TEXT NOT NULL,
  key TEXT NOT NULL,
  payload_digest TEXT NOT NULL,
  result_ref TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (operation, key)
);
