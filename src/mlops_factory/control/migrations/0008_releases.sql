-- S05: Blue-Green release operations, single-use release permits and the router's per-request
-- records (docs/adr/0030-blue-green-release.md). Release records themselves stay in `events`
-- (entity `release`, S04); these tables say how each switch was made and what it served.
--
-- One row per release operation (deploy, rollback, reconcile). An operation is active until it
-- ends (`ended_epoch` set): at most one active operation per case, so two deploys never interleave.
-- Its owner holds a lease (`lease_expires_epoch`, renewed while it makes progress): an owner that
-- stopped - also inside a process that keeps running - is taken over once the lease is over.
CREATE TABLE release_operations (
  op_id TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('deploy','rollback','reconcile')),
  state TEXT NOT NULL CHECK (state IN ('started','green_ready','checked','shadowed','admitted',
    'switching','routed','recorded','completed','aborted','rolled_back')),
  from_release TEXT,
  to_release TEXT NOT NULL,
  candidate TEXT NOT NULL,
  permit_id TEXT,
  permit_digest TEXT,
  from_generation INTEGER CHECK (from_generation >= 0),
  to_generation INTEGER CHECK (to_generation >= 0),
  port INTEGER,
  upstream TEXT,
  alias_state TEXT NOT NULL DEFAULT 'none' CHECK (alias_state IN ('none','pending','done','failed','skipped')),
  reason TEXT,
  detail_json TEXT NOT NULL DEFAULT '{}',
  owner_pid INTEGER NOT NULL,
  owner_create_time REAL NOT NULL,
  owner_token TEXT NOT NULL,
  lease_s REAL NOT NULL CHECK (lease_s > 0),
  lease_expires_epoch REAL NOT NULL,
  version INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  started_epoch REAL NOT NULL,
  ended_epoch REAL,
  CHECK ((ended_epoch IS NOT NULL) = (state IN ('completed','aborted','rolled_back')))
);
CREATE UNIQUE INDEX release_operations_one_active ON release_operations(case_id) WHERE ended_epoch IS NULL;
CREATE INDEX release_operations_case ON release_operations(case_id, started_epoch);
-- Every state an operation passed through, with what was observed at that step.
CREATE TABLE release_op_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  op_id TEXT NOT NULL REFERENCES release_operations(op_id),
  case_id TEXT NOT NULL,
  state TEXT NOT NULL,
  detail_json TEXT NOT NULL,
  at TEXT NOT NULL,
  epoch REAL NOT NULL
);
CREATE INDEX release_op_events_op ON release_op_events(op_id, seq);
CREATE TRIGGER release_op_events_no_update BEFORE UPDATE ON release_op_events
BEGIN
  SELECT RAISE(ABORT, 'release operation events are append-only');
END;
CREATE TRIGGER release_op_events_no_delete BEFORE DELETE ON release_op_events
BEGIN
  SELECT RAISE(ABORT, 'release operation events are append-only');
END;
-- A permit is used once: the row is written when a deploy starts its route switch and is never
-- removed, so neither a second deploy nor a deploy after a rollback can use the same permit.
CREATE TABLE permit_uses (
  permit_id TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  candidate TEXT NOT NULL,
  release_id TEXT NOT NULL,
  op_id TEXT NOT NULL REFERENCES release_operations(op_id),
  used_at TEXT NOT NULL
);
CREATE TRIGGER permit_uses_no_update BEFORE UPDATE ON permit_uses
BEGIN
  SELECT RAISE(ABORT, 'permit uses are final');
END;
CREATE TRIGGER permit_uses_no_delete BEFORE DELETE ON permit_uses
BEGIN
  SELECT RAISE(ABORT, 'permit uses are final');
END;
-- One row per prediction request the router answered: the route generation, the release that
-- produced the answer (for a replay of a finished key: the release that answered it first), whether
-- it went to the release its Idempotency-Key was reserved for, whether it was a replay, the status
-- and the error code. No body, record or header value other than a well-formed key is stored (a
-- malformed key is kept as its digest). Rows older than the recovery window are pruned.
CREATE TABLE route_requests (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  case_id TEXT NOT NULL,
  epoch REAL NOT NULL,
  at TEXT NOT NULL,
  generation INTEGER NOT NULL CHECK (generation >= 0),
  release_id TEXT NOT NULL,
  upstream TEXT NOT NULL,
  idempotency_key TEXT NOT NULL,
  client_key INTEGER NOT NULL CHECK (client_key IN (0, 1)),
  reserved INTEGER NOT NULL CHECK (reserved IN (0, 1)),
  replayed INTEGER NOT NULL DEFAULT 0 CHECK (replayed IN (0, 1)),
  status INTEGER NOT NULL,
  error TEXT,
  prediction_id TEXT,
  latency_ms REAL NOT NULL
);
CREATE INDEX route_requests_case ON route_requests(case_id, epoch);
CREATE TRIGGER route_requests_no_update BEFORE UPDATE ON route_requests
BEGIN
  SELECT RAISE(ABORT, 'route request records are append-only');
END;
