-- W03: budgets, atomic reservations, settled charges, control flags (kill switch).
CREATE TABLE flags (
  name TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  set_by TEXT NOT NULL,
  reason TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE budgets (
  scope TEXT PRIMARY KEY,
  limits_json TEXT NOT NULL,
  source TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE reservations (
  reservation_id TEXT PRIMARY KEY,
  idempotency_key TEXT NOT NULL UNIQUE,
  amounts_json TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('reserved','committed','released')),
  job_id TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE reservation_scopes (
  reservation_id TEXT NOT NULL REFERENCES reservations(reservation_id),
  scope TEXT NOT NULL,
  PRIMARY KEY (reservation_id, scope)
);
CREATE INDEX reservation_scopes_scope ON reservation_scopes(scope);
CREATE TABLE charges (
  reservation_id TEXT PRIMARY KEY REFERENCES reservations(reservation_id),
  amounts_json TEXT NOT NULL,
  unknown_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
