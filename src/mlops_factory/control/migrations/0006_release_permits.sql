-- G03: human release permits, their revocations, the standing release settings and the approval audit.
-- Permits, revocations and settings versions are immutable rows; each one names the audit entry that
-- was written in the same transaction (audit_hash), so a row without its audit record is detectable.
CREATE TABLE approval_audit (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  kind TEXT NOT NULL,
  outcome TEXT NOT NULL CHECK (outcome IN ('allow','deny','recorded')),
  actor_id TEXT,
  actor_role TEXT,
  case_id TEXT,
  permit_id TEXT,
  subject TEXT,
  detail_json TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  hash TEXT NOT NULL UNIQUE
);
CREATE INDEX approval_audit_permit ON approval_audit(permit_id, kind);
CREATE INDEX approval_audit_subject ON approval_audit(kind, subject);
CREATE TRIGGER approval_audit_no_update BEFORE UPDATE ON approval_audit
BEGIN
  SELECT RAISE(ABORT, 'approval audit is append-only');
END;
CREATE TRIGGER approval_audit_no_delete BEFORE DELETE ON approval_audit
BEGIN
  SELECT RAISE(ABORT, 'approval audit is append-only');
END;
CREATE TABLE release_permits (
  permit_id TEXT PRIMARY KEY,
  idempotency_key TEXT NOT NULL UNIQUE,
  request_digest TEXT NOT NULL,
  request_json TEXT NOT NULL,
  case_id TEXT NOT NULL,
  candidate TEXT NOT NULL,
  evaluation_report TEXT NOT NULL,
  expected_current_release TEXT,
  review_digest TEXT NOT NULL,
  permit_json TEXT NOT NULL,
  permit_digest TEXT NOT NULL UNIQUE,
  approved_by TEXT NOT NULL,
  issued_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  audit_hash TEXT NOT NULL
);
CREATE INDEX release_permits_candidate ON release_permits(candidate);
CREATE TRIGGER release_permits_no_update BEFORE UPDATE ON release_permits
BEGIN
  SELECT RAISE(ABORT, 'release permits are immutable');
END;
CREATE TRIGGER release_permits_no_delete BEFORE DELETE ON release_permits
BEGIN
  SELECT RAISE(ABORT, 'release permits are immutable');
END;
CREATE TABLE permit_revocations (
  permit_id TEXT PRIMARY KEY REFERENCES release_permits(permit_id),
  revoked_by TEXT NOT NULL,
  revoked_role TEXT NOT NULL,
  reason TEXT NOT NULL,
  revoked_at TEXT NOT NULL,
  audit_hash TEXT NOT NULL
);
CREATE TRIGGER permit_revocations_no_update BEFORE UPDATE ON permit_revocations
BEGIN
  SELECT RAISE(ABORT, 'permit revocations are final');
END;
CREATE TRIGGER permit_revocations_no_delete BEFORE DELETE ON permit_revocations
BEGIN
  SELECT RAISE(ABORT, 'permit revocations are final');
END;
CREATE TABLE approval_settings (
  case_id TEXT NOT NULL,
  version INTEGER NOT NULL CHECK (version > 0),
  settings_json TEXT NOT NULL,
  settings_digest TEXT NOT NULL,
  set_by TEXT NOT NULL,
  set_role TEXT NOT NULL,
  set_at TEXT NOT NULL,
  audit_hash TEXT NOT NULL,
  PRIMARY KEY (case_id, version)
);
CREATE TRIGGER approval_settings_no_update BEFORE UPDATE ON approval_settings
BEGIN
  SELECT RAISE(ABORT, 'standing settings are versioned, never edited');
END;
CREATE TRIGGER approval_settings_no_delete BEFORE DELETE ON approval_settings
BEGIN
  SELECT RAISE(ABORT, 'standing settings are versioned, never edited');
END;
