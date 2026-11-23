-- Q02: retention and deletion (docs/adr/0062-security-and-isolation.md, scenario X20).
-- A tombstone is the durable intent to delete a subject (a prediction, a request, a file) and the memory
-- that it was deleted: it carries identifiers and digests, never the data. The same records are kept in a
-- hash-chained log outside this database (.factory/lifecycle/tombstones.jsonl), because restoring a backup of
-- this database would otherwise restore the tombstones along with the data they delete; the restore
-- procedure replays that log (lifecycle/purge.py).
-- Every table here is append-only: UPDATE and DELETE are refused by triggers.
CREATE TABLE lifecycle_tombstones (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  tombstone_id TEXT NOT NULL UNIQUE,
  subject_kind TEXT NOT NULL CHECK (subject_kind IN ('prediction','request','file')),
  subject_ref TEXT NOT NULL,
  rule TEXT NOT NULL,
  expired_at TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  actor TEXT NOT NULL,
  detail_json TEXT NOT NULL,
  prev TEXT NOT NULL,
  digest TEXT NOT NULL,
  UNIQUE (subject_kind, subject_ref)
);
CREATE TRIGGER lifecycle_tombstones_no_update BEFORE UPDATE ON lifecycle_tombstones
BEGIN
  SELECT RAISE(ABORT, 'lifecycle tombstones are append-only');
END;
CREATE TRIGGER lifecycle_tombstones_no_delete BEFORE DELETE ON lifecycle_tombstones
BEGIN
  SELECT RAISE(ABORT, 'lifecycle tombstones are append-only');
END;
-- What a deletion did to each derived copy (the deleted reference): the copy's kind and place, its digest
-- before, and the action (`deleted`, `rewritten` without the expired rows, `scrubbed` of the expired rows).
CREATE TABLE lifecycle_deletions (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  tombstone_id TEXT NOT NULL,
  asset_kind TEXT NOT NULL,
  asset_ref TEXT NOT NULL,
  digest_before TEXT,
  digest_after TEXT,
  action TEXT NOT NULL CHECK (action IN ('deleted','rewritten','scrubbed','rows_deleted')),
  rows_affected INTEGER NOT NULL CHECK (rows_affected >= 0),
  at TEXT NOT NULL,
  UNIQUE (tombstone_id, asset_kind, asset_ref, action)
);
CREATE TRIGGER lifecycle_deletions_no_update BEFORE UPDATE ON lifecycle_deletions
BEGIN
  SELECT RAISE(ABORT, 'lifecycle deletions are append-only');
END;
CREATE TRIGGER lifecycle_deletions_no_delete BEFORE DELETE ON lifecycle_deletions
BEGIN
  SELECT RAISE(ABORT, 'lifecycle deletions are append-only');
END;
-- Evaluations (and candidates) whose data was deleted: the report itself is evidence and is never edited or
-- removed; the invalidation says it can no longer be reproduced from its inputs.
CREATE TABLE lifecycle_invalidations (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  subject_kind TEXT NOT NULL CHECK (subject_kind IN ('evaluation','candidate')),
  subject_ref TEXT NOT NULL,
  tombstone_id TEXT NOT NULL,
  reason TEXT NOT NULL,
  at TEXT NOT NULL,
  UNIQUE (subject_kind, subject_ref, tombstone_id)
);
CREATE INDEX lifecycle_invalidations_subject ON lifecycle_invalidations(subject_kind, subject_ref);
CREATE TRIGGER lifecycle_invalidations_no_update BEFORE UPDATE ON lifecycle_invalidations
BEGIN
  SELECT RAISE(ABORT, 'lifecycle invalidations are append-only');
END;
CREATE TRIGGER lifecycle_invalidations_no_delete BEFORE DELETE ON lifecycle_invalidations
BEGIN
  SELECT RAISE(ABORT, 'lifecycle invalidations are append-only');
END;
-- Restores of the control database (what was replayed afterwards).
CREATE TABLE lifecycle_restores (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  source_digest TEXT NOT NULL,
  tombstones_replayed INTEGER NOT NULL CHECK (tombstones_replayed >= 0),
  residual INTEGER NOT NULL CHECK (residual >= 0),
  at TEXT NOT NULL
);
CREATE TRIGGER lifecycle_restores_no_update BEFORE UPDATE ON lifecycle_restores
BEGIN
  SELECT RAISE(ABORT, 'lifecycle restores are append-only');
END;
CREATE TRIGGER lifecycle_restores_no_delete BEFORE DELETE ON lifecycle_restores
BEGIN
  SELECT RAISE(ABORT, 'lifecycle restores are append-only');
END;
-- The feedback tables (0010) refuse every DELETE. A row may now be deleted only while a tombstone for its
-- prediction exists (the TTL rule of docs/design/10-security.md); without one the old refusal stands.
DROP TRIGGER feedback_events_no_delete;
CREATE TRIGGER feedback_events_no_delete BEFORE DELETE ON feedback_events
WHEN NOT EXISTS (
  SELECT 1 FROM lifecycle_tombstones WHERE subject_kind = 'prediction' AND subject_ref = OLD.prediction_id
)
BEGIN
  SELECT RAISE(ABORT, 'feedback events are append-only: a correction is a new version');
END;
DROP TRIGGER feedback_quarantine_no_delete;
CREATE TRIGGER feedback_quarantine_no_delete BEFORE DELETE ON feedback_quarantine
WHEN NOT EXISTS (
  SELECT 1 FROM lifecycle_tombstones WHERE subject_kind = 'prediction' AND subject_ref = OLD.prediction_id
)
BEGIN
  SELECT RAISE(ABORT, 'feedback quarantine is append-only');
END;
DROP TRIGGER feedback_inputs_no_delete;
CREATE TRIGGER feedback_inputs_no_delete BEFORE DELETE ON feedback_inputs
WHEN NOT EXISTS (
  SELECT 1 FROM lifecycle_tombstones WHERE subject_kind = 'prediction' AND subject_ref = OLD.prediction_id
)
BEGIN
  SELECT RAISE(ABORT, 'feedback input bindings are append-only');
END;
