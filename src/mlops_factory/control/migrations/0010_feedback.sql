-- F01: delayed labels, corrections and feedback snapshots (docs/adr/0050-delayed-labels-and-snapshots.md).
-- One row per received label version, matched to a recorded prediction (online event or batch row).
-- A correction is a new row whose `corrects` names the feedback id it supersedes; no row is ever
-- updated, deleted or replaced. Per prediction the versions form one chain 1, 2, ...: unique
-- (prediction, version), and each feedback id is corrected at most once. A version may arrive before
-- the one it corrects (out of order): the id it names is then reserved for its prediction, and the
-- chain is used only once it is complete. `label_json` is the
-- canonical JSON of the label ('null' when the label was not observed, with the reason).
-- `input_expired`: the version arrived after the case's input retention (contract retention_days):
-- it is accepted (a correction or withdrawal must never be lost) but never enters a snapshot.
-- Every append-only table refuses UPDATE, DELETE and an INSERT that would meet an existing key
-- (INSERT OR REPLACE deletes the old row without firing delete triggers: recursive_triggers is off).
CREATE TABLE feedback_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  feedback_id TEXT NOT NULL UNIQUE,
  prediction_id TEXT NOT NULL,
  prediction_kind TEXT NOT NULL CHECK (prediction_kind IN ('online','batch')),
  case_id TEXT NOT NULL,
  release_id TEXT,
  candidate TEXT NOT NULL,
  prediction_at TEXT NOT NULL,
  prediction_epoch REAL NOT NULL,
  version INTEGER NOT NULL CHECK (version >= 1),
  corrects TEXT,
  source TEXT NOT NULL CHECK (source IN ('original','synthetic_truth','review','human')),
  label_json TEXT NOT NULL,
  unobserved_reason TEXT,
  observed_at TEXT NOT NULL,
  observed_epoch REAL NOT NULL,
  recorded_at TEXT NOT NULL,
  recorded_epoch REAL NOT NULL,
  maturity TEXT NOT NULL CHECK (maturity IN ('immature','mature')),
  input_expired INTEGER NOT NULL CHECK (input_expired IN (0, 1)),
  actor_id TEXT NOT NULL,
  actor_role TEXT NOT NULL,
  channel TEXT NOT NULL CHECK (channel IN ('api','cli','replay','library')),
  content_digest TEXT NOT NULL,
  event_digest TEXT NOT NULL,
  event_json TEXT NOT NULL,
  CHECK ((version = 1) = (corrects IS NULL)),
  CHECK ((label_json = 'null') = (unobserved_reason IS NOT NULL)),
  CHECK (recorded_epoch >= observed_epoch)
);
CREATE UNIQUE INDEX feedback_events_thread ON feedback_events(prediction_id, version);
CREATE UNIQUE INDEX feedback_events_successor ON feedback_events(corrects) WHERE corrects IS NOT NULL;
CREATE INDEX feedback_events_case ON feedback_events(case_id, prediction_epoch);
CREATE TRIGGER feedback_events_no_replace BEFORE INSERT ON feedback_events
WHEN EXISTS (
  SELECT 1 FROM feedback_events
  WHERE seq = NEW.seq OR feedback_id = NEW.feedback_id
    OR (prediction_id = NEW.prediction_id AND version = NEW.version)
    OR (NEW.corrects IS NOT NULL AND corrects = NEW.corrects)
)
BEGIN
  SELECT RAISE(ABORT, 'feedback events are append-only: an existing row cannot be replaced');
END;
CREATE TRIGGER feedback_events_no_update BEFORE UPDATE ON feedback_events
BEGIN
  SELECT RAISE(ABORT, 'feedback events are append-only: a correction is a new version');
END;
CREATE TRIGGER feedback_events_no_delete BEFORE DELETE ON feedback_events
BEGIN
  SELECT RAISE(ABORT, 'feedback events are append-only: a correction is a new version');
END;
-- Labels that name a prediction which produced no usable output (failed, rejected, expired,
-- cancelled): kept with the reason, never used.
CREATE TABLE feedback_quarantine (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  feedback_id TEXT NOT NULL UNIQUE,
  prediction_id TEXT NOT NULL,
  case_id TEXT,
  reason TEXT NOT NULL,
  content_digest TEXT NOT NULL,
  submission_json TEXT NOT NULL,
  actor_id TEXT NOT NULL,
  actor_role TEXT NOT NULL,
  channel TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  recorded_epoch REAL NOT NULL
);
CREATE TRIGGER feedback_quarantine_no_replace BEFORE INSERT ON feedback_quarantine
WHEN EXISTS (SELECT 1 FROM feedback_quarantine WHERE seq = NEW.seq OR feedback_id = NEW.feedback_id)
BEGIN
  SELECT RAISE(ABORT, 'feedback quarantine is append-only: an existing row cannot be replaced');
END;
CREATE TRIGGER feedback_quarantine_no_update BEFORE UPDATE ON feedback_quarantine
BEGIN
  SELECT RAISE(ABORT, 'feedback quarantine is append-only');
END;
CREATE TRIGGER feedback_quarantine_no_delete BEFORE DELETE ON feedback_quarantine
BEGIN
  SELECT RAISE(ABORT, 'feedback quarantine is append-only');
END;
-- Refused submissions: the code and the identifiers only (never a label or a body). Requests that
-- were not authenticated keep no client-chosen identifier (only a digest of the body).
CREATE TABLE feedback_refusals (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  code TEXT NOT NULL,
  status INTEGER NOT NULL,
  feedback_id TEXT,
  prediction_id TEXT,
  actor_id TEXT,
  actor_role TEXT,
  channel TEXT NOT NULL,
  content_digest TEXT,
  at TEXT NOT NULL
);
CREATE TRIGGER feedback_refusals_no_replace BEFORE INSERT ON feedback_refusals
WHEN EXISTS (SELECT 1 FROM feedback_refusals WHERE seq = NEW.seq)
BEGIN
  SELECT RAISE(ABORT, 'feedback refusals are append-only: an existing row cannot be replaced');
END;
CREATE TRIGGER feedback_refusals_no_update BEFORE UPDATE ON feedback_refusals
BEGIN
  SELECT RAISE(ABORT, 'feedback refusals are append-only');
END;
CREATE TRIGGER feedback_refusals_no_delete BEFORE DELETE ON feedback_refusals
BEGIN
  SELECT RAISE(ABORT, 'feedback refusals are append-only');
END;
-- The train/dev source row a prediction's input was built from (a replay knows it), checked
-- against the prediction's keyed input digest. Only bound predictions can enter a snapshot.
CREATE TABLE feedback_inputs (
  prediction_id TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  split TEXT NOT NULL CHECK (split IN ('train','dev')),
  row_id TEXT NOT NULL,
  split_manifest TEXT NOT NULL,
  record_digest TEXT NOT NULL,
  bound_by TEXT NOT NULL,
  bound_at TEXT NOT NULL
);
CREATE TRIGGER feedback_inputs_no_replace BEFORE INSERT ON feedback_inputs
WHEN EXISTS (SELECT 1 FROM feedback_inputs WHERE prediction_id = NEW.prediction_id)
BEGIN
  SELECT RAISE(ABORT, 'feedback input bindings are append-only: a binding cannot be replaced');
END;
CREATE TRIGGER feedback_inputs_no_update BEFORE UPDATE ON feedback_inputs
BEGIN
  SELECT RAISE(ABORT, 'feedback input bindings are append-only');
END;
CREATE TRIGGER feedback_inputs_no_delete BEFORE DELETE ON feedback_inputs
BEGIN
  SELECT RAISE(ABORT, 'feedback input bindings are append-only');
END;
-- Human decisions on the minimum label coverage of a mature cohort (data / evaluation owner).
-- The latest decision of a case is the approved policy; any other value is the caller's own.
CREATE TABLE feedback_coverage_decisions (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  case_id TEXT NOT NULL,
  min_coverage REAL NOT NULL CHECK (min_coverage > 0 AND min_coverage <= 1),
  min_labels INTEGER NOT NULL CHECK (min_labels >= 1),
  actor_id TEXT NOT NULL,
  actor_role TEXT NOT NULL CHECK (actor_role IN ('data_owner','evaluation_owner')),
  reason TEXT NOT NULL,
  decided_at TEXT NOT NULL,
  decided_epoch REAL NOT NULL
);
CREATE TRIGGER feedback_coverage_decisions_no_replace BEFORE INSERT ON feedback_coverage_decisions
WHEN EXISTS (SELECT 1 FROM feedback_coverage_decisions WHERE seq = NEW.seq)
BEGIN
  SELECT RAISE(ABORT, 'coverage decisions are append-only: a decision cannot be replaced');
END;
CREATE TRIGGER feedback_coverage_decisions_no_update BEFORE UPDATE ON feedback_coverage_decisions
BEGIN
  SELECT RAISE(ABORT, 'coverage decisions are append-only: a new decision is a new row');
END;
CREATE TRIGGER feedback_coverage_decisions_no_delete BEFORE DELETE ON feedback_coverage_decisions
BEGIN
  SELECT RAISE(ABORT, 'coverage decisions are append-only: a new decision is a new row');
END;
-- Snapshots built from mature cohorts (the data manifest itself is in the lineage store), with the
-- coverage policy used and whether it was the recorded human decision (`approved`).
CREATE TABLE feedback_snapshots (
  snapshot TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  as_of TEXT NOT NULL,
  file_path TEXT NOT NULL,
  file_digest TEXT NOT NULL,
  n_rows INTEGER NOT NULL CHECK (n_rows > 0),
  approved INTEGER NOT NULL CHECK (approved IN (0, 1)),
  policy_json TEXT NOT NULL,
  cohorts_json TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TRIGGER feedback_snapshots_no_replace BEFORE INSERT ON feedback_snapshots
WHEN EXISTS (SELECT 1 FROM feedback_snapshots WHERE snapshot = NEW.snapshot)
BEGIN
  SELECT RAISE(ABORT, 'feedback snapshots are append-only: a snapshot record cannot be replaced');
END;
CREATE TRIGGER feedback_snapshots_no_update BEFORE UPDATE ON feedback_snapshots
BEGIN
  SELECT RAISE(ABORT, 'feedback snapshots are append-only');
END;
CREATE TRIGGER feedback_snapshots_no_delete BEFORE DELETE ON feedback_snapshots
BEGIN
  SELECT RAISE(ABORT, 'feedback snapshots are append-only');
END;
