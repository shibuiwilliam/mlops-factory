-- F02: the human review queue (docs/adr/0054-human-review-queue.md).
-- A review request (from the operations loop or a person) names candidate predictions; the queue
-- records every candidate with its outcome (`review_frame`: enqueued or a skip reason, the inclusion
-- probability, the audit draw or the ranking score), one item per prediction (`review_items`) and one
-- selection per (item, queue kind) (`review_selections`: probability, design and reason). Reviewer
-- decisions are versions of an item (`review_decisions`, revision 1, 2, ...: compare-and-set by the
-- unique (item, revision)). Records hold identifiers, positions (split, row id) and digests only,
-- never an input; the human label is kept in `label_json` beside the F01 feedback version it wrote.
-- `review_audit` is a hash chain; requests, decisions and exports name the entry written in the same
-- transaction. Every table refuses UPDATE, DELETE and an INSERT that would meet an existing key.
-- `nonce`: a server-side secret drawn when a request is first recorded; random-audit draws hash it
-- with the request and prediction ids, so they are reproducible from the record but cannot be
-- predicted or steered beforehand by choosing a request key.
CREATE TABLE review_audit (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT NOT NULL,
  kind TEXT NOT NULL,
  outcome TEXT NOT NULL CHECK (outcome IN ('allow','deny','recorded')),
  actor_id TEXT,
  actor_role TEXT,
  case_id TEXT,
  item_id TEXT,
  subject TEXT,
  detail_json TEXT NOT NULL,
  prev_hash TEXT NOT NULL,
  hash TEXT NOT NULL UNIQUE
);
CREATE INDEX review_audit_item ON review_audit(item_id, kind, actor_id);
CREATE TRIGGER review_audit_no_replace BEFORE INSERT ON review_audit
WHEN EXISTS (SELECT 1 FROM review_audit WHERE seq = NEW.seq OR hash = NEW.hash)
BEGIN
  SELECT RAISE(ABORT, 'the review audit is append-only: an existing entry cannot be replaced');
END;
CREATE TRIGGER review_audit_no_update BEFORE UPDATE ON review_audit
BEGIN
  SELECT RAISE(ABORT, 'the review audit is append-only');
END;
CREATE TRIGGER review_audit_no_delete BEFORE DELETE ON review_audit
BEGIN
  SELECT RAISE(ABORT, 'the review audit is append-only');
END;
CREATE TABLE review_requests (
  request_id TEXT PRIMARY KEY,
  request_key TEXT UNIQUE,
  content_digest TEXT NOT NULL,
  case_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('uncertainty','high_risk','random_audit')),
  reason TEXT NOT NULL,
  requested_by TEXT NOT NULL,
  incident_id TEXT,
  nonce TEXT NOT NULL,
  n_candidates INTEGER NOT NULL CHECK (n_candidates >= 1),
  n_frame INTEGER NOT NULL CHECK (n_frame >= 0),
  enqueued INTEGER NOT NULL CHECK (enqueued >= 0),
  skipped_json TEXT NOT NULL,
  design_json TEXT NOT NULL,
  design_digest TEXT NOT NULL,
  received_at TEXT NOT NULL,
  received_epoch REAL NOT NULL,
  audit_hash TEXT NOT NULL
);
CREATE TRIGGER review_requests_no_replace BEFORE INSERT ON review_requests
WHEN EXISTS (
  SELECT 1 FROM review_requests
  WHERE request_id = NEW.request_id OR (NEW.request_key IS NOT NULL AND request_key = NEW.request_key)
)
BEGIN
  SELECT RAISE(ABORT, 'review requests are append-only: an existing request cannot be replaced');
END;
CREATE TRIGGER review_requests_no_update BEFORE UPDATE ON review_requests
BEGIN
  SELECT RAISE(ABORT, 'review requests are append-only');
END;
CREATE TRIGGER review_requests_no_delete BEFORE DELETE ON review_requests
BEGIN
  SELECT RAISE(ABORT, 'review requests are append-only');
END;
CREATE TABLE review_frame (
  request_id TEXT NOT NULL REFERENCES review_requests(request_id),
  prediction_id TEXT NOT NULL,
  outcome TEXT NOT NULL,
  detail TEXT,
  probability REAL CHECK (probability IS NULL OR (probability > 0 AND probability <= 1)),
  draw REAL CHECK (draw IS NULL OR (draw >= 0 AND draw < 1)),
  score REAL,
  PRIMARY KEY (request_id, prediction_id)
);
CREATE INDEX review_frame_prediction ON review_frame(prediction_id);
CREATE TRIGGER review_frame_no_replace BEFORE INSERT ON review_frame
WHEN EXISTS (
  SELECT 1 FROM review_frame WHERE request_id = NEW.request_id AND prediction_id = NEW.prediction_id
)
BEGIN
  SELECT RAISE(ABORT, 'the review frame is append-only: an existing row cannot be replaced');
END;
CREATE TRIGGER review_frame_no_update BEFORE UPDATE ON review_frame
BEGIN
  SELECT RAISE(ABORT, 'the review frame is append-only');
END;
CREATE TRIGGER review_frame_no_delete BEFORE DELETE ON review_frame
BEGIN
  SELECT RAISE(ABORT, 'the review frame is append-only');
END;
CREATE TABLE review_items (
  item_id TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  prediction_id TEXT NOT NULL UNIQUE,
  candidate TEXT NOT NULL,
  release_id TEXT,
  prediction_at TEXT NOT NULL,
  prediction_epoch REAL NOT NULL,
  input_split TEXT NOT NULL CHECK (input_split IN ('train','dev')),
  input_row_id TEXT NOT NULL,
  input_split_manifest TEXT NOT NULL,
  input_digest TEXT NOT NULL,
  ai_output_digest TEXT NOT NULL,
  created_at TEXT NOT NULL,
  created_epoch REAL NOT NULL
);
CREATE INDEX review_items_case ON review_items(case_id, created_epoch);
CREATE TRIGGER review_items_no_replace BEFORE INSERT ON review_items
WHEN EXISTS (
  SELECT 1 FROM review_items WHERE item_id = NEW.item_id OR prediction_id = NEW.prediction_id
)
BEGIN
  SELECT RAISE(ABORT, 'review items are append-only: an existing item cannot be replaced');
END;
CREATE TRIGGER review_items_no_update BEFORE UPDATE ON review_items
BEGIN
  SELECT RAISE(ABORT, 'review items are append-only');
END;
CREATE TRIGGER review_items_no_delete BEFORE DELETE ON review_items
BEGIN
  SELECT RAISE(ABORT, 'review items are append-only');
END;
CREATE TABLE review_selections (
  item_id TEXT NOT NULL REFERENCES review_items(item_id),
  kind TEXT NOT NULL CHECK (kind IN ('uncertainty','high_risk','random_audit')),
  request_id TEXT NOT NULL REFERENCES review_requests(request_id),
  probability REAL NOT NULL CHECK (probability > 0 AND probability <= 1),
  design TEXT NOT NULL CHECK (design IN ('poisson','deterministic')),
  reason TEXT NOT NULL,
  draw REAL CHECK (draw IS NULL OR (draw >= 0 AND draw < 1)),
  selected_at TEXT NOT NULL,
  CHECK ((kind = 'random_audit') = (design = 'poisson')),
  CHECK ((design = 'poisson') = (draw IS NOT NULL)),
  PRIMARY KEY (item_id, kind)
);
CREATE TRIGGER review_selections_no_replace BEFORE INSERT ON review_selections
WHEN EXISTS (SELECT 1 FROM review_selections WHERE item_id = NEW.item_id AND kind = NEW.kind)
BEGIN
  SELECT RAISE(ABORT, 'review selections are append-only: an existing selection cannot be replaced');
END;
CREATE TRIGGER review_selections_no_update BEFORE UPDATE ON review_selections
BEGIN
  SELECT RAISE(ABORT, 'review selections are append-only');
END;
CREATE TRIGGER review_selections_no_delete BEFORE DELETE ON review_selections
BEGIN
  SELECT RAISE(ABORT, 'review selections are append-only');
END;
-- A decision's intent is written before its feedback version: the exact F01 submission (a feedback
-- id derived from the decision key, a fixed observed time and version) is resent as is on a retry,
-- and an intent whose feedback version exists is completed into its decision (crash recovery).
CREATE TABLE review_intents (
  decision_key TEXT PRIMARY KEY,
  item_id TEXT NOT NULL REFERENCES review_items(item_id),
  revision INTEGER NOT NULL CHECK (revision >= 1),
  content_digest TEXT NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('label','hold','reject','second_review','correct')),
  state_after TEXT NOT NULL CHECK (state_after IN ('held','labelled','confirmed','disputed','rejected')),
  reason_code TEXT,
  label_json TEXT,
  label_digest TEXT,
  feedback_id TEXT UNIQUE,
  feedback_json TEXT,
  ai_output_digest TEXT NOT NULL,
  ai_agrees INTEGER CHECK (ai_agrees IS NULL OR ai_agrees IN (0, 1)),
  parties_json TEXT NOT NULL,
  reviewer_id TEXT NOT NULL,
  reviewer_role TEXT NOT NULL,
  channel TEXT NOT NULL CHECK (channel IN ('api','cli','library')),
  created_at TEXT NOT NULL,
  created_epoch REAL NOT NULL,
  CHECK ((feedback_id IS NULL) = (feedback_json IS NULL)),
  CHECK ((label_json IS NULL) = (label_digest IS NULL))
);
CREATE INDEX review_intents_item ON review_intents(item_id, revision);
CREATE TRIGGER review_intents_no_replace BEFORE INSERT ON review_intents
WHEN EXISTS (
  SELECT 1 FROM review_intents
  WHERE decision_key = NEW.decision_key OR (NEW.feedback_id IS NOT NULL AND feedback_id = NEW.feedback_id)
)
BEGIN
  SELECT RAISE(ABORT, 'review intents are append-only: an existing intent cannot be replaced');
END;
CREATE TRIGGER review_intents_no_update BEFORE UPDATE ON review_intents
BEGIN
  SELECT RAISE(ABORT, 'review intents are append-only');
END;
CREATE TRIGGER review_intents_no_delete BEFORE DELETE ON review_intents
BEGIN
  SELECT RAISE(ABORT, 'review intents are append-only');
END;
CREATE TABLE review_decisions (
  item_id TEXT NOT NULL REFERENCES review_items(item_id),
  revision INTEGER NOT NULL CHECK (revision >= 1),
  decision_key TEXT NOT NULL UNIQUE,
  content_digest TEXT NOT NULL,
  action TEXT NOT NULL CHECK (action IN ('label','hold','reject','second_review','correct')),
  state_after TEXT NOT NULL CHECK (state_after IN ('held','labelled','confirmed','disputed','rejected')),
  reason_code TEXT,
  label_json TEXT,
  label_digest TEXT,
  feedback_id TEXT,
  feedback_version INTEGER,
  feedback_event_digest TEXT,
  ai_output_digest TEXT NOT NULL,
  ai_agrees INTEGER CHECK (ai_agrees IS NULL OR ai_agrees IN (0, 1)),
  reviewer_id TEXT NOT NULL,
  reviewer_role TEXT NOT NULL,
  channel TEXT NOT NULL CHECK (channel IN ('api','cli','library')),
  decided_at TEXT NOT NULL,
  decided_epoch REAL NOT NULL,
  audit_hash TEXT NOT NULL,
  CHECK ((label_json IS NULL) = (label_digest IS NULL)),
  CHECK ((feedback_id IS NULL) = (feedback_version IS NULL)),
  PRIMARY KEY (item_id, revision)
);
CREATE TRIGGER review_decisions_no_replace BEFORE INSERT ON review_decisions
WHEN EXISTS (
  SELECT 1 FROM review_decisions
  WHERE (item_id = NEW.item_id AND revision = NEW.revision) OR decision_key = NEW.decision_key
)
BEGIN
  SELECT RAISE(ABORT, 'review decisions are append-only: an existing decision cannot be replaced');
END;
CREATE TRIGGER review_decisions_no_update BEFORE UPDATE ON review_decisions
BEGIN
  SELECT RAISE(ABORT, 'review decisions are append-only: a correction is a new decision');
END;
CREATE TRIGGER review_decisions_no_delete BEFORE DELETE ON review_decisions
BEGIN
  SELECT RAISE(ABORT, 'review decisions are append-only: a correction is a new decision');
END;
CREATE TABLE review_exports (
  export_digest TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  path TEXT NOT NULL,
  n_rows INTEGER NOT NULL CHECK (n_rows >= 0),
  summary_json TEXT NOT NULL,
  created_by TEXT NOT NULL,
  created_role TEXT NOT NULL,
  created_at TEXT NOT NULL,
  audit_hash TEXT NOT NULL
);
CREATE TRIGGER review_exports_no_replace BEFORE INSERT ON review_exports
WHEN EXISTS (SELECT 1 FROM review_exports WHERE export_digest = NEW.export_digest)
BEGIN
  SELECT RAISE(ABORT, 'review exports are append-only: an existing export cannot be replaced');
END;
CREATE TRIGGER review_exports_no_update BEFORE UPDATE ON review_exports
BEGIN
  SELECT RAISE(ABORT, 'review exports are append-only');
END;
CREATE TRIGGER review_exports_no_delete BEFORE DELETE ON review_exports
BEGIN
  SELECT RAISE(ABORT, 'review exports are append-only');
END;
