-- S06: A/B experiment plans, runs and records (docs/adr/0049-ab-design-and-analysis.md).
-- Every record names the digest of the immutable plan it was collected under; an analysis reads only
-- the rows of one digest. Times are stored as text (RFC 3339 UTC) and as integer microseconds.
--
-- Append-only: UPDATE and DELETE are refused by triggers. INSERT OR REPLACE would delete a conflicting
-- row without firing the DELETE triggers (recursive_triggers is off), so every table also has a
-- BEFORE INSERT trigger that refuses a row whose unique key already exists (it fires before REPLACE
-- deletes anything).
--
-- Plans are immutable documents: one row per digest, one digest per (experiment, version).
CREATE TABLE ab_plans (
  plan_digest TEXT PRIMARY KEY,
  experiment_id TEXT NOT NULL,
  version INTEGER NOT NULL CHECK (version >= 1),
  case_id TEXT NOT NULL,
  plan_json TEXT NOT NULL,
  registered_at TEXT NOT NULL,
  UNIQUE (experiment_id, version)
);
CREATE TRIGGER ab_plans_no_replace BEFORE INSERT ON ab_plans
WHEN EXISTS (SELECT 1 FROM ab_plans WHERE plan_digest = NEW.plan_digest
  OR (experiment_id = NEW.experiment_id AND version = NEW.version))
BEGIN
  SELECT RAISE(ABORT, 'experiment plans are immutable');
END;
CREATE TRIGGER ab_plans_no_update BEFORE UPDATE ON ab_plans
BEGIN
  SELECT RAISE(ABORT, 'experiment plans are immutable');
END;
CREATE TRIGGER ab_plans_no_delete BEFORE DELETE ON ab_plans
BEGIN
  SELECT RAISE(ABORT, 'experiment plans are immutable');
END;
-- The run of a plan: one start and at most one end (stopped, or superseded by a newer version).
CREATE TABLE ab_runs (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  experiment_id TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('started','stopped','superseded')),
  reason TEXT,
  at TEXT NOT NULL,
  at_us INTEGER NOT NULL
);
CREATE UNIQUE INDEX ab_runs_one_start ON ab_runs(plan_digest) WHERE state = 'started';
CREATE UNIQUE INDEX ab_runs_one_end ON ab_runs(plan_digest) WHERE state <> 'started';
CREATE TRIGGER ab_runs_no_replace BEFORE INSERT ON ab_runs
WHEN EXISTS (SELECT 1 FROM ab_runs WHERE seq = NEW.seq
  OR (plan_digest = NEW.plan_digest AND (state = 'started') = (NEW.state = 'started')))
BEGIN
  SELECT RAISE(ABORT, 'experiment runs are append-only');
END;
CREATE TRIGGER ab_runs_no_update BEFORE UPDATE ON ab_runs
BEGIN
  SELECT RAISE(ABORT, 'experiment runs are append-only');
END;
CREATE TRIGGER ab_runs_no_delete BEFORE DELETE ON ab_runs
BEGIN
  SELECT RAISE(ABORT, 'experiment runs are append-only');
END;
-- The first assignment of each subject under a plan (the arm is the plan's hash; a later request of the
-- same subject reads this row and never writes a second one).
CREATE TABLE ab_assignments (
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  subject_id TEXT NOT NULL,
  arm TEXT NOT NULL,
  bucket REAL NOT NULL CHECK (bucket >= 0 AND bucket < 1),
  probability REAL NOT NULL CHECK (probability > 0 AND probability < 1),
  assigned_at TEXT NOT NULL,
  assigned_us INTEGER NOT NULL,
  PRIMARY KEY (plan_digest, subject_id)
);
CREATE TRIGGER ab_assignments_no_replace BEFORE INSERT ON ab_assignments
WHEN EXISTS (SELECT 1 FROM ab_assignments WHERE plan_digest = NEW.plan_digest AND subject_id = NEW.subject_id)
BEGIN
  SELECT RAISE(ABORT, 'assignments are append-only');
END;
CREATE TRIGGER ab_assignments_no_update BEFORE UPDATE ON ab_assignments
BEGIN
  SELECT RAISE(ABORT, 'assignments are append-only');
END;
CREATE TRIGGER ab_assignments_no_delete BEFORE DELETE ON ab_assignments
BEGIN
  SELECT RAISE(ABORT, 'assignments are append-only');
END;
-- Requests without a subject id, per the plan's unknown-subject policy (no id, only the action).
CREATE TABLE ab_unknown_subjects (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  action TEXT NOT NULL CHECK (action IN ('served_control','refused')),
  at TEXT NOT NULL,
  at_us INTEGER NOT NULL
);
CREATE TRIGGER ab_unknown_subjects_no_replace BEFORE INSERT ON ab_unknown_subjects
WHEN EXISTS (SELECT 1 FROM ab_unknown_subjects WHERE seq = NEW.seq)
BEGIN
  SELECT RAISE(ABORT, 'unknown-subject records are append-only');
END;
CREATE TRIGGER ab_unknown_subjects_no_update BEFORE UPDATE ON ab_unknown_subjects
BEGIN
  SELECT RAISE(ABORT, 'unknown-subject records are append-only');
END;
CREATE TRIGGER ab_unknown_subjects_no_delete BEFORE DELETE ON ab_unknown_subjects
BEGIN
  SELECT RAISE(ABORT, 'unknown-subject records are append-only');
END;
-- A prediction generated for an assigned subject: the arm that served it. A fallback (the assigned arm
-- could not answer, another arm did) keeps the assigned arm (intention-to-treat) and says why.
CREATE TABLE ab_predictions (
  prediction_id TEXT PRIMARY KEY,
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  subject_id TEXT NOT NULL,
  assigned_arm TEXT NOT NULL,
  served_arm TEXT NOT NULL,
  fallback_reason TEXT,
  at TEXT NOT NULL,
  at_us INTEGER NOT NULL,
  FOREIGN KEY (plan_digest, subject_id) REFERENCES ab_assignments(plan_digest, subject_id),
  CHECK ((fallback_reason IS NULL) = (served_arm = assigned_arm))
);
CREATE INDEX ab_predictions_plan ON ab_predictions(plan_digest);
CREATE TRIGGER ab_predictions_no_replace BEFORE INSERT ON ab_predictions
WHEN EXISTS (SELECT 1 FROM ab_predictions WHERE prediction_id = NEW.prediction_id)
BEGIN
  SELECT RAISE(ABORT, 'prediction records are append-only');
END;
CREATE TRIGGER ab_predictions_no_update BEFORE UPDATE ON ab_predictions
BEGIN
  SELECT RAISE(ABORT, 'prediction records are append-only');
END;
CREATE TRIGGER ab_predictions_no_delete BEFORE DELETE ON ab_predictions
BEGIN
  SELECT RAISE(ABORT, 'prediction records are append-only');
END;
-- Whether a generated prediction was actually shown (exposure), separate from generating it. A
-- prediction that was not shown has a reason (explained); one without any row is lost (unexplained).
CREATE TABLE ab_exposures (
  exposure_id TEXT PRIMARY KEY,
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  prediction_id TEXT NOT NULL UNIQUE REFERENCES ab_predictions(prediction_id),
  shown INTEGER NOT NULL CHECK (shown IN (0, 1)),
  reason TEXT,
  at TEXT NOT NULL,
  at_us INTEGER NOT NULL,
  CHECK ((shown = 0) = (reason IS NOT NULL))
);
CREATE INDEX ab_exposures_plan ON ab_exposures(plan_digest);
CREATE TRIGGER ab_exposures_no_replace BEFORE INSERT ON ab_exposures
WHEN EXISTS (SELECT 1 FROM ab_exposures WHERE exposure_id = NEW.exposure_id
  OR prediction_id = NEW.prediction_id)
BEGIN
  SELECT RAISE(ABORT, 'exposure records are append-only');
END;
CREATE TRIGGER ab_exposures_no_update BEFORE UPDATE ON ab_exposures
BEGIN
  SELECT RAISE(ABORT, 'exposure records are append-only');
END;
CREATE TRIGGER ab_exposures_no_delete BEFORE DELETE ON ab_exposures
BEGIN
  SELECT RAISE(ABORT, 'exposure records are append-only');
END;
-- Outcomes as they arrived. An identical resend of an outcome id is not stored again; a different
-- content under a stored id is stored (append-only) and makes the analysis invalid (duplicate outcome).
CREATE TABLE ab_outcomes (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  outcome_id TEXT NOT NULL,
  subject_id TEXT NOT NULL,
  value REAL NOT NULL,
  content_digest TEXT NOT NULL,
  event_at TEXT NOT NULL,
  event_us INTEGER NOT NULL,
  observed_at TEXT NOT NULL,
  observed_us INTEGER NOT NULL,
  CHECK (observed_us >= event_us)
);
CREATE INDEX ab_outcomes_plan ON ab_outcomes(plan_digest, outcome_id);
CREATE TRIGGER ab_outcomes_no_replace BEFORE INSERT ON ab_outcomes
WHEN EXISTS (SELECT 1 FROM ab_outcomes WHERE seq = NEW.seq)
BEGIN
  SELECT RAISE(ABORT, 'outcome records are append-only');
END;
CREATE TRIGGER ab_outcomes_no_update BEFORE UPDATE ON ab_outcomes
BEGIN
  SELECT RAISE(ABORT, 'outcome records are append-only');
END;
CREATE TRIGGER ab_outcomes_no_delete BEFORE DELETE ON ab_outcomes
BEGIN
  SELECT RAISE(ABORT, 'outcome records are append-only');
END;
-- Every analysis that was run. A look before the end of the run is an interim look (recorded, counted,
-- never a decision). The first analysis after the last label cut-off is the final one (`final = 1`, at
-- most one per plan); later analyses return it.
CREATE TABLE ab_analyses (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  plan_digest TEXT NOT NULL REFERENCES ab_plans(plan_digest),
  as_of TEXT NOT NULL,
  as_of_us INTEGER NOT NULL,
  final INTEGER NOT NULL CHECK (final IN (0, 1)),
  verdict TEXT NOT NULL,
  report_digest TEXT NOT NULL,
  report_json TEXT NOT NULL,
  at TEXT NOT NULL
);
CREATE UNIQUE INDEX ab_analyses_one_final ON ab_analyses(plan_digest) WHERE final = 1;
CREATE TRIGGER ab_analyses_no_replace BEFORE INSERT ON ab_analyses
WHEN EXISTS (SELECT 1 FROM ab_analyses WHERE seq = NEW.seq
  OR (NEW.final = 1 AND final = 1 AND plan_digest = NEW.plan_digest))
BEGIN
  SELECT RAISE(ABORT, 'analysis records are append-only');
END;
CREATE TRIGGER ab_analyses_no_update BEFORE UPDATE ON ab_analyses
BEGIN
  SELECT RAISE(ABORT, 'analysis records are append-only');
END;
CREATE TRIGGER ab_analyses_no_delete BEFORE DELETE ON ab_analyses
BEGIN
  SELECT RAISE(ABORT, 'analysis records are append-only');
END;
-- The store's time high-water mark: the latest time any A/B write or analysis was made at. A store whose
-- clock is behind it (beyond a small skew) is refused; it only moves forward.
CREATE TABLE ab_clock (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  high_water_us INTEGER NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TRIGGER ab_clock_no_replace BEFORE INSERT ON ab_clock
WHEN EXISTS (SELECT 1 FROM ab_clock WHERE id = NEW.id)
BEGIN
  SELECT RAISE(ABORT, 'the clock high-water mark is single and monotone');
END;
CREATE TRIGGER ab_clock_monotone BEFORE UPDATE ON ab_clock
WHEN NEW.high_water_us < OLD.high_water_us OR NEW.id <> OLD.id
BEGIN
  SELECT RAISE(ABORT, 'the clock high-water mark never moves back');
END;
CREATE TRIGGER ab_clock_no_delete BEFORE DELETE ON ab_clock
BEGIN
  SELECT RAISE(ABORT, 'the clock high-water mark is single and monotone');
END;
