-- G02: acceptance evaluation intake (ADR-0024).
-- One logical evaluation per (candidate, evaluation contract digest); at most 2 per improvement
-- request and 10 cumulative per holdout. The ordinals with their CHECK and UNIQUE constraints make
-- the caps hold even if two writers raced past the application check.
CREATE TABLE evaluation_intake (
  intake_id TEXT PRIMARY KEY,
  candidate TEXT NOT NULL,
  evaluation_contract TEXT NOT NULL,
  case_id TEXT NOT NULL,
  request_id TEXT NOT NULL,
  holdout TEXT NOT NULL,
  holdout_seq INTEGER NOT NULL CHECK (holdout_seq BETWEEN 1 AND 10),
  request_seq INTEGER NOT NULL CHECK (request_seq BETWEEN 1 AND 2),
  baseline_candidate TEXT,
  evaluator TEXT NOT NULL,
  inputs_json TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('admitted','running','completed','refused')),
  version INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  report TEXT,
  verdict TEXT CHECK (verdict IS NULL OR verdict IN ('pass','fail','inconclusive')),
  refusal TEXT,
  outcome_json TEXT,
  admitted_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (candidate, evaluation_contract),
  UNIQUE (holdout, holdout_seq),
  UNIQUE (request_id, request_seq)
);
CREATE INDEX evaluation_intake_holdout ON evaluation_intake(holdout);
CREATE INDEX evaluation_intake_request ON evaluation_intake(request_id);
CREATE TRIGGER evaluation_intake_no_delete BEFORE DELETE ON evaluation_intake
BEGIN
  SELECT RAISE(ABORT, 'evaluation intake rows are never deleted');
END;
CREATE TRIGGER evaluation_intake_identity BEFORE UPDATE OF intake_id, candidate, evaluation_contract, case_id, request_id, holdout, holdout_seq, request_seq, baseline_candidate, evaluator, inputs_json, admitted_at ON evaluation_intake
BEGIN
  SELECT RAISE(ABORT, 'the identity of an admitted evaluation is immutable');
END;
CREATE TRIGGER evaluation_intake_terminal BEFORE UPDATE ON evaluation_intake
WHEN OLD.state IN ('completed','refused')
BEGIN
  SELECT RAISE(ABORT, 'a completed or refused evaluation is final');
END;
-- The evaluator bundle registered for an improvement request at its first admission.
CREATE TABLE evaluator_registrations (
  request_id TEXT PRIMARY KEY,
  evaluator TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('active','tainted')),
  detail TEXT,
  registered_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TRIGGER evaluator_registrations_no_delete BEFORE DELETE ON evaluator_registrations
BEGIN
  SELECT RAISE(ABORT, 'evaluator registrations are never deleted');
END;
CREATE TRIGGER evaluator_registrations_identity BEFORE UPDATE OF request_id, evaluator, registered_at ON evaluator_registrations
BEGIN
  SELECT RAISE(ABORT, 'a registered evaluator is immutable');
END;
CREATE TRIGGER evaluator_registrations_taint_is_final BEFORE UPDATE ON evaluator_registrations
WHEN OLD.state = 'tainted'
BEGIN
  SELECT RAISE(ABORT, 'a tainted request stays tainted');
END;
