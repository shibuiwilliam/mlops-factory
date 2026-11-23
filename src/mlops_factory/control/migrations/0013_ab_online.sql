-- S09: online A/B experiments (docs/adr/0053-online-ab.md).
-- The binding of a started online experiment to the case's runtime: which release (candidate, worker)
-- serves each arm of the fixed S06 plan (`ab_plans`), and the human permit that admitted the treatment.
-- The run itself (started, stopped) stays in `ab_runs` (S06); these rows say which runtime served it.
-- Workers check a request's assignment against this binding; the release controller refuses deploys and
-- rollbacks while a case has an unstopped binding. The router's experiment document
-- (`.factory/runtime/experiments/<case>.json`) is a projection of these rows.
--
-- Append-only, as the S06 tables: UPDATE, DELETE and INSERT OR REPLACE are refused by triggers.
CREATE TABLE ab_online_runs (
  plan_digest TEXT PRIMARY KEY REFERENCES ab_plans(plan_digest),
  case_id TEXT NOT NULL,
  experiment_id TEXT NOT NULL,
  arms_json TEXT NOT NULL,
  permit_id TEXT,
  permit_digest TEXT,
  route_generation INTEGER NOT NULL CHECK (route_generation >= 0),
  started_at TEXT NOT NULL,
  started_us INTEGER NOT NULL,
  ends_us INTEGER NOT NULL CHECK (ends_us > started_us)
);
CREATE INDEX ab_online_runs_case ON ab_online_runs(case_id);
-- A permit admits one online experiment (its use of kind experiment; the deploy's use is `permit_uses`).
-- A start that ended as `start_failed` before any subject was assigned exposed no traffic and does not
-- use the permit; the rule is checked in the activating transaction (`abtest.online.activate`), which the
-- case's release operation serialises.
CREATE INDEX ab_online_runs_permit ON ab_online_runs(permit_id);
CREATE TRIGGER ab_online_runs_no_replace BEFORE INSERT ON ab_online_runs
WHEN EXISTS (SELECT 1 FROM ab_online_runs WHERE plan_digest = NEW.plan_digest)
BEGIN
  SELECT RAISE(ABORT, 'online experiment bindings are append-only');
END;
CREATE TRIGGER ab_online_runs_no_update BEFORE UPDATE ON ab_online_runs
BEGIN
  SELECT RAISE(ABORT, 'online experiment bindings are append-only');
END;
CREATE TRIGGER ab_online_runs_no_delete BEFORE DELETE ON ab_online_runs
BEGIN
  SELECT RAISE(ABORT, 'online experiment bindings are append-only');
END;
-- The end of an online binding: `stopped` (a human stop), `emergency` (the pre-authorised emergency stop or
-- the guard's rollback), `revoked` (the treatment's permit was revoked; stopped by the router),
-- `inconsistent` (the router could not apply it: its document, route or plan no longer agree; stopped by
-- the router), `ended` (stopped after the plan's fixed end) or `start_failed` (the start did not complete).
-- Except `ended`, the S06 run is `stopped` before its fixed end, so its analysis is inconclusive.
CREATE TABLE ab_online_stops (
  plan_digest TEXT PRIMARY KEY REFERENCES ab_online_runs(plan_digest),
  kind TEXT NOT NULL CHECK (kind IN ('stopped','emergency','ended','start_failed','revoked','inconsistent')),
  reason TEXT NOT NULL,
  at TEXT NOT NULL,
  at_us INTEGER NOT NULL
);
CREATE TRIGGER ab_online_stops_no_replace BEFORE INSERT ON ab_online_stops
WHEN EXISTS (SELECT 1 FROM ab_online_stops WHERE plan_digest = NEW.plan_digest)
BEGIN
  SELECT RAISE(ABORT, 'online experiment stops are append-only');
END;
CREATE TRIGGER ab_online_stops_no_update BEFORE UPDATE ON ab_online_stops
BEGIN
  SELECT RAISE(ABORT, 'online experiment stops are append-only');
END;
CREATE TRIGGER ab_online_stops_no_delete BEFORE DELETE ON ab_online_stops
BEGIN
  SELECT RAISE(ABORT, 'online experiment stops are append-only');
END;
-- The plan a prediction reservation was assigned under (NULL: none). The assignment itself stays in
-- `assignment_json` (the S02 contract names the experiment, not the plan version): a resend is resumed
-- inside an experiment only when its key was reserved under the running plan's digest.
ALTER TABLE prediction_requests ADD COLUMN ab_plan_digest TEXT;
