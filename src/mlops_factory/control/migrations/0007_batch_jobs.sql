-- S03: batch inference jobs, their chunk checkpoints and an append-only job history
-- (docs/adr/0028-batch-inference.md). One row per job key: the key is derived from the input
-- digest, the candidate, the release and the config, so a rerun of the same request continues
-- the same row, never a second job.
CREATE TABLE batch_jobs (
  job_key TEXT PRIMARY KEY,
  case_id TEXT NOT NULL,
  candidate TEXT NOT NULL,
  release_id TEXT,
  bundle TEXT NOT NULL,
  input_digest TEXT NOT NULL,
  key_json TEXT NOT NULL,
  n_rows INTEGER NOT NULL CHECK (n_rows > 0),
  chunk_rows INTEGER NOT NULL CHECK (chunk_rows > 0),
  n_chunks INTEGER NOT NULL CHECK (n_chunks > 0),
  row_ids_digest TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('running','failed','completed','tolerance_exceeded','cancelled')),
  version INTEGER NOT NULL DEFAULT 0,
  attempt INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
  owner_token TEXT,
  owner_pid INTEGER,
  owner_create_time REAL,
  lease_expires_at REAL,
  cancel_requested INTEGER NOT NULL DEFAULT 0 CHECK (cancel_requested IN (0, 1)),
  failed_rows INTEGER CHECK (failed_rows >= 0),
  output_digest TEXT,
  manifest_path TEXT,
  manifest_digest TEXT,
  failed_manifest_path TEXT,
  failed_manifest_digest TEXT,
  last_error TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  ended_at TEXT,
  CHECK ((state = 'completed') = (manifest_digest IS NOT NULL))
);
CREATE INDEX batch_jobs_state ON batch_jobs(state);
-- One row per chunk of a job, in the fixed row order of the input. `pending` has no output;
-- `written` names a renamed, fsynced chunk file and its digest; `committed` was re-read and
-- matched that digest. Only committed chunks are reused on resume; a written one is redone.
CREATE TABLE batch_chunks (
  job_key TEXT NOT NULL REFERENCES batch_jobs(job_key),
  chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
  first_row INTEGER NOT NULL CHECK (first_row >= 0),
  n_rows INTEGER NOT NULL CHECK (n_rows > 0),
  row_ids_digest TEXT NOT NULL,
  state TEXT NOT NULL CHECK (state IN ('pending','written','committed')),
  attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
  output_file TEXT,
  output_digest TEXT,
  scored_rows INTEGER CHECK (scored_rows >= 0),
  failed_rows INTEGER CHECK (failed_rows >= 0),
  failed_json TEXT,
  committed_at TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (job_key, chunk_index),
  CHECK ((state = 'pending') = (output_digest IS NULL)),
  CHECK ((state = 'committed') = (committed_at IS NOT NULL))
);
-- What happened to a job (created, resumed, chunk committed/discarded, published, final state).
CREATE TABLE batch_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  job_key TEXT NOT NULL REFERENCES batch_jobs(job_key),
  attempt INTEGER NOT NULL,
  kind TEXT NOT NULL,
  chunk_index INTEGER,
  detail_json TEXT NOT NULL,
  at TEXT NOT NULL
);
CREATE INDEX batch_events_job ON batch_events(job_key, seq);
CREATE TRIGGER batch_events_no_update BEFORE UPDATE ON batch_events
BEGIN
  SELECT RAISE(ABORT, 'batch events are append-only');
END;
CREATE TRIGGER batch_events_no_delete BEFORE DELETE ON batch_events
BEGIN
  SELECT RAISE(ABORT, 'batch events are append-only');
END;
