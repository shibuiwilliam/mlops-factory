"""Quick modeling: a fast, dev-only check of how well a target can be predicted from a local table.

`factory quick` takes a CSV, TSV or Parquet file and a target column and runs ten checkpointed steps
(intake, profile, split, screen, features, baseline, tune, final, record, report). It is a sandbox
that is separate from the six cases: no acceptance evaluation, holdout, permit, deployment, Registry
or candidate freeze is involved, and it only reads (never edits) the protected paths. What it
reports is a dev result of one sample: the searched values are optimistic and the test split is used
once. It never states "pass", "deployable" or a causal claim.

This package holds the execution skeleton that every step stands on (design 18, ADR-0076):

- `errors`: the reason codes, exit codes and the redaction rules (no data value ever leaves)
- `ids`, `request`, `limits`: the run id, the validated request and the per-profile limits
- `intake`: the safe reading of the input file (bomb protection, header-only column checks)
- `manifest`, `results`, `steps`: atomic files, digests, the step result types, checkpoints and resume
- `guard`: the exclusive training lease, the kill switch and the audit events in the control ledger

Specification: docs/design/18-quick-modeling.md. Decision record: docs/dev/adr/0076-quick-modeling.md.
Product code: it must not import development modules (`mlops_factory.testing`, `mlops_factory.harness`).
"""
