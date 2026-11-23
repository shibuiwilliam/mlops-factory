"""Delayed labels and feedback snapshots (F01, docs/dev/adr/0050-delayed-labels-and-snapshots.md).

- `rules`: each case's label rule (delay from the data contract, bound to its text; replay delays
  for the cases without a time axis), label forms, input retention; `CoveragePolicy` (a human
  decision, passed explicitly).
- `predictions`: the recorded predictions a label can name (online events, published batch rows).
- `ledger`: the append-only feedback ledger (migration 0010): matching, idempotent resend,
  corrections as new versions, quarantine, refusals, input bindings.
- `cohorts`: label watermark, cohorts, maturity and coverage; quality on mature cohorts only.
- `snapshot`: immutable content-addressed snapshots of mature cohorts and their lineage.
- `replay` / `sources`: label disclosure on a virtual clock from train/dev rows (simulated).
- `intake`: the authenticated intake used by the operations API (`approval/app.py`) and the CLI.
- `cli`: `factory feedback ...` (`feedback_app`).

Nothing here prints or logs a label, an input, or a request body.
"""
