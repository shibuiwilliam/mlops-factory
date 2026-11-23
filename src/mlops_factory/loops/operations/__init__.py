"""The operations loop (L02, docs/dev/adr/0055-operations-loop.md): replayed events -> diagnosis -> action.

- `model`: observations (drift checks, label checks, service checks), limits, the improvement case
  document (`factory.ops.improvement_case/v1`, what L01 accepts as an improvement request).
- `store`: the loop's state as control-ledger events (entity `ops_loop`, fold, CAS, lease).
- `rules`: separate signals and incidents (confirmation, cooldown, duplicates on the window and the
  label cohort), the diagnosis rules (O03's, with the label-shortage rule in front) and their actions.
- `sources`: reading the evidence: stored DriftReports, F01 cohorts, release records and route records.
- `effects`: what an action does: review requests (`interfaces.labeling` only), improvement requests
  in the W01 `requests` table, the pre-authorised rollback through the release controller (after the
  operation policy allows it), escalation to people.
- `loop`: `OperationsLoop`, idempotent replay of observations on a virtual clock.
- `replay`: observations from O03's replayed scenarios (simulated).
- `offline`: the Evidently offline page of an incident (O02's renderer; simulated pages say so).
- `cli`: `ops_app` (`factory ops ...`).

Nothing here trains, freezes, promotes or deploys. Modules are imported explicitly; this package
imports nothing heavy.
"""
