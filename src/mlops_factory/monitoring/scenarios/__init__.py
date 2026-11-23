"""Drift use cases of the six cases and their replay scenarios (O03). docs/design/12-drift-detection.md,
docs/dev/adr/0020-drift-usecases.md.

Built on the O02 library (`monitoring.drift`) and F01's label rules and cohorts (`feedback`):

- `settings`: per-case monitoring settings (protected config versions v1..v3; O02 calibrates v4);
- `summaries`: derived fields for histories, baskets, images and texts (never the raw content);
- `transforms`, `fraud_gen`: injected synthetic transforms and the scenario generator `fraud-gen/1.1.0`
  (all `simulated`);
- `frames`, `replay`, `world`: windows, the virtual-clock replay (DriftReport, alert decisions,
  diagnosis) and shared builders; `anomaly` ... `nlp`: the scenarios of each case;
- `diagnosis`: the deterministic diagnosis rules (closed set: quarantine, wait, review,
  keep_monitoring, improvement_case), the interface the operations loop (L02) consumes;
- `catalog`: the expected-diagnosis table.

Nothing here trains, freezes, promotes or rolls back: drift is the start of a diagnosis.
"""
