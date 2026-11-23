"""Drift detection foundation (O02). docs/design/12-drift-detection.md, docs/dev/adr/0019-drift-detection.md.

Modules (import them directly; this package imports nothing heavy on its own):

- `stats`: PSI on fixed bins, KS (exact and against a quantile sketch), Jensen–Shannon, chi-square,
  Holm / Bonferroni / Benjamini–Hochberg adjustment.
- `config`: per-case `MonitoringConfig` (thresholds start `unknown`), versioned protected storage,
  human decisions; `defaults/<case>.yaml` is version 1 of each case.
- `baseline`: train/dev reference profiles (fixed bin edges, quantile sketches, category counts,
  optional seasonal references, concept reference).
- `windows`: windows from exported PredictionEvents, completed batch jobs or DataFrames; cohorts of
  mature labels.
- `signals`: the six signals (quality, input, prediction, label_prior, concept, operational) and
  `check`, which returns a `DriftReport`.
- `report`: the immutable, aggregate-only `DriftReport` and its content-addressed storage.
- `calibrate`: thresholds from no-drift windows (false-alarm cap) and power of injected shifts.
- `alerts`: confirmation, cooldown and de-duplication (no retrain storm).
- `html`: optional offline Evidently page. `cli`: `factory drift ...` commands.

Drift is the start of a diagnosis, never a retrain, promotion or rollback by itself.
"""
