<!-- translation-of: docs/design/12-drift-detection.md sha256:8d1c62e72ce603446cdd6329624a93784591f5ddc320e247dbd0394904c7e2db -->
> English translation of [docs/design/12-drift-detection.md](../../design/12-drift-detection.md). The Japanese original is canonical; if they differ, the original is right.

# Drift detection

> Added on 2026-11-14 at the user's instruction ([ADR-0018](../../dev/adr/0018-drift-detection-plan.md)). The implementation tasks are O02 (platform) and O03 (use cases for the six cases); the users are L02 (operation and diagnosis loop) and O01 (observability).

## Purpose and position

Drift detection is **the starting point of a diagnosis**, not the decision to retrain or promote itself ([09-feedback-human](09-feedback-human.md)). A detected signal is first separated into one of quality failure, arrival delay, insufficient labels, seasonality, true distribution change or concept change, and then proceeds to isolation, waiting, review, or issuing an improvement item. Automatic retraining or automatic promotion is not done for drift alone.

## Signals that are distinguished

| Signal | What is compared | Required input | Example |
|---|---|---|---|
| Data quality and schema | types, missing values, ranges, unknown categories, counts | inference inputs (input references and feature summaries of PredictionEvent) | a missing column, a wrong unit conversion |
| Input (covariate) drift | feature distributions: reference window vs current window | the reference profile of train/dev (D03), summaries of inference inputs | sensor calibration offset, seasonal change |
| Prediction drift | distributions of scores, predicted values and recommendations | PredictionEvent | a rise in anomaly scores, skew in recommendations |
| Change in the label prior | the ratio of matured labels | FeedbackEvent (matured cohorts only) | a rise in the fraud rate |
| Concept drift (performance degradation) | the primary metric and confidence interval on matured cohorts | matching of predictions and labels (F01) | accuracy falls under the same input distribution |
| Operational signals | 5xx, latency, timeouts, missing data | records of serving and batch | worse inference latency |

Quality failures and drift are not raised as the same alert (X13). Cohorts whose labels have not matured are not used to judge concept drift and are `inconclusive`.

## Method (implemented and calibrated in O02)

- **Statistics**: for numeric features PSI (the fixed bin boundaries are decided on the reference window) and KS; for categories the Jensen–Shannon distance and χ²; for text the distributions of text length and vocabulary and the mean distance of fixed embeddings; for images pixel statistics and the distance of fixed embeddings (frozen MobileNet); for recommendation the popularity distribution, catalog coverage and the cold-start rate. Evidently is used to generate offline reports (HTML/JSON), and the decision logic is in this project's code (decisions are not left to an external library's default thresholds).
- **Windows**: a reference window (train, or a fixed window from early operation) and a current window. A window that does not meet the minimum count is `inconclusive`. Time series are compared with **a seasonality-aware reference** (the same day of week and time of day, the same period of the previous year), so that normal seasonal change is not mistaken for true drift (X21).
- **Thresholds**: the per-case thresholds, minimum counts and handling of multiplicity (control of false positives when testing many features at once) start as unknown, like the evaluation thresholds, and are calibrated and fixed from **the false-alarm rate on dev/replay windows without drift**. Changing a threshold after calibration is a protected change (a new version and an independent check).
- **Suppression**: cooldown, suppression of duplicates of the same incident, and confirmation with multiple windows and multiple checks. Improvement items are not issued in bulk over a single outlier (preventing a retraining storm).
- **Records**: a `DriftReport` (digests of the reference and current windows, checks, statistics, threshold version, counts, the decision `no_drift | drift | inconclusive`, and candidate diagnoses) is saved as an immutable object and can be traced through lineage to PredictionEvent, FeedbackEvent, release and candidate.

## Per-case use cases (O03)

| case | Drift that can occur naturally (replay) | Drift injected for verification | Expected diagnosis |
|---|---|---|---|
| anomaly_demo | change in the composition of equipment types (L/M/H) | calibration offset of the process temperature (a fixed offset), wrong torque unit (quality failure) | calibration offset is input drift → review by the maintenance staff; the wrong unit is a quality failure → isolation |
| fraud_demo | change in transaction volume and amount distribution as customers grow | a new fraud pattern (changing the ratio of terminal compromise with another generator version `fraud-gen/1.1.x`), delayed label arrival | the change of pattern is confirmed as performance degradation on matured labels → improvement item. The delay → wait |
| forecast_demo | seasonal change from summer to autumn/winter (the acceptance period is autumn/winter) | missing weather data and sensor stoppage, a step in the demand level (an event) | seasonal change is no drift against the seasonal reference (no false alarm); the step is confirmed as performance degradation |
| recommendation_demo | change in popular items in the year-end busy season (November–December), more new items | the equivalent of a category being out of stock (items excluded), a surge of new customers | catalog drift → monitoring of cold-start and coverage, reporting a rise in the ratio of the popularity fallback |
| vision_demo | change in shooting conditions | transformations of brightness, contrast and rotation, skew in the class prior | input drift → decide after confirming performance on labelled audit samples |
| nlp_demo | change in vocabulary over time | vocabulary of a new spam pattern (synthesised messages), change in text length, non-English messages | a rise in the ratio of unknown words → review; out-of-scope input such as Japanese is refused as a quality failure |

The injected drift is a synthetic transformation for replay, and does not indicate the frequency or effect in real operation (it is labelled `simulated`).

## Acceptance points

- The false-alarm rate on windows without drift (an A/A-like split) is at or below the calibrated limit.
- Injected drift can be detected with the declared minimum count (the power is measured and recorded).
- Seasonal change, label delay and quality failure are each routed to a different diagnosis (X13, X21, X22).
- Detection of drift alone does not cause retraining or promotion. An improvement item is issued only after degradation on matured labels or a human judgement.
- Unknown and missing values are not displayed as 0 or normal (O01).
