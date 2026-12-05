<!-- translation-of: docs/design/06-evaluation.md sha256:7ebd0586559ec62d928d32e12940b764860bc9c0449c176befd5fb786293d5b5 -->
> English translation of [docs/design/06-evaluation.md](../../design/06-evaluation.md). The Japanese original is canonical; if they differ, the original is right.

# Evaluation invariants

> Split out of CLAUDE.md §7 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

EDA covers train and the permitted dev, and is not used to explore the acceptance ground truth. Schema, missing values, duplicates, label ratios, time ranges, outliers, out-of-scope rows, corrupted images and text lengths are output as JSON and HTML. Preprocessing, standardisation, vocabulary, feature selection and the classifier after embedding are fitted on train.

Exploration on dev is kept separate from acceptance evaluation of a frozen candidate. The evaluator recomputes the metrics from saved predictions. Self-reported values of the candidate are not used as evidence. Average Precision is defined as in `average_precision_score` and is not confused with PR-AUC by trapezoidal integration. Thresholds and calibration are decided on dev and are not changed at acceptance.

The improvement margin of the primary metric, the non-inferiority margin, the important slices, the required sample size and the CI method are fixed in the contract. Uncertainty is handled with paired bootstrap for classification, per customer when customers repeat, and with time blocks for time series. Promotion is not done on point estimates alone. Insufficient samples, a missing class on one side and missing required evidence are `inconclusive`. Acceptance evaluation is one logical run per candidate and evaluation contract, at most two candidates per improvement request, and at most ten candidates in total on the same holdout. Re-creating a request or contract does not reset the query history. When this is used up, promotion is stopped until a person fixes an evaluation design with new independent data.

The numeric thresholds are fixed after the first baseline's **dev** measurement and before the acceptance set is opened. An absolute quality floor and operational checks are applied to the first baseline deployment, and from then on a comparison against the current version is also required. Even when the evidence of improvement is insufficient, the local training and evaluation demo can complete, but the candidate is not promoted.

A seed alone does not guarantee full reproduction. The metric tolerance on the same CPU with the same lock is decided, and MPS/CPU are compared as separate conditions. Bit-identical weights are distinguished from reproduction of performance and conclusions. [PyTorch reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html)

**Parameter search added in M7 (implemented, anomaly and forecast only)**: Optuna's objective function uses only the primary metric of the validation split inside the training data and does not touch the acceptance data. The search report (`factory tune report`) shows the dev value as "a value chosen by the search, and optimistic". The other four cases end with exit 64 and `case_not_supported`. There are no parallel trials and no pruner ([ADR-0069](../../dev/adr/0069-optuna-tuning.md)).
