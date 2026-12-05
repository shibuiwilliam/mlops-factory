<!-- translation-of: docs/design/01-purpose.md sha256:9a5fd768ee4b8a5d060cec3329a97081a498af2dab6bca6b3508107e2155e0af -->
> English translation of [docs/design/01-purpose.md](../../design/01-purpose.md). The Japanese original is canonical; if they differ, the original is right.

# Purpose and definition of success

> Split out of CLAUDE.md §1 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

MLOps Factory is a factory that takes an improvement request as input and, with Claude Code iterating on code, ML pipelines and experiments, produces changes to an ML system that come with evidence able to explain whether they were adopted or rejected. Not only model accuracy, but also data provenance, the execution environment, evaluation, inference, operation and recovery are part of the deliverable. It turns the contracts, independent evaluation and three improvement loops of the [research report](../../dev/research/README.md) (not public) into a configuration that can be reproduced on a single Mac.

The hypothesis to be tested is: "By providing explicit contracts, an execution harness and finite improvement loops, ML development with Claude Code can be interrupted, resumed and verified without depending on the conversation." Keeping the status quo when no accuracy improvement can be confirmed, waiting for labels, and rejecting the hypothesis are also normal outcomes.

Completion requires all of the following.

- The six cases (anomaly detection, fraud detection, time-series forecasting, recommendation, image recognition, natural language processing) run on a common contract and case-specific adapters.
- For each case, EDA, pipeline, training, evaluation, experiment tracking, model registration, lineage, online and batch inference, inference records, feedback and human review can be run.
- A/B testing and Blue-Green Deployment actually run on the common deployment platform, and it can recover from failures. Compatibility with each case is also confirmed.
- The development, experiment, operation and factory-improvement loops have budgets and stop conditions, and can be resumed after the process ends.
- Re-running with the same input, and refusing tampering, leakage, double execution and missing evidence, are shown by automated checks and execution records.

It is not connected to production banking transactions, equipment control, medical decisions, or sanctions against individuals. Success in local replay is not to be read as proof of effectiveness in real business or of causal effects.
