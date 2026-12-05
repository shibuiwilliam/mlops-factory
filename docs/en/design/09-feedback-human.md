<!-- translation-of: docs/design/09-feedback-human.md sha256:72c2ed49ca4e0f740c7b6ea6d400879bacd9f707fa142e423700bea5454a5a7b -->
> English translation of [docs/design/09-feedback-human.md](../../design/09-feedback-human.md). The Japanese original is canonical; if they differ, the original is right.

# Feedback, people and the boundaries of responsibility

> Split out of CLAUDE.md §10 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

The event time and the recorded time of inference, deployment and labels are kept separate. `available_at <= prediction_at` is the condition for using a feature. When the raw data has no arrival time, this is recorded as a replay assumption and not passed off as a measurement. A label that has not arrived is not a negative. Quality is evaluated only on cohorts that satisfy the maturity watermark and coverage.

Drift detection is the starting point of a diagnosis. For a quality failure the data is isolated, for a delay in input arrival it waits, and for insufficient labels it is sent to review. Automatic retraining or promotion is not done for drift alone. In human review, uncertain samples are kept separate from random audit samples that represent the population, and the sampling probability, reason for the judgement, holds and correction history are kept. Model predictions are not used as ground-truth labels as they are.

Even when one operator holds several roles, the roles of business/data owner, model operator, Factory administrator and reviewer are recorded in the events. People decide the purpose, loss assumptions, data rights, changes to criteria and the release permit for each candidate. The agent proceeds with investigation, development, checks, training and local verification within the permitted scope. Already approved operations are not asked about again each time.

On a local screen, the candidate, evaluation, known weaknesses and recovery target are confirmed, and a release permit bound to the target digest and with an expiry is issued. Expiry, a replaced candidate, a replaced contract, and a mismatch with the expected current version are refused. Emergency stops and recovery to a known safe release are permitted in advance and audited after execution. The Model Card of each model states, from the evidence, the use, the out-of-scope uses, the limits of synthetic data / public models, the evaluation counts, monitoring, recovery and the responsible person.
