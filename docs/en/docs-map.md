<!-- translation-of: docs/README.md sha256:e3f9f6a041a655c4847b3bc3f7e9a4adbfb996fe2f529f108aa8c22e46cb565c -->
> English translation of [docs/README.md](../README.md). The Japanese original is canonical; if they differ, the original is right.

# Guide to docs/: users and developers

This factory's documents are divided between **users** and **developers** (the people and Claude Code who develop and verify the factory itself) ([ADR-0066](../dev/adr/0066-separate-dev-and-user-materials.md)). The classification of all files is in [materials.md](../dev/materials.md).

**The main entry point is Claude Code.** Users start `claude` in the project and ask for machine learning work in natural language (the steps are in [First use](user/guides/getting-started.md)). The CLI (`make` and `uv run factory …`) is an auxiliary entry point.

## Users

To read from the overall picture, see [MLOPS_FACTORY.md](MLOPS_FACTORY.md) (the flow of machine learning development, what is done automatically and what people decide, the evidence at each stage, what cannot be done).

1. [README](../../README.en.md): what it can do, how to run it, verification marks. What cannot be done and what has not been verified is in chapter 6 of the [overall picture](MLOPS_FACTORY.md).
2. [First use](user/guides/getting-started.md): what you need, terms, the steps for the first 30 minutes, common errors.
3. [Running the samples](user/guides/samples.md): small checks of the 6 cases, the wait in `make demo`, how to read results, an end-to-end example.
4. [Per-case guides](user/guides/cases/README.md): building, training, evaluating, running, stopping and deleting for the 6 cases (used with Claude Code).
5. [Advanced](user/guides/advanced.md): tuning, experiment loop, batch inference, asynchronous inference, management console.
6. [Quick validation of tabular data (quick)](user/guides/quick-modeling.md): quickly look at the target variable of your own CSV as a dev evaluation. A sandbox separate from the 6 cases.
7. [Management console](user/guides/console.md): in addition to viewing state, read quick, MLflow records, evaluation reports, data and records, inference, and the timeline of runs.
8. [Operations runbook](user/runbooks/operations.md): start, stop, resume, rollback, human approval, kill switch, recovery. The other runbooks are in `docs/user/runbooks/`.
9. [Data Card](user/cards/data/): a summary of each case's data sources, split and EDA.
10. Results and limitations (records for developers): [M7 results](../dev/report/m7-results.md), [record of the hands-on check](../dev/report/m7-usage-check.md), [verification report](../dev/report/verification-report.md) (M5), [ADR-0065](../dev/adr/0065-m5-results.md) (M5).

## Developers

The overall structure is in [ARCHITECTURE.md](ARCHITECTURE.md) (for developers: layers, direction of dependencies, state machines, ports, protected paths, extension points).

1. [DEVELOPMENT.md](DEVELOPMENT.md): the README for developers (the entry point). A task's `verify`→`done`, the layers of checks, parallel development, a map of code and materials.
2. [CLAUDE.md](../../CLAUDE.md): the development contract that is always followed (Claude Code reads it from the root).
3. [PLAN.md](../dev/PLAN.md): the index of plans. From the [task list](../dev/plan/status.md) (generated), the [M7 plan](../dev/plan/m7.md), the [M11 plan](../dev/plan/m11.md) (quick), the [M12 plan](../dev/plan/m12.md) (displaying records in the console), and the [M13 plan](../dev/plan/m13.md) (speed-up, ty) to the [M18 plan](../dev/plan/m18.md) (English editions) (including the redesign and multi-agent support; not implemented).
4. [Latest handoff](../dev/handoff/): state, open issues, next operations.
5. [ADR](../dev/adr/), [development runbook](../dev/runbooks/parallel-development.md), [research](../dev/research/README.md) (the grounds for the design; the research report is not public).

## Referenced by both

[docs/design/](design/01-purpose.md): the **canonical specification** of purpose, resources, structure, cases, contracts, evaluation, inference, harness, people, security, commands, drift detection and explainability.
