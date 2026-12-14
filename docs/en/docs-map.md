<!-- translation-of: docs/README.md sha256:dc2f8e6926e8e3f71968c075d1bf2436e4a6dda838cf64c89ddec18b617591d3 -->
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
6. [Quick validation of tabular data (quick)](user/guides/quick-modeling.md): quickly look at the target variable of your own CSV as a dev evaluation. A sandbox separate from the 6 cases. The steps for Hugging Face datasets and encoders are in [Importing from Hugging Face](user/guides/huggingface.md).
   The steps from a goal-shaped request such as improving a KPI to options and a dev evaluation are in [Starting from a goal (discovery)](user/guides/discovery.md).
7. [Management console](user/guides/console.md): in addition to viewing state, read quick, MLflow records, evaluation reports, data and records, inference, and the timeline of runs.
8. [Operations runbook](user/runbooks/operations.md): start, stop, resume, rollback, human approval, kill switch, recovery. The other runbooks are in `docs/user/runbooks/`.
9. [Data Card](user/cards/data/): a summary of each case's data sources, split and EDA.
10. Agents other than Claude Code: [OpenAI Codex](user/guides/agents/codex.md) (T0 advisory only. The guard's behaviour is unverified), [OpenCode](user/guides/agents/opencode.md) (T0 advisory only. Not installed in this factory; its behaviour is unverified).
11. Adapters for where objects are stored and where jobs run (the default stays local; a person chooses): [S3-compatible ObjectStore](user/guides/plugins/s3-objectstore.md) (connection to real S3 or MinIO unverified), [remote ComputeRunner](user/guides/plugins/remote-runner.md) (running on a real cloud unverified), [container ComputeRunner](user/guides/plugins/container-runner.md) (no operation has been declared yet as allowed to run in a container; choosing it in the settings is refused).
12. Results and limitations (records for developers): [M7 results](../dev/report/m7-results.md), [record of the hands-on check](../dev/report/m7-usage-check.md), [verification report](../dev/report/verification-report.md) (M5), [ADR-0065](../dev/adr/0065-m5-results.md) (M5).

## Developers

The overall structure is in [ARCHITECTURE.md](ARCHITECTURE.md) (for developers: layers, direction of dependencies, state machines, ports, protected paths, extension points).

1. [DEVELOPMENT.md](DEVELOPMENT.md): the README for developers (the entry point). A task's `verify`→`done`, the layers of checks, parallel development, a map of code and materials.
2. [CLAUDE.md](../../CLAUDE.md): the development contract that is always followed (Claude Code reads it from the root).
3. [PLAN.md](../dev/PLAN.md): the index of plans. From the [task list](../dev/plan/status.md) (generated), the [M7 plan](../dev/plan/m7.md), the [M11 plan](../dev/plan/m11.md) (quick), the [M12 plan](../dev/plan/m12.md) (displaying records in the console), and the [M13 plan](../dev/plan/m13.md) (speed-up, ty) to the [M18 plan](../dev/plan/m18.md) (English editions) (including the redesign and multi-agent support). What was implemented and its limits are in the results documents of [M13 and M14](../dev/report/m14-results.md), [M15](../dev/report/m15-results.md), [M16](../dev/report/m16-results.md), [M17](../dev/report/m17-results.md) and [M18](../dev/report/m18-results.md); the canonical state is `tasks/`.
4. [Latest handoff](../dev/handoff/): state, open issues, next operations.
5. [ADR](../dev/adr/), [development runbook](../dev/runbooks/parallel-development.md), [research](../dev/research/README.md) (the grounds for the design; the research report is not public).

## Referenced by both

[docs/design/](design/01-purpose.md): the **canonical specification** of purpose, resources, structure, cases, contracts, evaluation, inference, harness, people, security, commands, drift detection, explainability, ports and plugins, and the agent interfaces.

[docs/en/](README.md): the English editions (README, the overall picture, the user guides, the specifications, the developers' entry points). The Japanese documents are canonical; where they differ, the Japanese is right.
