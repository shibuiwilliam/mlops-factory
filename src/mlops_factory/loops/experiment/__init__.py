"""The bounded inner experiment loop (L01, docs/dev/adr/0051-experiment-loop.md).

    observe -> hypothesis -> scope check -> budget reservation -> DVC trial -> dev comparison
            -> next hypothesis / freeze the candidate spec / stop

Modules
- `hypothesis`: the falsifiable hypothesis schema (`factory.experiment.hypothesis/v1`): observation,
  proposed change, change scope as concrete params, expected direction and minimum effect on the
  dev primary metric, refutation condition;
- `scope`: the machine map from each case's tunable params to its experiment contract's
  `allowed_changes`, and the check that refuses anything else (evaluation contract, protected
  paths, acceptance data, forbidden changes) before any trial;
- `store`: the loop's state as events of the control ledger (entity `experiment_loop`), folded,
  appended by compare-and-swap, and the project's one-loop lease;
- `workspace`: the trial workspace (a copy of the project's pipeline inputs) and one DVC trial;
- `devcompare`: the dev comparison recomputed from stored dev predictions with the G01 library;
- `proposers`: the deterministic proposer and the Claude proposer (H02 adapter);
- `searching`: a search loop (N02, `factory tune run`): the proposer names search ranges inside TUNABLES,
  an Optuna study (`mlops_factory.tuning`) picks the points, each point runs as a one-point hypothesis;
- `controller`: the state machine, stop rules, budget reservations and resume;
- `memory`: the searchable index of decisions, reasons, hypotheses and evidence runs;
- `cli`: the Typer app the main CLI mounts as `experiment`.
"""
