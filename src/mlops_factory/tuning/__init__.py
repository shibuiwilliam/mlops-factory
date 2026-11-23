"""Hyperparameter search (Optuna studies) under the experiment loop (M7, N01).

- `space`: the search space, built from `loops.experiment.scope.TUNABLES` (optionally narrowed inside it);
- `study`: `TuningStudy`, an Optuna study on a project-local SQLite as a working store (ask/tell, trial cap
  from the profile, typed `TrialRecord`s for the ledger);
- `objective`: `DevOnlyObjective`, the dev-only objective whose value is the evaluator's recomputation.

Plan: docs/dev/adr/0067-m7-plan.md, docs/dev/adr/0069-optuna-tuning.md. Trial execution (training) is N02.
"""
