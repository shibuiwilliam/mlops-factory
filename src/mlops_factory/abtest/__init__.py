"""A/B experiments: design and offline analysis (S06, docs/dev/adr/0049-ab-design-and-analysis.md).

- `plan`: the immutable experiment plan (`factory.abtest.plan/v1`) and the per-case designs;
- `assignment`: the stable hash assignment of subjects to arms;
- `stats`: required sample, Wald comparison, SRM;
- `store`: plans, runs, assignments, predictions, exposures, outcomes and analyses in the control database
  (migration 0009);
- `analysis` and `report`: the fixed-horizon ITT analysis and its report (`factory.abtest.report/v1`);
- `responder`: the simulated responder and replays (simulated, never real user effects);
- `online` (S09, docs/dev/adr/0053-online-ab.md): the experiment document, the binding of arms to releases,
  subjects, the router's assignment claims and the worker's check of them, exposure and outcome intake;
- `cli`: `factory abtest ...` (S09 adds `online-start`, `online-stop`, `online-status`).

Modules are imported explicitly; this package imports nothing heavy.
"""
