"""Goal-driven discovery: organise the goal of a request and look at a table without a target (ADR-0088, A08).

`factory discover init` records the goal (KPI, direction, decision, population, levers, data) as
`goal.json`: every field is `confirmed` (the user's own words) or `unknown`, and an unknown field is never
filled in. `factory discover profile` reads a CSV, TSV or Parquet table WITHOUT a target column and writes
`profile.json`: per column the type, missing rate, cardinality, role candidates and cautions (leakage-like
and personal-data-like), aggregates only. No data value is printed or stored: no top value, no example, no
minimum or maximum of a number; the one value-derived item is the day-precision time range of a time
column that is neither id-like nor personal-data-like.

It is a dev-only sandbox beside `quick`: no acceptance evaluation, holdout, permit, deployment or Registry
is involved, and the ledger gets audit events only (entity `discovery`). Nothing here states that a KPI
improves.

- `errors`, `ids`: reason codes and the locations of one discovery
- `goal`: the goal document and its validation
- `profile`: the target-free profile of a table
- `store`: files and audit events
- `wording`, `options`: the options of a discovery (`discover propose`) and the check against asserting
  that the KPI will improve
- `gate`: the person's decision (`discover decide`) and `require_decision`, the gate of the later stages
- `project`, `evaluate`, `report`: the project of a decided option (`scaffold`), its dev evaluation and the
  report; templates `tabular` (quick pipeline) and `ranking` (`ranking`, `ranking_core`: a time split,
  popularity against item cosine and SVD, Recall@10, NDCG@10 and coverage by the repository's metric library)
- `cli`: `factory discover init|profile|propose|decide|scaffold|evaluate|report`

Decision record: docs/dev/adr/0088-goal-driven-discovery.md.
"""
