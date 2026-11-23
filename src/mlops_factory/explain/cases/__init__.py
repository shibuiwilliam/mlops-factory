"""Explanation units of the five M3 cases (E02, ADR-0044): fraud, forecast, recommendation, vision, nlp.

Each module is trusted-side code like `explain.anomaly`: it reads the dev split of the candidate's own
split manifest (digest-checked, `explain.data.split_file`), builds the dev requests with the trusted
request builders of the acceptance evaluator (`evaluation.builders`, G04), defines the units on the
request (`interfaces/cases.py`) so that every replacement keeps the request rules (H1–H3, F1–F3,
R1–R4, V1, N1), and never imports the agent-side `mlops_factory.cases`.

Global reports use one fixed unit list per case; local explanations of nlp and recommendation use
per-request units (words, baskets) that are returned to the caller only (`units.VariableUnits`).
"""
