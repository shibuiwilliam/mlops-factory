"""Explanations of frozen candidates: trusted-side, model-agnostic, through the Predictor (E01, ADR-0043).

Explanations are diagnostics. They describe how a frozen candidate's output responds when parts of a
request (explanation units) are replaced by reference values; they are not causal effects, not an
acceptance criterion and not a basis for actions about individuals (docs/design/13-explainability.md).

Modules
- `contracts`: `ExplanationReport` (`factory.explanation.report/v1`), `LocalExplanation`
  (`factory.explanation.local/v1`) and the fixed limitation texts;
- `units`: the `UnitSet` protocol (units defined on the request) and `FieldUnits`;
- `scoring`: budgeted, batched predictor calls (`Evaluator`, `CallBudget`) and the control predictors;
- `shapley`: exact Shapley (<= 6 units), seeded permutation-sampling Shapley, single-unit ablation;
- `importance`: permutation importance of the primary metric with bootstrap CIs, contribution summaries;
- `checks`: completeness, dummy, deletion test, model randomization, stability, sample adequacy;
- `data`, `specs`, `registry`, `anomaly`: the trusted inputs of a case and the anomaly units;
- `cases`: the units of fraud, forecast, recommendation, vision and nlp (E02, ADR-0044), with dev
  requests from the trusted request builders (`evaluation.builders`);
- `privacy`: k-anonymity of words in global outputs and the rules that keep raw data out of reports;
- `report`: global reports and local explanations; `store`: content-addressed storage and attachment;
- `source`: the explainer digest.

This package never imports `mlops_factory.cases` (the agent side); candidates are reached only through
`serving.loader.load_predictor`.
"""
