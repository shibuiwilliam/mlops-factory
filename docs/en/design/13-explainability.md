<!-- translation-of: docs/design/13-explainability.md sha256:996f3378797a0afb66f0f65c4693ccfe21760faacd81a5cf551285b8c5606e43 -->
> English translation of [docs/design/13-explainability.md](../../design/13-explainability.md). The Japanese original is canonical; if they differ, the original is right.

# Explainability

> Added on 2026-11-15 (the user's instruction "Add Explainability to MLOps Factory", [ADR-0042](../../dev/adr/0042-explainability.md)). A summary is in CLAUDE.md §3.

## Purpose and position

An explanation is a diagnosis that lets people and the Factory check **what a frozen candidate depended on to produce its output**. Main uses:

- Finding suspected shortcuts and leakage (for example, depending only on the terminal history in fraud_demo, or only on the calendar in forecast_demo).
- Giving reviewers a clue when they make a needs-review judgement (F02).
- Reading it next to the evaluation report before a release permit (G03).
- Seeing changes in dependence when diagnosing drift (O03).

An explanation is none of the following.

- **It is not proof of causation.** An explanation describes the model's behaviour, not causes in the world. Results of local replay are not read as causal effects in real business (CLAUDE.md §1).
- **It is not grounds for pass/fail.** The decision of acceptance evaluation (G02) is made only from the metrics on saved predictions. An explanation looking good is not a reason for promotion.
- **It is not a reason for sanctions against individuals.** The `prohibited_uses` of fraud_demo (automatic refusal of transactions, sanctions against or reporting of individuals) do not change even with an explanation.

## Kinds of explanation

| Kind | Target | Method (model-agnostic, through the Predictor) | Storage |
|---|---|---|---|
| Global explanation | the frozen candidate and dev samples | permutation importance per explanation unit (drop in the primary metric, bootstrap CI) and the mean absolute value of local contributions | explanation report (`ExplanationReport`, content-addressed, attached to the candidate's lineage) |
| Local explanation | one request | ablation contribution of explanation units. For cases with few units, exact Shapley values relative to a reference point (all coalitions) | returned to the caller. The inference record holds only the method, digest and numbers within the limit |
| Counterfactual clue (optional) | one request | the change in output when a unit is replaced with its reference value (whether it crosses the threshold) | same as the local explanation |

Global explanation and permutation importance need the same list of units for every request. Therefore, cases whose units vary per request (recommendation_demo, nlp_demo) use fixed units globally and variable units locally (ADR-0044).

**Explanation units** are defined on the case's request ([interfaces/cases.py](../../../src/mlops_factory/interfaces/cases.py)). Names of internal features are not used. Reasons:

- For the same request, any model (baseline or comparison) can be explained with the same units.
- It does not depend on the code of the candidate's author.

| case | Explanation units | Replacement (reference value) |
|---|---|---|
| anomaly_demo | 6 inputs (`Type` and 5 numeric columns) | the dev median (the mode for `Type`) |
| fraud_demo | `amount`, customer history, terminal history, history labels, time-of-day band | the amount is the dev median. Histories are empty. Labels are null (unobserved) |
| forecast_demo | demand of the last 24 hours, the same time one week before, demand at other hours, weather history, the calendar of the target hour (other hours were added in E02, to explain lag 336 and the 168-hour average) | demand and weather are null (the model's behaviour on missing values is the reference). The calendar is set to a normal day of the same weekday (hr, mnth, weekday and yr are not changed, because a contradictory calendar is an input violation) |
| recommendation_demo | global: the latest basket, the 2nd–3rd, the 4th–10th, and earlier ones (fixed). Local: the baskets of the history (up to the latest 10) | that basket is removed (leave-one-basket-out). Change in rank and score of the recommended items. country keeps R4 with the remaining lines |
| vision_demo | patches of 4×4 pixels (49 of them) | 0 (background). Drop in the probability of the predicted class |
| nlp_demo | global: kinds of words (URL-like, currency, number-like, uppercase only, short words, others, fixed and not containing the words). Local: space-separated words (up to 64 words) | the word is removed. Change in `spam_score` |

## Faithfulness and sanity checks (conditions for treating an explanation as evidence)

Producing an explanation does not by itself show that it is correct. The explanation report includes the following check results, and an explanation that does not pass is shown as `unfaithful` or `inconclusive`.

| Check | Content | When it does not pass |
|---|---|---|
| Completeness | For exact Shapley, the sum of contributions equals `f(x) − f(基準)` (within tolerance) | Stop as an implementation error |
| Dummy | The contribution of a unit that does not affect the output is 0. For a Predictor whose output does not depend on the input, all units are 0 | Stop as an implementation error |
| Deletion check | The change in output when units are replaced in order of largest contribution is larger than for a random order (mean over dev samples, paired bootstrap CI) | `unfaithful` |
| Sanity (model randomisation) | For a control Predictor with randomised output, the explanation breaks down (low rank correlation) | `unfaithful` |
| Stability | The same request and the same seed give the same explanation (deterministic). The difference of sampled Shapley with a different seed is within the limit | `inconclusive` |
| Samples | The number of samples or positives is below the evaluation contract's `min_samples` | `inconclusive` |

A suspected shortcut (such as one unit taking most of the global importance) is put in the report as **a warning to people**. It is not made an automatic pass/fail.

## Trust boundary and security

- **The explainer is trusted-side code** (`src/mlops_factory/explain/`).
  - It computes with the candidate's Predictor (frozen bundle) and dev requests built by the trusted-side request builder (G04).
  - The code of the candidate's author (the agent-side case package) is not imported except for calling the Predictor.
  - The explainer's digest is recorded in the explanation report. Changing the explainer makes a new version. Existing explanation reports are not rewritten.
  - Adding `explain/` to the protected paths of the development loop needs a new version of the autonomy contract (a factory_admin decision, undecided). Until then, the fact that it is not covered by the checks of the hook and the controller is recorded as a limit.
- **Raw data is not put into stored outputs.**
  - Explanation reports and inference records do not contain raw SMS text, words, images or customer histories.
  - Local explanations of nlp_demo words and vision_demo patches are returned only to the caller who requested them. The record keeps only the word positions, scores and digests.
  - In the nlp_demo global explanation, only words that satisfy k-anonymity (words that appear in duplicate groups of at least k=20; numbers are masked) are output.
- **Computation limits**:
  - The number of Predictor calls per local explanation is limited. Exact Shapley is used only when there are 6 units or fewer (64 coalitions); above that, permutation sampling (fixed seed) is used.
  - Online explanations have limits on count and time, and are explicitly refused when the limit is exceeded (not silently omitted).
  - Sample sizes for the global explanation per profile: lite 200 rows, standard 1,000 rows, extended 5,000 rows.
- **Explanations are not treated as instructions**: the text and words of an explanation do not become instructions to Claude (they are data).

## Output contract

Main fields of an `ExplanationReport` (canonical JSON, `factory.explanation.report/v1`):

- Target
  - the candidate digest, case, model id
  - the explainer digest, method and version
  - the digest of the definitions of the explanation units and reference values
  - the digest of the dev split manifest, the digest of the sample row ids, seed, profile
- Results
  - the global importance per unit (value and CI) and a summary of local contributions (mean absolute value, sign proportions)
  - check results (completeness, dummy, deletion check, sanity, stability, samples)
  - state (`faithful` / `unfaithful` / `inconclusive`) and reasons
  - warnings of suspected shortcuts, statements of limits (not causal, and so on)

Main fields of a local explanation (`factory.explanation.local/v1`):

- candidate digest, method, reference values
- contribution per unit
- the predicted value and the predicted value at the reference
- number of calls
- whether it was truncated

## Display and use

- **model card** (R02): has an explanation section. "Explanation on dev samples, not causal, state and check results" — all numbers come from the explanation report. If there is no explanation report, it says "not computed" and does not fill it in.
- **Review screens** (G03, F02): the release permit screen shows a summary of the global explanation, its state, and suspected shortcuts. When reviewing transactions, images or texts that need review, a local explanation is computed on the spot and displayed, and not saved.
- **CLI**:
  - `factory explain report --candidate <digest>`: creates the global explanation report and attaches it to the candidate.
  - `factory explain local --candidate <digest> --input <file>`: local explanation.
- **Online**: `POST /v1/explain`. Explains the same frozen candidate with the same input checks and limits as inference. Following the same rules as inference records, the payload is not duplicated.

## Tasks and verification

| task | Content |
|---|---|
| E01 | The explanation contract and common library (Shapley, ablation, permutation importance, deletion check, sanity check, bootstrap CI), the explanation units of anomaly_demo, storing explanation reports |
| E02 | Explanation units of five cases (fraud_demo, forecast_demo, recommendation_demo, vision_demo, nlp_demo) and the privacy rules |
| E03 | Attaching explanation reports to candidates, the model card section, display on the release permit screen, CLI |
| E04 | Online explanation (`/v1/explain`, limits, records) |

Verification checks correctness with synthetic control Predictors (with known contributions). Explanations on real data are not used as evidence of performance or causation.
