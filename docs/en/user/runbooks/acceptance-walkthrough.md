<!-- translation-of: docs/user/runbooks/acceptance-walkthrough.md sha256:5f310c6260dc23f76afb018226ce4453ae9689364964cd7a6e7ab90e0b381f5d -->
> English translation of [docs/user/runbooks/acceptance-walkthrough.md](../../../user/runbooks/acceptance-walkthrough.md). The Japanese original is canonical; if they differ, the original is right.

# Acceptance evaluation procedure (done by a human)

This is the procedure for evaluating a frozen candidate with the thresholds and loss assumptions a human decided, reading the result, and recording the decision. **The acceptance evaluation is run by a human.** Claude Code does not run it.

> [!IMPORTANT]
> Passing the acceptance evaluation is **not a deployment permit.** Deployment requires a human to read the evaluation report and then issue a permit. If performance does not improve or the result is `inconclusive`, no permit is issued, and keeping the status quo is the normal result.

## 1. What to check before you start

- **A human has decided the thresholds.** If the thresholds in the evaluation contract (`contracts/cases/<case>/evaluation.yaml`) are not decided, the verdict is `inconclusive` (`threshold_pending`). Deciding the thresholds is a human's job. Do not move the thresholds after seeing the result.
- **A human has decided the loss assumptions.** If the business contract (`loss_assumptions` in `contracts/cases/<case>/business.yaml`) stays unknown, the contract treats it as an item that blocks the release approval (`approve_release`).
- **The candidate is frozen with the current code.** A candidate is evaluated with the state of the code at the time it was frozen. If the code is changed after freezing, the evaluation is refused with `candidate_code_changed` (§2).
- **The holdout is pinned to the current evaluator.** In M17 the version of the evaluator was raised (version 2). For a holdout pinned to an evaluator of the earlier version (version 1), the acceptance evaluation is refused with `evaluator_changed` (the detail says that a re-pin is required). In an environment where acceptance evaluations were run in M5, those holdouts are pinned to version 1. Before the next acceptance evaluation, a human re-pins the holdout to the current evaluator (§3).
- **There is room in the number of attempts.** Check the limits below (§4).

## 2. About the M5 candidates

The candidates frozen in M5 are pinned to the code of M5. In M7 that code was changed. Therefore, if an M5 candidate is put through the acceptance evaluation as it is, it is expected to be refused with `candidate_code_changed` (△: according to the description of the code. No acceptance evaluation was run in M7).

A human chooses one of the following.

- **Re-pin**: freeze a new candidate with the current code and evaluate it. It is treated as a new candidate, so about 8 slots remain in the holdout of each case (M5 used 2 per case. The limit is 10).
- **Restore**: go back to the code of M5 and evaluate with the existing candidate.

Which one to choose is a human's judgement. Do not change the evaluation criteria so that a candidate passes. Even when Re-pin is chosen, if the holdout is pinned to the evaluator of version 1, the holdout must be re-pinned first (§3).

## 3. Procedure

**First: re-pin the holdout to the evaluator (a human does this).** When the acceptance evaluation is refused with `evaluator_changed` and the detail says that a re-pin is required, that holdout is pinned to an evaluator of an earlier version. The re-pin is done by a human whom the approval policy allows to change the evaluator (`change_evaluator`) (evaluation_owner). Claude Code (the agent role) is not allowed to. The human first confirms the current evaluator's metrics with the independent recheck, and then re-pins. There is no `factory` command for the re-pin (for developers: `repin_evaluator` in `src/mlops_factory/evaluation/acceptance.py`; the independent recheck is `src/mlops_factory/evaluation/recheck.py`). The evaluator and the evaluation reports from before the re-pin remain without being rewritten. No re-pin was done in M17. Whether to re-pin is a human decision.

### 3.1 Freeze the candidates

Freeze **both** the baseline (the current model) and the candidate you want to compare.

```bash
uv run factory candidate freeze --case <case> --model <model> --request-id req-<case>-1 --reservation-id res-<case>-1
```

Note down the `candidate` (`sha256:...`) in the output. The same content gives the same digest (△: re-pinning has not been confirmed on the real machine. The checks of the mechanism are in the repository's tests). For details see ② of the [per-case guides](../guides/cases/README.md).

### 3.2 Run the acceptance evaluation (a human runs it)

```bash
# 基準を（baseline なしで）
uv run factory acceptance --case <case> --candidate <基準のdigest> --request-id req-<case>-1
# 比較候補を、基準を指定して
uv run factory acceptance --case <case> --candidate <候補のdigest> --request-id req-<case>-1 --baseline <基準のdigest>
```

- A human operator token (role `model_operator` or `evaluation_owner`) is required. When run, it asks for input (it can also be passed with `FACTORY_OPERATOR_TOKEN`. Do not write it in the arguments). The record keeps the id of the authenticated human. `--actor` can be omitted (if you give it, it must match the authenticated id). `make acceptance` authenticates in the same way. It is refused inside an agent's session.
- The output is JSON and contains only `verdict` (`pass`, `fail`, `inconclusive`), the reason codes (`reason_codes`) and aggregate metrics. No rows or labels are output.
- The full report is stored in `.factory/reports/evaluation/reports/`.

(○: according to the M5 record, the acceptance evaluation was run for the 6 cases. All were `inconclusive`. No acceptance evaluation was run in M7.) (For developers: [M5 results](../../../dev/adr/0065-m5-results.md))

### 3.3 Read the result

| verdict | Meaning | What to do next |
|---|---|---|
| `pass` | Met the defined criteria | Read the evaluation report and the Model Card (§3.4). It is not a deployment permit |
| `fail` | Did not meet the criteria | Keep the status quo. Read the reason codes |
| `inconclusive` | Not enough grounds for a verdict (threshold undecided, too few samples, and so on) | Keeping the status quo is the normal result. Even when fixing the reason, do not change the threshold to make it pass |

### 3.4 Read the evaluation report and the Model Card

```bash
uv run factory report cards --case <case> --candidate <候補のdigest> --out <自分の出力先>
```

Always specify `--out`. The default output location is the place of the development records. Read the "adoption and current state" section of the Model Card, and decide together with the metrics, confidence intervals and verdict reasons of the evaluation report.

### 3.5 A human issues the permit

Even if it passes, deployment needs a human to issue a permit. For the procedure see the [operations runbook](operations.md#human-approval), and for handling the operator token see 4.5 of the [per-case guides](../guides/cases/README.md).

## 4. Limits on the number of attempts

| Scope | Limit |
|---|---|
| One candidate | One acceptance evaluation |
| One improvement request | Up to 2 candidates |
| The same holdout | Up to 10 candidates in total |

When a limit is reached, no further evaluation is possible. Do not run it again and again just because the result is not what you hoped for.

## 5. Acceptance data

The acceptance data (holdout) is read only by the evaluator. It is not shown to Claude Code or on any screen. The only things that come out of the evaluation are the aggregate metrics and the verdict.

## More details

- Design decisions on the acceptance evaluation: [ADR-0064](../../../dev/adr/0064-final-acceptance-tooling.md) (for developers)
- M5 results: [ADR-0065](../../../dev/adr/0065-m5-results.md) (for developers)
- M7 results and how the M5 candidates are handled: [M7 results](../../../dev/report/m7-results.md) (for developers)
- Version 2 of the evaluator and the re-pin of the holdout: [M17 results](../../../dev/report/m17-results.md) (for developers)
