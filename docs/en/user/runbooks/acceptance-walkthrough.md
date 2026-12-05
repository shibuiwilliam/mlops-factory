<!-- translation-of: docs/user/runbooks/acceptance-walkthrough.md sha256:e25f68ac2be64e464d03175886baf9e31b6aa133278825d02258773cb94abf9f -->
> English translation of [docs/user/runbooks/acceptance-walkthrough.md](../../../user/runbooks/acceptance-walkthrough.md). The Japanese original is canonical; if they differ, the original is right.

# Acceptance evaluation procedure (done by a human)

This is the procedure for evaluating a frozen candidate with the thresholds and loss assumptions a human decided, reading the result, and recording the decision. **The acceptance evaluation is run by a human.** Claude Code does not run it.

> [!IMPORTANT]
> Passing the acceptance evaluation is **not a deployment permit.** Deployment requires a human to read the evaluation report and then issue a permit. If performance does not improve or the result is `inconclusive`, no permit is issued, and keeping the status quo is the normal result.

## 1. What to check before you start

- **A human has decided the thresholds.** If the thresholds in the evaluation contract (`contracts/cases/<case>/evaluation.yaml`) are not decided, the verdict is `inconclusive` (`threshold_pending`). Deciding the thresholds is a human's job. Do not move the thresholds after seeing the result.
- **A human has decided the loss assumptions.** If the business contract (`loss_assumptions` in `contracts/cases/<case>/business.yaml`) stays unknown, the contract treats it as an item that blocks the release approval (`approve_release`).
- **The candidate is frozen with the current code.** A candidate is evaluated with the state of the code at the time it was frozen. If the code is changed after freezing, the evaluation is refused with `candidate_code_changed` (§2).
- **There is room in the number of attempts.** Check the limits below (§4).

## 2. About the M5 candidates

The candidates frozen in M5 are pinned to the code of M5. In M7 that code was changed. Therefore, if an M5 candidate is put through the acceptance evaluation as it is, it is expected to be refused with `candidate_code_changed` (△: according to the description of the code. No acceptance evaluation was run in M7).

A human chooses one of the following.

- **Re-pin**: freeze a new candidate with the current code and evaluate it. It is treated as a new candidate, so about 8 slots remain in the holdout of each case (M5 used 2 per case. The limit is 10).
- **Restore**: go back to the code of M5 and evaluate with the existing candidate.

Which one to choose is a human's judgement. Do not change the evaluation criteria so that a candidate passes.

## 3. Procedure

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
