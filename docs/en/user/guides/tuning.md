<!-- translation-of: docs/user/guides/tuning.md sha256:cf2b25a5eb8ebe375f340f84aeca40912c3ad2b71d1c34c94fabec89fb532645 -->
> English translation of [docs/user/guides/tuning.md](../../../user/guides/tuning.md). The Japanese original is canonical; if they differ, the original is right.

# Parameter search guide (Optuna. anomaly_demo and forecast_demo)

These are the steps to search for parameter values within ranges, in response to an improvement request. Search uses Optuna. **The search result is not a candidate.** Values chosen by search are optimistic in the dev evaluation. The effect is judged only by acceptance evaluation after a human has decided the thresholds.

The verification status is at [the end](#7-verification-status) (◎ a test or record ran it, ○ confirmed in the manual record (M7), △ described only).

## 1. What it can and cannot do

| Item | Contents |
|---|---|
| Target cases | **`anomaly_demo` and `forecast_demo` only**. Running it on other cases is refused with `case_not_supported` (exit 64) (◎ confirmed by a test) (for developers: `tests/integration/test_n02_tuning_loop.py`) |
| Range searched | Only the ranges allowed by each case's experiment contract (`contracts/cases/<case>/`). Values decided by humans (the alert rate cap, loss assumptions, `ham_fpr_cap` and so on), forbidden columns, the target, labels and IDs cannot be searched |
| Objective value | The primary metric on the dev validation split (the value recalculated by the evaluator). **The acceptance data (holdout) is not used** |
| Trial limit | Per improvement request, a limit per profile: `lite` 3, `standard` 8, `extended` 12. The limits are not changed for the sake of search |
| Stopping | When improvement has stalled 3 times, when the limit is reached, and on cancellation (kill switch). Stopping is decided by the existing controller. The exit code when stopped by the kill switch is 75 |
| Concurrency | One training at a time. Each trial runs as one pipeline (a Temporal workflow), and within it a per-workspace dev server is started and stopped |

## 2. Running

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

Template: "Run the equipment anomaly detection search with the deterministic proposer and a small trial limit. When it finishes, report whether it succeeded and whether the incumbent was kept or something was adopted."

```bash
uv run factory tune run anomaly_demo --request req-anomaly-tune-1
uv run factory tune run forecast_demo --request req-forecast-tune-1 --profile lite --trials-per-range 3
```

Main options (you can see all of them with `--help`):

| Option | Default | Meaning |
|---|---|---|
| `--request <id>` | Required | The improvement request's identifier. Re-running with the same id resumes from where it left off |
| `--profile` | `lite` | `lite` / `standard` / `extended`. Decides the trial limit |
| `--model` | The contract's comparison model | The model to search |
| `--proposer` | `deterministic` | `deterministic` (does not use Claude. No cost) or `claude` (uses the Claude CLI's hypotheses. Incurs cost) |
| `--hypotheses <json>` | None | A list of range hypotheses (JSON) passed to the deterministic proposer |
| `--max-trials <n>` | None | Lowers the trial limit of the improvement request (it cannot be raised) |
| `--trials-per-range` | 3 | The number of points drawn from one range. After that, the proposer is asked for the next |

`--proposer claude` calls the Claude CLI (default `claude`). The cost is an estimate, not the amount billed. It is not run in the normal checks (`make check`).

**Even if you stop a search partway, you can resume from where it left off with the same `--request`** (it continues from the control ledger).

If you only want to check that it works, you can make a short run with `--max-trials 1 --trials-per-range 1` (exit 0 on the fixture, about 29 seconds). However, with this setting the record shows 0 completed trials, so **the reproduction check (`--reproduce`) always ended with exit 2**. When you need the reproduction check, increase the trials (chapter 3).

Confirmation: ◎ a case not in scope (`tune run fraud_demo`) is refused with exit 64 (`test_n02_tuning_loop.py`). ○ `factory tune run anomaly_demo` was run on a fixture project (exit 0. Records C23 and C24). △ There is no record of running `factory tune run forecast_demo` with the CLI. △ Running `--proposer claude` (Claude was not called in M7).

## 3. Viewing the state and records

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

Template: "Read the state and the trial records of that search, and report the number of trials, the reason for stopping, and whether the dev values were labelled 'optimistic'. Do not write the search values on their own as an achievement."

```bash
uv run factory tune status --request req-anomaly-tune-1      # 最新の loop と study の DB の検査
uv run factory tune records --request req-anomaly-tune-1     # 型のある試行の記録（台帳から。study は作業用）
uv run factory tune report --request req-anomaly-tune-1      # 報告（JSON）：回数、採用の連鎖、dev の値、停止の理由、seed と digest、再現の方法
```

What to look at in the output of `tune report`:

- **The number of trials and the number of times acceptance (holdout) was used are shown separately.** Search does not use the holdout.
- **The dev values are labelled "a value chosen by search, and optimistic".** When you choose the best from many trials, the dev value looks better than it really is. Do not report the dev values on their own as an achievement.
- The reason for stopping (stalled improvement, limit, cancellation).

### The reproduction check

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

Template: "Run the reproduction check of the search and report the result and its meaning (match, mismatch, cannot reproduce). Do not write a mismatch or cannot-reproduce as a success."

```bash
uv run factory tune report --request req-anomaly-tune-1 --reproduce
```

It queries the recorded points again with a new study and checks whether the sequence matches (training is not re-run. The recorded dev values are used).

| Exit code | Meaning |
|---|---|
| 0 | Matched |
| 1 | Mismatch (differs from the record) |
| 2 | Cannot reproduce (the sequence could not be reproduced from the record. Example: it was run with a different seed, there are no completed trials) |

**Do not treat a mismatch or "cannot reproduce" as a success.**

**Conditions under which the reproduction check holds** (from the M7 hands-on record):

- There is **at least 1 trial that received a dev value and completed**. If there are 0 completed trials, there is nothing to reproduce, and it ends with exit 2 (○: `not_reproducible`, `no trial was told a value: there is nothing to reproduce from`). In the record of a run with `--max-trials 1`, there were 0 completed trials, so it always ended with exit 2 (○. C26).
- Even if all trials are `failed` (example: `evidence_insufficient`), there are no values, so it ends with exit 2 (○: all 3 trials failed on the fixture).
- The exit 0 (match) path was confirmed by tests that call the functions (N03 and Q05). The same seed matched (exit 0), and a different seed gave `not_reproducible` (exit 2). **In the hands-on record, the path that produces exit 0 with the CLI was not confirmed.** There is also no record of confirming a match with the user's CLI on trials with real data (△).

Confirmation: ◎ a match with the same seed (exit 0), `not_reproducible` with a different seed (exit 2), and a mismatch when the record is tampered with (exit 1) were confirmed by tests (19) and by Q05's measurement. ◎ `tune status` and `tune records` are run by tests through the CLI app (the loop summary and study check, the typed trial records). (For developers: `tests/integration/test_n03_tuning_evidence.py`, `tests/integration/test_n02_tuning_loop.py`)

## 4. Cautions when using search results

- **The search loop ends by freezing at most 1 candidate** (exit 0 = it froze one, or there was no improvement and it kept the incumbent. When there is no improvement it freezes nothing. It does not run acceptance evaluation). The frozen candidate has not been evaluated yet. Acceptance evaluation (`factory acceptance`) follows the rules of once per candidate, 2 candidates per request, and up to 10 candidates cumulatively for the same holdout.
- Do not try to change the acceptance pass/fail with search results. Thresholds are decided by humans.
- Search only covers the ranges allowed by the contract. Widening the ranges needs a new version of the contract and an independent check (a human decision).

## 5. Limits

- Only `anomaly_demo` and `forecast_demo` are covered. Search for other cases is not implemented.
- Parallel trials are not implemented (reproduction in parallel is not claimed).
- With the lite trial limit (3), the effect of search is limited. Whether to raise the limit is decided by a human.
- The dev values chosen by search are optimistic. The effect cannot be judged until the acceptance evaluation result is available.
- If the dev positives do not reach the contract's minimum count (50), the trial fails with `evidence_insufficient`. The M7 fixture had 11 dev positives, and all 3 trials failed (○). Behaviour on real data has not been confirmed (△).
- Reproduction means a match on the same machine in the same environment. It has not been confirmed on another machine or with other library versions.

## 6. Interruption, resumption and cancellation

- Even if you interrupt (Ctrl-C), the trials recorded in the control ledger remain. Running `tune run` with the same `--request` resumes from where it left off.
- An emergency stop (`uv run factory stop --reason "<理由>"`) stops the search's child processes and keeps the state. In this case the exit code is 75. To resume, after a human runs `uv run factory resume --reason "<理由>"` (needs an operator token), run `tune run` with the same `--request`.
- The state of the stopped trial is recorded in the control ledger (check it with `tune records`). Training is not retried automatically ([Temporal runbook](../runbooks/temporal.md)).

## 7. Verification status

Meaning of the marks: ◎ run, ○ recorded, △ described (the definitions are in the README's "verification status marks").

| Step | Mark | Basis |
|---|---|---|
| `tune run anomaly_demo` (deterministic proposer) | ○ | Run on a fixture project (exit 0. About 29 seconds and about 51 seconds. Records C23 and C24). Unverified on real data (△) |
| `tune run forecast_demo` (deterministic proposer) | △ | No record of running it with the CLI. `test_n02_tuning_loop.py` runs the same experiment loop (M7 evidence N02 pass) |
| Refusal of `tune run fraud_demo` and others (exit 64) | ○ | Run on the fixture; exit 64 with `case_not_supported` (record C27). `test_n02_tuning_loop.py` also confirms the same refusal (◎) |
| `tune report --reproduce` (match, mismatch, cannot reproduce) | ◎ | `test_n03_tuning_evidence.py`, Q05's measurement (exit 0, 1 and 2 confirmed by calling the functions. There is no hands-on record of exit 0 from the CLI) |
| `tune report --reproduce` (0 completed trials. `--max-trials 1`) → exit 2 | ○ | Run on the fixture (record C26). It always ends with exit 2 |
| `tune report` (the JSON report) | ○ | Run on the fixture (record C25). Confirmed that "a value chosen by search, and optimistic" is shown |
| `tune status`・`tune records` | ◎ | `test_n02_tuning_loop.py` (runs the CLI app) |
| Resuming `tune run` (the same `--request`) | △ | Described only (continuing from the control ledger). Not confirmed in the M7 record |
| `tune run --proposer claude` | △ | Described only (Claude was not called in M7. It incurs cost) |
