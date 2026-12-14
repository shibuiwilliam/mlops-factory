<!-- translation-of: docs/user/guides/quick-modeling.md sha256:0ee00841814368ccc575950c073f4fb5228de2a67f10dcd5a90cbbc36fdb3898 -->
> English translation of [docs/user/guides/quick-modeling.md](../../../user/guides/quick-modeling.md). The Japanese original is canonical; if they differ, the original is right.

# Guide to quick verification of tabular data (quick modeling)

On a CSV, TSV or Parquet table you have, quickly check **how far the target looks predictable**, following a fixed procedure. It does everything at once — understanding the data, splitting, features, baselines, search, the final evaluation, recording and the report — and keeps the result as a **dev evaluation**.

**The main entry point is Claude Code.** Start `claude` in the project and make requests in natural language ([chapter 2](#2-asking-claude-code)). The `uv run factory quick …` CLI is the **auxiliary entry point** ([chapter 3](#3-using-the-cli-directly-auxiliary)).

This feature is **a sandbox separate** from the 6-case mechanism. It is not connected to acceptance evaluation, the holdout, permits, deployment or the Registry. The result is "a dev description of this one sample", and it does not show a verdict that it passes or may be deployed, causality, or effectiveness on real data.

The verification status is at [the end](#9-verification-status).

## 1. What it can and cannot do

| Item | Contents |
|---|---|
| Input tables | CSV (a header row is required), TSV, Parquet. Regular files only. Symlinks and files under `.factory` are refused |
| Task | Binary classification, multiclass classification (50 classes or fewer), regression. If `--task` is omitted, it is decided from the distribution of the target |
| Comparison | Simple untuned models (`dummy` and `linear`) and the model chosen by search are compared on the same test |
| Position | Dev evaluation only. Not connected to acceptance evaluation, permits, deployment or the Registry |
| Meaning of the result | A description of this sample. Values chosen by search are optimistic. The test is used only once |
| What it creates | A per-run work location, a report, an MLflow experiment, and audit events in the control ledger ([chapter 6](#6-where-results-go-and-resuming)) |

The input limits are the following guidelines per profile. The default is `lite`.

| profile | File | Rows | Columns |
|---|---|---|---|
| `lite` | 100 MiB | 500,000 | 300 |
| `standard` | 500 MiB | 2,000,000 | 500 |
| `extended` | 1 GiB | 5,000,000 | 1,000 |

- At least 50 rows are required. Fewer than 50 rows is refused (exit 1). Fewer than 200 rows gives a warning and continues, but the verdict tends to be unstable ([chapter 7](#7-reading-the-report)).
- It is refused (exit 1) when it exceeds the limits, when the estimated memory exceeds the profile's guideline, or when it exceeds the storage limit.

## 2. Asking Claude Code

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

> Template: "Take (the column to predict) of (the path of my CSV) as the target and run a quick validation of tabular data (quick modeling). Report whether the run succeeded to the end, the verdicts against the baselines, and the test value, which is used only once at the end. Do not put values of data rows or columns into the conversation."
> Template: "For the run whose identifier I will tell you, report whether it succeeded or failed to the end and the exit code, then read its summary and report the primary metric, the verdict and the location of the report. Add that the conclusion is a description within the dev sample."
> Template: "Resume the stopped run (the run identifier) from where it stopped, and report whether it succeeded and its current state. Do not start over from the beginning."
> Template: "List the recent runs, newest first, and report the state and primary metric of each."
> Template: "Do not use this result for acceptance evaluation. Do not use it for deployment decisions either. Report it, stating clearly that it is a dev evaluation."

- It is a human who decides acceptance evaluation or deployment from the result. Claude Code does not do it on your behalf (chapter 2 of [the overview](../../MLOPS_FACTORY.md)).
- **Do not put data rows into the conversation.** Claude Code reading a CSV outside `.factory` is not technically prevented (the hooks only stop reads under `.factory` (except the allowed locations) and secret files). In requests, handle only column names and summaries, and do not paste row values.

## 3. Using the CLI directly (auxiliary)

These are the same tools that Claude Code runs behind the scenes. People who do not use Claude Code, and automation, can use them directly.

**Permissions when you leave it to Claude Code (auxiliary)**

- For Claude Code to run `factory quick …`, permission is needed. The permission is set by a human (for developers: `permissions.allow` in `.claude/settings.json`). The permissions currently set are only for commands starting with `uv run factory quick run`・`list`・`show`・`report`. Commands in a form not covered by this permission are not automatically allowed by the settings.
- When an argument is exactly one of the single words `start`, `done`, `verify`, `release` or `sweep` (for example `--target done`), the hooks of Claude Code's subagents and loops refuse it. Column names that merely contain one as part of a word, such as `start_date`, are not affected. This does not happen in interactive Claude Code.

```bash
uv run factory quick run --data <CSV または Parquet のパス> --target <目的変数の列>
uv run factory quick run --data <パス> --target <列> --task regression --metric mae --trials 40 --minutes 20
uv run factory quick run --resume <run id>
uv run factory quick list --limit 10
uv run factory quick show <run id>
uv run factory quick report <run id>
```

The options of `run` are as shown by `uv run factory quick run --help`.

| Option | Default | Meaning |
|---|---|---|
| `--data` | None (required except with `--resume`) | A CSV, TSV or Parquet file (not under `.factory`) |
| `--target` | None (required except with `--resume`) | The column to predict |
| `--task` | `auto` | One of `auto`, `classification`, `regression` |
| `--time-column` | None | A column to split in time order (cannot be used together with `--group-column`) |
| `--group-column` | None | A column that puts the same group into the same split |
| `--exclude` | None | Columns not to use. Can be given repeatedly |
| `--metric` | The primary metric for the task (table below) | The primary metric. Only metrics allowed for that task are accepted |
| `--trials` | 20 | The total number of search trials (1–200) |
| `--minutes` | 10 | A guideline for the time of the whole run. 1 or more, and no more than the per-profile limit. Only the search is cut off by time ([chapter 5](#5-flow-of-a-run-10-steps)) |
| `--seed` | 42 | The seed for splitting, search, resampling and permutation |
| `--profile` | `lite` | `lite`, `standard`, `extended` (decides the resource limits) |
| `--resume` | None | Continues a stopped run. Cannot be combined with other options |
| `--asset` | None | Uses an already imported Hugging Face dataset as the input (exclusive with `--data`). Never fetches |
| `--text-column` | None | Embeds a text column with a fixed encoder into features (given together with `--encoder`) |
| `--encoder` | None | A fetched encoder (`hf:<id>`) of the allow-list. The plugin must be approved (a person does that) |

The steps for importing and using a Hugging Face dataset and encoder are in [Importing from Hugging Face](huggingface.md) (a person registers the allow-list entries and approves the plugin).

The metrics per task are as follows.

| Task | Default primary metric | Selectable metrics | Direction |
|---|---|---|---|
| Binary classification | `average_precision` | `average_precision`・`roc_auc`・`f1`・`log_loss`・`accuracy` | `log_loss`: smaller is better. The others: larger is better (`f1` uses threshold 0.5) |
| Multiclass classification | `macro_f1` | `macro_f1`・`accuracy`・`log_loss` | `log_loss`: smaller is better. The others: larger is better |
| Regression | `mae` | `mae`・`rmse`・`r2` | `mae` and `rmse`: smaller is better. `r2`: larger is better |

- When `--task` is given explicitly, only metrics allowed for that task are accepted. When `--task` is omitted, only metrics that belong to no task are refused (exit 64).
- If after the task is decided the metric turns out not to fit the task, the run remains with state `failed` (reason `metric_not_allowed`, exit 1).
- Specifying `--time-column` and `--group-column` together is refused with exit 64.

The roles of `list`, `show` and `report` are as follows.

- `list`: outputs the list of runs, newest first. The default of `--limit` is 20.
- `show <run id>`: outputs the summary of one run. It only reads and writes nothing.
- `report <run id>`: rebuilds the report from the saved results. However many times it is rebuilt, the result is the same. It does not run at the same time as processing of the same run id; when it cannot take the lock, it exits with 73.

## 4. Output and exit codes

`run`, `show` and `report` output one line of JSON to standard output. The keys are sorted, and undefined values are `null`. On failure or stop, only one line with the reason code is written to standard error.

| Key | Contents |
|---|---|
| `run_id` | The run id ([chapter 6](#6-where-results-go-and-resuming)) |
| `run_created` | Whether the run location was created. `false` when refused before starting |
| `state` | One of `succeeded`, `failed`, `stopped`. When a running run is pointed to by `show`, `report` or `--resume`, `running` also appears |
| `task` | One of `binary`, `multiclass`, `regression` |
| `primary_metric` | The name of the primary metric |
| `test_value` | The final model's primary metric on the test |
| `dummy_value`・`linear_value` | The baselines' primary metric on the test (both are test values) |
| `best_family` | The model family chosen (example: `hgb`, `logistic`, `ridge`, `lightgbm`, `xgboost`, `torch_mlp`. `linear_baseline` when search has no completed trial) |
| `verdict_vs_dummy`・`verdict_vs_linear` | The verdicts of the comparison with the baselines (the terms in [chapter 7](#7-reading-the-report)) |
| `report`・`summary` | The locations of the report and `summary.json` (paths relative to the project). `null` when they do not exist yet |
| `steps` | The states of the 10 steps. In the form `[{"step": 名前, "state": "pending" または "done" または "failed"}]` |
| `warnings` | The number of warnings |
| `exit_code`・`reason` | The exit code, and the reason code for failure or stop (`null` on success) |

`list` returns `runs` (the list), `count`, `limit` and `exit_code`. Each row of the list is the run id, state, task, primary metric, creation time and reason. A run whose manifest cannot be read is listed with state `unreadable` and reason `run_corrupt`.

The output does not contain data values, rows, column values or the data's path. An unexpected exception is shown without its message, only with reason `internal_error` and the JSON key `exception` (the class name).

The exit codes are as follows.

| Exit code | Meaning | Example reason codes |
|---|---|---|
| 0 | Success. When `--resume` is given a run that has already succeeded, the saved result is returned | None |
| 1 | Input refused, or the run failed (`reason` is shown) | `path_refused`・`header_missing`・`too_few_rows`・`encoding_unreadable`・`unreadable_file`・`datetime_unparsed`・`split_too_small`・`class_too_small`・`group_split_unbalanced`・`split_invariant_violated`・`too_many_classes`・`single_class`・`too_large_for_profile`・`storage_cap_reached`・`no_model`・`test_already_used`・`run_corrupt`・`code_changed`・`not_resumable`・`kill_switch_unknown`・`internal_error`・`not_ready` (when `report` is run before the final evaluation) |
| 3 | Run outside the project | `outside_project` |
| 64 | Usage error (a required option missing, out of range, a column that does not exist, a combination, a run that does not exist) | `column_not_found`・`metric_not_allowed`・`time_group_conflict`・`resume_with_args`・`run_not_found`・`invalid_argument` |
| 73 | The training lock cannot be taken (another training is running). The run location is not created | `lease_busy` |
| 75 | Stopped by the kill switch (state `stopped`). Can be continued with `--resume` | `kill_switch_set` |

## 5. Flow of a run (10 steps)

The figure below shows the 10 steps of one run and the points where it stops (the kill switch and the training lock).

```mermaid
flowchart TD
    pre{"引数・パス・ヘッダの検査の後、kill switch と学習の排他"}
    pre -->|"止まっている（75）"| st75["stopped（実行の場所は作らない）"]
    pre -->|"別の学習が実行中（73）"| ex73["拒否（実行の場所は作らない）"]
    pre -->|"取れた"| s1["1 intake 取り込みの安全"]
    s1 --> s2["2 profile 列の理解（目的変数に依らない）"]
    s2 --> s3["3 split 分割"]
    s3 --> s4["4 screen 目的変数との関係（train だけ）"]
    s4 --> s5["5 features 特徴量（train で決める）"]
    s5 --> s6["6 baseline dummy と linear"]
    s6 --> s7["7 tune 探索（valid で選ぶ）"]
    s7 --> ks{"各 trial の前後で kill switch"}
    ks -->|"立っている（75）"| st75b["stopped（--resume で続けられる）"]
    ks -->|"立っていない"| s8["8 final test は 1 回だけ"]
    s8 --> s9["9 record MLflow と台帳"]
    s9 --> s10["10 report 集計だけ"]
    s10 --> ok["succeeded（終了 0）"]
```

| Order | Step | Contents (only aggregates are saved) |
|---|---|---|
| 1 | `intake` | Safety checks on the input (regular file, extension, outside `.factory`, limits, minimum number of rows). Saves to a copy after taking in only the columns that are used |
| 2 | `profile` | Drops rows with a missing target, decides the task, and removes columns that are not used (ID-like columns, constants, columns with many missing values, text-like columns, columns that cannot be read as datetimes, and so on). It does not look at the relationship with the target |
| 3 | `split` | Splitting (train 70%, valid 15%, test 15%). One of time order, group, stratified, or random |
| 4 | `screen` | Removes columns that carry the same information as the target (equal, monotonic, fully determining). Uses only train. Suspected leakage becomes a warning |
| 5 | `features` | Builds features. The transformations are decided on train only, and names are numbers such as `f0001` |
| 6 | `baseline` | Evaluates `dummy` and `linear` on valid |
| 7 | `tune` | Search over the usable model families. The objective is the primary metric on valid |
| 8 | `final` | Retrains the best configuration on train and valid, and evaluates using the test **only once**. Outputs the difference from the baselines and the interval |
| 9 | `record` | Records to MLflow (experiment `quick/<run id>`) and the control ledger (audit events only) |
| 10 | `report` | Builds the report |

- The kill switch is checked not only at the points in the figure but also before each step.
- When it stops partway, the completed steps remain. When you continue with `--resume`, completed steps are skipped ([chapter 6](#6-where-results-go-and-resuming)).
- `--minutes` cuts off only the search. What is allotted to the search is part of the remaining time at the point the search starts; the final evaluation, recording and the report are not cut off by time. The actual time can exceed `--minutes`.

### Model families

The model families that are candidates in the search (the step `tune`) are, per task, as follows (chapter 7.1 of [design 18](../../design/18-quick-modeling.md)). A family is a declaration (descriptor) in the code; there is nothing for the user to configure.

| Tasks the family is used for | Families |
|---|---|
| Binary classification | `logistic`, `hgb`, `lightgbm`, `xgboost`, `torch_mlp` |
| Multiclass classification | `logistic`, `hgb`, `torch_mlp` |
| Regression | `ridge`, `hgb`, `lightgbm`, `xgboost`, `torch_mlp` |

- `lightgbm` and `xgboost` are candidates only when they are judged usable in this environment. When they are not usable, the run leaves the warning `booster_unavailable` and continues.
- `torch_mlp` is a small PyTorch MLP (CPU only). It runs as the plugin `torch-tabular`, in a separate process. It is a candidate only when the project's plugin allow-list (`contracts/plugins/allow-list.yaml`) lists `torch-tabular`. This project's allow-list lists `torch-tabular` by the requester's approval. Putting a plugin on the allow-list is a human decision; Claude Code does not put it there. When the plugin's code changes, it is not used until it is approved again.
- `torch_mlp` starts a process that imports torch on every call, so each call takes a few seconds. Like the other families, it is dev evaluation only, and the search values are optimistic.
- A family that is on the allow-list but cannot be used (the plugin is missing, the digest does not match, torch is missing, and so on) is removed from the candidates, and the run leaves the warning `family_unavailable` with a reason code (example: `plugin_missing`, `plugin_refused`, `dependency_missing`). The run continues. A plugin family that is not on the allow-list is not made a candidate, and no warning is left.

## 6. Where results go and resuming

Each run creates the following locations.

| Location | Contents | How to read it |
|---|---|---|
| `.factory/reports/quick/<run id>/` | `.factory/reports/quick/<run id>/report.md`, `report.html`, `summary.json`, and figures (PNG) in `.factory/reports/quick/<run id>/charts/`. Aggregates only | The hooks allow reads of this location. The location appears in the `report` field of `show` |
| `.factory/quick/<run id>/` | The work location (the request, the per-step results, the copy after intake, the search records, the saved models, `manifest.json`) | This is not a location for Claude Code to read. The hooks refuse reads here other than `manifest.json` (only the run id, step states, digests, counts and reason codes). Read the results with `show` |
| MLflow experiment `quick/<run id>` | The baselines, each trial, the final evaluation | The MLflow steps are in [the MLflow runbook](../runbooks/mlflow.md) |
| `quick_run` audit events in the control ledger (`.factory/control.sqlite`) | Start, step completion, end, stop, failure (only counts, metrics and reason codes) | Handling of the control ledger is in [control ledger maintenance](../runbooks/control-ledger.md) |

- The hooks look at reads by Read, Grep and Glob; Bash's `cat` and the like are not covered. The hooks are an aid and can be bypassed. Humans maintain the practice of not letting it read.
- A **run id** has the form `{YYYYMMDD}-{uuid4}`. The first 8 digits are the date it was run (local date), followed by the canonical form (lowercase) of a uuid4. Each run gets a new id.
- **Runs are independent of each other.** Two runs have separate run ids, work locations, MLflow experiments and reports. Deleting one does not affect the others. There is no delete command. When a human deletes one, target only the work location and report location of that run id (`.factory/quick/<run id>/` and `.factory/reports/quick/<run id>/` in the table above). This guide has no steps for deleting the MLflow experiment and the audit events in the control ledger.
- **Resuming a stopped run.** `factory quick run --resume <run id>` uses the saved request and the copy after intake. It does not use the original CSV's path. Changing the original file does not affect resumption.

The rules for resuming are as follows.

| State | Resume |
|---|---|
| A stopped (`stopped`) or crashed run | Continues. Completed steps are skipped. The kill switch that caused the stop is released by a human before resuming (`uv run factory resume --reason "<理由>"`. Needs an operator token) |
| A successful run (`succeeded`) | Does not continue. Returns the saved result as is (exit 0) |
| A failed run (`failed`) | Does not continue (exit 1, `not_resumable`). Start a new run |
| A run whose version or library versions changed | Does not continue (exit 1, `code_changed`). Start a new run |
| A run whose saved results' digests do not match | Does not continue (exit 1, `run_corrupt`) |
| Another training is running | Does not continue (exit 73) |

`--resume` cannot be used together with other options (exit 64). A run id that does not exist is also exit 64.

### Viewing in the management console

The list and details of runs can also be read on the management console's browser screens. **It is read-only.** You cannot start quick from the console, nor stop or resume it. Preparation for starting the console is in [the management console guide](console.md).

```bash
uv run factory console serve      # http://127.0.0.1:8300/ を開き、左の一覧の「クイック」を選ぶ
```

| Screen | What can be read |
|---|---|
| Quick (`/quick`) | Run id, state, task, primary metric, test value, verdicts against dummy and linear, creation time |
| Run details (`/quick/:run`) | The states of the 10 steps, split and search counts, verdicts and intervals, warnings, importance, model family and digest, report location, audit events in the control ledger, the run's command (as a string only) |
| Tracking (`/tracking/:experiment`) | The MLflow experiment of this run. Linked from the details |
| Activity (`/activity`) and Overview (`/`) | A timeline alongside other runs, and the number of quick runs created recently |

- What the console reads is each run's `manifest.json` and `summary.json`, the audit events in the control ledger, and the MLflow experiment. It does not show data rows, feature values or the report body (the names of the target's classes are shown only when fixed conditions are met). Read the report by opening the file at the location shown on the screen.
- Column names and class names are shown only when they have a fixed form; others are shown as a marker. Because this is a check of form, if a column name is the same word as a data value, it is shown.
- The console has no login. Any process on the same Mac can read what is displayed (chapter 3 of [the management console guide](console.md)).

## 7. Reading the report

The report is at `.factory/reports/quick/<run id>/report.md`. In the same location there are `report.html` with the same content and `summary.json`, a machine-readable version of the same aggregates (including unrounded values); the figures are in `.factory/reports/quick/<run id>/charts/` in the same location. The report is in Japanese and has the following 13 sections in this order.

| Order | Section | What to read |
|---|---|---|
| 1 | Conclusion | The verdicts of the comparison with the baselines. That it is a description within the dev sample. A caution when the sample is small |
| 2 | Run information | Run id, date, task, primary metric, seed, profile, whether it was cut off by time |
| 3 | Data overview | Number of rows and columns, distribution of the target (for classification, the count per class), missing values |
| 4 | Excluded columns and reasons | Column names and reason codes only |
| 5 | Split | Policy, counts, ratios, count of the minority class |
| 6 | Feature processing | Number of features per original column (names are numbers) |
| 7 | Baselines | `dummy` and `linear`. That `linear` is not tuned |
| 8 | Search | Number of trials per model family, the best value on valid (an optimistic value), notes |
| 9 | Final test result | The primary metric on the test, the interval (with the method's name), the difference from the baselines |
| 10 | Feature importance (diagnostic) | Importance per original column, measured on valid with the model from the search stage (trained on train only) |
| 11 | Warnings | The list of warnings |
| 12 | Reproduction information | The data's SHA-256, versions, seed, arguments |
| 13 | Limits | 6 sentences, and the key points of [chapter 8](#8-limits-and-what-is-not-verified) |

The verdict terms are as follows.

| Verdict | Sentence in the report | Condition |
|---|---|---|
| `better` | Suggested to be better than the baseline | The interval in the direction of improvement does not contain 0 |
| `worse` | Worse than the baseline | The interval in the direction of degradation does not contain 0 |
| `no_detectable_difference` | No difference can be detected | The interval contains 0 |
| `inconclusive` | Too few samples to decide | The test has fewer than 30 rows, or the minority class has fewer than 5, or the metric or interval is undefined |

- The interval method is decided according to the split, and its name appears in the report (`cluster_bootstrap` for groups, `block_bootstrap` for time order, `paired_bootstrap` otherwise).
- **When the test has fewer than 200 rows**, a caution is attached to the conclusion. At this size, it may state `better` even for data with no signal.
- Feature importance is a diagnosis. It is not grounds for judgements of causality or importance.
- The verdict is a description within the dev sample. It is not a pass or fail verdict.

## 8. Limits and what is not verified

- **Dev evaluation only.** It is not acceptance evaluation. It is not grounds for deployment or a permit.
- **Search values are optimistic.** Search uses valid for selection, so the valid value looks better than it really is.
- **The test is used only once.** Repeated hold-out with different splits is not done. It depends on the chance of the split.
- **It does not show effectiveness on real data.** Nor does it show causality or production performance. The result is the result of one sample.
- **With a small sample it cannot decide.** If the test has fewer than 30 rows, the verdict is always `inconclusive`. Below 200 rows, read it with caution.
- **The metrics have biases (described in chapter 6.4 of [design 18](../../design/18-quick-modeling.md)).** Binary `average_precision` comes out higher than the prior even on a table with no signal, so it may state `better` against `dummy`. Multiclass `macro_f1` tends to be `better` against `dummy` (which predicts only the most frequent class) even on a table with no signal, so do not use `better` against `dummy` as grounds for a signal. For multiclass, read mainly the comparison with `linear`. However, even in the comparison with `linear`, a false `better` is not guaranteed not to occur.
- **`linear` is not tuned.** The comparison with the model chosen by search includes the difference due to tuning.
- **`--minutes` is the limit for the search.** The clock is counted afresh on every resumption. For a run cut off by time, it is not claimed that the same result is reproduced (this is written in the report).
- **The determinism claim is narrow.** With the same data, arguments, versions and number of threads, and if not cut off by time, the split is the same and the metrics are the same within floating-point error.
- **What it cannot do.** Time-series-specific features (seasonality, autocorrelation), text and images, deep learning (except the small MLP family `torch_mlp`), multiple targets, ensembles, search over feature selection, deployment of the model and inference, and fetching data (fetching like `make fetch`) are outside the scope of this feature.
- **What is not verified.** Runs on users' real data. Responses to requests from Claude Code. Runs through Claude Code's permissions (set by a human). ([chapter 9](#9-verification-status))

## 9. Verification status

The meaning of the marks follows [the README's verification status marks](../../../../README.en.md#verification-marks) (◎ run, ○ recorded, △ described). In addition, this guide uses **□ (unverified)**. □ means there is neither a test nor a record.

◎ only means that a test ran the same path. The tests use synthetic data, and they do not show effectiveness on real data or of real Claude's responses.

| Item | Mark | Basis |
|---|---|---|
| The 10 steps of `run` (from intake to the report) | ◎ | Tests (for developers: `tests/integration/test_a06_quick_pipeline.py`, `tests/integration/test_a01_quick_guard.py`) |
| Argument checks and exit code 64 (a column that does not exist, out of range, combinations, metrics) | ◎ | Tests (for developers: `tests/unit/test_a06_quick_cli.py`, `tests/unit/test_a01_quick_core.py`) |
| Input refusal (exit 1), and refusal under `.factory` | ◎ | Tests (for developers: `tests/unit/test_a01_quick_core.py`, `tests/security/test_a07_quick_security.py`) |
| The training lock (exit 73) and the kill switch (exit 75) | ◎ | Tests (for developers: `tests/unit/test_a06_quick_cli.py`, `tests/integration/test_a07_quick_failures.py`) |
| `--resume` (resuming from a stop or crash, returning an already successful run, refusing a failed one) | ◎ | Tests (for developers: `tests/integration/test_a01_quick_guard.py`, `tests/integration/test_a07_quick_failures.py`) |
| Output of `list`, `show` and `report` | ◎ | Tests (for developers: `tests/unit/test_a06_quick_cli.py`) |
| The management console's `/quick` and `/quick/:run` (showing runs on synthetic data) | ◎ | Tests (for developers: `tests/integration/test_y31_quick_console.py`, `tests/security/test_y31_quick_console_security.py`) |
| The order of the report's 13 sections, and the verdict terms | ◎ | Tests (for developers: `tests/unit/test_a05_quick_report.py`) |
| Not putting data values into the output and the report | ◎ | Tests (for developers: `tests/security/test_a07_quick_security.py`, `tests/integration/test_a05_quick_record.py`) |
| Training of `lightgbm` and `xgboost` candidates (in a separate process) | ◎ | Tests (for developers: `tests/integration/test_a03_quick_boosters.py`) |
| Training and recording of `torch_mlp` candidates (in the plugin's separate process; with an allow-list made in the test) | ◎ | Tests (for developers: `tests/integration/test_v06_torch_plugin.py`) |
| The bias of multiclass `macro_f1` (on a no-signal table with one fixed seed, `better` against `dummy` and not `better` against `linear`) | ◎ | Tests (for developers: `tests/integration/test_a07_quick_evaluation.py`) |
| The rate of false `better` for binary `average_precision` | △ | Described only. Written in chapter 6.4 of [design 18](../../design/18-quick-modeling.md). The test only confirms, on tables with a small fixed set of seeds, that a no-signal table does not become `better` (for developers: `tests/integration/test_a07_quick_evaluation.py`) |
| Runs on real data (users' CSVs) | □ | No record and no test |
| Responses to requests (templates) from Claude Code | □ | No record of a real Claude run |
| Runs from Claude Code through the permissions in `.claude/settings.json` | □ | The permission settings were confirmed. There is no record of a run from Claude Code (for developers: `.claude/settings.json`) |
