<!-- translation-of: docs/design/18-quick-modeling.md sha256:2e4b3211421738b2281310f5d5bcc607710a9f080cb4b9e4bd4c5675b338c1f3 -->
> English translation of [docs/design/18-quick-modeling.md](../../design/18-quick-modeling.md). The Japanese original is canonical; if they differ, the original is right.

# Quick modeling (quickly checking local tabular data)

> Added on 2026-11-28 (specification. [ADR-0076](../../dev/adr/0076-quick-modeling.md); the plan is [m11.md](../../dev/plan/m11.md)). On 2026-11-28, the decisions of the specification's owner (decisions.md, and decisions2.md, the decisions on the review that followed) were reflected in the body. The mapping of the decisions is in the table in §11.2. **This document is a specification.** The scope and limits of the implementation are written in §13 (where the code is, and references to each task's evidence. The canonical source of status is `tasks/<ID>.yaml` (H14, A01–A07, K13, T11)). The handling of Claude Code follows [CLAUDE.md](../../../CLAUDE.md) and [ADR-0074](../../dev/adr/0074-claude-code-first-and-console-i18n.md).

## 1. Purpose and positioning

- **Purpose**: with local tabular data (CSV, TSV, Parquet), to check quickly, by a fixed procedure, "how well the target variable could likely be predicted with this data". In the requester's words, it is "a feature that, given the data, the target variable and a minimum of parameters, automatically runs data splitting, feature engineering, baseline model development, hyperparameter tuning, evaluation, recording and reporting in an appropriate procedure" (2026-11-28). Through comparison with baselines, it produces material for judging whether it is worth proceeding to model development.
- **Separate from the 6-case mechanism**: it is a sandbox for checking, **dev evaluation only**, independent of the contracts, acceptance evaluation, permits and deployment of the 6 cases such as anomaly_demo and fraud_demo. It does not connect to acceptance evaluation, holdout, permits, deployment, the Registry or candidate freezing. Protected paths are only reused for reading. It does not change the evaluation criteria, the approval policy, the budget limits, contract v1 or the M5 evidence.
- **Meaning of the results**: values chosen by search are optimistic values. The test set is used only once (§5.10). It does not write "passed", "OK to deploy" or "there is a causal effect". It is not proof of effectiveness on real data or of performance in production.
- **Main entry point**: Claude Code (request in natural language). The CLI (`uv run factory quick …`) is auxiliary (§3).

## 2. Scope and non-goals

- **In scope**: tabular binary classification, multiclass classification and regression.
- **Non-goals** (in M21, only the embedding of a text column by a fixed encoder was added, in §12A; nothing else was changed): dedicated time-series forecasting features, text and image features, deep learning, multiple target variables, ensembling and stacking, search over feature selection, model deployment and serving, running from the management console (the viewing screen was placed, separately from this specification, in §8.1 of [design 17](17-management-console.md). The canonical source of status is `tasks/<ID>.yaml`), data acquisition (`fetch`), replacing the existing 6 cases.

## 3. Entry points (CLI, arguments, output, exit codes)

### 3.1 Claude Code and the CLI

- The main entry point is Claude Code (request in natural language). The CLI is auxiliary: `uv run factory quick run|list|show|report`.
- Unless the settings' allow list has them, Claude Code asks for permission for `factory quick …` on every run. It is not allowed automatically. A person sets the permission in `.claude/settings.json` or `settings.local.json`. **As of 2026-11-28, the requester has added the following 4 entries to `permissions.allow` in `.claude/settings.json`**: `Bash(uv run factory quick run:*)`, `Bash(uv run factory quick list:*)`, `Bash(uv run factory quick show:*)`, `Bash(uv run factory quick report:*)`. This feature does not change the permission settings.
- **Reserved words**: when a command argument (including column-name values, such as `--target` and `--exclude`) is a single word that exactly equals one of `start`, `done`, `verify`, `release`, `sweep`, the subagent and loop hooks refuse it (`is_orchestrator_only` in `src/mlops_factory/harness/parallel.py` decides by exact word match. Column names that merely contain the word, such as `start_date`, are not affected. This does not happen in interactive Claude Code). This restriction is written in the guide (§11.1).

### 3.2 `factory quick run`

The two arguments `--data` and `--target` are required when `--resume` is not used. The CLI receives defaults as `None` in order to detect combined arguments; after resolution they become the defaults below.

| Argument | Required | Default | Rule |
|---|---|---|---|
| `--data <ファイル>` | Required (except with `--resume`) | none | CSV (a header row is required), TSV, Parquet. It must be a regular file, not a symlink, and its realpath must not be under `.factory/` (§5.3) |
| `--target <列名>` | Required (except with `--resume`) | none | The target variable's column. If the column does not exist, exit 64 (`column_not_found`) |
| `--task auto\|classification\|regression` | Optional | `auto` | Binary and multiclass are determined automatically within classification (§5.4). An explicit `--task` takes precedence |
| `--time-column <列>` | Optional | none | If given, split in time order (a datetime or a sortable number). If the column does not exist, exit 64 (`column_not_found`) |
| `--group-column <列>` | Optional | none | If given, the same group goes into the same split. If the column does not exist, exit 64 (`column_not_found`). Cannot be used together with `--time-column` (exit 64, `time_group_conflict`. §5.5) |
| `--exclude <列>` | Optional (repeatable) | none | Columns not to use, such as IDs or suspected leaks. If the column does not exist, exit 64 (`column_not_found`) |
| `--metric <名前>` | Optional | the primary metric per task | One of the metrics allowed for that task (§6.1). When `--task` is explicit, it is checked against the metrics that task allows; if not allowed, exit 64 (`metric_not_allowed`). With `auto`, only a metric that no task has gives exit 64. A metric that does not fit the task after the determination leaves the run as failed (exit 1, `metric_not_allowed`) (§3.7) |
| `--trials <N>` | Optional | 20 | Total number of search trials. A fixed range of 1–200. Not changed by the profile (§7.4) |
| `--minutes <N>` | Optional | 10 | Guideline for the time of the whole run (the search limit. Final evaluation, recording and the report are outside the budget, §10). 1 to the profile's `max_request_minutes` (current values: lite 30, standard 120, extended 240. [profiles.py](../../../src/mlops_factory/profiles.py) is canonical) |
| `--seed <N>` | Optional | 42 | Seed for splitting, search, bootstrap and feature permutation |
| `--profile lite\|standard\|extended` | Optional | `lite` | Determines the resource limits (§10) |
| `--resume <run_id>` | Optional | none | Resumes an interrupted run. Uses the saved request. **Cannot be combined with other options** (combining gives exit 64, `resume_with_args`). `--data` and `--target` are not needed. If the run does not exist or the run id has an invalid format, exit 64 (`run_not_found`). The resume rules are in §5.2.1 |
| `--asset hf:<id>` | Optional | none | Uses a Hugging Face dataset that was already imported as the input (exclusive with `--data`; exactly one of the two is required). Only a fetched asset that still matches its allow-list entry is used, and it is never fetched here. One file only. The run record keeps the origin (repo, commit, file digests, license, approver) and never a value. An asset that is not listed, not fetched, changed, or against a rule exits 1 (`path_refused`). M21 (D06) |
| `--text-column <col>` | Optional | none | Embeds a text column with a fixed encoder into numeric features (given together with `--encoder`; one column). M21 (D07) |
| `--encoder hf:<id>` | Optional | none | A fetched `model` entry of the allow-list (`model.safetensors`, `config.json`, `tokenizer.json`). The plugin `text-embed` must be approved in the project's plugin allow-list. Refusals exit 1 (`path_refused`, `encoder_*`, `plugin_*`, `text_*`); usage errors exit 64. M21 (D07) |

### 3.3 Auxiliary commands

| Command | Content |
|---|---|
| `factory quick list [--limit N]` | List of runs (run id, state, task, primary metric, date and time). The default for `--limit` is 20. Newest first |
| `factory quick show <run_id>` | JSON summary of one run (read only) |
| `factory quick report <run_id>` | Rebuilds the report from the saved results and prints its location. Idempotent. Takes the shared lock `quick-<run_id>.lock` and does not conflict with `run` |

### 3.4 Output

- The output is one line of JSON (`sort_keys`, `ensure_ascii=False`, `allow_nan=False`). Undefined values are `null`.
- The keys are: `run_id`, `run_created` (boolean. `false` for a refusal before start, and then `--resume` is not possible), `state` (one of `succeeded`, `failed`, `stopped`), `task`, `primary_metric`, `test_value`, `dummy_value`, `linear_value`, `best_family`, `verdict_vs_dummy`, `verdict_vs_linear`, `report` (path), `summary` (path), `steps`, `warnings` (count), `exit_code`, `reason` (on failure or stop).
- `dummy_value`, `linear_value` and `test_value` are all values of the primary metric on **test** (values of the models refit on train+valid).
- `steps` has the form `[{"step": 名前, "state": "pending|done|failed"}]`.
- Failures and stops are returned with a reason code (`reason`).
- Raw values and rows are not output (§10). An unexpected exception is returned, without its message, as `{"state":"failed","reason":"internal_error","exception":"<クラス名>"}` with exit 1 (§3.7).

### 3.5 Exit codes

| Exit code | Meaning | Example reason codes |
|---|---|---|
| 0 | Success (including the case where `--resume` returns the saved result of a succeeded run) | — |
| 1 | Input refused or run failed (with `reason`) | `path_refused`, `header_missing`, `too_few_rows`, `encoding_unreadable`, `split_too_small`, `class_too_small`, `group_split_unbalanced`, `split_invariant_violated`, `too_many_classes`, `single_class`, `too_large_for_profile`, `storage_cap_reached`, `no_model`, `test_already_used`, `run_corrupt`, `code_changed`, `not_resumable`, `kill_switch_unknown`, `internal_error`, `metric_not_allowed` (after the auto determination) |
| 3 | Outside the project | — |
| 64 | Usage error (missing required argument, value outside the choices, out of range, column not found, combination, run not found) | `column_not_found`, `metric_not_allowed`, `time_group_conflict`, `resume_with_args`, `run_not_found` |
| 73 | Another training is running (the exclusive lease cannot be taken). Decided before the run directory is created (§5.2) | — |
| 75 | Stopped by the kill switch (state `stopped`) | `kill_switch_set` |

- **Policy**: refusal because of the input's content is 1, usage errors are 64, resource conflict (exclusivity) is 73, the kill switch is 75.
- **Reason codes only in the CLI**: `outside_project` (exit 3) and `not_ready` (exit 1. `quick report` returns it for a run before the final evaluation. As the state it outputs the run's real state [`running`, `stopped`] and does not make it `failed`) are not in the `errors.Reason` enumeration; they appear only in the output of the CLI (`quick/cli.py`, `quick/pipeline.py`).
- `--resume` follows the same rules for the exclusive lease and the kill switch.

### 3.6 Existing conventions

- Do not use, for subcommands or values, an argument that is the single word `start`, `done`, `verify`, `release` or `sweep` (because it hits the subagent and loop refusal. §3.1).

### 3.7 Order of checks (precedence of exit codes)

1. The shape of the arguments (a Click usage error is turned into exit 64 by `main()`). `resume_with_args`, `run_not_found` and `time_group_conflict` are decided here.
2. Checking the input path: a regular file, not a symlink, the extension, realpath not under `.factory/` (exit 1, `path_refused`).
3. Reading the header (data rows are not read): existence of the columns (exit 64, `column_not_found`), presence of a header row (exit 1, `header_missing`), checking `--metric`: when `--task` is explicit, against the metrics that task allows (exit 64, `metric_not_allowed`). With `auto`, only a metric that no task has (exit 64).
4. Read the kill switch (§5.2).
5. Take the exclusive lease.
6. Create the run directory and write `request.json` and `manifest.json`. Refusals after this point (such as `too_few_rows`) remain as a run in state `failed`.

- When refused at 1–5, the run directory is not created. `run_created` in the output is `false`.
- "Whether `--metric` fits the task" can be decided only after the task determination (which needs the target variable's distribution). A metric that does not fit the task determined by `auto` becomes known after step 6. In that case the run directory already exists, so it remains with state `failed`, reason `metric_not_allowed` and exit 1 (52 in §11.2).

## 4. Run naming and storage

### 4.1 run id

- The format is `{YYYYMMDD}-{uuid4}`. Example: `20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c`.
- The date is the local run date, and the uuid is the standard notation of `uuid.uuid4()` (lowercase).
- Regular expression: `^\d{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`
- The run id corresponds to the "project name". However, no project entity is created in the control ledger.
- A run id is issued and included in the output even when the run stopped before start (`run_created: false`).

### 4.2 Files of one run

```mermaid
flowchart LR
  rid["run id: YYYYMMDD-uuid4（1回の実行）"]
  subgraph run [".factory/quick/{run_id}/"]
    req["request.json 検証済みの要求"]
    man["manifest.json 状態・digest・件数・理由コード"]
    stp["steps/*.json 手順の結果と final_predictions.npz"]
    dat["data/frame.parquet 使う列だけの取込後のコピー"]
    stu["study.db Optuna（SQLite）"]
    mdl["models/ 保存したモデル（変換の状態を含む）"]
    log["logs/"]
  end
  subgraph rep [".factory/reports/quick/{run_id}/"]
    rmd["report.md"]
    rhtml["report.html"]
    rsum["summary.json"]
    chr["charts/*.png"]
  end
  subgraph mlf ["MLflow 実験 quick/{run_id}"]
    mb["baseline-dummy・baseline-linear"]
    mt["族-trial-NNN（各 trial）"]
    mf["final"]
  end
  subgraph led [".factory/control.sqlite"]
    ev["quick_run: started・step_done・finished・failed・stopped"]
  end
  rid --> run
  run --> rep
  run --> mlf
  run --> led
```

- **What each location means**: `.factory/quick/{run_id}/` is the working location for resuming and reproduction, and cannot be read by Claude Code's file tools (except that `manifest.json` can be read. §10). `logs/` is placed in here, not in `.factory/logs/`. `.factory/reports/quick/{run_id}/` is a location Claude Code can read, holding aggregates only. MLflow (experiment `quick/{run_id}`) records the experiment and the metrics. The control ledger in `.factory/control.sqlite` keeps only audit events (no job rows or budget reservations are created. §8.2).
- **Independence**: two runs differ in run id, directory, experiment, study and report. Deleting one does not affect the others. A person does the deletion (Claude Code is not allowed to edit `.factory/**`). No command is provided; the guide states the locations.
- **MLflow**: experiment `quick/<run_id>`, trial key `quick-<run_id>-<step>` (lowercase).

## 5. Steps (with checkpoints. Completed steps are skipped on resume)

### 5.1 Overview

There are 10 steps. `intake` → `profile` → `split` → `screen` → `features` → `baseline` → `tune` → `final` → `record` → `report`. The exclusive lease is taken before the run directory is created and is held through the whole of `intake` to `report`. The kill switch is checked before taking the exclusive lease and during the run (before each step, and before and after each trial).

```mermaid
flowchart TD
  req["factory quick run（引数とヘッダの検査。run id を採番）"] --> pre{"起動前の検査（64・1。dir は作らない）"}
  pre -- "拒否" --> rej["終了64または1（reason）"]
  pre -- "通る" --> ks0{"kill switch を読む（排他の前）"}
  ks0 -- "読めない" --> rej1["拒否 kill_switch_unknown・終了1・failed を best-effort で記録"]
  ks0 -- "立っている" --> st75a["stopped・kill_switch_set・終了75（dir は作らない）"]
  ks0 -- "立っていない" --> lk{"排他リース training を取る"}
  lk -- "取れない" --> ex73["拒否・終了73（dir は作らない）"]
  lk -- "取れた" --> dir["run dir を作り request と manifest を書く"]
  dir --> s1
  subgraph lease ["排他リース training"]
    s1["1 intake 取り込みの安全（checkpoint）"] --> s2["2 profile label 非依存の理解（checkpoint）"]
    s2 --> s3["3 split quick 専用の分割（checkpoint）"]
    s3 --> s4["4 screen train だけで label の検査（checkpoint）"]
    s4 --> s5["5 features train だけで fit（checkpoint）"]
    s5 --> s6["6 baseline（checkpoint）"]
    s6 --> s7["7 tune 探索（checkpoint）"]
    s7 --> ks1{"各 trial の前後・各手順の前で kill switch"}
    ks1 -- "立っていない" --> s7
    ks1 -- "立っている" --> st75b["stopped・終了75（dir は残り --resume で再開）"]
    s7 --> s8["8 final test は1回（宣言・予測・指標）"]
    s8 --> s9["9 record MLflow と台帳（checkpoint）"]
    s9 --> s10["10 report 集計だけ（checkpoint）"]
  end
  s10 --> ok["succeeded・終了0"]
  ok -.-> human["人だけ：実行の削除（コマンドは無い）"]
```

- The diamonds are the kill-switch check points and the pre-start checks. The enclosure is the scope of the exclusive lease and contains the whole of `intake` (1) to `report` (10). The dotted line is a human operation.
- The kill switch is also checked before each step (the diagram draws only the check after `tune`).

### 5.2 Common rules

| Rule | Content |
|---|---|
| Order and names | `intake` → `profile` → `split` → `screen` → `features` → `baseline` → `tune` → `final` → `record` → `report`. Also used as the file names of `steps/<step>.json` |
| checkpoint | Each step writes `steps/<step>.json` atomically (temporary file → fsync → rename). `manifest.json` holds `{state, result_digest, attempt}` per step. On resume, steps that are `done` are skipped |
| manifest | `quick_format` (an integer version. This version is 1), library versions (numpy, pandas, scikit-learn, optuna), `data_sha256` (SHA-256 of the original file's bytes. Recorded only), the state per step, `state` (`running`, `succeeded`, `failed`, `stopped`), `test_claim`, `ledger_emitted`. `request.json` and `manifest.json` are written atomically right after the run directory is created (at the start of intake) |
| Exclusive lease | `runtime.exclusive.hold(paths, "training", detail="quick:<run_id>")` is taken before the run directory is created and held through the whole run from `intake` to `report`. The same for `--resume`. If it cannot be taken, exit 73. In that case the run directory is not created |
| Kill switch (before the exclusive lease) | `orchestration.ledger.read_kill_switch(root)` is read before the exclusive lease. If it is set, the run directory is not created, exit 75, state `stopped` (`reason: kill_switch_set` in the output JSON), and one audit event `stopped` is left (a run id is issued and recorded. `run_created: false`). If it cannot be read (`sqlite3.Error`), `reason: kill_switch_unknown`, exit 1. One audit event `failed` (reason `kill_switch_unknown`) is left best-effort (not left when the control ledger cannot be written) |
| Kill switch (during the run) | Read before each step and before and after each trial. If it is set, state `stopped`, exit 75. The directory remains and the run can be resumed with `--resume` |
| Audit | `started`, `step_done`, `finished`, `failed`, `stopped` are left in the control ledger (§8.2). **at-least-once**: emitted after the step's checkpoint and recorded in `ledger_emitted`. They may be emitted again on resume and can be duplicated (distinguished by `attempt` in detail) |
| Limits | `--minutes` is the search limit and a guideline for the whole run (§10). The profile's `max_trial_minutes` (one trial. A soft limit checked between trials) and `cpu_threads` (threads). The number of trials is not changed by the profile (§7.4) |
| How results are produced | Step results are aggregates only (column names, counts, ratios, reason codes). No raw values or rows. The target variable's class labels are output, with counts, only under the conditions of §5.4.2 |

#### 5.2.1 Resume rules

`--resume <run_id>` continues from the saved `data/frame.parquet` and `request.json`. The path of the original data is not used (changes to the original file have no effect).

| State | Resume | Result |
|---|---|---|
| `succeeded` | no | Returns the saved result as is (exit 0) |
| `stopped` | yes (checks that the kill switch is not set, and takes the exclusive lease) | Skips the completed steps and continues |
| `running` and the exclusive lease can be taken | yes (treated as `crashed`) | Same as above |
| `running` and the exclusive lease is held by another | no | Exit 73 |
| `failed` | no | Exit 1, `not_resumable`. Start a new run |
| `quick_format` in `manifest` differs, or a library version changed in its major version (numpy, pandas, scikit-learn, optuna) | no | Exit 1, `code_changed`. Start a new run |
| A step's `result_digest` does not match | no | Exit 1, `run_corrupt` |

- On resume, continuing from a step where `steps/final.json` does not exist follows the state of the declaration in §5.10.
- Optuna study: on resume, trials left RUNNING are set to FAIL, and the number of completed trials is counted again.
- MLflow recording is idempotent. Frozen runs are not rewritten (§8.1).
- A refusal before start (kill switch, exclusivity, argument errors) does not create the run directory, so `--resume` is not possible.

### 5.3 intake (safety of ingestion)

| Rule | Content | On failure |
|---|---|---|
| Regular file | Not a symlink (`O_NOFOLLOW`). A regular file | Refused (before start. `path_refused`, exit 1) |
| Extension | `.csv`, `.tsv`, `.parquet`, `.pq` | Refused (before start. `path_refused`, exit 1) |
| Forbidden locations | realpath under `.factory/` (including `.factory/operator`, `.factory/data/raw`, `.factory/data/derived`, `.factory/data/labels`, `.factory/data/splits` and so on). Including the same inode | Refused (before start. `path_refused`, exit 1) |
| Header | A csv requires a header row | `header_missing` (before start. Exit 1). Because without a header, a data row would become the column names |
| Encoding | utf-8 csv | `encoding_unreadable` (exit 1) |
| Size bomb | For parquet, the metadata (number of rows and columns) is read first. For csv, the file size is checked first, and it is read in chunks of 100,000 rows up to the row limit + 1 before reading the whole | Over the limit, `too_large_for_profile` (exit 1) |
| Limits | The table in §5.3.1. Refused when the file's byte count, rows or columns exceed the values | `too_large_for_profile` (exit 1) |
| Estimated memory (intake) | Refused when rows × columns (all columns except `--exclude`, counted before the profile's exclusions) × 8 × 4 bytes exceeds half of the profile's `rss_target_gib`. **The stricter** of the limits and the estimated memory applies | `too_large_for_profile` (exit 1) |
| Estimated memory (after features) | Refused when the expanded matrix (train rows × number of features × 8 bytes) exceeds 35% of `rss_target_gib` (§5.7) | `too_large_for_profile` (exit 1) |
| Storage limit | Before copying the data, refused if the size of `.factory` + the estimate of the copy exceeds `storage_cap_gib` (§5.3.1) | `storage_cap_reached` (exit 1) |
| Minimum rows | 50 rows | `too_few_rows` (exit 1. Fewer than 50 is refused) |
| Few rows | Fewer than 200 rows | `small_data` (warning) |

- Refusal messages do not include values or column values. Only reason codes, counts, column names (in a safe form. §9.4) and limits are output.
- After ingestion, only the columns used (target variable, time, group, features) are copied to `data/frame.parquet` (for reproduction).
- The SHA-256 (of the bytes) of the original file is recorded. Changes to the original file later can be detected.

#### 5.3.1 Limits per profile (guideline)

| profile | File | Rows | Columns | `rss_target_gib` (profiles.py) | `storage_cap_gib` (`Profile.storage_cap_gib` in profiles.py) | Limit derived from the estimated-memory rule (*) |
|---|---|---|---|---|---|---|
| lite | 100 MiB | 500,000 | 300 | 2.0 | 3 | 1 GiB. At rows × columns × 32 bytes, about 33.55 million cells |
| standard | 500 MiB | 2,000,000 | 500 | 6.0 | 10 | 3 GiB. About 100 million cells |
| extended | 1 GiB | 5,000,000 | 1,000 | 10.0 | 20 | 5 GiB. About 167.77 million cells |

(*) The last column is a conversion derived from the estimated-memory formula (rows × columns × 8 × 4 bytes at most rss/2). It is not specification text. The row and column limits (the table values) cannot both be reached at the same time under this rule. Both are in force, and the stricter applies. `storage_cap_gib` is an existing item in profiles.py (`Profile.storage_cap_gib`: lite 3, standard 10, extended 20 GiB) (27 in §11.2).

### 5.4 profile (understanding the data. Label-independent)

- `profile` does not include model training or checks of the relation to the target variable. It uses only column types, missing values and distributions, and the following two treatments of the target variable: (a) drop rows where the target variable is missing (the count is recorded), and convert integer-valued floats (values such as 0.0 and 1.0) to integers, (b) the task determination.
- **Task determination** (uses only the target variable's distribution):

| Type of the target variable | Determination |
|---|---|
| bool, string, category | classification |
| integer with 20 or fewer distinct values | classification (warning `numeric_as_class`: "numeric, but treated as classification") |
| other numeric | regression |

- In classification, 2 distinct values means binary, 3 or more means multiclass. An explicit `--task` takes precedence.
- More than 50 classes is refused (`too_many_classes`, exit 1). A single class is refused (`single_class`, exit 1).
- How the positive class of a binary task is decided is in §5.4.3.

- **Column exclusion** (at the profile stage). The precedence of exclusions is in this order (earlier first. A column gets only the first reason it hits): `user_excluded` > `split_key` > `high_missing` > `constant` > `id_like` > `text_like` > `datetime_unparsed`. The excluded columns and the reason codes are left in the results and the report (column names and reason codes only). `target_reproduction` is checked in screen (§5.6).

| Reason code | Condition |
|---|---|
| `user_excluded` | Specified with `--exclude` |
| `split_key` | The time column or the group column. Used for splitting, so automatically excluded from the features |
| `high_missing` | Missing values exceed 60% |
| `constant` | 1 or fewer distinct values excluding missing values |
| `id_like` | The ratio of distinct values is 0.98 or more, and there are more than 50 distinct values, and it is a string or an integer |
| `text_like` | A string whose average length exceeds 50 and whose ratio of distinct values exceeds 0.5 (text is not made into features) |
| `datetime_unparsed` | A column that looks like a datetime but cannot be interpreted as one (§5.4.1). Exit 1 when it is the `--time-column` |

- **Warnings** (the column is kept):

| Reason code | Condition |
|---|---|
| `class_imbalance` | The ratio of the minority class is less than 5% |
| `small_data` | Fewer than 200 rows |
| `duplicate_rows` | The ratio of rows whose features and target variable are exactly the same is 1% or more |
| `numeric_as_class` | Integer with 20 or fewer distinct values (treated as classification) |
| `many_missing` | Among the kept columns, there are columns with more than 30% missing (the number of such columns is output) |

- **Results**: per column, the type, missing rate, number of distinct values and handling policy (aggregates only). Raw values and rows are not put in the results. The target variable's class labels are output, together with the count per class, only when the conditions of §5.4.2 are met.

#### 5.4.1 Datetime determination

- A column whose dtype is datetime64 is a datetime.
- An object column is a datetime when 95% or more of its values excluding missing ones can be interpreted by `pandas.to_datetime(errors="coerce")`, and the values look like dates (contain digits and `-` `/` `:`).
- An object column that looks like a datetime but is below 95% is `datetime_unparsed`. When the column specified as `--time-column` cannot be interpreted, it is also `datetime_unparsed`, and then exit 1.
- The reference date of datetime features is the minimum datetime in train (fit on train only).

#### 5.4.2 Output of the target variable's class labels

- The target variable's class labels may be output as an aggregate (count per class). The condition is that all three of the following hold: 20 or fewer classes, each label is 40 characters or fewer, and the label matches `^[A-Za-z0-9_.\- ]+$`.
- Labels that do not meet the condition are written as `class_<k>` (k is the number in order of count).
- The canary tests are placed on **feature values, category names, column values and ID values** (the target variable's class labels are out of scope). The rule of not outputting data values applies to all values other than the labels.

#### 5.4.3 Positive class of a binary task

- How the positive class is decided: if the labels are {0, 1}, 1; if {False, True}, True; otherwise **the minority class in train** (if tied, the class that sorts last).
- The decided positive class is recorded as `positive_label` and also written in the report (the conditions for outputting labels are in §5.4.2).
- When the target variable is 0/1 and contains NaN so that it becomes float64, NaN is dropped and then it is converted to integers, and after that the task is determined.

### 5.5 split (splitting. Dedicated to quick)

`data.split` is not used (because the names in `SPLITS` are `train`, `dev`, `acceptance`, and its per-day cuts and per-stratum rounding do not match the specification). It is written in `quick/split.py`.

- Ratios: train 0.70, valid 0.15, test 0.15. Counts are made integers by the largest remainder method.
- **Key**: the hash (with the seed mixed in. The target variable is not included) of **the content of the features (the columns used, excluding `split_key` columns)** of each row is turned into a value u in [0, 1). Rows with the same content get the same u and go into the same split (duplicate rows do not straddle splits). The key does not depend on row order.
- **The policy is chosen in the following order of precedence**: time > group > stratified (classification) > random (regression).

| Condition | Policy | Rule |
|---|---|---|
| `--time-column` is given | time order | Stable-sort by `(時間, 元の行番号)` and cut by **row ratio** (the latest 15% is test, the 15% before it is valid). A numeric time column is also allowed |
| `--group-column` is given (no time column) | group | Sort the groups by ascending u of the group value, assign whole groups to train until the train target row count is reached, then to valid, and the rest to test |
| Classification (no time column or group column) | stratified | Per class, sort by ascending u and cut into train, valid and test with **exact counts per class** (largest remainder method) |
| Regression (no time column or group column) | random | Cut the whole into 70, 15, 15 by ascending u |

- Specifying `--time-column` and `--group-column` together is refused (exit 64, `time_group_conflict`).
- **Dependence on row order**: the time-order split depends on row order only among rows with the same time (through the original row number of the stable sort). The others (stratified, group, random) do not depend on row order. The same data and seed give the same split.

- **Checks**:

| Check | Content | On failure |
|---|---|---|
| Row counts | train has 20 rows or more, valid and test each 10 rows or more | `split_too_small` (exit 1) |
| Classes (train) | In classification, each class has 3 or more in train | `class_too_small` (exit 1. The counts may be output) |
| Classes (valid, test) | For binary, the positive and the negative class; for multiclass, each class; 3 or more in each of valid and test | `class_too_small` (exit 1) |
| Realized ratio | A group split is refused if it deviates from the target ratio by ±10 points or more. Other splits ±3 points (including tolerance for rounding) | For group, `group_split_unbalanced` (exit 1). For others, `split_invariant_violated` (exit 1) |
| Time order | max of train ≤ min of valid ≤ min of test | `split_invariant_violated` (exit 1) |
| group | Groups do not straddle splits | `split_invariant_violated` (exit 1) |
| Statistics | Statistics of test are not used for fitting on train | — |

- The smallest data that can run is about 70 rows (`too_few_rows` is fewer than 50 rows. This is the row count at which the 15% ratio satisfies 10 rows each for valid and test).
- The results of the split (counts, ratios, counts of the minority class, policy) are left, as aggregates only, in `steps/split.json`.

### 5.6 screen (label-dependent checks. train only)

`screen` is done after `split` and uses **train only**. It does not look at the target variable of test or valid (M5).

- **target_reproduction** (`data.validate.detect_target_reproduction` is not used, because it is slow and narrower than the specification). For each feature column of train (the original columns, excluding `split_key`), if any of the following holds, it is excluded as `target_reproduction` (reason precedence: at this stage, columns that overlap with other exclusion reasons have already been excluded in profile):
  - (a) It equals the target variable.
  - (b) Between numerics, the absolute Spearman rank correlation is 0.999999 or more (a monotone relation with the target variable).
  - (c) In a low-cardinality column (ratio of distinct values < 0.5), the target variable is constant per value (it fully determines it).
  - Columns that are all NaN are out of scope.
- The time limit of the run is 20% of `--minutes`. The kill switch is checked before each column. When the time limit is reached, the checks of the remaining columns are cut off and the warning `screen_time_cut` is left (30 in §11.2).
- **leak_suspect** (the column is kept; warning only): predict the target variable with a shallow tree on one column only. The evaluation method is to split train 3 : 1 in the order of the hash u, train on the first part and measure on the latter part (29 in §11.2). The warning conditions are as follows.
  - Binary: AP ≥ 0.99 and at least +0.2 higher than the AP of the prior (the class proportion).
  - Multiclass: accuracy ≥ 0.99 and at least 0.05 higher than dummy. Even if the majority class is 99% or more, not every column is warned about.
  - Regression: R² ≥ 0.99 (dummy's R² is about 0, so no difference condition is attached).
- A person looks at the warnings and decides columns with `--exclude` (a decision for the next run. The columns of this run are kept).

### 5.7 features (features. Fit on train only)

| Kind | Processing |
|---|---|
| Numeric | Impute with the median. A missing flag is added for columns with 1 or more missing values in train. Standardized for linear models |
| Categorical (string, category, low-cardinality integer) | If 20 or fewer distinct values, one-hot (unknown ignored). If 21 or more, ordinal by rank of frequency of occurrence (unknown is -1) |
| Datetime | Year, month, day, day of week, hour (only non-constant ones), and days from the reference date (the minimum datetime in train) |
| Boolean (bool) | 0 / 1 |

- **Feature names are numbers** (`f0001`, `f0002`, …). Category values are not put in names (`col=value` is not created).
- Only the mapping to the original columns (which column, by which processing, became how many features) is kept in `features.json`.
- The internal state of the transformations (including the list of category values) is saved in `models/` and not output.
- Fit is on train only (on train + valid in the final refit).
- The size of the expanded matrix is checked (the table in §5.3. If train rows × number of features × 8 bytes exceeds 35% of `rss_target_gib`, `too_large_for_profile`).

### 5.8 baseline (baselines)

| Name | Classification | Regression |
|---|---|---|
| `dummy` | For binary, a prior score (the proportion of positives in train). For multiclass, **the prior probabilities of the classes** (predicted probabilities. log_loss can be computed. The hard prediction is the class with the maximum probability = the most frequent class) | The median of train |
| `linear` | Logistic regression (C=1, `max_iter` 1000 or more). The same for multiclass | Ridge (alpha=1). Both are simple models that are not tuned |

- The baselines are evaluated on valid. In the final step they are refit on train + valid and evaluated on test (the same conditions as the other models).
- `linear` is **not tuned**. The comparison with the tuned model chosen by search includes the difference due to tuning (noted in the report).

### 5.9 tune (hyperparameter search)

- Model families and search spaces are in §7. The objective is **the primary metric on valid** (fit on train, measure on valid).
- **Trial allocation** (§7.2): order the available families by the priority `hgb`, linear (`logistic`/`ridge`), `lightgbm`, `xgboost`. F = the number of available families. Each family is allocated `floor(trials / F)`, and the remainder is added one at a time from the family at the head of the priority. The total is exactly `--trials`. When `trials < F`, only the first `trials` families in the priority are searched, and the rest are not searched, leaving the warning `family_skipped_budget` (the baselines are always evaluated).
- **Time allocation**: per family, the remaining time is allotted by "the family's remaining number of trials ÷ the remaining number of trials over all families". Earlier families do not use up the time of later families.
- **Failure**: when the valid metric is undefined (None, NaN) or a trial ends with an exception, the trial is counted as an Optuna FAIL and the warning `trial_failed` (count) is left. If all trials of a family fail, the run continues without that family, warning `family_failed`. If all families fail, `no_model` (exit 1).
- If `--minutes` runs out and not a single trial has completed, the run continues with the baseline (`linear`) as the final model and leaves the warning `no_trials_completed`.
- Sequential (parallelism 1). The kill switch is checked before and after each trial (§5.2). `max_trial_minutes` is a soft limit checked between trials (it cannot stop in the middle of one fit).
- The study is `.factory/quick/<run_id>/study.db` (SQLite. No pickle). When interrupted, it resumes from the study DB, trials left RUNNING are set to FAIL, and the same trial is not repeated (§5.2.1).
- Search values are shown as **optimistic** (because valid is used for selection).

### 5.10 final (final evaluation. test only once)

The use of test is kept to once by the following order of declaration and saving (B1).

| Order | Content | Record |
|---|---|---|
| (1) | Refit the best configuration and the baselines on train + valid | — |
| (2) | Save the models atomically and record their digests | `models/`, manifest |
| (3) | **Declare the use of test** (before touching test's X and y). The declaration is the set of digests of the models to evaluate and the time | `test_claim = {model_digests, at}` in the manifest, written with fsync |
| (4) | Compute the predictions on test and save only the predicted values atomically (not data values) | `steps/final_predictions.npz` |
| (5) | Compute the metrics and intervals from the saved predictions | — |
| (6) | Write the results | `steps/final.json` |

- **Resume rules**: if there is no declaration, continue from (3) ((1) and (2) are done). If there is a declaration and the predictions are saved, reuse the predictions (do not re-evaluate). If there is a declaration and no predictions, recomputing the predictions of the same models is allowed if the model digests in the declaration match the saved models (the result is identical, and it is not adaptation to test). If they do not match, `test_already_used` (exit 1, not resumable).
- Before declaring the use of test, the processing that depends only on train and valid (computing feature importance) and the checks that do not read test's values (the time keys of the time order, NaN and length of the group IDs, the length of class_order, whether the metric is allowed) are completed. This is to avoid failing after the declaration and using up test.
- After the declaration, when the declared models are read back from their saved files, they are checked against the set of digests in the manifest's declaration. If the set differs, `test_already_used`; if a file is missing, `run_corrupt`.
- `test_evaluations` is "the number of evaluations with distinct sets of model digests" and is always 1. It is recorded in the manifest.
- **Metrics and intervals**: the primary metric and the auxiliary metrics (§6), confidence intervals (§6.2), and the paired differences between the final model and the baselines (dummy, linear) with their intervals.
- **Feature importance (diagnostic)**: the permutation importance (n_repeats = 5, fixed seed), measured on **valid**, of the model with the best configuration fit on train only (the model at the search stage). **Per original column**, the original column is permuted and then transformed. It is not computed on the final model (the model refit on train + valid) (because it is measured with a model that has not seen valid). The report states explicitly "importance of the model at the search stage (train only)". It also states explicitly "importance is a diagnostic, not a basis for judging causality or significance".

### 5.11 record and report (overview)

- `record`: leaves the MLflow records (experiment `quick/<run_id>`) and the audit events in the control ledger. Details in §8.
- `report`: creates an aggregates-only report in `.factory/reports/quick/<run_id>/`. Details in §9.
- Both are idempotent.

### 5.12 List of reason codes and warnings

The reason codes the specification named (the wording of decisions.md and decisions2.md) and those named in this version (decision 53) are listed by step.

| Reason code | Step | Kind | Rule | Exit code |
|---|---|---|---|---|
| `path_refused` | before start | refusal | Not a regular file, a symlink, the extension, realpath under `.factory/` | 1 |
| `header_missing` | before start | refusal | The csv has no header row | 1 |
| `too_few_rows` | intake | refusal | Fewer than 50 rows | 1 |
| `too_large_for_profile` | intake, features | refusal | Exceeds the file (byte count), row or column limit, or exceeds the estimated memory (the intake rule, or the 35% after features) | 1 |
| `storage_cap_reached` | intake | refusal | Exceeds the storage limit of `.factory` (before copying) | 1 |
| `encoding_unreadable` | intake | refusal | Cannot be read as a utf-8 csv | 1 |
| `too_many_classes` | profile | refusal | More than 50 classes | 1 |
| `single_class` | profile | refusal | A single class | 1 |
| `split_too_small` | split | refusal | train has fewer than 20 rows, or valid or test has fewer than 10 rows | 1 |
| `class_too_small` | split | refusal | In classification, a class with fewer than 3 in train, or a minority class with fewer than 3 in valid or test | 1 |
| `group_split_unbalanced` | split | refusal | The realized ratio of a group split deviated from the target by ±10 points or more | 1 |
| `split_invariant_violated` | split | refusal | Time-order inversion, a group straddling splits, a large deviation from the target ratio (other than group) | 1 |
| `column_not_found` | before start (header) | usage error | The column of `--target`, `--time-column`, `--group-column` or `--exclude` does not exist | 64 |
| `metric_not_allowed` | before start (header) | usage error | `--metric` specified a metric not allowed by the task when `--task` is explicit, or a metric that no task has with `auto` (one that does not fit the task after the determination leaves the run as failed with exit 1) | 64 (1 after the determination) |
| `time_group_conflict` | request check | usage error | `--time-column` and `--group-column` were specified together | 64 |
| `resume_with_args` | request check | usage error | `--resume` was combined with other options | 64 |
| `run_not_found` | request check | usage error | The run of `--resume` does not exist, or the run id has an invalid format | 64 |
| `not_resumable` | resume | refusal | Tried to resume a `failed` run (start a new run) | 1 |
| `code_changed` | resume | refusal | `quick_format` or the version of a major library changed (start a new run) | 1 |
| `run_corrupt` | resume | refusal | A step's `result_digest` does not match | 1 |
| `test_already_used` | final | refusal | The digests of the declared models do not match the saved models (not resumable) | 1 |
| `no_model` | tune | refusal | Trials of all families failed | 1 |
| `internal_error` | any | failure | Unexpected exception (the message is not output; only the class name is) | 1 |
| `kill_switch_set` | before start, during the run | stop | The kill switch is set (state `stopped`) | 75 |
| `kill_switch_unknown` | before start | refusal | The kill switch cannot be read (`sqlite3.Error`). Audit `failed` is left best-effort | 1 |
| `constant` | profile | exclusion | 1 or fewer distinct values excluding missing values | — (the run continues) |
| `id_like` | profile | exclusion | ID-like column | — (the run continues) |
| `high_missing` | profile | exclusion | Missing values exceed 60% | — (the run continues) |
| `text_like` | profile | exclusion | Text-like column | — (the run continues) |
| `datetime_unparsed` | profile | exclusion | Looks like a datetime but cannot be interpreted (§5.4.1). Exit 1 when it is the `--time-column` | — (the run continues) |
| `user_excluded` | profile | exclusion | Specified with `--exclude` | — (the run continues) |
| `split_key` | profile | exclusion | The time column or the group column (because they are used for splitting) | — (the run continues) |
| `target_reproduction` | screen | exclusion | Identical to, monotone with, or fully determining the target variable (§5.6) | — (the run continues) |
| `leak_suspect` | screen | warning | A shallow tree on one column gives a metric that is too high (the column is kept) | — (the run continues) |
| `class_imbalance` | profile | warning | The ratio of the minority class is less than 5% | — (the run continues) |
| `small_data` | intake, profile | warning | Fewer than 200 rows | — (the run continues) |
| `duplicate_rows` | profile | warning | The ratio of rows whose features and target variable are exactly the same is 1% or more | — (the run continues) |
| `numeric_as_class` | profile | warning | Integer with 20 or fewer distinct values (treated as classification) | — (the run continues) |
| `many_missing` | profile | warning | Among the kept columns, there are columns with more than 30% missing | — (the run continues) |
| `screen_time_cut` | screen | warning | At screen's time limit (20% of `--minutes`), the checks of the remaining columns were cut off | — (the run continues) |
| `booster_unavailable` | tune | warning | libomp or the package is missing, or disabled. The booster families are removed (which family is written) | — (the run continues) |
| `family_unavailable` | tune | warning | This process cannot use a family that has a gate other than the boosters (V05). That family is removed, and `<族> <理由コード>` is written. The reason code is from a closed list (`plugin_refused`, `plugin_missing`, `dependency_missing`, `not_on_allow_list` and so on), and the probe's text is not recorded. For a plugin family, a warning is given only when the plugin's id **is on** the allow-list but cannot be used; when it is not on it, the family is not a candidate and nothing is recorded (§7.1) | — (the run continues) |
| `family_skipped_budget` | tune | warning | `trials` is less than the number of available families, and the families later in the priority are not searched | — (the run continues) |
| `trial_failed` | tune | warning | The number of failed trials | — (the run continues) |
| `family_failed` | tune | warning | All trials of a family failed, and that family was removed | — (the run continues) |
| `no_trials_completed` | tune | warning | `--minutes` ran out with no completed trial (the baseline is made final) | — (the run continues) |

- Reason code names do not contain column names or values.

## 6. Metrics and comparison (verdict words)

### 6.1 Metrics

| task | Default primary metric | Allowed metrics (`--metric`) | Direction |
|---|---|---|---|
| binary | `average_precision` | `average_precision`, `roc_auc`, `f1` (threshold 0.5), `log_loss`, `accuracy` | `log_loss` is better when smaller. The others are better when larger |
| multiclass | `macro_f1` | `macro_f1`, `accuracy`, `log_loss` | `log_loss` is better when smaller. The others are better when larger |
| regression | `mae` | `mae`, `rmse`, `r2` | `mae` and `rmse` are better when smaller. `r2` is better when larger |

- `--metric` chooses one of the metrics allowed for that task. The chosen one becomes the primary metric, and the rest are reported as auxiliary. A metric not allowed gives exit 64 (`metric_not_allowed`).
- Where they are computed: `average_precision`, `macro_f1`, `accuracy`, `mae`, `rmse` use `evaluation.metrics`, and `roc_auc`, `f1`, `log_loss`, `r2` use `sklearn.metrics`. `quick/metrics.py` unifies these two into common functions.
- `macro_f1` is passed `n_classes` (the number of classes is fixed even if a resample lacks a class).
- **Handling of undefined values**:
  - Values of a metric that are undefined (None, NaN) are not recorded (omitted). In JSON they are `null`.
  - sklearn's `roc_auc` and `log_loss` are wrapped in thin functions that return None on a single-class resample.
  - In the resampling for the confidence interval, when resamples lacking a class or undefined resamples exceed 1%, the interval is undefined (`undefined`) and the verdict is `inconclusive`.

### 6.2 Confidence intervals and paired differences

- The interval method follows the split (M11): a group split uses `cluster_bootstrap` (cluster = the groups of test), time order uses `block_bootstrap` (block length ⌈√n⌉), and the others (stratified, random) use `paired_bootstrap`. The name of the method is written in the report.
- All are percentile bootstrap, 1000 times, 95%. The seed is fixed. The existing parts of `evaluation.bootstrap` may be reused for reading (not edited).
- The paired differences between the final model and the baselines (dummy, linear) and their intervals are output (the paired differences are computed on the same resamples).
- Metric values are values on test (§3.4).

### 6.3 Verdict words (per comparison)

| verdict | Condition | Wording in the report |
|---|---|---|
| `better` | The interval does not contain 0 in the direction of improvement | Suggested to be better than the baseline |
| `worse` | The interval does not contain 0 in the direction of worsening | Worse than the baseline |
| `no_detectable_difference` | The interval contains 0 | No difference can be detected |
| `inconclusive` | test has fewer than 30 rows, or test's minority class has fewer than 5, or the metric is undefined, or the interval is undefined | Too few samples to decide |

- Definition of the minority class: for binary, whichever of test's positives and negatives is fewer; for multiclass, the smallest class in test.
- The verdict is decided only from the confidence interval of the paired difference between the final model and the baseline (`metrics.verdict`). It is not overridden by a second test separate from the interval (for example, a label permutation test).
- **Words for pass, fail, deployable or causality are not used.** Pass/fail is not used for the verdict words.
- The report's conclusion states explicitly that it is a description within the dev sample (§9).

### 6.4 When the sample is small

- If test has fewer than 30 rows, the verdict is always `inconclusive`. With `n < 200`, test can fall below this lower bound (a 15% test).
- The effect of chance in the split is large. Repeated hold-out is left for future consideration and is not done in this version.
- The point estimate of Average Precision is biased in small samples. Even random scores come out higher than the prior. Because the interval is a percentile bootstrap around this biased point estimate, it can judge `better` even on data without signal (in a simulation with n_test=100, about 11% against a one-sided nominal 2.5%). When test has fewer than 200 rows (the constant `SMALL_SAMPLE_CAUTION_N = 200`), read the results with care. An additional brake by a label permutation test was tried, but for rmse, mae, log_loss and r2 its calibration broke depending on the variance of the predictions and `worse` and `better` stopped appearing, so it is not put into this design.
- **Limits measured in the A07 evaluation (the specification is not changed)**: (1) On tables without signal, even with n_test = 450, the proportion in which binary Average Precision stated `better` against dummy was 4 of 30 tables (about 13%) (`roc_auc`, accuracy, MAE and RMSE were each 1/30). False `better` can occur even with 200 rows or more. (2) Multiclass `macro_f1` became `better` against dummy (which predicts only the most frequent class, with a macro-F1 of about 1/number of classes) in 30 of 30 tables, even on tables without signal. In the comparison with linear it was 8/30. This is because the definition of dummy (§5.8) is weak; for multiclass, **read mainly the comparison with linear**, and do not take `better` against dummy as grounds for signal. These two points are written in the report's limits and in the user guide (K13).

## 7. Candidate models and search spaces

### 7.1 Model families

| task | Families | Note |
|---|---|---|
| Binary classification | `logistic`, `hgb` (HistGradientBoosting), `lightgbm`, `xgboost` | The boosters (lightgbm, xgboost) only when `available_boosters()` determines that they can be used (§10) |
| Multiclass classification | `logistic`, `hgb` | The boosters' objectives are only binary and regression, so boosters are not used for multiclass |
| Regression | `ridge`, `hgb`, `lightgbm`, `xgboost` | Boosters as above. The linear one is `ridge` |
| Binary, multiclass, regression | `torch_mlp` (plugin. V06) | A candidate only in a project where a person has put the plugin `torch-tabular` on the allow-list (`contracts/plugins/allow-list.yaml`). Runs in a separate process |

- When the boosters cannot be used, the run continues, leaving the warning `booster_unavailable` (which family). Unusable families are not counted in F (the number of families) (§7.2).
- `hgb`'s `random_state` is derived from the seed, with `early_stopping=False` (for determinism. §11.1).

**The plugin family `torch_mlp` (V06, [design 19](19-ports-and-plugins.md) §4)**: a small PyTorch MLP (CPU only. It reads the standardized features of `linear`). The code is the plugin `torch-tabular` (`plugins/torch_tabular/`. A data-only manifest and one entry file), and the quick process does not import torch. Fit and prediction are each one run of the plugin host (a separate process with `python -I -S -B`, allowed by the id on the allow-list and the digest of the distribution, exchanging files only: `config.json`, `train.npz`, `rows.npz`, `model.npz`, `scores.npz`). Because of the manifest's `environment = "project"`, the host adds the site-packages of the factory's pinned environment to the child process's path, so numpy and torch can be used. The factory's own package is not on the default path (because of `-S`, `.pth` does not run automatically), but this is not enforcement (it is a process of the same OS user with no sandbox, and if the plugin runs `site` itself, it can reach it). The control is that a person approves the checked code by digest on the allow-list ([design 19](19-ports-and-plugins.md) §4, ADR-0083). This value is included in the digest, and changing it requires the allow-list approval to be redone. The model is an arrays-only `.npz` (`torch.save` and pickle are not used), and it is loaded only after the digest match and a structure check. Determinism comes from the seed, `torch.use_deterministic_algorithms` and the number of threads (the profile's `cpu_threads`). The search space is width 8–64 (log, integer), layers 1–2, learning rate 1e-4–1e-1 (log), L2 (weight decay) 1e-6–1e-2 (log), epochs 10–100. Both the allocation order and the tie order put it after the existing families.

**Conditions for a plugin family to be a candidate (warning policy)**: the family declarations are built into the code, but it is registered, only for the duration of the run, when that project's allow-list **has** the plugin's id. If it is not on it, the family is "not asked for", so it is not made a candidate, and there is no warning and no record (because of this, the records of runs in projects that do not put it on the allow-list are the same as before V06). When it is on the list but cannot be used (the digest differs, a file is missing, torch is missing, the host cannot prepare the environment, the list is broken), it is removed as a candidate family that cannot be used, and the warning `family_unavailable` (§5.12) is left with a reason code. Putting it on the allow-list is a human decision; the agent does not put it there.

### 7.2 Trial allocation

- `--trials` is the total over all families, and the total is exactly `--trials`.
- **Allocation priority**: `hgb`, linear (`logistic`/`ridge`), `lightgbm`, `xgboost`. F is the number of available families.
- Each family is allocated `floor(trials / F)`. The remainder is added one at a time from the family at the head of the priority.
- When `trials < F`, only the first `trials` families in the priority are searched, and the rest are not searched, leaving the warning `family_skipped_budget`. The baselines are always evaluated.
- The default stays at 20. With 4 families, each family gets 5 trials (2 startup trials), which is close to random search. The report notes this and advises increasing `--trials`.
- Sequential (parallelism 1).
- Sampler: `TPESampler(seed=derive_sampler_seed(seed, trial_number), n_startup_trials=startup_trials(cap))` (uses the pure functions of `tuning/study.py` for reading). `cap` is the number of trials allocated to that family.
- The study is `.factory/quick/<run_id>/study.db` (SQLite, no pickle). Study names are separated per family.
- The objective is the primary metric on valid (fit on train, measure on valid).

### 7.3 Search spaces (inside the ranges)

The names of the search spaces are **concept names**. The actual argument names and the allowed ranges are canonical in `src/mlops_factory/tabular/params.py` (`extra=forbid`), and the boosters' ranges are placed inside its limits. Example: LightGBM's arguments are `min_data_in_leaf`, `bagging_fraction`, `feature_fraction`, `lambda_l2` and so on.

| Family | Concept name | Range |
|---|---|---|
| `hgb` | learning rate | 0.01–0.3 (log) |
| `hgb` | number of iterations | 50–400 |
| `hgb` | maximum number of leaves | 8–64 |
| `hgb` | minimum samples per leaf | 5–50 |
| `hgb` | L2 regularization | 1e-3–10 (log) |
| `lightgbm` | number of trees | 50–500 |
| `lightgbm` | learning rate | 0.01–0.3 (log) |
| `lightgbm` | number of leaves | 8–64 |
| `lightgbm` | minimum data per leaf | 5–50 |
| `lightgbm` | row sampling rate | 0.6–1.0 |
| `lightgbm` | column sampling rate | 0.6–1.0 |
| `lightgbm` | L2 regularization | 1e-3–10 (log) |
| `xgboost` | number of trees | 50–500 |
| `xgboost` | learning rate | 0.01–0.3 (log) |
| `xgboost` | tree depth | 2–8 |
| `xgboost` | minimum child weight | 1–10 |
| `xgboost` | row sampling rate | 0.6–1.0 |
| `xgboost` | column sampling rate | 0.6–1.0 |
| `xgboost` | L2 regularization | 1e-3–10 (log) |
| `logistic` | inverse regularization strength C | 1e-3–100 (log) |
| `ridge` | alpha | 1e-3–1000 (log) |
| `torch_mlp` | width (number of hidden-layer units) | 8–64 (log, integer) |
| `torch_mlp` | number of layers | 1–2 |
| `torch_mlp` | learning rate | 1e-4–1e-1 (log) |
| `torch_mlp` | L2 regularization (weight decay) | 1e-6–1e-2 (log) |
| `torch_mlp` | number of epochs | 10–100 |

### 7.4 Limits and selection

- **Number of trials**: `--trials` is a fixed range of 1–200 (default 20). The profile's `max_trials_per_request` is the limit for requests of the 6 cases and does not apply to quick.
- **What the profile determines**: the limits on file, rows, columns and memory (§5.3.1), the limit on `--minutes` (`max_request_minutes`), the time of one trial (`max_trial_minutes`, soft), threads (`cpu_threads`), the storage limit of `.factory` (`storage_cap_gib`).
- **Time**: `--minutes` (the whole run). When exceeded, no new trial is started and the run continues with the best so far (the time allocation in §5.9). What `--minutes` limits is the search (screen and tune); the final evaluation after the search (refit, intervals, importance), recording and the report have no budget, and by that much the actual elapsed time can exceed `--minutes` (measured on the implementation: about 89 seconds with 150,000 rows × 20 columns, `--minutes 1`, `--trials 200`). On resume, the clock is counted again for each resumed run, so `--minutes` is a limit per run, not cumulative.
- **Threads**: `threadpoolctl` is imported with a guard. When it can be used, threads are limited with `threadpoolctl.threadpool_limits(limits=cpu_threads)` (`profile.thread_env` does not take effect after numpy is imported, so it alone is not enough). When it cannot be used, the child process's environment variables are set to `cpu_threads`, and the boosters' `n_jobs` is narrowed to ≤ `cpu_threads` (§10).
- **Profile values** ([profiles.py](../../../src/mlops_factory/profiles.py)):

| profile | `rss_target_gib` | `cpu_threads` | `max_trial_minutes` | `max_request_minutes` |
|---|---|---|---|---|
| lite | 2.0 | 2 | 10 | 30 |
| standard | 6.0 | 4 | 30 | 120 |
| extended | 10.0 | 4 | 60 | 240 |

- **Selection**: among the trials of all families, the one with the best primary metric on valid. Ties favor the simpler family (in the order logistic and ridge, hgb, lightgbm, xgboost). This is an order separate from the allocation order (§7.2).
- Search values are shown as **optimistic** (because valid is used for selection).
- The chosen tuned model is compared with the untuned `linear` baseline (§5.8).

## 8. Recording (MLflow, control ledger, files)

### 8.1 MLflow

| Item | Content |
|---|---|
| Experiment | `quick/<run_id>` (independent per run) |
| run | `quick-<run_id>-baseline-dummy`, `quick-<run_id>-baseline-linear`, `quick-<run_id>-<族>-trial-<NNN>` (each trial), `quick-<run_id>-final` |
| params | request, family, configuration (keys are lowercase) |
| metrics | valid, test, intervals, resources (passed with the `Resources` type: wall seconds, `peak_rss_mib_process`). Undefined values are omitted |
| Data | The digest of the data (`DatasetRef`, `sha256:`) |
| tags | `quick=1` (tags starting with `factory.` or `mlflow.` are not used, because `TrialRecord` refuses them), task, split policy |
| artifact | report, summary (written with `store.client` (`MlflowClient`)) |
| Registry | Not registered |
| What it reads | **record reads only the values saved in the checkpoints (wall seconds, RSS)**. To avoid `TrackingConflict` |
| Idempotent | Re-recording the same run does not duplicate. Frozen runs are not rewritten |

- `peak_rss_mib_process` is the maximum of the process (`ru_maxrss`), not a per-step value.
- Saving models: sklearn with skops (`mlops_factory.skops_io`), boosters with `tabular.save_model` (native format). The digest is recorded. pickle and joblib are not used.
- MLflow uses `MlflowTracking.local` (no network).

### 8.2 Control ledger (audit events only. at-least-once)

Recorded with `Ledger.record("quick_run", <run_id>, kind, actor, **detail)` (the control ledger. `.factory/control.sqlite`).

| kind | Content (detail is only digests, counts, metrics and reason codes. Includes `attempt`) |
|---|---|
| `started` | The digest of the request, the digest of the data |
| `step_done` | The digest of the step, counts |
| `finished` | Primary metric, verdict |
| `failed` | Reason code (`kill_switch_unknown` is best-effort. §5.2) |
| `stopped` | Reason code (`kill_switch_set`. Both a stop before the exclusive lease and a stop during the run) |

- **at-least-once**: audit events are emitted after the step's checkpoint. What was emitted is recorded in `ledger_emitted`. They may be emitted again on resume and can be duplicated.
- **No job rows are created. Budget reservations are not used.** Reasons (ADR-0076 decision 4):
  - The number of trials of `profile:lite` is shared with the 6 cases.
  - `budgets.yaml` is a protected setting. quick keeps the limits itself from the profile's values (§7.4).
  - An unregistered job would be mishandled by the kill switch and reconcile.

### 8.3 Files

The locations are as in §4.2.

## 9. Report

### 9.1 Location and format

- Location: `.factory/reports/quick/<run_id>/`. `report.md`, `report.html`, `summary.json`, `charts/*.png`. A location Claude Code can read, holding aggregates only.
- Charts: matplotlib (Agg). Comparison of the baselines and the final model (with intervals), the progress of the search, feature importance (per original column), precision and recall per class, the confusion matrix (counts), quantiles of the regression residuals. Axis names follow the rule in §9.4.
- HTML is escaped with the standard library's `html` and does not load external resources. jinja2 is not declared, so it is not used.
- Idempotent: `factory quick report <run_id>` rebuilds from the saved results.

### 9.2 Content (in this order)

| Order | Section | Content |
|---|---|---|
| 1 | Conclusion | A description of the verdict of the comparison with the baselines. That it is a description within the dev sample. With `n < 200`, a note on the limits of the verdict |
| 2 | Run information | run id, date, task, primary metric, seed, profile, `time_cut` (whether it was cut by time) |
| 3 | Data overview | Number of rows and columns, the distribution of the target variable (for classification, the count per class. Labels under the conditions of §5.4.2), the positive class (binary), the breakdown of types, missing values |
| 4 | Excluded columns and reasons | Column names and reason codes only (including `split_key`, `target_reproduction`, and the `leak_suspect` warnings) |
| 5 | Split | Policy, counts, ratios, realized ratios, counts of the minority class. A caution about the variability of the split (it depends on the chance of the split) |
| 6 | Feature processing | The number of features per original column. Feature names are numbers (`f0001`…) |
| 7 | Baselines | dummy, linear. A note that `linear` is not tuned |
| 8 | Search | The number of trials per family, the best on valid, the progress. A note on **optimistic values**. Notes on `family_skipped_budget`, `trial_failed`, `family_failed`, `no_trials_completed`. A note when the number of trials is small (§7.2) |
| 9 | Final test results | Intervals (the name of the method), comparison with the baselines. The primary metric on valid and on test shown side by side |
| 10 | Feature importance | The permutation importance of "the model at the search stage (train only)" (computed on valid. Per original column). Stating explicitly that it is a diagnostic |
| 11 | Warnings | The warnings of §5.12 |
| 12 | Reproduction information | The SHA-256 of the data, versions, seed, the command's arguments. When `time_cut: true`, stating explicitly that reproduction is not claimed (§11.1) |
| 13 | Limits | The 6 sentences below (always included) and the main points of the limits in §11.1 |

### 9.3 Sentences on limits (always included)

1. It is dev evaluation only, not acceptance evaluation.
2. It is not grounds for deployment or a permit.
3. Search values are optimistic.
4. test was used only once.
5. It does not show effectiveness on real data, causality or production performance.
6. It is the result of a single sample.

### 9.4 Aggregates only

- Raw values, rows, category names and values of minority classes are not included. However, the target variable's class labels are output, together with the count per class, only when they meet the conditions of §5.4.2 (20 or fewer classes, each label 40 characters or fewer, matching `^[A-Za-z0-9_.\- ]+$`). Labels that do not meet the conditions are written as `class_<k>`. The same rule applies to the confusion matrix.
- Feature values, category names, column values and ID values are not output under any condition (the target of the canary).
- **Column-name rule**: only column names that match `^[A-Za-z0-9_.\- ]{1,80}$` are output as they are; the others are written as `col_<k>`. The same rule applies to the axis names of the charts (PNG). A header row is required (§5.3).

## 10. Resources and safety

| Item | Rule |
|---|---|
| Concurrent training | 1. The exclusive lease is taken before the run directory is created and held from `intake` to `report`. If it cannot be taken, exit 73 (the directory is not created) |
| Kill switch | Read before the exclusive lease (if set, exit 75 and the directory is not created. If it cannot be read, exit 1, `kill_switch_unknown`. Audit `failed` is left best-effort). During the run, read before each step and before and after each trial (if set, exit 75; the directory remains and the run can be resumed with `--resume`) |
| Booster process | Run in a process that does not load `torch` (import `mlops_factory.tabular` first). Do not import plain `skops.io`. `quick/cli.py` keeps imports light and does not import `tabular`, `mlflow` or `orchestration.ledger` at the top level (lazy import inside the command). In the pytest process, importing xgboost and lightgbm is forbidden, so the booster tests are done in a child process with `python -I`. A06 and A07 each pass one end-to-end with boosters in a child process |
| `available_boosters()` | Placed in `quick/boosters.py`. Does not raise exceptions. Returns empty on `ImportError`, missing libomp, the pytest tripwire, or the environment variable `FACTORY_QUICK_DISABLE_BOOSTERS=1`, and leaves the warning `booster_unavailable` |
| Network | Not used (works with `FACTORY_NO_NETWORK=1`). MLflow is `MlflowTracking.local` |
| Boundary of product code | Does not import `mlops_factory.testing` or `mlops_factory.harness`. Does not edit protected paths. Does not change `pyproject.toml` or `uv.lock` (adds no new dependencies) |
| Threads | `threadpoolctl` is imported with a guard (`try`/`except ImportError`). When it can be used, `threadpoolctl.threadpool_limits(limits=cpu_threads)`. When it cannot be used, the child process's environment variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) are set to `cpu_threads`, and the boosters' `n_jobs` is narrowed to `cpu_threads` or less. `threadpoolctl` is a transitive dependency of scikit-learn and is not declared in pyproject (no new dependencies are added. 54 in §11.2) |
| Output | No data values in stdout, stderr, logs, MLflow, the control ledger, the report or the summary (checked by canary tests). The target variable's class labels are the exception only under the conditions of §5.4.2. Unexpected exceptions output only the class name, without the message (§3.7) |
| Content of `manifest.json` | Only the run id, step states, digests, counts and reason codes. Neither column names nor data values (5 in §11.2) |
| Claude Code's file tools | `.factory/quick/**` cannot be read (the read rule for `.factory/**`). However, through the hook's allowance (`**/manifest.json`), quick's `manifest.json` can be read. `.factory/reports/quick/**` can be read |
| Claude Code's permissions | `permissions.allow` in `.claude/settings.json` has 4 Bash permissions for `factory quick run・list・show・report` (2026-11-28, added by the requester). This feature does not grant permissions automatically |
| The user's CSV | Claude Code reading files outside `.factory` is not technically prevented (§11.1). The guide says "do not put data rows in the conversation", and this is kept by human practice |
| Resource limits | §5.3.1 (ingestion, storage), §5.7 (expanded matrix), §5.9 and §7.4 (time, threads), §5.2 (kill switch) |
| Deletion | Done by a person. Claude Code is not allowed to edit `.factory/**`. No command is provided (the guide states the locations). Runs are independent of each other |

## 11. Limits

### 11.1 Limits of the specification

- Claude Code's file tools are not technically prevented from reading the user's CSV directly (raw rows enter the conversation). The guide's "do not put data rows in the conversation" is kept by human practice.
- It does not show effectiveness on real data.
- It is an estimate from a single sample and depends on the chance of the split. With `n < 200`, test becomes fewer than 30 rows, and the verdict can become `inconclusive` (§6.4).
- Search values are optimistic. The comparison between the chosen tuned model and the untuned `linear` includes the difference due to tuning.
- **The claim of determinism is narrow**: with the same data (SHA-256), arguments, library versions and number of threads, and if not cut by `--minutes`, the split is identical and the metrics are the same within floating-point error. When cut by time, `time_cut: true` is recorded and reproduction is not claimed. `hgb` derives `random_state` from the seed and uses `early_stopping=False`. The determinism of the boosters follows the flags in `tabular/params.py`.
- Boosters are not used for multiclass.
- **The plugin family (`torch_mlp`) is dev evaluation only**. Like the other families, its values are optimistic, and it does not connect to acceptance evaluation, holdout, permits, deployment or the Registry (the plugin host refuses stages other than `dev`). Registration on the allow-list is a human decision (the requester approved it on 2026-12-05, and `torch-tabular` is on the allow-list with its current digest. In this project's quick runs, `torch_mlp` is a candidate). The child process runs as the same OS user as the main process, and there is no OS sandbox (the limits in [design 19](19-ports-and-plugins.md) §4).
- **Cost and time of the plugin family**: each call starts a process that imports torch (a few seconds per call on a Mac). A trial is 2 calls, fit and prediction. The final evaluation is the search-stage fit, the predictions for permutation importance (the matrices of all permutations are predicted together in one process. One call's input is split up to 48 MiB in float32 and its output up to 48 MiB, and processes increase only for the excess), the refit, and the predictions on test, which is 4 calls regardless of the number of columns (measured on the implementation, synthetic 160 rows, `--trials 3`: with 12 columns and with 40 columns alike, the final evaluation used 4 processes, about 11–18 seconds. Before batching, it was 64 calls and about 162 seconds with 12 columns). The kill switch is checked between each model call of the final evaluation, and if it is set, the run stops without starting the next call (it can be resumed). The predictions for permutation importance are cut off by what remains of `--minutes`; when time has run out, the importance of the remaining columns is not recorded (no value), and `time_cut: true` is recorded (the same record as for a cut-off of the search). Calls in the search are cut off by the time allocation of the trials and become failed trials. Importance for the families that run in this process (scikit-learn, boosters) is as before and is not subject to this cut-off.
- **Size of the input to the plugin**: the plugin host limits one call's input to 256 MiB in total. The fit input is the train matrix (float32, rows × columns × 4 bytes) and the target variable, so when train rows × feature columns exceeds about 60 million, the fit is refused and that trial fails. Prediction is subject to the same limit per matrix.
- Time-series characteristics (seasonality and autocorrelation features) are not created.
- **Reserved words for column names in arguments**: when a column name in `--target`, `--exclude` and so on exactly equals one of `start`, `done`, `verify`, `release`, `sweep`, the subagent and loop hooks refuse it (merely containing it as part of a word is not affected. This does not happen in interactive Claude Code). Written in the guide.
- A person sets Claude Code's permissions. This feature does not grant permissions automatically (the 4 entries in §3.1 are a fact of the requester having added them).

### 11.2 What was decided in this version

On 2026-11-28, the decisions of the specification's owner (1–20 of decisions.md, and B1, B2, M3–M14, structure and minor points of decisions2.md, the decisions on the review that followed) are summarized in the following table. The content of each decision is written in the body of the section it was reflected in. The **Source** column is the number in the decision document (`d` is decisions.md, `r` is decisions2.md).

| No. | Decision (summary) | Reflected in | Source |
|---|---|---|---|
| 1 | Time order is a stable sort by `(時間, 元の行番号)`. Only the time-order split depends on row order, among rows with the same time. Hash splits do not depend on row order | §5.5 | d1 |
| 2 | Trial allocation is `floor(trials/F)`, the remainder one at a time from the head of the priority. The total is exactly `--trials`. `trials < F` searches only the first `trials` families (`family_skipped_budget`). The "minimum of 3" rule is abolished | §5.9, §7.2 | d2 |
| 3 | Feature importance measures the model at the search stage (train only) on valid (n_repeats = 5, fixed seed). **Per original column**. Not computed on the final model | §5.10, §9.2 | d3, r (M8) |
| 4 | Class labels may be output as counts when there are 20 or fewer classes, each is 40 characters or fewer, and they match `^[A-Za-z0-9_.\- ]+$`. The canary is placed on feature values, category names, column values and ID values | §5.4.2, §9.4 | d4 |
| 5 | `manifest.json` contains only the run id, step states, digests, counts and reason codes. Neither column names nor data values | §5.2, §10 | d5, additional decision |
| 6 | The kill switch is checked before the exclusive lease. If set, no dir is created, exit 75, `stopped` (`kill_switch_set`), one audit `stopped` (a run id is issued and recorded). If it cannot be read, exit 1 (`kill_switch_unknown`) and audit `failed` best-effort. During the run, checked before each step and before and after each trial; if set, `stopped`, exit 75, the dir remains and can be resumed | §5.1, §5.2 | d6, additional decision |
| 7 | `--trials` is fixed at 1–200 (default 20). The profile's `max_trials_per_request` does not apply to quick. What the profile determines is file, rows, columns, memory, `max_request_minutes`, `max_trial_minutes` (soft), `cpu_threads`, `storage_cap_gib` | §3.2, §7.4 | d7, r (M13) |
| 8 | Values for rows, columns and file are limits. Refused when the estimated memory (rows × columns × 8 × 4 bytes) exceeds half of `rss_target_gib`, or when a limit is exceeded. The stricter applies. After features, refused if the expanded matrix exceeds 35% | §5.3, §5.7 | d9′, r (M9) |
| 9 | Exit codes: input refusal is 1 (with `reason`). Usage errors (missing required, outside the choices, out of range, `column_not_found`, `metric_not_allowed`, `time_group_conflict`, `resume_with_args`, `run_not_found`) are 64. Exclusivity is 73 (taken before creating the dir and held through the whole run. The same for `--resume`). The kill switch is 75 | §3.5, §3.7, §5.12 | d10 |
| 10 | Split minimums: train 20 rows or more, valid and test each 10 rows or more. Otherwise `split_too_small` (exit 1). The smallest that can run is about 70 rows | §5.5 | d11 |
| 11 | Warning thresholds and exclusion precedence. `many_missing` = a kept column with more than 30% missing, `duplicate_rows` = a ratio of 1% or more of rows whose features and target variable are exactly the same, `constant` = 1 or fewer distinct values excluding missing values. The exclusion precedence is `user_excluded` > `split_key` > `high_missing` > `constant` > `id_like` > `text_like` > `datetime_unparsed` (the position of `split_key` is this document's judgment. 31 in §11.2) | §5.4 | d12, r (M5, minor points) |
| 12 | Datetime determination: datetime64 is a datetime. object is a datetime when 95% or more of the values can be interpreted by `pandas.to_datetime(errors="coerce")` and look like dates (digits and `-` `/` `:`). The reference date of datetimes is the minimum datetime in train | §5.4.1, §5.7 | d13 |
| 13 | Specifying `--time-column` and `--group-column` together is refused (64, `time_group_conflict`). The policy precedence is time > group > stratified (classification) > random (regression) | §3.2, §5.5 | d14 |
| 14 | `--metric` is chosen from the metrics the task allows (§6.1). The chosen one is primary, the rest auxiliary. Direction: `log_loss`, `mae`, `rmse` are better when smaller. Computation is `evaluation.metrics` (`average_precision`, `macro_f1`, `accuracy`, `mae`, `rmse`) and `sklearn.metrics` (`roc_auc`, `f1`, `log_loss`, `r2`). Unified in `quick/metrics.py` | §6.1 | d15 |
| 15 | `dummy_value`, `linear_value` and `test_value` in the JSON are all the primary metric on test. `steps` is `[{"step": 名前, "state": ...}]`. The default for `--limit` of `list` is 20 (newest first) | §3.3, §3.4 | d16 |
| 16 | `inconclusive`: test has fewer than 30 rows, or test's minority class (for binary, the fewer of positives and negatives; for multiclass, the smallest) has fewer than 5, or the metric is undefined, or the interval is undefined | §6.3 | d17, r (M6) |
| 17 | `--resume` cannot be combined with other options (64, `resume_with_args`). `--data` and `--target` are not needed. If the run does not exist or the format is invalid, 64 (`run_not_found`). The resume state table | §3.2, §5.2.1 | d18, r (M3) |
| 18 | The cap of `startup_trials(cap)` is the number of trials allocated to that family | §7.2 | d19 |
| 19 | When boosters cannot be used, they are not counted in the number of families (F). Allocation is over the available families only. Warning `booster_unavailable` (which family) | §5.9, §7.1 | d20 |
| 20 | The "columns used" of the estimated memory counts, at the time of intake, all columns except `--exclude` (before the profile's exclusions). A conservative reading | §5.3 | additional decision 1 |
| 21 | Exceeding the limits (file byte count, rows, columns, estimated memory) is all `too_large_for_profile` (exit 1) | §5.3, §5.12 | additional decision 4 |
| 22 | Violations of the split's internal invariants (time-order inversion, a group straddling splits) are `split_invariant_violated` (exit 1) | §5.5, §5.12 | additional decision 5 |
| 23 | B1: test once. The order of final is (1) refit → (2) save the models → (3) declare the use of test (`test_claim`, fsync) → (4) save the predictions → (5) metrics → (6) results. Resume branches on the state of the declaration; if the model digests differ, `test_already_used`. `test_evaluations` is always 1 | §5.10 | r (B1) |
| 24 | B2: the split is dedicated to quick (`data.split` is not used). The key is a hash of the features' content (with the seed, not including the target variable). Classification uses exact counts per stratum, time order uses row ratios, group uses whole groups (`group_split_unbalanced` at ±10 points), regression without time uses 70, 15, 15 of the whole | §5.5 | r (B2) |
| 25 | M3 resume: `request.json` and `manifest.json` are written atomically right after the run dir is created. The state table (`succeeded` returns the result, `stopped` and `running` (exclusive lease obtainable) are resumed, `failed` is `not_resumable`). A change of `quick_format` or of a major version is `code_changed`, a mismatch of result_digest is `run_corrupt`. Resume uses the saved copy of the data. RUNNING trials are set to FAIL and counted again. The control ledger is at-least-once (`attempt`) | §5.2, §5.2.1, §8.2 | r (M3) |
| 26 | M4 MLflow: the tag is `quick=1` (tags `factory.` and `mlflow.` are **not attached by itself**. `factory.trial_key`, `factory.baseline` and `factory.dataset.*`, which the tracking adapter itself writes for idempotency, remain. A failed trial remains as `FINISHED` with the tag `trial_state=fail`). Resources use the `Resources` type. record reads only checkpoint values. Peak RSS is the process maximum (`peak_rss_mib_process`). Undefined metrics are omitted. Artifacts are written with `store.client` (`MlflowClient`) | §8.1 | r (M4) |
| 27 | `storage_cap_gib` uses the existing item `Profile.storage_cap_gib` in profiles.py (lite 3, standard 10, extended 20 GiB). Not an interpretation | §5.3.1 | confirmation (decision 5) |
| 28 | M5 order of steps: `intake → profile → split → screen → features → baseline → tune → final → record → report` (10 steps). `profile` is label-independent (distribution and task determination only). Label-dependent checks are in `screen` (train only) | §5.1, §5.4, §5.6 | r (M5) |
| 29 | `screen`'s leak check splits train 3 : 1 by the hash u, trains (fit) on the first part and measures (probe) on the latter part. Confirms a method that was not in the specification | §5.6 | confirmation (decision 2) |
| 30 | `screen`'s time limit is 20% of `--minutes`. When exceeded, the remaining columns are cut off, warning `screen_time_cut` | §5.6, §5.12 | r (M10) + this document's judgment (the warning's name) |
| 31 | `split_key` is added to the profile's exclusions, and its position in the precedence is right after `user_excluded` | §5.4 | r (minor points) + this document's judgment |
| 32 | M6 search failures: a trial failure is FAIL (`trial_failed`). A whole family failing is excluded with `family_failed`. All families failing is `no_model`. When time runs out with no completed trial, `linear` becomes final (`no_trials_completed`). Time is allotted by the families' remaining trial counts. Multiclass `macro_f1` is passed `n_classes`. If the interval is undefined (more than 1% of resamples), `inconclusive` | §5.9, §6.1, §6.3 | r (M6) |
| 33 | The multiclass dummy is the prior probabilities of the classes (log_loss can be computed). The hard prediction is the most frequent class | §5.8 | r (M6) |
| 34 | M7 labels: the positive class of binary is 1 if {0,1}, True if {False,True}, otherwise the minority class in train. `positive_label` is recorded. A float containing 0/1 and NaN has NaN dropped and is converted to integers before the task is determined | §5.4.3 | r (M7) |
| 35 | M7 leak: multiclass when accuracy ≥ 0.99 and at least 0.05 higher than dummy (not every column is warned about because of the majority-class skew). Binary when AP ≥ 0.99 and at least +0.2 above the prior. Regression only R² ≥ 0.99 on the probe (no difference condition against dummy. Confirmation) | §5.6 | r (M7), confirmation (judgment) |
| 36 | M8 names: features are numbers (`f0001`…). Only the mapping to the original columns is kept. Category values are not put in names | §5.7 | r (M8) |
| 37 | M8 column names: only column names matching `^[A-Za-z0-9_.\- ]{1,80}$` are output, the others are `col_<k>`. The same for chart axes. A header row is required (`header_missing`) | §5.3, §9.4, §5.12 | r (M8) + this document's judgment (`header_missing`) |
| 38 | M9 input: refused if the realpath of `--data` is under `.factory/` (`path_refused`). Symlinks are refused. parquet is checked by its metadata, csv by reading in chunks (100,000 rows) up to the row limit + 1. The storage limit (`storage_cap_reached`) is checked before copying | §5.3 | r (M9) + this document's judgment (`path_refused`) |
| 39 | M10 target_reproduction: `data.validate.detect_target_reproduction` is not used. Three conditions: (a) equal, (b) absolute Spearman rank correlation 0.999999 or more, (c) low cardinality with the target variable constant per value. All-NaN columns are out of scope. The kill switch is checked before each column | §5.6 | r (M10) |
| 40 | M11 intervals: a group split uses `cluster_bootstrap`, time order uses `block_bootstrap` (block length ⌈√n⌉), the others use `paired_bootstrap`. The method is written in the report | §6.2 | r (M11) |
| 41 | M12 CLI: a Click usage error is 64 from `main()`. Each option's default is received as `None` to detect combinations. Exceptions are caught at the top level and, without the message, `internal_error` (class name) with exit 1. JSON uses `allow_nan=False`. Column and header checks (`column_not_found`, `metric_not_allowed`) are done before the kill switch, the exclusive lease and the dir, and 64 does not create the dir (except that the per-task check of `metric_not_allowed` is row 52) | §3.2, §3.4, §3.7 | r (M12) |
| 42 | M13 imports and processes: `quick/cli.py` uses lazy imports. `available_boosters()` in `quick/boosters.py` does not raise exceptions (including the disabling environment variable `FACTORY_QUICK_DISABLE_BOOSTERS=1`). Threads use `threadpoolctl` (with a guard. Row 54). `max_trial_minutes` is soft | §10, §5.9 | r (M13) |
| 43 | M14 determinism: narrow the claim (§11.1). When `time_cut: true`, reproduction is not claimed. `hgb` uses `random_state` (derived from the seed) and `early_stopping=False`. The names of the search spaces are concept names, and `tabular/params.py` is canonical | §7.1, §7.3, §11.1 | r (M14) |
| 44 | Structure: the responsibilities of the modules (§12). `quick report` takes the shared lock `quick-<run_id>.lock` and does not conflict with `run`. K13 after A07 (A07 and K13 are not done in parallel) | §3.3, §12 | r (structure) |
| 45 | The default of 20 trials stays. A note that with 4 families, 5 trials per family (2 startup) is close to random search, with advice to increase `--trials`. A note on the limits of the verdict with n < 200 | §6.4, §7.2 | r (minor points) |
| 46 | A note that the tuned model chosen by search is compared with the untuned linear (including the difference due to tuning) | §5.8, §7.4 | r (minor points) |
| 47 | Reserved words for column names in arguments (`start`, `done`, `verify`, `release`, `sweep`. A single word with an exact match) are refused by the hook. Written in the limits of the guide | §3.1, §11.1 | r (minor points) |
| 48 | `logistic`'s `max_iter` is 1000 or more. `logs/` is placed in `.factory/quick/<id>/logs/` | §5.8, §4.2 | r (minor points) |
| 49 | Added to the report: precision and recall per class (counts), the confusion matrix (counts), quantiles of the regression residuals, the primary metric on valid and test side by side, a caution about the variability of the split, a record of whether it was cut by time | §9.2 | r (minor points) |
| 50 | Adding `factory quick` to `docs/design/11-commands.md` is K13 | §13 | r (minor points) |
| 51 | Order of checks: the shape of the arguments → path → header (columns, header row, the all-task check of `--metric`) → kill switch → exclusive lease → dir. Later refusals remain as a `failed` run | §3.7 | this document's judgment (derived from r M12) |
| 52 | `metric_not_allowed`: when `--task` is explicit, checked against the metrics that task allows (exit 64. The dir is not created). With `auto`, only a metric that no task has gives exit 64 (the dir is not created). A metric that does not fit the task after the determination makes the run failed (exit 1, with the dir). "64 does not create the dir" is kept | §3.2, §3.5, §3.7, §5.12 | confirmation (decision 1) |
| 53 | The reason codes `path_refused`, `header_missing`, `screen_time_cut` and `internal_error` are used as named reason codes (the * mark is removed) | §5.12 | confirmation (decision 3) |
| 54 | `threadpoolctl` is not declared in pyproject (a transitive dependency of scikit-learn). Imported with a guard (`try`/`except ImportError`). When it can be used, `threadpool_limits(limits=cpu_threads)`. When it cannot, the child process's environment variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`) are set to `cpu_threads`, and the boosters' `n_jobs` is narrowed to `cpu_threads` or less | §10, §7.4 | confirmation (decision 4) |
| 55 | `storage_cap_gib` uses `profiles.Profile.storage_cap_gib` (an existing item. 3, 10, 20 GiB) | §5.3.1 | confirmation (decision 5) |
| 56 | The precedence of `split_key` is right after `user_excluded` (row 31). The regression leak is R² ≥ 0.99 on the probe without the dummy difference condition | §5.4, §5.6 | confirmation (judgment) |
| 57 | The hard prediction of the multiclass dummy is the most frequent class (the probabilities are the classes' prior probabilities. Row 33). screen's time limit is 20% of `--minutes` (row 30) | §5.6, §5.8 | confirmation (judgment) |


## 12. Module structure (division of implementation)

`src/mlops_factory/quick/` (product code. Does not import development modules. [ADR-0066](../../dev/adr/0066-separate-dev-and-user-materials.md)).

| Task | Module | Content |
|---|---|---|
| A01 | `__init__.py` | Package entry |
| A01 | `ids.py` | run id |
| A01 | `request.py` | `QuickRequest` (the validated request) |
| A01 | `errors.py` | Reason code type (the names in the table of §5.12) |
| A01 | `limits.py` | Limits per profile (file, rows, columns, memory, storage, time, threads) |
| A01 | `intake.py` | Ingestion of the input and safety checks (§5.3) |
| A01 | `manifest.py` | `RunManifest` (canonical JSON and digest, atomic writes) |
| A01 | `results.py` | Types of step results: `ColumnRoles`, `ProfileResult`, `SplitResult`, `FeatureResult`, `TuneResult`, `FinalResult` |
| A01 | `steps.py` | Checkpoint and resume rules (§5.2, §5.2.1) |
| A01 | `guard.py` | Exclusive lease, kill switch, audit (at-least-once) |
| D06 | `asset.py` | Resolves and checks the `--asset hf:<id>` input (never fetches; M21) |
| D07 | `text_embed.py` | `--text-column` and `--encoder`: embeds a text column with a fixed encoder (M21) |
| A02 | `profile.py` | Label-independent understanding (§5.4) and `screen` (§5.6) |
| A02 | `split.py` | Split dedicated to quick (§5.5) |
| A03 | `features.py` | Features (fit on train only. Numbered names and the mapping. §5.7) |
| A03 | `models.py` | Baselines and candidate models |
| A03 | `metrics.py` | Metrics (unified functions), handling of undefined values, confidence interval methods |
| A03 | `boosters.py` | `available_boosters()` (§10) |
| V05 | `families.py` | Family declarations (`FamilyDescriptor`, `FamilyRegistry`, gates and probes, `FamilyContext`) |
| V06 | `torch_family.py` | The plugin family `torch_mlp` (fit, prediction, save and load on the plugin host, registration by the allow-list. §7.1) |
| A04 | `tune.py` | Search (Optuna. Trial allocation, failures, time allocation. §5.9) |
| A04 | `final.py` | Final evaluation (test once. The order of declaration and saving. Intervals, importance, verdict. §5.10) |
| A05 | `record.py` | Recording to MLflow and the control ledger (§8) |
| A05 | `report.py` | Report (Markdown, HTML, JSON. §9) |
| A05 | `charts.py` | Charts (matplotlib, Agg) |
| A06 | `pipeline.py` | Integration of the 10 steps |
| A06 | `cli.py` | `quick_app` (run, list, show, report. Shared lock `quick-<run_id>.lock`) |
| A07 | (tests and evaluation) | Evaluation of scenarios, security and quality. verify includes the tests of A01–A06 |

- Integration: add `app.add_typer(quick_app, name="quick")` to `src/mlops_factory/cli/main.py` (a shared file. The main session integrates it). Registration in `cli/panels.py` is A06.
- Tests: `tests/unit/test_a0N_*`, `tests/integration/…`, `tests/security/test_a07_quick_security.py`.
- Public names: `QuickRequest`, `RunManifest` and the module names follow this table. The names of other functions are not fixed by this specification. They are decided in the implementation, and making one public is treated as a change that adds it to this document.

## 12A. Hugging Face datasets and text embedding (M21)

> Added on 2026-12-14 ([ADR-0087](../../dev/adr/0087-huggingface-import.md), D05 to D08). **This chapter describes what is in the code.** The source of truth for status is `tasks/<ID>.yaml` (D05 to D08 and T21). The allow-list, the gates and fetching are in [design 04](04-cases-data.md), the threats and boundaries are in [design 10](10-security.md), and the steps for users are in the [guide](../user/guides/huggingface.md). **A real connection to the hub is unverified** (12A.7). The non-goal "text and image features" of §2 had only **the embedding of a text column by a fixed encoder** added by this chapter. Nothing else was changed.

### 12A.1 Entry points

Three options were added to `uv run factory quick run` (the code is `asset.py`, `text_embed.py`, `request.py` and `cli.py` under `src/mlops_factory/quick/`).

| Option | Meaning |
|---|---|
| `--asset hf:<id>` | Use a dataset that has been fetched and is on the allow-list as the input, instead of `--data`. Specify exactly one of it and `--data`. It does not fetch (`factory fetch --asset hf:<id>` is a separate command) |
| `--text-column <column>` | Turn a text column into the embeddings of a fixed encoder and use them as features. One column only. Specify it together with `--encoder` |
| `--encoder hf:<id>` | An encoder (`kind: model`) that has been fetched and is on the allow-list. Specify it together with `--text-column`. It needs the plugin's approval (a person gives it) |

- `--asset` and `--encoder` only read and verify the tree under `.factory/data/raw/hf-<id>/` and the allow-list, and do not fetch (fetching is `factory fetch --asset hf:<id>`). This means the code of this route has no connection; it does not mean communication is technically blocked.
- Neither is connected to the six cases, acceptance evaluation, the holdout, permits, deployment or the Registry. It stays a dev-evaluation sandbox: values chosen by search are optimistic, and the test is used only once.

### 12A.2 `--asset`

- Resolution is offline, and it is redone at the start and at every intake step of a resume. A resumed run reads the same bytes or stops with `asset_changed`.
- The entry must be `kind: dataset` with exactly one data file (Parquet or CSV). Several files are refused rather than concatenated (`asset_file_count`).
- The gates are the same as when fetching (license, gated, personal data, file name and size; the reasons are `asset_license`, `asset_gated`, `asset_personal_data`, `asset_file_kind`, `asset_file_too_large` and `asset_file_collision`).
- It is `asset_changed` unless the tree is exactly the same as the entry (no extra file, no link, no other commit or license, and every digest matches). It is `asset_not_fetched` if it has not been fetched, `asset_not_listed` if it is not on the list, `asset_allow_list_invalid` if the list cannot be read, `asset_not_a_dataset` if it is not a dataset, `asset_linked` if a file has another name (a hard link), and `asset_repo` if the repo name contains `..`.
- **Record of origin** (`AssetProvenance`): `asset`, `repo`, `commit`, the `name`, `size` and `sha256` of the file, `license`, `approver`, `approved_on` and the digest of the entry. It holds no data value and no path (the approver is shown only when it consists of safe characters, and `purpose` and `personal_data` are not held). It goes into the run manifest, the start audit event, the report, the summary and the tracking params. `approver` is shown only when it consists of safe characters, and otherwise as `<redacted>`.

### 12A.3 `--text-column` and `--encoder`

- **Rules for combinations** (exit 64, `invalid_argument`): giving only one of the two, the same column as `--time-column` or `--group-column` (`split_column`), a column in `--exclude` (`excluded`) and a reference that is not of the form `hf:<id>` (`bad_ref`) are refused. If the column is not in the table it is `column_not_found` (exit 64).
- **The encoder**: an entry of `kind: model` that has all of `model.safetensors`, `config.json` and `tokenizer.json` (at the root). The other files are verified but not used. If `model.safetensors` is over 192 MiB it is `encoder_too_large`. The plugin handles only an encoder whose `model_type` is `bert`, which has a WordPiece tokenizer, and whose weights are F32, F16 or BF16; anything else is refused with `encoder_unsupported_config`, `encoder_unsupported_weights` or `encoder_unsupported_tokenizer` (nothing is guessed).
- **The plugin**: `text-embed` (`plugins/text_embed/`) is checked against the project's plugin allow-list (`contracts/plugins/allow-list.yaml`) before the run (before a run directory is made). If it is not listed, the digest differs, the plugin is missing or its environment cannot be provided, it is refused with `plugin_not_allowed`, `plugin_digest_mismatch`, `plugin_missing`, `plugin_environment` or `plugin_refused`. **The order of refusals is the input (`--asset`, file, columns), the encoder (`encoder_*`), and then the plugin (`plugin_*`)** (`text_embed.prepare` checks the encoder first and only then checks the plugin against the allow-list). **The plugin's entry is not in the allow-list as of the time this chapter was written (2026-12-14).** At that time the Hugging Face allow-list (`contracts/hf/allow-list.yaml`) is also empty, so the first refusal for `--encoder` is `encoder_not_listed`, and `plugin_not_allowed` appears only after an encoder has been registered and fetched. A person adds the plugin's entry after reading the plugin's code and approving its digest.
- **Nature of the plugin**: it runs in a separate process and is "declared network-free and reviewed". **The host does not block communication, so this is not enforced. The real control is a person reading the code and approving its digest.** The plugin only reads input files and writes output files, and fetches nothing.
- **Embedding**: it is done once, in the intake step. The text column is replaced, at its position, by numeric columns starting with `text_emb_0000` (width `dim`, at most 1,024), and the later steps see an ordinary numeric table. It is the mean of the BERT tokens normalized to unit L2 norm (`mean_l2`). The encoder is fixed and each text does not depend on other rows, so nothing leaks across the splits. A missing cell is embedded as an empty text and counted in `n_missing`. The original text is stored nowhere in this run and is not output (the embeddings go only into the run's `data/frame.parquet`). A name starting with `text_emb_` in another column is refused with `encoder_column_name`.
- **Record of origin** (`TextEmbeddingProvenance`): the entry of the encoder (id, repo, commit, the `size` and `sha256` of the three files, license, approver, date, digest of the entry), the plugin's `id`, `version` and distribution digest, and the counts (`n_texts`, `n_missing`, `dim`, `max_tokens`, `n_calls`). It holds no text, no embedding value and no path.

### 12A.4 Bounds (refused, not truncated)

| Bound | Value | `why` when exceeded |
|---|---|---|
| Rows (number of texts) | 50,000 | `text_too_many_rows` |
| Characters per text | 4,000 | `text_too_long` |
| Tokens per text (including `[CLS]` and `[SEP]`) | 512 (or the encoder's `max_position_embeddings` if that is smaller) | `text_too_many_tokens` |
| Embedding width | 1,024 | refused by the encoder's config (`encoder_unsupported_config`) |
| `model.safetensors` | 192 MiB | `encoder_too_large` |
| Rows per plugin call | 2,000 | split into several calls when exceeded |

- **The profile limits of quick, and time**: the limits of the profile of `quick run` (`_SIZE_LIMITS` in `limits.py`) also apply to the file of `--asset`. File size, rows and columns are `lite`: 100 MiB, 500,000 rows and 300 columns; `standard`: 500 MiB, 2,000,000 rows and 500 columns; `extended`: 1,024 MiB, 5,000,000 rows and 1,000 columns. They are smaller than the limit of fetching (512 MiB per dataset file), so **a dataset that could be fetched can still be refused by `quick run --asset` with `too_large_for_profile` (the `reason`; exit 1)** (for example, when it is over 100 MiB under `lite`). It is also refused with the same `reason` when rows x used columns x 8 bytes x 4 exceeds half of `rss_target_gib` (for `lite`, half of 2.0 GiB, which is 33,554,432 cells). In embedding, the columns become `dim` columns, so it is checked with the encoder's `hidden_size` before the calls and with the real `dim` afterwards. The same applies when the matrix after features, train rows x number of features x 8 bytes, exceeds 35% of `rss_target_gib`.
- **Time**: the limit of one plugin call is the shorter of `PLUGIN_TIMEOUT_S` (900 seconds) and what is left of the run's `--minutes` (10 minutes by default, up to 30 minutes for `lite`; 10 seconds even if less than 10 seconds is left). If it is exceeded, the plugin is stopped and it becomes an `internal_error` (`plugin_failed_timeout`). The time it takes to embed 50,000 rows with numpy has not been measured, so whether it fits in `--minutes` is unverified.
- **Rule for splitting**: the texts are cut by their size in bytes as UTF-8 JSON, and one call has at most 2,000 rows and a size that fits in what is left of the plugin host's input limit (256 MiB) after the encoder's files. So the number of calls is at least `ceil(rows / 2000)`. If what is left is under 64 KiB, there is no room for the texts because the encoder is too large, and it is refused with `encoder_too_large`. If a single text does not fit one call's budget it is `text_input_too_large`.
- **The token bound is found inside a call**: the number of characters and the number of rows are checked before the calls, but the number of tokens is counted by the plugin that ran the tokenizer. So a text that exceeds it is refused by the call that holds that text, and the earlier calls have already run (it is not checked early; checking beforehand would need another operation added to the plugin, which changes the digest and so is a human decision). It fails closed.
- **Work copies of texts**: they are placed in `<run>/work/text_embed/` for each call and removed after the call and in a `finally`. A kill or a power loss cannot remove them, so **at every start and resume**, after the training lease is taken and before any data is read, the `work/text_embed` of all runs is removed (`sweep_stale_texts`; this is done even for a run without a text column). If it cannot be removed it is an `internal_error` (`text_work_not_removed`) and the run does not start.

### 12A.5 Reason codes

The JSON on standard output holds only the `reason` and the exit code. The one line on standard error is `quick: <reason> <why>`, and `why` is shown only when it is an identifier that starts with `asset_`, `encoder_`, `plugin_` or `text_` (`_refusal` in `cli.py`). In the table below, `bad_ref`, `split_column` and `excluded` of `invalid_argument`, and the option name of `column_not_found`, exist only in the error's detail and are shown neither on standard output nor on standard error.

| `reason` (exit code) | `why` |
|---|---|
| `invalid_argument` (64) | only the `reason` is shown. The values in the detail are `bad_ref` (`field` is `asset` or `encoder`), `split_column` and `excluded` (`field` is `text_column`). A wrong specification of `--asset` and `--data`, or only one of `--text-column` and `--encoder` |
| `column_not_found` (64) | the column of `--text-column` is missing (the option name `text_column` is only in the detail and is not shown) |
| `path_refused` (1) | `asset_not_listed`, `asset_not_fetched`, `asset_changed`, `asset_allow_list_invalid`, `asset_not_a_dataset`, `asset_file_count`, `asset_linked`, `asset_repo`, `asset_license`, `asset_gated`, `asset_personal_data`, `asset_file_kind`, `asset_file_too_large`, `asset_file_collision` |
| `path_refused` (1) | `encoder_not_listed`, `encoder_not_a_model`, `encoder_files`, `encoder_too_large`, `encoder_not_fetched`, `encoder_linked`, `encoder_changed`, `encoder_allow_list_invalid`, `encoder_repo`, `encoder_column_name`, `encoder_license`, `encoder_gated`, `encoder_personal_data`, `encoder_file_kind`, `encoder_file_too_large`, `encoder_file_collision`, `encoder_unsupported_config`, `encoder_unsupported_weights`, `encoder_unsupported_tokenizer` |
| `path_refused` (1) | `plugin_not_allowed`, `plugin_digest_mismatch`, `plugin_missing`, `plugin_environment`, `plugin_refused`, `plugin_input_refused` |
| `path_refused` (1) | `text_too_many_rows`, `text_too_long`, `text_too_many_tokens`, `text_not_text`, `text_input_too_large` |
| `internal_error` (1) | `plugin_failed_<code>` (the plugin ended abnormally), `plugin_outputs` (the plugin's output fails the checks of shape, type and finiteness), `text_work_not_removed` |

- `text_input_too_large` and `plugin_input_refused`: a refusal because a call's input exceeds the plugin host's limit (256 MiB) is `text_input_too_large`, and a refusal by the host under any other rule on inputs is `plugin_input_refused`.
- `encoder_too_large` means both the case where `model.safetensors` is over 192 MiB and the case where, once the encoder's files are passed, no room is left for the texts.

### 12A.6 What is not done

- Fine-tuning of the encoder. The embedding is the output of a fixed encoder and is not trained to fit the data.
- Images and audio, nested columns, and several text columns.
- Private and gated repos (no token is sent).
- Connecting an imported dataset or model to the six cases, freezing, acceptance evaluation, permits, deployment or the Registry.
- The `datasets` library, loading scripts and `trust_remote_code`.

### 12A.7 Unverified

- **A real connection to the hub has not been confirmed.** The allow-list is empty. The ordinary checks use a fake transfer and do not communicate.
- The hosts the files redirect to (`HF_DOWNLOAD_HOSTS`) and the shape of the answer of the metadata API that `factory hf inspect` reads are unmeasured assumptions.
- A person confirms the real connection by registering one public repo in the allow-list. The steps and the items to record are written at the end of the [guide](../user/guides/huggingface.md).
- There is no record of Claude Code's response to a request, or of running text embedding on a user's real data (unverified).

## 13. Implementation status

- The canonical source of status is `tasks/<ID>.yaml` ([H14](../../../tasks/H14.yaml), [A01](../../../tasks/A01.yaml)–[A07](../../../tasks/A07.yaml), [K13](../../../tasks/K13.yaml), [T11](../../../tasks/T11.yaml)). Evidence is in `tasks/evidence/<ID>.json`. This section writes where the code is and its limits. For verification results, the evidence and `tasks/` are canonical, not this section.
- **What is in the code**: `src/mlops_factory/quick/` has the modules of the table in §12. Ingestion safety (§5.3), label-independent understanding and splitting (§5.4, §5.5), `screen` (§5.6), features, baselines and candidate models, metrics and intervals (§6), search (§5.9, §7), the final evaluation that keeps test to one use (§5.10), recording to MLflow and the control ledger (§8), the report (§9), integration of the 10 steps (§5.1), and the 4 commands of `factory quick` (§3, [11-commands](11-commands.md)). Boosters are used only when `available_boosters()` determines that they can be used (§10).
- **Where the tests are**: the tests of A01–A07 are in `test_a0N_quick_*` in `tests/unit/`, `tests/integration/` and `tests/security/` (§12). The tests use synthetic data and include the CLI path, exclusivity (73), the kill switch (75), resume, and not outputting values. The number of tests is not written.
- **What has not been checked**: there is no record of runs on users' real data, of responses to requests from Claude Code, or of runs from Claude Code under the permissions in `.claude/settings.json` (unverified).
- **Measured limits**: the two biases in §6.4 (binary Average Precision and multiclass macro-F1) are written in §6.4 as measured in the A07 evaluation. The user guide (chapter 8 of [the quick guide](../user/guides/quick-modeling.md)) also writes the same limits.
- **Family declarations and the plugin family (M16)**: the code of V05's family declarations (`families.py`) and of V06's plugin family `torch_mlp` (`torch_family.py`, `plugins/torch_tabular/`) exists. The canonical source of status is [V05](../../../tasks/V05.yaml) and [V06](../../../tasks/V06.yaml). V06's tests (`tests/integration/test_v06_torch_plugin.py`) use an allow-list created inside the test. The actual allow-list lists `torch-tabular`, by the requester's approval of 2026-12-05 (a change to the plugin needs a new approval).
- **Remaining**: for the result of the full regression (T11), `tasks/T11.yaml` is canonical.
