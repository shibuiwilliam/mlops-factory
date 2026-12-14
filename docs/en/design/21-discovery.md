<!-- translation-of: docs/design/21-discovery.md sha256:fa6f263250fb522073731c52302a2f78dccea925e0d43173ba84dcdcda8f5b67 -->
> English translation of [docs/design/21-discovery.md](../../design/21-discovery.md). The Japanese original is canonical; if they differ, the original is right.

# 21. Goal-driven discovery

This document records the **as-built shape** of `factory discover`, which takes a request in the shape of a goal ("improve KPI X with this data") through organising the goal, looking at the data, options for action, a person's choice, a dev evaluation and a report. The rationale is [ADR-0088](../../dev/adr/0088-goal-driven-discovery.md), and the plan is [m22.md](../../dev/plan/m22.md). The source of truth for the state of the implementation is `tasks/<ID>.yaml` (A08 to A13, T22); this document does not claim a state. How to use it is in the [guide to discovery](../user/guides/discovery.md).

**The point (first)**: discovery does not show that the KPI improves. What it shows is "the value of the chosen option tried in an offline dev evaluation" and the fact that "every link of the chain of assumptions up to the KPI is unverified and can only be checked online". It is not connected to acceptance evaluation, the holdout, permits, deployment or the Registry, and it does not use words of cause, passing or deployability.

## 1. Position

| Item | Contents |
|---|---|
| What it is | A sandbox of **dev evaluation only**, from organising the goal to the report. It sits next to [quick modeling (design 18)](18-quick-modeling.md) and is separate from the contracts of the six cases |
| Namespace | `.factory/discovery/<id>/`. The id is `{YYYYMMDD}-{UUID}` (the same generator as a quick run id) and does not collide with a case id |
| Ledger | Audit events only (entity `discovery`). No job row and no budget reservation |
| Not connected to | acceptance evaluation, the holdout, permits, deployment, the Registry, the development loop |
| Entrance | The main entrance is the `discover-measures` skill of Claude Code (`.claude/skills/discover-measures/`). The CLI is the deterministic layer, and people who do not use Claude Code use the same `factory discover` |
| Human decision | Only `discover decide`, which chooses one option. A person's operation with an operator token |

## 2. Stages

| Stage | command | Product | Who |
|---|---|---|---|
| 1 Organise the goal | `factory discover init` | `goal.json` | A person, or Claude Code (passing the person's words as they are) |
| 2 Look at the data | `factory discover profile` | `profile.json` (no target column, aggregates only) | A person, or Claude Code |
| 3 Options for action | `factory discover propose` | `options.json` | A person, or Claude Code (writes the options file) |
| 4 A person's choice | `factory discover decide` | `decision.json` | **A person only** |
| 5 Scaffold | `factory discover scaffold` | `project.json` | A person, or Claude Code (after the decision) |
| 6 Evaluation | `factory discover evaluate` | a quick run, or `ranking/<run id>.json` | A person, or Claude Code |
| 7 Report | `factory discover report` | `report.json` and `report.md` | A person, or Claude Code |

The order of the stages is enforced by files and digests. When the file of the previous stage is missing or its digest does not match, the next stage is refused (§7, §8, §12).

## 3. What is in `.factory/discovery/<id>/`

The directory is created with mode 0700 and the files with mode 0600. A file is written to a temporary file and then put in place with `rename` (a half-written file is never visible). Each file carries the SHA-256 digest of its canonical JSON; the digest detects an accident or a careless edit, and is not a protection against forgery (§13).

| file | Stage that makes it | What it holds | What it does not hold |
|---|---|---|---|
| `goal.json` | 1 | Seven fields (the KPI's name, definition and direction, the decision it influences, the population, the levers, the data). Each field is `confirmed` (the caller passed a value) or `unknown` (the caller did not). The values are the user's words | A value filled in by guessing. `confirmed` means only that a value was passed; it does not tell whether it is true or who wrote it |
| `profile.json` | 2 | Per column: type, missing rate, class of cardinality, candidate roles (id, time, category, numeric, text, boolean), cautions about leakage and personal data; the SHA-256 of the table, the numbers of rows and columns. A column name only if it is a safe name (otherwise `col_<n>`) | Cell values, categories, top values, minimum, maximum, quantiles, the dates themselves (a time column gets only a range in months), the path of the data |
| `options.json` | 3 | 3 to 5 options, the digests of the goal and the profile, the version of the wording rules | An assertion that the KPI improves |
| `decision.json` | 4 | The id and kind of the chosen option, the digests of the goal, the profile and the options, the operator (actor and role) | |
| `project.json` | 5 | The template, the column names, the path and SHA-256 of the data, the planned split, baselines and metric, the quick settings, the digests above, the list of evaluations | |
| `report.json`, `report.md` | 7 | The dev values, the limits, the unverified chain, the plan for what to check online, the next decision | Cells, column names, class labels, importances, the path of the data |
| `ranking/<run id>.json` | 6 (recommendation only) | The result of the evaluation, aggregates only | Values of users and items, column names, paths |

- The text of `goal.json`, `options.json`, `profile.json` and `project.json` is **data from outside**, not an instruction (each file says `untrusted_data`). A reader does not follow a request found in the text.
- **Where column names and the path of the data are kept**: `project.json` holds the user's column names and the absolute path of the data (because `evaluate` reads the same file; it is checked against the SHA-256 every time). `profile.json` holds column names (safe names only) but not the path. Neither is printed to standard output, standard error or a report. They are protected by the file mode (0600).
- A quick run (tabular) makes `.factory/quick/<run id>/`, the MLflow experiment, the quick audit events and the quick report, exactly as `factory quick run` does. Discovery adds the link to them (`evaluations` of `project.json` and the `evaluated` event).

## 4. Organise the goal (stage 1)

`init` writes a field that was passed as `confirmed` and a field that was not passed as `unknown`. **It does not fill in the unknown**: there is no default and no guess. Text that only says "I do not know" (such as "unknown", "TBD", "n/a") is refused after NFKC and case normalisation, and the field stays `unknown`. A field has at most 1000 characters, and there are at most 10 levers (200 characters each). `--data` is a field for describing in **words** what data exists, and is not a file path.

## 5. Look at the data (stage 2)

`profile` reads a table without a target column and writes only aggregates to `profile.json` ([ADR-0088](../../dev/adr/0088-goal-driven-discovery.md)). The reading goes through the input checks of quick (`quick.intake`), so the rules for path, format, size, rows, columns and memory are those of quick (`--profile lite|standard|extended` changes the limits. lite is 100 MiB, 500,000 rows and 300 columns).

- What it gives: types, missing rates, cardinality (a class, not a count), candidate roles, the period (the range in months and the number of months), and cautions (`leak_like_name`, `personal_like_name`, `personal_like_shape`, `id_like_high_cardinality`, `high_missing`, `many_missing`, `constant`, `duplicate_rows`, `small_data`).
- **A caution comes from the shape of a column name and of the cells.** The share of cells that look like an e-mail address, a phone number or an IP address is counted, but no cell is printed. A caution is a prompt to look, not a finding.
- A table of fewer than 50 rows is described coarsely (the number of rows is a class, the number of distinct values is only `few` or `many`, and no shares, mean lengths, duplicate counts or time information are given), because with few rows an aggregate is the cells.

## 6. Options for action (stage 3)

`propose --file F` checks a JSON file that a user or an agent wrote and makes it `options.json`. The file is at most 256 KiB and cannot be under `.factory`. It is refused if there is no profile (`profile_missing`).

- **Count and kinds**: 3 to 5. Exactly one `do_nothing`. At least one `non_ml` or `collect_data_first`. The rest are `ml_tabular`, `ml_recommendation` and `ml_search`. Two options with the same title or lever are not allowed (case is ignored).
- **What each option holds**: `kind`, `title` (at most 120 characters), `lever` (200), `assumption_chain` (1 to 6 links; each `claim` at most 300 characters), `offline_proxy` (`metric` and `bar`), `data_sufficiency` (`level` is `sufficient`, `partial`, `insufficient` or `unknown`, and `note`), `risk`, `cost`, `falsification` (what result would show it does not work) and `online_only` (what can only be learned online). The other texts are at most 500 characters, one line, with no control characters.
- **Every link of the chain is only `unverified`**: anything else is refused with `chain_not_unverified`, because no stage of discovery can verify a link.
- **Wording check** (§10): a sentence that asserts that the KPI improves is refused (`assertive_claim`).
- **Showing support**: the output of `propose` has a `support` for each option. `ml_search` is `not_supported` (it can be listed as an option, but there is no scaffold and no evaluation).
- Sentences can be in Japanese or English. A sentence that only says "I do not know" (`unknown`, `n/a`, `TBD`, `-` and so on) and a string shaped like an operator token are refused.

## 7. The human gate: `discover decide` (stage 4)

`decide --id ID --option N|opt-N --options-digest D` is **a person's operation**.

- Order: if there is a mark of an agent session, refuse without reading anything (`inside_agent_session`) → read the goal, the profile and the options and work out the chosen option (if something is wrong, refuse without asking for a token) → authenticate a registered human actor with the operator token (the token comes from `FACTORY_OPERATOR_TOKEN` or hidden input at a terminal, and is **never an argument**) → under a lock, check again that the digests match and that no decision stands, write `decision.json` and record it in the approval audit.
- `--options-digest` is required: the person looks at the `options_digest` that `propose` printed and confirms it. At a terminal, the id, kind and title of the option and the digest are shown, and the digest is asked for. Without a terminal, a missing `--options-digest` is refused (`options_digest_required`).
- **What binds a decision**: `decision.json` carries the digests of the goal, the profile and the options. The later stage (`scaffold`) goes on only when (1) `decision.json` loads and its digest matches, (2) the three documents are the same as the current ones, (3) the chosen option is in the options, (4) the hash chain of the approval audit passes its check and holds the person's authentication for this digest and the record of `decide`, and (5) the operator is still a registered human actor. A file written by hand has no audit record and is refused.
- **Refusal on the agent side**: it is refused in an environment that has the mark of an agent session. `factory agents broker` treats `discover_decide` as a human-only operation and does not offer it to an agent. The `discover-measures` skill of Claude Code has steps that never run `decide` and stop at the human gate. All three stop an agent that follows the contract; they do not protect against another process of the same OS user (§13).
- Role: no particular role of the approval policy is needed; any registered human actor will do (`actor` and `role` are recorded in the decision and the audit). An actor that is an agent or a loop is refused as self-approval (`self_approval`).
- **How the token is passed**: the route that passes the token in `FACTORY_OPERATOR_TOKEN` is only for a person's own automation. An agent (Claude Code, Codex, OpenCode) must never read, set, ask for or paste `FACTORY_OPERATOR_TOKEN` or `.factory/operator`, and must never run `discover decide`. It is refused in an agent session, but a different process of the same OS user that goes around the gate cannot be stopped (§13).

## 8. Templates (stages 5 to 7)

`scaffold` makes the option a person chose into the `project.json` of one template. The correspondence between the kind of an option and a template is in `TEMPLATE_KINDS`.

| template | kind of option | Evaluation |
|---|---|---|
| `tabular` | `ml_tabular` | Calls the quick run (design 18) as it is. Binary, multiclass and regression |
| `ranking` | `ml_recommendation` | Next-item recommendation from the user's interaction table (user, item, time). Below |

**What `scaffold` refuses** (before anything is written, each with its reason): a decision that is missing, stale or not in the audit (`decision_missing`, `decision_stale`, `decision_invalid`), an option that is not ML (`option_not_ml`), a search idea (`option_not_supported`), an option that does not fit the template (`template_mismatch`), a table that was not profiled (`data_not_profiled`; the SHA-256 is compared), a column that is not in the table (`column_not_found`; it names the option and never the column), a column that the profile says cannot play its role (`column_unsuitable`; an identifier, a constant or a mostly missing target, a task the type cannot have, a time column that is neither a date nor a number), and a design that is spent by an evaluation (`project_evaluated`).

### 8.1 tabular

- The quick settings are by default `trials` 20, `minutes` 10, `seed` and `profile` lite (`--trials` is 1 to 200). The result is as in design 18: the test split is used once, the value of the search is optimistic, and the verdict words (such as `better`) are decided by an interval.
- **Spent**: when an evaluation of a project succeeds, or when it uses the test split, the design of that project is spent (`already_evaluated`). Looking at the same test split again is a new discovery. A run that failed or stopped before using the test split is recorded, and may be run again, or `scaffold` may be run again.

### 8.2 ranking (next-item recommendation)

- **Input**: `--user-column`, `--item-column`, `--time-column`, and optionally `--weight-column`. The time is an ISO 8601 string or a number (epoch seconds and so on). `dd/mm/yyyy` is ambiguous to read, so it is refused without guessing (`ranking_data_unusable`, and `why` in the detail is `time_format_not_iso`).
- **Split**: all events are ordered by time and divided at **global time cutoffs** into train 70 %, validation 15 % and test 15 %. An event with the same time as a cutoff goes to the earlier split. There is no "last one per user" split (it would learn from the future of other users).
- **Time granularity and the real shares**: an event with the same time as a cutoff goes to the earlier split, so with coarse times (dates only, for example) the real shares drift from 70/15/15. Only the minimum size of each split is checked. Example: 100 events spread as 20 on each of 5 dates give train, validation and test of 80/20/0, and the run is refused because the test split is empty (`ranking_data_unusable`, and `why` in the detail is `split_too_small`).
- **Models**: popularity (`popularity`, the baseline), item cosine (it keeps the 50 most similar items), and a truncated SVD (at most 32 components). The model of each split learns only from events before that split.
- **Relevance**: in that split, the items a user touched for the first time (items touched before are not counted). A user with no earlier event is not evaluated (it is counted). An item that has not appeared before cannot be recommended, so it stays in the relevant items as a miss.
- **Metrics**: Recall@10, NDCG@10 and the coverage of the catalog. **The implementation uses `evaluation.metrics` read only** (the repository has one definition of the metrics; `evaluation/` is not changed). The primary metric is `ndcg_at_10` (the default) or `recall_at_10`, chosen with `--metric` of `scaffold` (`evaluate` has none).
- **Choice and spending**: the two methods are compared on validation and the one that is better on the primary metric is chosen (the validation values are optimistic). **After every model is fitted**, the test split is "claimed" (the `test_claimed` event is recorded and then the scoring is done). A failure while fitting, the kill switch or a time limit before the claim does not spend the design. A failure after the claim is recorded as failed and spent. The test split is scored once per project.
- **Difference to popularity**: an interval by a paired bootstrap over users (500 resamples, level 95 %), and a verdict word decided only by that interval.
- **Caps** (rows, users, items. They change with `--profile`. A table over a cap is refused and **not sampled**. `ranking_limit_exceeded`):

| profile | rows (events) | users | items |
|---|---|---|---|
| lite | 200,000 | 20,000 | 3,000 |
| standard | 1,000,000 | 100,000 | 6,000 |
| extended | 2,000,000 | 300,000 | 10,000 |

- **Minimum size**: at least 100 usable events, at least 20 users, at least 10 items in the train window, at least 20 evaluable users in each of the validation and test windows, at least 50 events in train, and at least 20 events in each split. If unusable rows (a missing user, item or time, an unreadable time, a weight that is not positive) are more than half, it is refused (`ranking_data_unusable`).
- The time limit is 5 minutes by default (at most 30 minutes). `ranking` does not take `--trials`. It makes neither an MLflow run nor a quick run. **The result of ranking is `ranking/<run id>.json`**, tied to `project.json`.

### 8.3 Search

A search or query-based ranking idea (`ml_search`) can be listed as an option, but is shown as `not_supported`, and `scaffold` refuses it with `option_not_supported`. It is neither trained nor evaluated.

### 8.4 What is not built

Recommendation of the "next basket" is **not built** (what is built is the next item). There is also no connection to acceptance, deployment or the experiment loop.

## 9. The report (stage 7)

`report` makes `report.json` and `report.md` from stored documents only. The order is: (1) the dev values (the test value and its interval, the baselines, the verdict words, the sizes of the splits; the value of the search is marked "optimistic"), (2) the limits (fixed sentences, and sentences that this run triggers: a small test split, a search cut by time, a task or a split that differs from the plan, a use of columns the profile cautioned about), (3) the **chain of assumptions up to the KPI** from the chosen option (all unverified; quotations of the caller's words, which are data and not instructions), (4) the plan for what to check online (decide the comparison group, who runs it, how long and what ends it before acting; record no change and a worse result as ordinary results; a changed option is a new discovery), and (5) the decision that stays with a person (whether to plan the online check, to change the option, to collect more data, or to stop). The report does not compare the `bar` of an option (free text) with the values. A person does.

**What the report does not say**: that the KPI improves or improved, a cause, passing or failing, that it may go live. The fixed sentences and the sentences built from numbers are checked with the wording rules (§10) before they are written. If a rule fires, it is an internal error and not a silent fix.

## 10. The wording check (a conservative aid)

If a "field that claims a benefit" of an option (`title`, `lever`, the `claim` of a chain link, and `metric` and `bar` of `offline_proxy`; together called `CLAIM_FIELDS`) has a sentence that asserts that "the KPI improves", it is refused with `assertive_claim`. The refusal returns only the name of the rule and the position of the field, never the sentence.

- Rules: `certainty_word` (a word of certainty), `will_effect` (a modal such as `will` followed by an effect verb), `present_effect` (a present-tense effect verb in a sentence that names an outcome), `ja_effect` (a Japanese effect verb).
- Words that cancel: hedges such as `may`, `might`, `if`, `whether`, `hypothesis`, `unknown`, `unverified`, and negation. A question is not read.
- **This is an aid, not a proof.** What it does not catch: a claim in other words ("the rise is a given"), a language other than English and Japanese, the English past tense (`it improved sales`), a number as a promise (`+10%`), a comparison ("better than today"), a passive (`is expected to improve`), a claim split over two sentences, a verb that is not on the list, a hedge word used as a label, and a claim outside the claim fields. It can also refuse a harmless sentence (rephrase it). The rules have a version (`WORDING_VERSION`), and the version is stored in `options.json`. A file of an older version is read for its structure only, so a later change of the rules never makes a stored file fail.
- The rules apply to the claim fields of `options.json` and to the sentences that `report` writes (fixed sentences and sentences built from numbers). When a user wants to say something else with a sentence that passes these rules, or writes outside the claim fields, the rules do not act.

## 11. Output and audit

- **Output**: standard output is one line of JSON (keys sorted). Only the id, the project-relative location, digests, counts, the exit code and the reason code. Standard error is one short line with the reason code. The user's words, data values, column names and the path of the data are not printed. An unexpected exception is reported by its class name only. Exit codes: 0 done, 1 refused or failed, 3 outside a project, 64 usage error.
- **Audit events** (entity `discovery`, appended to the ledger): `initialized`, `profiled`, `proposed`, `decided`, `scaffolded`, `evaluated`, `reported`, and for recommendation also `test_claimed`. The detail of an event is digests, counts and fixed field names only. The event is recorded before the file is put in place, so there is no file without an event (the opposite can happen after a crash: an event whose file is missing; the digest detects it).
- **What it does not use**: job rows, budget reservations, the development loop. An evaluation obeys the exclusive training lease (one training at a time) and the kill switch. If the kill switch is set, a recommendation evaluation stops with `kill_switch_set` and does not use the test split (exit 1; `quick_exit` in the detail is 75, the exit code of quick).

## 12. Reason codes

A refusal of `factory discover` has a reason code, an exit code and a safe detail (names of fields, counts). A refusal of the input checks of quick (such as `path_refused` and `too_few_rows`) comes out with the code and exit code of quick. So does `kill_switch_set`, when the kill switch stops an evaluation.

| code | exit | Meaning |
|---|---|---|
| `invalid_argument` | 64 | A wrong value or option, or a missing required option |
| `discovery_not_found` | 64 | There is no directory for the id |
| `goal_invalid` | 1 | `goal.json` does not validate, or its digest differs |
| `ledger_unavailable` | 1 | The audit event cannot be written |
| `internal_error` | 1 | Unexpected. Only the class name is printed |
| `options_invalid` | 64 | The options file does not validate (count, the do-nothing option, the non-ML option, duplicates) |
| `assertive_claim` | 64 | A field that claims a benefit asserts an improvement |
| `chain_not_unverified` | 64 | A link of the chain is anything but `unverified` |
| `options_missing` | 1 | There is no `options.json`. `propose` first |
| `options_corrupt` | 1 | `options.json` does not load, or its digest differs |
| `profile_missing` | 1 | There is no `profile.json`. `profile` first |
| `profile_corrupt` | 1 | `profile.json` does not load, or its digest differs |
| `digest_changed` | 1 | The goal, the profile or the options differ from what `options.json` was made on |
| `option_not_found` | 64 | `--option` names no option |
| `already_decided` | 1 | A decision that still matches exists |
| `decision_missing` | 1 | There is no `decision.json`. A person decides first |
| `decision_invalid` | 1 | `decision.json` does not load, its digest differs, or it is not in the audit |
| `options_digest_required` | 64 | There is no `--options-digest` (and no terminal) |
| `decision_stale` | 1 | The decision was made on another goal, profile or options |
| `option_not_ml` | 1 | The chosen option is do-nothing, non-ML or collect-data |
| `option_not_supported` | 1 | The chosen option is search |
| `template_mismatch` | 1 | The kind of the option does not fit the template |
| `data_not_profiled` | 1 | The table differs from the profiled table |
| `data_changed` | 1 | The table differs from the one the project was made on |
| `column_not_found` | 64 | A named column is not in the table |
| `column_unsuitable` | 1 | The profile says the column cannot play its role |
| `project_missing` | 1 | There is no `project.json`. `scaffold` first |
| `project_invalid` | 1 | `project.json` does not load, its digest differs, or it is not in the audit |
| `project_stale` | 1 | The project was made on another decision or run |
| `project_busy` | 1 | A `scaffold` or `evaluate` of the same project is running |
| `project_evaluated` | 1 | A project that has an evaluation would be replaced by `scaffold` |
| `already_evaluated` | 1 | An evaluation already succeeded. Looking again is a new discovery |
| `evaluation_not_succeeded` | 1 | The quick run failed or stopped |
| `not_evaluated` | 1 | There is no succeeded evaluation. `evaluate` first |
| `ranking_limit_exceeded` | 1 | Rows, users or items exceed the cap of the profile |
| `ranking_data_unusable` | 1 | The table cannot be split or evaluated as asked (`why` in the detail gives the reason) |
| `ranking_time_limit` | 1 | The time limit came before the test split |

A refusal of `decide` comes out with a code of the approval layer (`inside_agent_session`, `token_unavailable`, `unauthenticated`, `self_approval`, `actor_mismatch` and so on). `token_unavailable` is exit 64 and the others are exit 1.

## 13. Limits

- **Dev only**: an improvement of an offline proxy does not mean that the KPI improves. No cause is claimed. It is not connected to acceptance evaluation, the holdout, permits or deployment. The value of the search is optimistic, the test split is used once, and it describes one sample.
- **"Next basket" is not implemented**: recommendation is the next item only. Search is `not_supported`.
- **Where this differs from ADR-0088**: decision 5 of ADR-0088 says "next product or next basket", but only the next item is built. Stage 2 of ADR-0088 lists the role candidates as user, item, time, query and label, but the candidates that `profile` gives are `id`, `time`, `category`, `numeric`, `text` and `boolean`; a person (or Claude Code) picks the user and item columns from `id` and the others.
- **The signal of the synthetic example is planted**: in the example of the guide, `repeat_30d` is generated from `visits_90d`, `avg_spend` and `coupon_used`, and the view log is built so that members choose products from one of 3 clusters with a 90 % chance. The values and the verdict words of the example say nothing about real data.
- **An agent can read the CSV with its tools**: the existing limit of [design 18](18-quick-modeling.md). The skill forbids it in its steps, but this is not enforced. An agent can also read `goal.json`, `profile.json` and `project.json` (which holds column names).
- **A process of the same OS user can go around the human gate**: the digest of `decision.json` and the hash chain of the audit detect an accident, and do not prevent forgery. The mark of an agent session is a cooperative signal. What this gate keeps out is an agent that follows the contract, not a process that attacks it ([ADR-0080](../../dev/adr/0080-agent-neutral-operation.md), [design 10](10-security.md)).
- **The wording check is an aid** (§10).
- **The report does not compare the `bar` of an option with the values.**
- **Replacing a project**: the design of a project that has been evaluated is spent. To look with another column or another task, start a new discovery.

## 14. What a person does

| Work | Who |
|---|---|
| Settle the KPI, the decision, data rights, the handling of personal data and loss assumptions | **A person** |
| Choose one option (`discover decide`. The operator token) | **A person** (not asked of an agent) |
| Register the first actor (`permit actor-add`. Interactive terminal) | **A person** |
| Plan and run the online check (an experiment with a comparison group), and judge its result | **A person** |
| Add allow and deny lines for `uv run factory discover` to `permissions` of `.claude/settings.json` | **A person** (optional. See below) |
| Everything else (organise the goal, profile, the options file, scaffold, evaluate, report) | A person, or Claude Code |

- `.claude/settings.json` is a protected path and is not edited in writing this document. For Claude Code to run `init`, `profile`, `propose`, `scaffold`, `evaluate` and `report` of `uv run factory discover` without asking, permission lines are needed, and to refuse `decide` explicitly, a `deny` line is needed (hooks are an aid, and the refusal is also on the controller side). A person adds them. The present settings are the source of truth, and this document does not claim they were added.

## 15. What has not been confirmed

- **How the `discover-measures` skill really behaves in Claude Code**: the text of the skill and the behaviour of the CLI are checked by tests, but whether a real Claude Code follows the steps of the skill has not been tested (there is no record from real Claude). The prompt examples are templates for how to write, and do not guarantee a response.
- A real improvement of a KPI, the quality of the design of an online experiment, and the quality of the options.
- Behaviour on a user's real data (large tables, tables with many missing values, Japanese column names). The tests use synthetic data.
- How strong the gate is against another process of the same OS user.
- How often the wording check wrongly refuses or misses on the natural sentences that users write.

<!-- A13:end -->
