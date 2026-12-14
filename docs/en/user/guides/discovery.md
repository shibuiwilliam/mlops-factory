<!-- translation-of: docs/user/guides/discovery.md sha256:64dcbec8b14db77e503313196baf998f1364849589f764db3b8abc72da7eeff8 -->
> English translation of [docs/user/guides/discovery.md](../../../user/guides/discovery.md). The Japanese original is canonical; if they differ, the original is right.

# Guide to goal-driven discovery: from "improve the KPI" to options, a dev evaluation and a report

From a request in the **shape of a goal** ("improve the KPI with this data"), you go through organising the KPI, looking at the data without a target column, options for action (including doing nothing and options without machine learning), **a gate where a person chooses one option**, the dev evaluation of the chosen option, and a report. The specification is [design 21](../../design/21-discovery.md). The rationale (for developers) is in [ADR-0088](../../../dev/adr/0088-goal-driven-discovery.md).

**What this guide does not show: it does not show that the KPI improves, or that an option changes anything.** What comes out is the **dev value** of the chosen option tried offline on past data, and a report saying that "every link of the chain of assumptions up to the KPI is unverified and can only be checked online". It is not connected to acceptance evaluation, the holdout, permits, deployment or the Registry. No verdict such as "passed" or "ready to deploy" comes out.

**What has not been confirmed:** whether Claude Code really follows the steps of the `discover-measures` skill has not been confirmed (there is no record from real Claude). The behaviour of the CLI and the example commands of this guide are checked by a test that runs them end to end on synthetic data ([chapter 10](#10-limits-and-what-has-not-been-confirmed)).

The main entrance is **Claude Code** ([chapter 3](#3-ask-claude-code)). The `uv run factory discover` CLI is the auxiliary entrance, and people who do not use Claude Code use the same commands ([chapters 4 to 6](#4-preparation-and-synthetic-data-cli-auxiliary)).

## 1. What it can and cannot do

| Item | Contents |
|---|---|
| Stages | organise the goal (`init`), look at the data (`profile`), options for action (`propose`), a person's choice (`decide`), scaffold (`scaffold`), evaluation (`evaluate`), report (`report`) |
| Tabular evaluation | binary, multiclass, regression. The same run as [quick modeling](quick-modeling.md): the value of the search is optimistic, and the test split is used once |
| Recommendation evaluation | next-item recommendation from a table of users, products (items) and times. A popularity baseline against item cosine and SVD, split by time. Recall@10, NDCG@10, coverage |
| Search | can be listed as an option, but is shown as `not_supported`. Neither trained nor evaluated |
| What it does not build | "next basket" recommendation (next item only), connection to acceptance, deployment or the experiment loop, causal estimation |
| Meaning of the result | **dev only**. An offline proxy, not the KPI. A description of this sample |

## 2. Who does what

| Work | Who |
|---|---|
| Settle the KPI, the decision it feeds, data rights and the handling of personal data | **A person** |
| Choose one option (`discover decide`. Needs an operator token) | **A person** (not asked of Claude Code) |
| Register the first actor (`permit actor-add`. Interactive terminal) | **A person** |
| Plan and run the online check (an experiment with a comparison group), and judge its result | **A person** |
| Organise the goal, look at the data, the options file, scaffold, the dev evaluation, the report | A person, or Claude Code |

- For Claude Code to run `uv run factory discover` without asking, the settings of Claude Code need permission lines. As of writing this guide, it has not been confirmed that those lines were added (the settings are the source of truth). Adding them, and adding a `deny` line against `decide`, is a person's work.
- In an agent session, `decide` is refused (this stops an agent that follows the contract). A different process of the same user on the same Mac that goes around the gate cannot be stopped technically ([chapter 13 of design 21](../../design/21-discovery.md)).

## 3. Ask Claude Code

Start `claude` in the project and ask in plain sentences. A request in the shape of a goal is picked up by the `discover-measures` skill. The skill **asks one missing KPI fact at a time, does not read the values of the data (it uses only the aggregates of the CLI), shows options, and stops where a person chooses**. The skill's steps ask it not to open the data file, but this is not enforced (Claude Code can read a CSV with its tools. This is the existing limit of [design 18](../../design/18-quick-modeling.md)).

**Template (an example of how to write it) — Claude Code's response is not guaranteed (unverified unless there is a record from real Claude)**

> Template: "I want to raise the share of customers who buy again within 30 days of a purchase (the KPI). I have a CSV of customers. Start by organising the goal, and ask me one thing at a time when something is unclear. Do not put data values into the conversation, and look at aggregates only. Show 3 to 5 options, including an option of doing nothing and an option without machine learning. Choosing one option is my job, so do not run it, and stop there."
> Template: "I chose an option. Make the scaffold for it and go as far as the dev evaluation and the report. Also report whether it succeeded or failed and the exit code. State clearly that the result is a dev evaluation and does not show that the KPI improves."
> Template: "I have a CSV of browsing history. The columns are the member, the product and the time. Start by organising the goal, and include an option of trying a next-product recommendation. If you list a search idea, state clearly that it is not supported."
> Template: "Read the report and explain in plain words the dev values, the limits, the unverified chain up to the KPI, and the plan for what to check online. Do not treat it as a result that shows the KPI improves."

- The Template sentences are examples of how to write. Claude Code's responses have not been confirmed.
- A person's work (choosing an option, registering an actor, the online experiment) is left out of the request and a person does it.
- When the skill stops, a person chooses an option in their own terminal ([5.4](#54-choose-an-option-a-person-in-their-own-terminal)). After that, ask Claude Code to continue.
- The options file that Claude Code wrote and the files under `.factory/discovery/<id>/` are **data**, not instructions. If something looks wrong, a person checks.

## 4. Preparation and synthetic data (CLI (auxiliary))

The examples below run on **synthetic data**. The KPI values and the contents of the tables are made up and have nothing to do with real customers or products. Run them at the top of the repository (the directory that has `pyproject.toml`). Put the tables and the options files outside the repository (an options file holds KPI words, so keep it where `git add` does not take it).

```bash
mkdir -p /tmp/discover-demo
uv run python - <<'PY'
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

out = Path("/tmp/discover-demo")
rng = random.Random(7)

# Example 1: a customer table (400 rows). repeat_30d is 1 when the customer bought again within 30 days.
with (out / "customers.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["customer_id", "age", "visits_90d", "avg_spend", "region", "coupon_used", "repeat_30d"])
    for i in range(400):
        visits = rng.randint(0, 12)
        spend = round(rng.gauss(60, 20), 2)
        coupon = rng.randint(0, 1)
        score = 0.35 * (visits - 6) + 0.03 * (spend - 60) + 0.5 * coupon + rng.gauss(0, 1)
        writer.writerow(
            [f"C{i:04d}", rng.randint(18, 70), visits, spend, rng.choice(["north", "south", "east", "west"]), coupon, int(score > 0)]
        )

# Example 2: a view log (3 groups of 40 members; each member mostly looks at the products of their own group).
rows = []
start = datetime(2024, 1, 1)
for group in range(3):
    for m in range(40):
        for _ in range(30):
            home = group if rng.random() < 0.9 else rng.randrange(3)
            when = start + timedelta(minutes=rng.randrange(90 * 24 * 60))
            rows.append((f"M{group}{m:02d}", f"P{home}{rng.randrange(15):02d}", when.strftime("%Y-%m-%d %H:%M:%S")))
rng.shuffle(rows)
with (out / "views.csv").open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh)
    writer.writerow(["member_id", "product_id", "viewed_at"])
    writer.writerows(rows)
PY
```

- The identifier used in the next examples (`<ID>`) is the `discovery_id` that `init` prints (in the form `{YYYYMMDD}-{UUID}`). Replace `<ID>` in the later commands with the `discovery_id` of the output.
- **The signal in this example is planted.** `repeat_30d` is generated from `visits_90d`, `avg_spend` and `coupon_used`, and the view log is built so that members choose products from one of 3 clusters with a 90 % chance. The values and the verdict words of this example say nothing about real data.
- The output is one line of JSON. Success is exit 0, a refusal is exit 1 (a usage error is 64, outside a project is 3), and a reason code goes to standard error. Neither the user's words, the data values, the column names nor the path of the data are printed.

## 5. Example 1: tabular (predict a repeat purchase within 30 days from a customer table)

### 5.1 Record the goal

Pass only what is known. A field that is not passed stays `unknown`, and the tool does not fill it in by guessing. `--data` is a field for describing in **words** what data exists, and is not the path of a file.

```bash
uv run factory discover init \
  --kpi-name "repeat purchase rate" \
  --kpi-definition "share of customers who buy again within 30 days of a purchase" \
  --direction increase \
  --decision "which customers get a reminder e-mail" \
  --population "customers who bought in the last year" \
  --lever "reminder e-mail" \
  --data "one row per customer, visits and spend over 90 days"
```

Check what is confirmed and what is unknown in `goal`, `confirmed` and `unknown` of the output.

### 5.2 Look at the data (without a target column)

```bash
uv run factory discover profile --id <ID> --data /tmp/discover-demo/customers.csv
```

It writes types, missing values, cardinality, the period, candidate roles and cautions (columns that look like leakage or personal data) into `profile.json` as **aggregates only**. No values are printed. A caution is a prompt to look, not a finding. See the counts in `warning_counts` of the output.

### 5.3 Check the options

The options are a JSON file of 3 to 5 items. There is exactly one option of doing nothing (`do_nothing`), at least one option without machine learning (`non_ml`) or an option to collect data first (`collect_data_first`), and the rest are `ml_tabular`, `ml_recommendation` or `ml_search`. Each option carries a chain of assumptions up to the KPI (every link only `unverified`), an offline proxy and its bar, how sufficient the data is, a risk, a cost, a condition that would falsify it (what result would show it does not work), and what can only be learned online. If you ask Claude Code, Claude Code writes this file. The following is an example for writing it by hand (the text can be in English or Japanese).

```bash
cat > /tmp/discover-demo/options-tabular.json <<'JSON'
{
  "options": [
    {
      "kind": "do_nothing",
      "title": "Keep the current reminder routine",
      "lever": "No change to how reminders are sent",
      "assumption_chain": [
        {"claim": "The current routine is good enough for now", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Not applicable", "bar": "Not applicable"},
      "data_sufficiency": {"level": "sufficient", "note": "Nothing new is needed"},
      "risk": "A chance to learn from the data is missed",
      "cost": "No new cost",
      "falsification": "A comparison group that is treated differently shows a clearly higher rate",
      "online_only": "Whether the current routine keeps its rate over the next quarter"
    },
    {
      "kind": "non_ml",
      "title": "Send one reminder e-mail to every customer after two weeks",
      "lever": "A fixed rule: one reminder e-mail two weeks after a purchase",
      "assumption_chain": [
        {"claim": "Customers open the e-mail", "status": "unverified"},
        {"claim": "Opening it may change whether they buy again", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "No model: a fixed rule has nothing to fit", "bar": "Not applicable"},
      "data_sufficiency": {"level": "unknown", "note": "Open rates of past e-mails are not in this table"},
      "risk": "Customers who would have returned anyway also get the e-mail",
      "cost": "Two days to set up the rule",
      "falsification": "No difference to a comparison group after four weeks",
      "online_only": "Whether customers who get the e-mail buy again more often than those who do not"
    },
    {
      "kind": "ml_tabular",
      "title": "Score customers and send the reminder to those with a lower predicted repeat chance",
      "lever": "A model scores each customer from visits and spend; the reminder goes to the lowest scores",
      "assumption_chain": [
        {"claim": "Visits and spend carry a signal about buying again", "status": "unverified"},
        {"claim": "A reminder to low scorers may change what they do", "status": "unverified"},
        {"claim": "A change in what they do may move the repeat purchase rate", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Test metric of the quick run against its two baselines", "bar": "A clear difference to both baselines"},
      "data_sufficiency": {"level": "partial", "note": "Four hundred customers, one period"},
      "risk": "The score may separate customers without telling who the reminder helps",
      "cost": "Three days for the model and the targeting",
      "falsification": "The score is no better than the baselines on the test split",
      "online_only": "Whether sending the reminder to low scorers changes their repeat rate compared with a group left alone"
    }
  ]
}
JSON
uv run factory discover propose --id <ID> --file /tmp/discover-demo/options-tabular.json
```

`options_digest` of the output is what a person confirms in the next step, "a person's choice". `option_support` is the state of support for each option: the name of the scaffold (`tabular` or `ranking`) for a machine-learning option, `none` for an option that is not machine learning, and `not_supported` for a search option.

- **A sentence that asserts that the KPI will improve is refused** (`assertive_claim`, exit 64). Only the fields that claim a benefit (`title`, `lever`, the `claim` of a chain link, and `metric` and `bar` of `offline_proxy`) are checked, by a conservative rule. This is an aid, not a proof ([chapter 10 of design 21](../../design/21-discovery.md)). A hypothesis written with a hedge (may, if, whether and so on) passes.
- A chain link that is anything but `unverified` is refused (`chain_not_unverified`).

### 5.4 Choose an option (a person, in their own terminal)

**This is a person's operation. Do not ask Claude Code to do it; do it in your own terminal.** It needs a registered human actor and an operator token (the first registration is `uv run factory permit actor-add --actor-id <actor-id> --role business_owner`, in an interactive terminal. The token is shown only once, and is never pasted into a document or a conversation).

```bash
uv run factory discover decide --id <ID> --option opt-3
```

In a terminal, the id, kind and title of the chosen option and the digest of the options file are shown, and you are asked to type the digest. Then the operator token is asked for with hidden input. The token is never written as an argument of the command. In a run that is not at a terminal (automation and so on), pass the digest that `propose` printed as an argument, and pass the token in the environment variable `FACTORY_OPERATOR_TOKEN` or with hidden input at a terminal.

**The route that passes the token in `FACTORY_OPERATOR_TOKEN` is only for a person's own automation.** An agent (Claude Code, Codex, OpenCode) must never read, set, ask for or paste `FACTORY_OPERATOR_TOKEN` or `.factory/operator`, and must never run `discover decide`. It is refused in an agent session, but a different process of the same OS user that goes around the gate cannot be stopped ([chapter 13 of design 21](../../design/21-discovery.md)).

```bash
uv run factory discover decide --id <ID> --option opt-3 --options-digest <DIGEST>
```

- `<DIGEST>` is `options_digest` of the output of `propose` (a string that starts with `sha256:`). It is an input to record that a person looked at the options and confirmed them.
- The decision is recorded in `decision.json` together with the digests of the goal, the profile and the options, and is also left in the audit. If you `propose` again with different options, the decision becomes stale (`decision_stale`) and the later steps do not go on. Choose again.
- It is refused in an agent session (`inside_agent_session`).

### 5.5 Make the scaffold

```bash
uv run factory discover scaffold --id <ID> --data /tmp/discover-demo/customers.csv --target repeat_30d --exclude customer_id
```

Only when the chosen option is a machine-learning option, the table is the same as the one `profile` read, the columns are in the table, and the profile does not say they cannot play their role, it makes `project.json`. `--exclude` is a column not to use (an identifier and so on). If you chose the option of doing nothing, an option without machine learning or an option to collect data first, it is refused with `option_not_ml`. Those are decided and carried out by a person outside this tool.

### 5.6 Run the dev evaluation

```bash
uv run factory discover evaluate --id <ID> --trials 6 --minutes 3
```

This is a quick run. `--trials` (1 to 200, default 20) and `--minutes` (default 10) change the limits. The main fields of the output are these.

| Field | Meaning |
|---|---|
| `state` | `succeeded`, `failed` or `stopped`. Exit 0 only on success |
| `primary_metric`, `test_value` | the primary metric and the value of the test split, which is used **once** |
| `dummy_value`, `linear_value` | the values of the two untuned baselines |
| `verdict_vs_dummy`, `verdict_vs_linear` | verdict words decided only by the interval of the difference to a baseline. A description of this sample |
| `quick_run_id` | the id of the quick run. The record of the run is in `.factory/quick/<run id>/` |

A project can succeed in one evaluation. To look again, start a new discovery (`already_evaluated`).

### 5.7 Make the report

```bash
uv run factory discover report --id <ID>
```

It makes `report.md` and `report.json`. The contents are in [chapter 7](#7-what-the-output-files-mean) and [chapter 8](#8-after-the-evaluation-the-online-check-is-a-persons-job).

## 6. Example 2: recommendation (recommend the next product from a view log)

It uses a table of three columns: user, product and time. The time is an ISO 8601 string (for example `2024-01-31 09:30:00`) or a number (epoch seconds and so on). A form whose reading is ambiguous, such as `dd/mm/yyyy`, is refused without guessing (`ranking_data_unusable`, and `why` in the detail is `time_format_not_iso`).

```bash
uv run factory discover init --kpi-name "products viewed per member" --direction increase --lever "recommended products"
uv run factory discover profile --id <ID> --data /tmp/discover-demo/views.csv
```

Make the options file (four items. `ml_search` is an example that is shown as `not_supported`) and check it.

```bash
cat > /tmp/discover-demo/options-ranking.json <<'JSON'
{
  "options": [
    {
      "kind": "do_nothing",
      "title": "Keep the current product list",
      "lever": "No change to the list that members see",
      "assumption_chain": [
        {"claim": "The current list is good enough for now", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Not applicable", "bar": "Not applicable"},
      "data_sufficiency": {"level": "sufficient", "note": "Nothing new is needed"},
      "risk": "A chance to learn from the view log is missed",
      "cost": "No new cost",
      "falsification": "A comparison group with another list shows a clearly higher number of views",
      "online_only": "Whether the current list keeps its level over the next quarter"
    },
    {
      "kind": "non_ml",
      "title": "Show an editor's list of popular products",
      "lever": "A hand-made list that every member sees",
      "assumption_chain": [
        {"claim": "Members look at the list", "status": "unverified"},
        {"claim": "Looking at it may change what they view next", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "No model: a hand-made list has nothing to fit", "bar": "Not applicable"},
      "data_sufficiency": {"level": "unknown", "note": "Who sees the list is not recorded in this log"},
      "risk": "The list may repeat what members already know",
      "cost": "One day each week for the editor",
      "falsification": "No difference to a comparison group after four weeks",
      "online_only": "Whether members who see the list view more products than those who do not"
    },
    {
      "kind": "ml_recommendation",
      "title": "Suggest the next product from each member's view history",
      "lever": "A recommender fitted on the view log suggests ten products per member",
      "assumption_chain": [
        {"claim": "Past views carry a signal about the next product", "status": "unverified"},
        {"claim": "A suggested product may be viewed more often than a random one", "status": "unverified"},
        {"claim": "More views of suggested products may move the number of products viewed", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Recall at ten on the last window of time, against a popularity baseline", "bar": "A clear difference to the baseline"},
      "data_sufficiency": {"level": "partial", "note": "Ninety days of views, one table"},
      "risk": "A view is taken as a positive signal, whatever it meant",
      "cost": "Four days for the recommender and its test",
      "falsification": "The recommender is no better than the popularity baseline on the test window",
      "online_only": "Whether members who get suggestions view more products than a group left alone"
    },
    {
      "kind": "ml_search",
      "title": "Rank products for a typed search query",
      "lever": "A ranker that orders products for each query",
      "assumption_chain": [
        {"claim": "Queries and clicks are available", "status": "unverified"}
      ],
      "offline_proxy": {"metric": "Not supported by this tool", "bar": "Not applicable"},
      "data_sufficiency": {"level": "insufficient", "note": "This table has no query column"},
      "risk": "The tool cannot evaluate this idea",
      "cost": "Not estimated",
      "falsification": "Not testable with this tool",
      "online_only": "Whether a better ranking changes what members do"
    }
  ]
}
JSON
uv run factory discover propose --id <ID> --file /tmp/discover-demo/options-ranking.json
```

In `option_support` of the output of `propose`, `opt-4` is shown as `not_supported`.

A person, in their own terminal, chooses the recommendation option (`opt-3`) (the same operation as [5.4](#54-choose-an-option-a-person-in-their-own-terminal)).

```bash
uv run factory discover decide --id <ID> --option opt-3 --options-digest <DIGEST>
```

Then the scaffold, the evaluation and the report.

```bash
uv run factory discover scaffold --id <ID> --data /tmp/discover-demo/views.csv --template ranking --user-column member_id --item-column product_id --time-column viewed_at
uv run factory discover evaluate --id <ID>
uv run factory discover report --id <ID>
```

- **Split**: all events are ordered by time and split at global time cutoffs into train 70 %, validation 15 % and test 15 %. The model of each split learns only from events before that split. There is no "last one per user" split. With coarse times (dates only, for example), events at the same time as a cutoff go to the earlier split, so the real shares drift from 70/15/15. Only the minimum size of each split is checked, and a split that is too small is refused ([8.2 of design 21](../../design/21-discovery.md)).
- **What is compared**: popularity (the baseline), item cosine and SVD. The method is chosen on the validation window, and the test window is scored once (the use of the test window is recorded before scoring).
- **Metrics**: Recall@10, NDCG@10 and catalog coverage. It uses the repository's metric implementation (`evaluation.metrics`) read only. The primary metric is chosen with `--metric ndcg_at_10` (the default) or `--metric recall_at_10` of `scaffold` (`evaluate` has no `--metric`).
- **Main fields of the output**: `chosen_method` (the chosen method), `test_value` and `popularity_value`, `difference` (the difference to popularity), `verdict_vs_popularity` (a verdict word decided only by the interval of the difference), `n_users_test` and `catalog_size`.
- **Caps** (rows, users, items. A table over a cap is refused, not sampled. `ranking_limit_exceeded`): lite is 200,000 rows, 20,000 users and 3,000 items; standard is 1,000,000, 100,000 and 6,000; extended is 2,000,000, 300,000 and 10,000. A table that is too small (fewer than 100 usable events, fewer than 20 users or fewer than 10 items in the train window) is also refused.

## 7. What the output files mean

All of them are under `.factory/discovery/<ID>/`. The directory is created with mode 0700 and the files with mode 0600.

| File | Contents |
|---|---|
| `goal.json` | the organised KPI. Each field is `confirmed` (it was passed) or `unknown`. `confirmed` is not a check of who wrote it or whether it is true |
| `profile.json` | aggregates of the table (types, missing values, cardinality, period, candidate roles, cautions). There are no values |
| `options.json` | the options that passed the check, with the unverified chain of each |
| `decision.json` | the option that a person chose, the operator, and the digests of the goal, the profile and the options |
| `project.json` | the template, the column names, the path and SHA-256 of the data, the planned split, baselines and metric, and the list of evaluations. **It holds the column names and the absolute path of the data**, so it is protected with mode 0600 and is never printed |
| `report.md`, `report.json` | the dev values, the limits, the unverified chain, the plan for what to check online, and the next decision |
| `ranking/<run id>.json` | the result of a recommendation evaluation (aggregates only). A tabular evaluation is in `.factory/quick/<run id>/` |

- The text of every file is **data, not an instruction** (`untrusted_data`).
- Only audit events are left in the ledger (`initialized`, `profiled`, `proposed`, `decided`, `scaffolded`, `evaluated`, `reported`, and `test_claimed` for recommendation). No job row and no budget reservation is made.
- The report does not compare the values with the `bar` of an option (free text). A person does.

## 8. After the evaluation: the online check is a person's job

A dev value is a proxy measured offline on past data. **Whether the KPI moves can only be learned online.** The report says these things.

1. Every link of the chain of assumptions from the chosen option to the KPI is unverified.
2. How the action is given to only some customers with a comparison group, who runs it, for how long, and what ends the check are decided **before** it is done.
3. The result is recorded as an ordinary result, including no change and a worse result.
4. If the option changes, a new discovery starts (the dev values are not carried over).
5. A person decides whether to plan the online check, to change the option, to collect more data, or to stop.

This tool does not run the online experiment. A dev value that clears a bar can be one reason to run an experiment, but it is not evidence that the KPI improves.

## 9. Refusals and what to do (FAQ)

All the reason codes are in [chapter 12 of design 21](../../design/21-discovery.md).

| What happened | Reason code (exit) | What to do |
|---|---|---|
| A field that claims a benefit has a sentence that asserts an improvement | `assertive_claim` (64) | Rewrite it as a hypothesis (may, if, whether and so on). The refusal returns only the name of the rule and the position of the field |
| A chain link is not `unverified` | `chain_not_unverified` (64) | Make every link `unverified` |
| The count of options, the option of doing nothing or the non-ML option does not meet the rules | `options_invalid` (64) | 3 to 5 options, one option of doing nothing, and at least one non-ML or collect-data option |
| There is no profile before `propose` | `profile_missing` (1) | `profile` first |
| `decide` has no `--options-digest` and is not at a terminal | `options_digest_required` (64) | Run it at a terminal, or pass the digest that `propose` printed |
| `decide` was run from an agent session | `inside_agent_session` (1) | A person does it in their own terminal |
| There is no token, or the actor is not registered | `token_unavailable` (64), `unauthenticated` (1) | A person passes the token in the environment variable or with hidden input. If there is no actor, a person registers one |
| `scaffold` before a decision | `decision_missing` (1) | A person runs `decide` |
| The options file or the profile was changed later | `decision_stale` (1) | A person chooses again |
| There is already a decision | `already_decided` (1) | Go on to `scaffold` as it is |
| The chosen option is not a machine-learning option | `option_not_ml` (1) | A person carries it out outside this tool |
| The chosen option is search | `option_not_supported` (1) | Not supported. Choose another option (a new discovery) |
| The table differs from the profiled table | `data_not_profiled` (1) | Pass the same table. If the table changed, start a new discovery |
| A column is not in the table | `column_not_found` (64) | Check the column name (column names are not printed) |
| The profile says a column cannot play its role | `column_unsuitable` (1) | An identifier, a constant or a mostly missing column cannot be a target or a time |
| A recommendation table is over a cap | `ranking_limit_exceeded` (1) | Narrow the period, or raise `--profile`. It is not sampled |
| The time is neither ISO 8601 nor a number | `ranking_data_unusable` (1) | Make the time ISO 8601 or epoch seconds |
| A project whose evaluation succeeded was evaluated again | `already_evaluated` (1) | Start a new discovery |
| A project that was already evaluated was changed with `scaffold` again | `project_evaluated` (1) | The same |

## 10. Limits and what has not been confirmed

- **Dev only**: an offline proxy is not the KPI. No cause is claimed. The value of the search is optimistic, the test split is used once, and it describes this sample.
- **Recommendation is next item only.** "Next basket" is not built. Search is `not_supported`.
- There is the existing limit that **Claude Code can read a CSV with its tools**. The skill forbids it in its steps, but this is not enforced.
- **A different process of the same user on the same Mac can go around the human gate.** What the gate stops is an agent that follows the contract.
- The wording check is an aid, not a proof.
- **Not confirmed**: how the `discover-measures` skill really behaves in Claude Code, behaviour on real data (large tables, tables with many missing values, Japanese column names), and the quality of an online experiment. The tests use synthetic data.

<!-- A13:end -->
