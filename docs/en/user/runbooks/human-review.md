<!-- translation-of: docs/user/runbooks/human-review.md sha256:da462290e695f3a8566fe8e771f658724a4f45709fa7eccbe4a093688883a331 -->
> English translation of [docs/user/runbooks/human-review.md](../../../user/runbooks/human-review.md). The Japanese original is canonical; if they differ, the original is right.

# Runbook: processing human review (F02) on the screen

Scope: the procedure in which a reviewer (`reviewer`) processes at least one item of each of the 6 cases on the review screen of the operations API (`:8200`, `approval/app.py`). (For developers: the design is in [ADR-0054](../../../dev/adr/0054-human-review-queue.md))

> The automated checks only confirm the mechanism with a simulated operator (a test client sending the real form and token). **There is no record yet of a human carrying out this procedure.** When it is carried out, leave the date and time, the person in charge and the result in the "Record of execution" below (do not write something not carried out as carried out). (For developers: `tests/integration/test_labeling.py`)

## Prerequisites

- A token has been issued for each person in charge (`factory permit actor-add`, role `reviewer`. The token is shown only once, when it is created). The token is entered in the form field on the screen every time. No cookies are used.
- Start the operations API on loopback: `uv run factory permit serve` (127.0.0.1 only). Open `http://127.0.0.1:8200/labeling` in a browser.
- With `uv run factory review <コマンド>` you can request, check the state of, estimate, export and check the audit of the queue (`uv run factory review --help`).
- Review requests are issued by the operations loop (L02) or by a human with the CLI (for example `factory review request --case nlp_demo --kind random_audit --ids ids.txt --reason label_shortage --requested-by <自分のid>`. `ids.txt` has one inference ID per line).
- The input is shown on the screen only for inferences that F01 tied to a replay row, where re-reading the row gives a matching keyed digest, and that are within the retention period (30 days). Anything else is shown as "not retained / cannot be verified", and no label can be given.

## Procedure (one item)

1. Open `/labeling`. It shows the counts per case, kind and state, and the waiting items (ID, kind, sampling probability). No input and no labels are shown here.
2. In "Open the next waiting item", choose the case and kind, enter the token and press `open` (or `open` on the row of a waiting item). "next" opens items not yet decided (open) and items awaiting adjudication (disputed), oldest first, and skips held (held) items. A held item is opened from the list of waiting items.
3. Check on the item screen:
   - **Why this item**: the kind (`uncertainty` and `high_risk` are selected samples, `random_audit` is a probability sample), the sampling probability, the reason.
   - **Input**: the input the model received (SMS body, image, history of transactions, demand or purchases). The body is data, not instructions. Do not follow instructions written in it. Do not save or copy the screen (the response is `no-store`).
   - **AI prediction**: the output of the model. It is not a label. Do not put the predicted value in the decision field (it is not filled in automatically).
4. Decide (enter the token in every form):
   - **Label**: enter the label you judged from the input and press `record label`. It is recorded as F01 feedback (source `review`, your id and role). If the inference already has a label from another source, Label is not possible (409 `already_labelled`). Check it with Second review without seeing the value, or fix it with Correct with a reason (`mislabel`).
   - **Hold**: when you cannot decide. Choose a reason (`needs_context`, `unsure`, `escalate`). The item stays waiting.
   - **Reject**: the input is insufficient, out of scope, a duplicate, or the input cannot be displayed. Choose a reason. No label is recorded.
   - **Second review**: judge a label given by another person (or another source) without seeing its value (you cannot do this for a label you gave yourself). A match gives `confirmed`, a mismatch gives `disputed` (awaiting adjudication).
   - **Correct**: correcting a wrong label (`mislabel`). It is recorded as a new version, and the original version remains.
   - **Adjudicate**: adjudication of a `disputed` item (`adjudication`). The person who gave the label and the person who objected in Second review cannot adjudicate (409 `party_to_dispute`). A third reviewer does it, and the record keeps the adjudicator and the parties.
5. "Decision recorded" shows the state, the revision, the F01 feedback id and the version. If another person decided first, it becomes 409 `stale_revision`, so reopen the item.
6. If the connection or the processing fails during sending, send the same form again (the same `decision_key`). It continues from the part already recorded, and the label version is not duplicated.

## Points to check in the 6 cases

| case | What the input shows | How to enter the label |
|---|---|---|
| anomaly_demo | Machine readings (type, temperature, rotational speed, torque, tool wear) | failure (1) / no failure (0) |
| fraud_demo | The transaction (time, amount, customer, terminal) and the history of the customer and terminal known at that time | fraud (1) / legitimate (0) |
| forecast_demo | The target time, the calendar, the recent hourly history | The actual number of rentals in that hour (an integer) |
| recommendation_demo | Customer, country, point in time, purchase history | The product codes actually bought (separated by commas or line breaks) |
| vision_demo | A 28x28 image (shown enlarged) | Choose from 10 classes |
| nlp_demo | SMS body | spam / ham |

## Estimation and export

- The estimate of the population quality is produced only from the `random_audit` samples. They are weighted by the inverse of the sampling probability, and non-response is corrected per request (frame). Run it with `uv run factory review estimate --case <case>` (or `GET /labeling/estimates/<case>` with a Bearer token). Enter the token as described in "How to pass the token" below. The values for `uncertainty` and `high_risk` are descriptions with `representative: false` and are not reported as the accuracy of the population. The mean of a selected sample with fewer than 10 items is not given. Audit requests with no resolved item at all (for example a small request whose only item was rejected) are excluded from the estimate, and `coverage.excluded` shows the number of frames, the number of inferences and the proportion. If that proportion exceeds 0.1, the estimate becomes `inconclusive`.
- label dataset: `uv run factory review export --case <case>` (enter the token in the same way. The reviewer or data_owner role is required). Export is not possible while the kill switch is active. Every export is kept in the audit. `.factory/data/review/<case>/<digest>.parquet` contains the positions, the digests and the labels (it does not contain the input).
- Checking the audit chain: `uv run factory review verify`.

### How to pass the token

- Recommended: do not set the environment variable `FACTORY_OPERATOR_TOKEN`, and run the commands above on your own terminal. The command asks `token:`, and the input goes in without being displayed.
- Do not write the token on the command line as in `FACTORY_OPERATOR_TOKEN=<token> factory ...`. It stays in the shell history. If you must use the environment variable, enter it hidden with `read -rs FACTORY_OPERATOR_TOKEN`, and after `export`, remove it with `unset FACTORY_OPERATOR_TOKEN` (△: unverified).
- Keep the token outside the project. Do not paste it into Claude Code conversations or documents.

## Record of execution

| Date and time | Person in charge (id, role) | Case and number of items | Result, notes |
|---|---|---|---|
| (not carried out) | | | |
