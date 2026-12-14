<!-- translation-of: docs/user/guides/huggingface.md sha256:02f9a399dbad7a03fbac4cd49485ee91b46c804a487e347049791270513a677a -->
> English translation of [docs/user/guides/huggingface.md](../../../user/guides/huggingface.md). The Japanese original is canonical; if they differ, the original is right.

# Guide to importing Hugging Face datasets and models and using them in quick

You import public datasets and models on Hugging Face (below, the hub) **only if a person registered them in the allow-list**, and use them in the quick verification of a table you have ([quick modeling](quick-modeling.md)). There are two uses: using a tabular dataset directly as the input, and embedding a text column of the dataset with a fixed encoder to make features. The result is a **dev evaluation**, and it is not connected to acceptance evaluation, the holdout, permits, deployment or the Registry.

**A real connection to the hub has not been confirmed yet.** The allow-list starts empty, and the communication parts of this guide (`inspect` and `fetch`) have been checked only by tests that use a fake transfer. A person confirms the real connection ([chapter 8](#8-real-connection-check-run-by-a-person-unverified)). The list of hosts it communicates with and the shape of the metadata API's answer are unmeasured assumptions.

## 1. What it can and cannot do

| Item | Contents |
|---|---|
| What can be imported | Only the files on the list, at the commit SHA on the list, of a repo on the allow-list. A branch and a tag cannot be used |
| Dataset formats | Parquet (`.parquet`) and CSV (`.csv`) only. What quick can take as input is an entry that has exactly one data file |
| Model formats | Only `.safetensors`, config and tokenizer json (`config.json`, `tokenizer.json` and others), `vocab.txt` and similar. Pickle, `*.py`, `.bin`, `.pt`, `.joblib` and archive formats are refused |
| Handling of executable code | A config that contains `auto_map`, `trust_remote_code` or `custom_pipelines` is refused. A loading script is not run |
| Authentication | No token is sent. Private and gated repos are not handled |
| Use | Quick's dev evaluation only (`--asset`, `--text-column`, `--encoder`) |

What is not handled: fine-tuning, images and audio, nested columns, private and gated repos, and connection to the contracts, acceptance evaluation or deployment of the six cases.

## 2. Who does what

| Work | Who |
|---|---|
| Choosing a repo, confirming the license, and confirming the rights to the data and personal data | **A person** |
| Registering in the allow-list (`contracts/hf/allow-list.yaml`) and deciding the set of allowed licenses | **A person** (a protected path; the agent does not edit it) |
| Reading the code of the embedding plugin (`text-embed`) and approving its digest (adding to `contracts/plugins/allow-list.yaml`) | **A person** |
| Confirming the real connection to the hub | **A person** |
| Printing a registration proposal with `inspect`, fetching with `fetch`, running `quick run`, and reading and reporting the result | A person, or Claude Code |

- To run these, Claude Code needs permission. What is set now is only `uv run factory quick run`, `list`, `show` and `report`. `uv run factory hf inspect` and `uv run factory fetch` ask for confirmation each time they are run (the settings are the source of truth).
- Registering in the allow-list, deciding the set of licenses and approving the plugin are human decisions. The contract is that Claude Code does not do them on a person's behalf (self-approval by an agent is refused. However, it cannot be technically stopped completely that a process of the same user on the same Mac rewrites the allow-list file).

## 3. Steps (a synthetic example)

The identifiers below (such as `example-org/example-data`) and the parts in `<...>` are **examples and do not exist as real repos**. Replace them with the repo and commit SHA you chose.

### 3.1 Print a registration proposal

```bash
uv run factory hf inspect <owner/name> --revision <commit-sha> --kind dataset
```

- It reads only the hub's metadata. No row and no card text is printed. **It registers nothing.**
- `--revision` takes only a full commit SHA. A branch and a tag are refused (exit 64).
- The output is YAML with `note`, `entry`, `verdicts` and `refused_files`. What you use is `entry` (the proposed entry). `id`, `purpose`, `approver` and `date` are empty, `personal_data` is `unknown`, and `sha256` is `null` for a file for which the hub gives no SHA-256 (a small non-LFS file, for example). It is not a valid entry until a person fills them. If `personal_data` is left as `unknown`, the gate of fetching refuses it with `personal_data` (anything other than `no` needs `personal_data_accepted_by`).
- Exit codes: 0 success, 1 refusal or failure (a refusal is shown on standard error as `refused (<code>): ...`, and a communication failure and the like as `FAILED: ...`), 3 outside the project, 64 wrong usage (`usage` and `revision`).

### 3.2 A person writes the allow-list

A person confirms the license and the rights to the data, and writes to `contracts/hf/allow-list.yaml` (the form of an entry is explained at the top of that file). The following is a synthetic example to show the form (the repo, commit and digests do not exist).

```yaml
schema_version: factory.hf-allow-list/v1
allowed_licenses: ["apache-2.0"]
entries:
  - id: example-table
    kind: dataset
    repo: example-org/example-data
    commit: "0123456789abcdef0123456789abcdef01234567"
    files:
      - name: data/train.parquet
        size: 12345
        sha256: "sha256:0000000000000000000000000000000000000000000000000000000000000000"
    license: apache-2.0
    purpose: "dev evaluation by quick"
    personal_data: "no"
    personal_data_accepted_by: null
    gated: false
    approver: "a person"
    date: "2026-12-14"
  - id: example-encoder
    kind: model
    repo: example-org/example-encoder
    commit: "0123456789abcdef0123456789abcdef01234567"
    files:
      - name: model.safetensors
        size: 20000000
        sha256: "sha256:1111111111111111111111111111111111111111111111111111111111111111"
      - name: config.json
        size: 600
        sha256: "sha256:2222222222222222222222222222222222222222222222222222222222222222"
      - name: tokenizer.json
        size: 700000
        sha256: "sha256:3333333333333333333333333333333333333333333333333333333333333333"
    license: apache-2.0
    purpose: "text embedding for quick (dev evaluation)"
    personal_data: "no"
    personal_data_accepted_by: null
    gated: false
    approver: "a person"
    date: "2026-12-14"
```

- `size` is also the download cap of that file. `sha256` is compared after the file is fetched.
- `commit` is 40 lowercase hexadecimal digits. Put the date in quotation marks (a YAML date without quotation marks is refused).
- If the list cannot be read or fails validation, it is an error and is not treated as an empty list (so that a mistaken edit is noticed). YAML anchors and aliases cannot be used.

### 3.3 Fetch

```bash
uv run factory fetch --asset hf:example-table
uv run factory fetch --asset hf:example-table --offline
```

- It fetches only an entry on the list. A name that is not on the list is refused with `unlisted`.
- The gates of license, gated, personal data, file name and kind, and size are checked before any communication. Only when they pass, the files on the list are taken over HTTPS from the allowed hosts.
- It is published at `.factory/data/raw/hf-example-table/`, which holds the fetched files and `provenance.json` and `manifest.json` that record the origin. If it fails midway, nothing is left. `provenance.json` and `manifest.json` store `purpose`, the approver, `personal_data_accepted_by` and `personal_data` as a person wrote them in the allow-list (they are not data values, but a person's name stays as written if one is written).
- If the copy of the same entry matches in sizes, digests and tree contents, it shows `cached` and does not fetch again. `--offline` does only this verification, and refuses with `offline` if there is no copy.
- Exit codes: 0 success (`downloaded` or `cached`), 1 refusal or failure (`REFUSED (<code>)` or `FAILED`), 3 outside the project, 64 using `--asset` together with `--case`.

### 3.4 Use a tabular dataset as the input of quick

```bash
uv run factory quick run --asset hf:example-table --target <target-column>
```

- `--asset` is used in place of `--data`. Specify exactly one of them. It does not fetch. It reads only a tree that has been fetched and matches the list entry.
- The origin (repo, commit, file digests, license, approver, date, the digest of the entry) stays in the run's records (the run manifest, the start audit event, the report and the summary). No data value is output.
- If an entry on the list has several data files, it is refused without concatenating (`asset_file_count`).

### 3.5 Embed a text column and use it

```bash
uv run factory fetch --asset hf:example-encoder
uv run factory quick run --asset hf:example-table --target <target-column> --text-column <text-column> --encoder hf:example-encoder
```

- Specify `--text-column` and `--encoder` together. The encoder's entry is a `model` that has all of `model.safetensors`, `config.json` and `tokenizer.json`.
- The text column is replaced by the embeddings of a fixed encoder (BERT family; `model_type` is `bert`), which are numeric columns starting with `text_emb_0000`. The encoder is not trained. The original text is stored nowhere in this run and is not output.
- The embeddings are computed by the plugin `text-embed` in a separate process. **This plugin is declared network-free and its code is reviewed. However, the host that runs the plugin does not block communication (it is not enforced). The real control is a person reading the code and approving its digest.** The order of refusals is the input, the encoder (`encoder_*`) and then the plugin (`plugin_*`). As of when this guide was written (2026-12-14), neither the allow-list of encoders nor an entry for `text-embed` in `contracts/plugins/allow-list.yaml` exists, so the first refusal is `encoder_not_listed`. `plugin_not_allowed` or `plugin_digest_mismatch` appears only after an encoder has been registered and fetched, when the plugin's approval is missing or its digest differs.
- When a person approves the plugin, after reading the code they compute the digest as follows and add an entry to the allow-list (the form of an entry is explained at the top of that file).

```bash
uv run python -c "from pathlib import Path; from mlops_factory.plugins import digest_plugin_root; print(digest_plugin_root(Path('plugins/text_embed')))"
```

## 4. Asking Claude Code

**Template (an example of how to phrase it) — does not guarantee Claude Code's response (unverified unless there is a record of a real Claude run)**

> Template: "Fetch the dataset on the allow-list (I will tell you its name), take (the column to predict) as the target, and run a quick validation of tabular data (quick modeling). Report whether the run succeeded to the end, the verdicts against the baselines, and the test value, which is used only once at the end. Do not put values of data rows into the conversation."
> Template: "Embed (the text column) with the encoder on the allow-list (I will tell you its name), and run the same validation. If it is refused, report the reason code. Do not edit the allow-list."

- The result is a description within the dev sample. It is not used for acceptance evaluation or a deployment decision.

## 5. License, personal data and rights

- **A license label is not a check of the rights to the training data.** The `license` in the allow-list is a label that a person read. The factory only checks whether it is in the allowed set. A person confirms the rights to the data, whether it fits the purpose, and the conditions of redistribution.
- Even if put in the allowed set (`allowed_licenses`), a license that is none, `other`, unknown, non-commercial, or contains a word for gated or custom terms is refused. The set is empty by default, and when it is empty nothing passes.
- An entry whose `personal_data` is not `no` is refused unless a person writes a name in `personal_data_accepted_by`. Whether to use it left as `unknown` is a human decision.
- The record of origin is what the approving person recorded. It is not a guarantee of fact.

## 6. Bounds

| Item | Bound |
|---|---|
| One dataset file | 512 MiB |
| One model file | 2 GiB |
| Total of one entry | 4 GiB |
| Number of files of one entry | 64 |
| A json whose content is checked | 8 MiB (a json over this is refused) |
| Number of text rows | 50,000 |
| Characters per text | 4,000 |
| Tokens per text | 512 (or the encoder's bound if smaller) |
| Embedding width | 1,024 |
| `model.safetensors` | 192 MiB |

- What exceeds a bound is refused, not truncated and not skipped.
- The texts are cut by their size in bytes to fit the plugin host's input limit and passed in several calls. The number of calls is at least `ceil(rows / 2000)`.
- The number of tokens is counted in the call that holds the text. If a text exceeds it, the earlier calls have already run, and it is refused with `text_too_many_tokens` (it is not checked early).
- A copy of the texts is placed in `<run>/work/text_embed/`. What is left by a kill and the like is removed at every start and resume of quick. If it cannot be removed, it is `text_work_not_removed` and the run does not start.
- **The profile limits of quick apply separately.** Apart from the limits of fetching (512 MiB per dataset file), `quick run` has limits for each profile.

| profile | File | Rows | Columns |
|---|---|---|---|
| `lite` | 100 MiB | 500,000 | 300 |
| `standard` | 500 MiB | 2,000,000 | 500 |
| `extended` | 1,024 MiB | 5,000,000 | 1,000 |

- Under `lite` (the default), a dataset that could be fetched is refused by `quick run --asset` with `too_large_for_profile` (exit 1) if it is over 100 MiB. The same applies when rows x used columns x 8 bytes x 4 exceeds half of `rss_target_gib` (for `lite`, half of 2.0 GiB). The embedding turning the column into `dim` columns (at most 1,024) is counted too.
- The time of one embedding call is the shorter of 900 seconds and what is left of `--minutes` (10 minutes by default, at least 10 seconds). If it is exceeded, the plugin is stopped and it becomes an `internal_error` (`plugin_failed_timeout`). Whether embedding 50,000 rows fits in `--minutes` has not been measured (unverified).

## 7. When it is refused

A reason code (`why`) that starts with `asset_`, `encoder_`, `plugin_` or `text_` is shown in the one line on standard error of `quick run` (`quick: <reason> <why>`). The codes of `factory fetch` and `factory hf inspect` (`unlisted`, `license` and others) are shown in `REFUSED (<code>)` and `refused (<code>)`. For a wrong usage of `quick run` (exit 64), only the `reason` is shown and the `why` is not. The main ones are shown. The whole list is in 12A.5 of [design 18](../../design/18-quick-modeling.md).

| `why` and others | Meaning and what to do |
|---|---|
| `unlisted`, `asset_not_listed`, `encoder_not_listed` | It is not on the list. A person registers it |
| `license`, `asset_license`, `encoder_license` | The license is not in the allowed set, or is a refused kind. A person decides |
| `personal_data`, `asset_personal_data` | A person has not recorded how personal data is handled |
| `gated` | Private and gated repos are not handled |
| `file_kind`, `remote_code`, `content` | A format that is not allowed, a config that calls executable code, or a file whose content framing is wrong |
| `host_refused` | A host refused an anonymous request with 401 or 403 (it is not assumed to be gated) |
| `asset_not_fetched`, `encoder_not_fetched` | Fetch first with `factory fetch --asset` |
| `asset_changed`, `encoder_changed` | The tree changed after fetching. Fetch again |
| `plugin_not_allowed`, `plugin_digest_mismatch` | There is no approval of the plugin, or the digest differs. A person approves |
| `text_too_many_rows`, `text_too_long`, `text_too_many_tokens` | A bound on texts was exceeded |
| `text_input_too_large`, `plugin_input_refused` | One call's input exceeded the limit, or hit the host's rule on inputs |
| `encoder_too_large` | `model.safetensors` is over 192 MiB, or no room is left for the texts |
| `text_work_not_removed` | The work copy of the texts could not be removed. The run does not start. Check by hand |

## 8. Real connection check (run by a person, unverified)

**Nobody has done this check yet.** A person does the following with one public repo. The ordinary checks (pytest) block communication, so the check is done with the CLI.

Preparation (a person):

1. Choose one small public dataset. Choose one whose license you can allow, which is not gated and which you judge does not contain personal data. Note the full 40-digit commit SHA on the hub's page. No token is used (`HF_TOKEN` and the like are not read even if they are in the environment).
2. Run the following.

```bash
uv run factory hf inspect <owner/name> --revision <commit-sha> --kind dataset
```

3. Copy `entry` of the output into `entries` of `contracts/hf/allow-list.yaml`, fill `id`, `purpose`, `approver` and `date`, decide `personal_data`, and add that license to `allowed_licenses`. For a file whose `sha256` or `size` is `null` (for a small non-LFS file the hub's metadata often gives no SHA-256), pin it by the following before writing it.

Pinning a file that is `null` is **a step a person does outside the factory**. The factory does not compute the SHA-256 or write it. A file you take is untrusted data. Do not open or run it, and put it in a new empty directory outside the project.

```bash
curl -L -o <new-empty-dir>/pin-check "https://huggingface.co/datasets/<owner/name>/resolve/<commit-sha>/<path-in-repo>"
shasum -a 256 <new-empty-dir>/pin-check
wc -c < <new-empty-dir>/pin-check
```

- For a model repo, remove `datasets/` from the URL. Take it twice and check that the SHA-256 and the number of bytes are the same. If the hub's page shows the size of the file, check that it matches.
- Write `sha256:` followed by 64 lowercase hexadecimal digits in `sha256`, and the number of bytes in `size`. `size` is also the download cap, so write it exactly.
- This value only pins the bytes you took at that time. It does not show that the author or the content of the file is right.
4. Run the following.

```bash
uv run factory fetch --asset hf:<id>
uv run factory fetch --asset hf:<id>
uv run factory fetch --asset hf:<id> --offline
```

What to record (with the date of the check, the commit SHA and the person who ran it):

- The exit code of `inspect`, and whether the shape of the answer was as expected. The expectation is that the metadata has the list of files (name, size, the LFS SHA-256), the commit SHA, the marks for gated and private, and the license. Write the names of the items that were missing (do not write rows or the card text).
- The exit code and display of the first `fetch` (it should be `downloaded`). The second should be `cached`, and `--offline` the same.
- **The redirect host**: if the fetch succeeded, write `download_hosts` of `.factory/data/raw/hf-<id>/provenance.json`. If it stopped with `FAILED: host not in allowlist: <host>`, write that host name. This is the fact that shows whether the unmeasured list of hosts (`HF_DOWNLOAD_HOSTS` in `data/hf.py`) matches. Whether to change the list of hosts is a human decision (it is a change of code).
- If it failed, the reason code and the one line on standard error. Do not record the token or the query of a URL.

How to read the result:

- Until the items above are recorded, keep writing that the **real connection is unverified**. Success with one repo does not show success with other repos or after future changes of the hub.
- If it differs from the expectation (the shape of the answer, the host), record the facts and make it a request for a fix. Do not rewrite the record to fit the expectation.

## 9. Verification status

- The allow-list, the gates, fetching, `inspect`, `--asset`, `--text-column` and `--encoder` have been checked with tests that use synthetic data, a fake transfer and a small synthetic encoder. No communication was made.
- **The real connection to the hub**, the redirect hosts, the shape of the metadata API's answer, running the embedding with a real encoder (a real model), running on a user's real data, and Claude Code's response to a request have no record (unverified).
- A person approves the embedding plugin `text-embed`. At the time of this guide there is no entry for it in the allow-list.

<!-- D08:end -->
