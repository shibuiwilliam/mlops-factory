<!-- translation-of: docs/user/guides/plugins/remote-runner.md sha256:947b7662df661a3c0a23a39566d0d584fe440bd4d025e3536ee690bf679e8b76 -->
> English translation of [docs/user/guides/plugins/remote-runner.md](../../../../user/guides/plugins/remote-runner.md). The Japanese original is canonical; if they differ, the original is right.

# The remote ComputeRunner (unverified on a real cloud)

> This guide summarises the configuration and the limits of the adapter that runs control-ledger jobs not on the local Mac but on a remote execution platform (a cloud VM, a GPU machine, an in-house execution service and so on). The specification is §3 (the ComputeRunner port), §5 (what stays local) and §6 (checks) of [design 19](../../../design/19-ports-and-plugins.md). **Its behaviour has not been confirmed on a real cloud (unverified).** Until a human runs the real-connection test with `network` given explicitly and records it in [section 8](#8-verification-status), execution on a cloud is "unverified".

## 1. Position

- It provides the same port as the local ComputeRunner (the one that starts child processes under `.factory/jobs/`) (`submit`, `poll`, `cancel`, `collect`, `reap`) on top of a remote HTTP JSON service. The remote **only executes**. Job state, budget, the kill switch and permits stay local ([section 5](#5-what-stays-local-and-what-is-checked-locally)).
- No SDK of a specific cloud is used. With only the Python standard library, it speaks the protocol in [section 4](#4-the-protocol-of-the-remote-service) over HTTPS. No dependencies are added. Any cloud or any service can connect if it implements this protocol, but **there is no real service that implements this protocol yet**.
- This guide is under `plugins`, but this adapter is not a plugin running in a separate process. It is an adapter running inside the factory's process, and only the factory's composition root (`mlops_factory.composition`) loads it. This is because no SDK is needed and so that the remote token is not passed to a child process.
- The default remains the local ComputeRunner as before. If there is no configuration file, nothing changes.
- **The factory's current processing does not go through the ComputeRunner port yet.** Running a case's pipeline is done directly by the local execution mechanism, as before. Choosing remote does not change where those run. Only code that asks the composition root (`mlops_factory.composition.compute_runner`) for the ComputeRunner port uses this adapter.
- It does not connect to acceptance evaluation, holdout, issuing and revoking permits, the Registry, or the management console.

## 2. Choosing (done by a human)

Running a job remotely means sending the job's arguments and the digests of its inputs outside the Mac and having that machine process them (the input bytes themselves are not sent; [section 4](#4-the-protocol-of-the-remote-service)). **Whether to choose remote, and which operations to send to the remote, are human decisions.** Do not let an agent such as Claude Code choose them. A human writes the configuration file in the operator's area.

```text
.factory/operator/compute_runner.yaml
```

```yaml
schema_version: factory.compute-runner/v1
kind: remote
endpoint_id: lab-gpu-1                 # remote の名前（小文字・数字・'.'・'_'・':'・'-'）。台帳と候補に残るのはこの名前だけ
endpoint: https://compute.example.internal/api   # service の基底の URL
target:
  os: linux                            # linux か darwin
  arch: x86_64                         # x86_64 か arm64
device: cpu                            # cpu・mps・cuda
operations:                            # remote に送ってよい、登録済みの operation（1 つ以上）
  - pipeline.repro
credentials:                           # secret の「名前」だけ。値は書かない
  token: remote.compute-token
```

| Field | Content |
|---|---|
| `kind` | `remote` for the remote execution platform, `local` for the local ComputeRunner (no other fields can be written). When there is no file, it is also local |
| `endpoint_id` | The name of the execution target. It remains in the remote record of the control-ledger job's result and in the execution target of the candidate's contract (`endpoint_id` of `ExecutionTarget`). URLs and credentials are not kept. Do not change it while there are running jobs ([section 7](#7-limits-and-assumptions)) |
| `endpoint` | An `https` URL. `http` can be used only for loopback (`127.0.0.1`, `::1`, `localhost`). User info, query and fragment cannot be written. The path may only be segments of alphanumerics and `.`, `_`, `~`, `-` |
| `target` | The OS and architecture of the remote machine. Sent to the remote together with the job |
| `operations` | Only the operations written here are sent to the remote. Names not registered in the factory are refused. A job for an operation not listed here is refused with `Unsupported`, and nothing is sent |
| `credentials` | SecretProvider names ([section 3](#3-token-placed-by-a-human)). Writing values is refused by the configuration check. The refusal message does not quote the written value |

- The configuration file must be a regular file owned by the user themself, with a mode that group and others cannot write (e.g. `0600`). Otherwise it is refused. Symlinks are also refused.
- Unknown fields, an unknown `kind`, and a different `schema_version` are refused (it does not fall back to local).
- Configuration error messages show only which field violated which rule, and do not quote the written value.
- File operations by an agent such as Claude Code are refused for writes under `.factory/`. However, this is a logical separation within the same macOS user, not an enforcement.
- From code, the configuration document can also be passed directly with `composition.compute_runner(paths, settings)` (it takes precedence over the file).

## 3. Token (placed by a human)

Authentication to the remote service is a single bearer token. The token is put neither in the configuration nor in environment variables. It is read by name, on each operation, from the factory's SecretProvider (`.factory/operator/secrets/`). The purpose is `remote_compute`.

```text
.factory/operator/secrets/            # mode 0700、利用者自身の所有
  remote.compute-token.json           # mode 0600
```

```json
{"schema_version": "factory.operator-secret/v1", "purposes": ["remote_compute"], "value": "<値>"}
```

- A secret whose `purposes` does not include `remote_compute` cannot be used (it is refused, and no request is sent).
- The token's value is only put into the `Authorization: Bearer` header. It is not put into display (repr), exception messages, logs, environment variables, or child processes. The adapter does not start processes. In real communication, it uses one thread per request that watches for timeouts, and stops it before that request returns. An error response can contain the headers that were sent, so the response body is not displayed; only the HTTP status is displayed.
- The token must be an ASCII string without line breaks or whitespace (so that it cannot split the header).
- The only credential the remote receives is this token. The control-ledger path, budget reservations, permits, the local token that marks ownership of the job, and the operator's keys are not sent.
- Issuing, rotating and revoking the token is done by a human. If you replace the file, the new value is used from the next operation. Limit the permissions to submitting, reading and cancelling this service's jobs and fetching outputs.

## 4. The protocol of the remote service

The remote service (prepared by a human or a provider) implements the following HTTP JSON protocol (version 1). Paths are under `endpoint`. Every request carries `Authorization: Bearer <トークン>`.

| Request | Meaning | Response |
|---|---|---|
| `PUT /v1/jobs/{job_id}` | Submit a job. The job id is the idempotency key | 200 or 201 and the job state. 409 for a different request with the same job id (a different `owner` or `request_digest`), or for a job id that has a cancellation record (tombstone) |
| `GET /v1/jobs/{job_id}` | Job state | 200 and the state. For an unknown job, 404 and a typed answer (below) |
| `POST /v1/jobs/{job_id}/cancel` | Stop the job (forced after a grace period) | 200 and the state. For an unknown job id, 404 and a typed answer; it keeps a tombstone for that id and refuses a submission that arrives later with 409. 409 if the `owner` differs |
| `GET /v1/jobs/{job_id}/result` | The result manifest of a successful job | 200 and `{"schema_version": "factory.remote-result/v1", "job_id": ..., "files": {名前: digest}}`. 409 if it has not succeeded |
| `GET /v1/blobs/sha256/{hex}` | The bytes of one output (addressed by the SHA-256 of its content) | 200 and the bytes. If absent, 404 and `{"error": "unknown_blob"}` |

**"Absent" is shown with a typed answer.** For an unknown job, it returns HTTP 404 and `{"error": "unknown_job", "job_id": "<job id>"}`. A 404 whose body lacks this answer (an error from a proxy along the way, a wrong path and so on) is not taken as evidence of "absent". The adapter treats the result as unknown (`PortUnavailable`), does not make the job `lost`, and asks again later.

The fields of the submission body (`factory.remote-job/v1`) are as follows.

| Field | Content |
|---|---|
| `schema_version` | `factory.remote-job/v1` |
| `job_id` | The control-ledger job id |
| `operation` | The name of a registered operation |
| `args`, `positional` | The job's arguments (the same as the control-ledger job's payload) |
| `inputs` | The names of the inputs and the digests of their contents. The remote fetches the bytes by digest from a shared store (such as the S3-compatible ObjectStore) and verifies them itself. The adapter does not send input bytes |
| `env_digest` | The digest of the execution environment (`null` if absent) |
| `limits` | Limits on time, memory, logs and output (`wall_seconds`, `rss_bytes`, `log_bytes`, `output_bytes`, `heartbeat_timeout_s`, `grace_seconds`). The remote enforces them |
| `target` | The execution target (`kind: remote`, `os`, `arch`, `endpoint_id`) |
| `device` | `cpu`, `mps`, `cuda` |
| `owner` | The job's ownership mark. It is the digest of the local token, not the token itself. The remote includes it in the state it returns |
| `request_digest` | The digest of the canonical JSON of the body excluding `owner` and `request_digest`. A resend for the same job id has the same value |

The state response (`factory.remote-job-status/v1`) has `job_id`, `state` (`queued`, `running`, `succeeded`, `failed`, `cancelled`, `lost`), `owner`, `request_digest`, and the optional `remote_job_id`, `exit_code` and `failure_class`. The cancellation body is `factory.remote-cancel/v1` (`job_id`, `owner`, `grace_seconds`). Unknown fields are ignored.

## 5. What stays local and what is checked locally

- **Control ledger**: the local control ledger is the source of truth for job state (`reserved`→`running`→`succeeded`, `failed`, `cancelled`, `lost`). The remote state is only a report to be copied into the local control ledger.
- **Budget and kill switch**: budget reservations stay in the local control ledger; the adapter neither reads, writes nor sends reservations. If the kill switch is on, `submit` is refused, and running remote jobs are asked to stop the next time their state is checked.
- **Permits**: issuing, revoking and reviewing permits stay local. The adapter does not load the code of permits, acceptance evaluation, holdout or the approval policy (confirmed by tests).
- **Ownership**: the job's ownership mark (token) is created locally, and its digest (`owner`) and the request digest are kept in the control ledger as the job's remote record. Only `owner` is sent to the remote. A job whose remote state does not return the recorded `owner` and `request_digest` cannot be proven to be "ours", so it is not asked to stop and is made `lost`.
- **Budget settlement**: reservations of remote jobs are settled by `factory reconcile`, the same as for local jobs (`succeeded`, `failed` and `cancelled` jobs; `lost` jobs are not settled).

| Operation | What is checked |
|---|---|
| `submit` | That the control-ledger job is `reserved`; that the request matches the job's payload (operation, arguments) and the digest of the request sent earlier (inputs, limits, execution environment); that the operation is in the configured list and the arguments are as registered; that the kill switch is not on. Before sending, it writes the ownership token and the remote record (`endpoint_id`, `owner`, `request_digest`; placed in the control-ledger job's result) to the control ledger. It does not touch `external_run_id` (the id of the MLflow run). It moves to `running` only after confirming that the job the remote received is ours |
| `poll` | Answers with the control-ledger state. Before that, it asks the remote for the state, and if the job has finished, records it in the control ledger (if the remote cannot be reached, the answer stays the control ledger's) |
| `cancel` | Writes the cancellation request to the control ledger **first**, asks the remote to stop only jobs confirmed to be ours, and records `cancelled` after the remote reports the end. If the remote reports success after the cancellation request, that is not accepted and the outputs are not fetched |
| `collect` | When the remote reports success, it fetches the result manifest, fetches the outputs one by one by digest, and **recomputes the SHA-256 locally**. It also checks the names (relative paths, no `..`, no `result.json`, no pairs of names that become one file on macOS) and the total size of the outputs (`output_bytes`). Only after everything matches does it write to `out/` and record `succeeded`. On every later `collect` too, it re-hashes `out/`, and if anything changed it is `CorruptData` |
| `reap` | Asks the remote for the state of running jobs, jobs in the middle of submission, and jobs that are `lost` in the control ledger but whose end on the remote is not yet known. It makes `lost`, and returns, running jobs that the remote answered with a typed answer that it does not know, that are not ours, or that the remote reported as `lost`. Jobs whose remote could not be reached are left as they are |

When a success reported by the remote is not accepted, the job is made `failed` and nothing is written to `out/`.

| Situation | Failure class |
|---|---|
| An output does not match its digest (corrupted inside the remote or in transit) | `implementation_bug` |
| The result manifest is absent, unreadable, or contains dangerous names (including names with a segment over 255 bytes, and names containing control characters such as line breaks); an output is absent on the remote; an output's name cannot be written on this Mac's file system | `implementation_bug` |

In the control-ledger record (reason), an output is identified by its number in the manifest, and the name the remote gave it is not written. Write failures caused by the state of this Mac, such as a full disk or missing write permission, do not make the job fail (`PortUnavailable`); the outputs are fetched again the next time the state is checked.
| The total of the outputs exceeds `output_bytes` | `compute_resource` |
| The remote reported `failed` | The remote's class (`implementation_bug` for one not in the factory's classes) |

## 6. Error handling

| Situation | Port exception | Meaning |
|---|---|---|
| Timeout (`timeout_s`) | `PortTimeout` | The result is unknown. Resend the same `submit`, or check with `poll` (the remote job stays a single job) |
| Communication failure, 5xx, 429, malformed state response | `PortUnavailable` | The result is unknown. Same as above |
| 3xx (redirects are not followed), 400, 401, 403, 405, 413, 422 | `Refused` | Nothing has been applied. When the first submission is refused, the token and mark in the control ledger are removed, so you can fix things and resend |
| 409 to a submission | `IdempotencyConflict` | The remote has a different request with the same job id |
| 501 | `Unsupported` | That service does not provide that request |
| The token cannot be read | `Refused` (a read timeout is `PortTimeout`) | No request is sent |
| A job not in the control ledger | `NotFound` | |
| `collect` of a cancelled job | `Cancelled` | |
| `collect` of a failed or `lost` job | `WorkFailed` | Shows the failure class |

## 7. Limits and assumptions

- **Unverified on a real cloud.** Tests were done with a fake remote in memory (which implements the protocol and can inject communication faults). The part that actually communicates (`HttpTransport`: requests via `http.client`) was run only over plain `http`, with a loopback (`127.0.0.1`) HTTP server inside this Mac placed in front of the fake remote. It has not been run with HTTPS (TLS) or with a real service's responses. Until a human runs and records the real-connection test, execution on a cloud is "unverified".
- **There is no real service that implements the protocol.** To use it, a human or a provider prepares the service of [section 4](#4-the-protocol-of-the-remote-service). Which cloud to use, the cost, and the credentials are decided by a human.
- **Nothing watches remote jobs locally.** The end is recorded in the control ledger when someone checks the state with `poll`, `collect`, `cancel` or `reap`. The kill switch also reaches the remote only the next time the state is checked.
- **The remote enforces the limits.** The limits on time, memory and logs are sent with the job, and the remote enforces them. The only thing the adapter checks locally is the total size of the outputs it fetches.
- **Reconciliation after an interruption (`factory reconcile`) can also be run on a control ledger that has remote jobs.** Reconciliation makes running remote jobs that have no local process `lost`, and removes the token of jobs whose submission response was lost. The adapter recovers both. For a `lost` job, it asks the remote the next time the state is checked, and if the remote reports success or failure, it records that end (the control ledger allows only the transitions from `lost` to `succeeded` or `failed`). If the job is still running, it waits until it ends, and if there is a cancellation request or the kill switch, it asks the remote to stop. A job whose token was removed is resent with the recorded `owner`, so it remains the same job on the remote. However, a job that the remote cancelled or lost stays `lost` in the control ledger, and reconciliation does not settle the reservation of a `lost` job. The local ComputeRunner's `reap` does not touch jobs that have a remote record.
- **Changing `endpoint_id` leaves jobs on the previous execution target behind.** The adapter looks only at jobs with its own `endpoint_id`. If you change the configured `endpoint_id`, jobs running on the previous execution target are looked at by no one until the configuration is changed back to the previous name (their reservations also remain). Sending a job in the middle of submission to the previous execution target to the new execution target is refused. Change it only after confirming there are no running jobs.
- **Cancellation during submission**: a job cancelled while waiting for the submission response becomes `cancelled` in the control ledger and leaves a tombstone on the remote. On a service that does not keep tombstones, a submission that arrives late can start after that.
- **Outputs are held in memory.** Each output is read whole into memory, one at a time, re-hashed, and then written.
- **There is one time limit per operation.** Each request is given the remaining time, and once the limit has passed, no further request is sent. In real communication, the socket limit is reset to the remaining time before connecting, sending, the start of the response, and each chunk of the body, and there is also a watcher that closes the socket at the deadline, so even a peer that sends one byte at a time slowly cannot extend the limit. However, the limit does not apply to DNS name resolution before connecting. A single control-ledger statement waits up to the remaining time as of when the operation opened the control ledger.
- HTTP proxy environment variables are not used. Redirects are not followed.
- The protection of the token is a logical separation within the same macOS user. Processes running as the same user (including agents) can read the secret files.
- Computation and transfer on the remote incur the provider's charges. The factory's budget does not count this cost.

### Real-connection test (done by a human)

Confirmation on a real remote is run by a human, after a human has decided to run jobs outside the Mac and has prepared a service that implements the protocol. The test is not selected by default, and runs only when `network` is given explicitly and all of the following environment variables are set. In the environment variables, write only the endpoint, names and the **names** of the secrets (do not write the token's value; the value is read from the SecretProvider in [section 3](#3-token-placed-by-a-human)).

| Environment variable | Content |
|---|---|
| `FACTORY_REMOTE_TEST_ENDPOINT` | The base URL of the service (`https`, or `http` to loopback) |
| `FACTORY_REMOTE_TEST_ENDPOINT_ID` | The name of the execution target |
| `FACTORY_REMOTE_TEST_TOKEN_SECRET` | The name of the token's secret (purpose `remote_compute`) |
| `FACTORY_REMOTE_TEST_OPERATION` | The name of the operation to run on the remote (one that runs without arguments and produces one or more outputs) |
| `FACTORY_REMOTE_TEST_OS` | `linux` or `darwin` |
| `FACTORY_REMOTE_TEST_ARCH` | `x86_64` or `arm64` |
| `FACTORY_REMOTE_TEST_PROJECT` (optional) | The root of the project where the secret is placed (default: this checkout) |

For developers: the test is `test_v12_network_a_job_round_trips_on_a_real_remote` in `tests/unit/test_v12_remote_runner.py`, run with `uv run pytest -m network tests/unit/test_v12_remote_runner.py`.

- The test creates one job in a temporary control ledger, performs `submit`→`collect`, and re-hashes the outputs locally.
- It does not run if `FACTORY_NO_NETWORK` is set. It is not selected by the normal checks (a selection that excludes `network`). A skip is not a success.

## 8. Verification status

| Item | Status |
|---|---|
| Conformance tests of the ComputeRunner port (timeout, duplicates, lost responses, cancellation, corrupt bytes, basics) | Confirmed with the fake remote |
| Refusal of outputs corrupted inside the remote or in transit, dangerous names, and outputs over the limit | Confirmed with the fake remote |
| The control ledger, budget and kill switch stay local, and the control ledger, reservations and permits are not sent | Confirmed with the fake remote |
| The token not appearing in display, exceptions, logs or environment variables; no child process started | Confirmed with the fake remote |
| Selection via the composition root's configuration, and `submit`→`collect` | Confirmed with the fake remote |
| The part that actually communicates (`HttpTransport`) | Confirmed with loopback `http` (round trip, and timeout against a peer that sends slowly). HTTPS is **unverified** |
| Execution on a real cloud | **Unverified** (the real-connection test is written, but no human has run and recorded it) |
| Use from the factory's existing processing (running a case's pipeline) | **None** ([section 1](#1-position)) |

### Record of runs on a real cloud

While there is no record, execution on a cloud is "unverified". A record is added by the person who ran the real-connection test, writing the date, the `endpoint_id`, the test that was run, the result, and who recorded it. The "unverified" in this section and in the table above is pinned by a check, so when adding a record, a human also reviews that check's rule and amends it in the same change (the shape of the record is decided in that review).
For developers: what pins it is `test_v12_s2_the_guide_says_unverified_until_a_network_run_is_recorded` in `tests/unit/test_v12_remote_runner.py`.

- (no record)
