<!-- translation-of: docs/user/guides/plugins/s3-objectstore.md sha256:1f0129ec4ede09372bf6bc1597b3a64505e1b05dd54d4ea60fe8509d911f129d -->
> English translation of [docs/user/guides/plugins/s3-objectstore.md](../../../../user/guides/plugins/s3-objectstore.md). The Japanese original is canonical; if they differ, the original is right.

# The S3-compatible ObjectStore (includes unverified parts)

> This guide summarises the configuration and the limits of the adapter that places copies of the factory's objects (content-addressed, immutable bundles of files) in an S3-compatible bucket (AWS S3, MinIO and so on). The specification is §3 (the ObjectStore port), §5 (what stays local) and §6 (checks) of [design 19](../../../design/19-ports-and-plugins.md). **Its behaviour has not been confirmed on real S3 or MinIO** ([section 8](#8-verification-status)).

## 1. Position

- It provides the same port as `.factory/objects/sha256` (the local ObjectStore) (`put`, `exists`, `verify`, `materialize`) on top of an S3-compatible bucket. The digest scheme is the same as locally, and the same content gets the same digest.
- No SDK is used. With only the Python standard library, it performs AWS Signature Version 4 signing and HTTPS requests. No dependencies are added.
- This guide is under `plugins`, but this adapter is not a plugin running in a separate process. It is an adapter running inside the factory's process, and only the factory's composition root (`mlops_factory.composition`) loads it. This is so that credentials are not passed to a child process.
- The default remains the local ObjectStore as before. If there is no configuration file, nothing changes.
- **The factory's current processing does not use the ObjectStore port yet.** Freezing candidates, the evaluator bundle and loading for inference read and write the local object processing (`.factory/objects`) directly, as before. Choosing S3 does not change where these processes store things. Only code that asks the composition root (`mlops_factory.composition.object_store`) for the ObjectStore port uses this adapter. There is also no command yet that copies local objects to a bucket. "End to end" in this guide means as far as choosing S3 in the composition root's configuration and doing `put`→`exists`→`verify`→`materialize` through that port.
- It does not connect to acceptance evaluation, holdout, the control ledger, budget, permits or the Registry ([section 7](#7-what-it-does-not-connect-to)).

## 2. Choosing (done by a human)

Copying objects to a bucket means sending the factory's files (which may include models and data) outside the Mac. **Whether to choose S3 is a human decision.** Do not let an agent such as Claude Code choose it. A human writes the configuration file in the operator's area.

```text
.factory/operator/object_store.yaml
```

```yaml
schema_version: factory.object-store/v1
kind: s3
bucket: my-factory-objects        # 小文字・数字・'.'・'-'（3〜63 文字）
prefix: factory/objects           # 省略可（bucket の直下）。小文字の英数字・'.'・'_'・'-' を '/' でつなぐ
region: ap-northeast-1
endpoint: null                    # 省略時は https://s3.<region>.amazonaws.com
addressing: virtual               # virtual（<bucket>.<host>）か path（<host>/<bucket>）
credentials:                      # secret の「名前」だけ。値は書かない
  access_key_id: s3.access-key-id
  secret_access_key: s3.secret-access-key
  session_token: null             # 一時的な資格情報を使うときだけ名前を書く
```

| Field | Content |
|---|---|
| `kind` | `s3` for an S3-compatible bucket, `local` for the local ObjectStore (no other fields can be written). When there is no file, it is also local |
| `endpoint` | For MinIO and the like, write something like `https://minio.example.internal:9000`. `http` can be used only for loopback (`127.0.0.1`, `::1`, `localhost`). User info, path and query cannot be written |
| `prefix` | Segments of lowercase alphanumerics, `.`, `_` and `-` joined with `/` (no leading or trailing `/`, up to 256 bytes). Uppercase is refused so that a secret access key pasted by mistake (which contains uppercase) is not accepted |
| `addressing` | For MinIO it is usually `path`. When using a bucket whose name contains `.` over `https`, `path` is required (because the name on the TLS certificate does not match). When the endpoint is an IP address or `localhost`, `virtual` cannot be used (because a name like `<bucket>.<IP>` cannot be resolved). Use `path` |
| `credentials` | SecretProvider names ([section 3](#3-credentials-placed-by-a-human)). Writing values is refused by the configuration check. The refusal message does not quote the written value |

- The configuration file must be a regular file owned by the user themself, with a mode that group and others cannot write (e.g. `0600`). Otherwise it is refused. Symlinks are also refused.
- Unknown fields, an unknown `kind`, and a different `schema_version` are refused (it does not fall back to local).
- Configuration error messages show only which field violated which rule, and do not quote the written value (so as not to display a secret pasted into the wrong field).
- File operations by an agent such as Claude Code are refused for writes under `.factory/`. However, this is a logical separation within the same macOS user, not an enforcement.
- From code, the configuration document can also be passed directly with `composition.object_store(paths, settings)` (it takes precedence over the file).

## 3. Credentials (placed by a human)

Credentials are put neither in the configuration nor in environment variables. They are read by name, on each operation, from the factory's SecretProvider (`.factory/operator/secrets/`). The purpose is `object_store`.

```text
.factory/operator/secrets/            # mode 0700、利用者自身の所有
  s3.access-key-id.json               # mode 0600
  s3.secret-access-key.json           # mode 0600
```

Each file has the following shape (the value is not an example; replace it with the real value).

```json
{"schema_version": "factory.operator-secret/v1", "purposes": ["object_store"], "value": "<値>"}
```

- A secret whose `purposes` does not include `object_store` cannot be used (it is refused, and no request is sent).
- The value is used only for signing inside the adapter. It is not put into display (repr), exception messages, logs, environment variables, or child processes. The adapter does not start processes. In real communication, it uses one thread per request that watches for timeouts, and stops it before that request returns. S3 error responses can contain the access key id or the string to sign, so the response body is not displayed; only the HTTP status and the S3 error `Code` are displayed.
- Keep permissions minimal. Only `s3:PutObject`, `s3:GetObject` and `s3:ListBucket` on the target prefix are needed. It is recommended not to grant `s3:DeleteObject` (the adapter does not delete).
- Issuing, rotating and revoking keys is done by a human. If you replace the file, the new value is used from the next operation.

## 4. Layout inside the bucket

```text
<prefix>/sha256/<hex>/files/<member>    member ごとに 1 つの S3 object（中身の byte）
<prefix>/sha256/<hex>/manifest.json     {"files": {member: "sha256:<hex>"}, "meta": {...}} の canonical JSON
```

- `<hex>` is the digest of the object. The SHA-256 of the manifest's bytes matches the digest.
- The manifest is written **last**. The presence of the manifest is the mark of publication. Members without a manifest (leftovers of an interrupted `put`) are not an object (`exists` is false, `verify` is `NotFound`).
- For member names, in addition to the local ObjectStore's rules, it refuses pairs that become the same after Unicode NFC normalization and case folding (`Model.bin` and `model.bin`, precomposed and decomposed `café`, including directory names). On macOS (APFS) they become one file and one overwrites the other. On `put` they are refused (`Refused`); in a stored manifest they are `CorruptData`.

## 5. What is checked

| Operation | What is checked |
|---|---|
| `put` | Before sending, it computes the digest of each member locally, and reads it again just before sending to confirm that it matches (if it changed in between, it refuses and publishes nothing). It attaches `If-None-Match: *` to every write and does not overwrite an existing key. If an object with the same content is already published, it verifies the whole object, returns the same digest, and writes nothing. If a published object is corrupt, it is `CorruptData` and it is not repaired (the operator repairs it). An existing member is fetched and verified; if its bytes differ, it is `CorruptData` and left as is |
| `exists` | Only checks whether the manifest exists (does not check the bytes) |
| `verify` | Fetches the manifest and confirms that it matches the digest and that the member names are well-formed. It lists the member keys and makes missing members and extra keys `CorruptData`. It fetches every member and recomputes the SHA-256 locally |
| `materialize` | Creates nothing locally until the manifest and the listing are confirmed. Then, while performing the same checks as `verify`, it writes into a temporary directory next to `dest`, re-hashing each file as it is written. After writing everything, it looks at the whole temporary directory, confirms once more that only the members are there, each matching its digest, and then renames it to `dest`. If anything fails, it does not create `dest`, and removes the temporary directory and the parent directories this operation created. If `dest` already exists, it refuses |

Errors map as follows.

| Situation | Port exception | Meaning |
|---|---|---|
| Timeout (`timeout_s`) | `PortTimeout` | The result is unknown. Resend the same `put`, or check with `exists` |
| Communication failure, 5xx, 429 (throttling) | `PortUnavailable` | The result is unknown. Same as above |
| 3xx (wrong region or endpoint), 400, 401, 403, 405, 411, 413 | `Refused` | Nothing has been applied |
| 404 to a write, or the error `Code` is `NoSuchBucket` | `Refused` | The bucket does not exist (a configuration error). This is distinguished from an object not existing |
| 501 | `Unsupported` | That store does not provide conditional writes or the like |
| Mismatch in a published object's bytes, manifest, or member count | `CorruptData` | Returns nothing and writes nothing |
| No manifest | `NotFound` | |
| Credentials cannot be read | `Refused` (a read timeout is `PortTimeout`) | No request is sent |

## 6. Limits and assumptions

- **Unverified on real S3 and MinIO.** Tests were done with a fake S3 in memory (which checks the shape of the signature and `If-None-Match: *`). The part that actually communicates (`HttpTransport`: requests via `http.client`) was run only over plain `http`, with a loopback (`127.0.0.1`) HTTP server inside this Mac placed in front of the fake S3. It has not been run with HTTPS (TLS) or with real S3 responses. Until a human runs and records the real-connection test, support for the cloud is "unverified".
- The signing implementation was confirmed by reproducing AWS's published Signature Version 4 example (IAM `ListUsers`). The S3-specific points (encoding the path only once, attaching `x-amz-content-sha256`) have not been confirmed on the real thing.
- **`exists` and `verify` need `s3:ListBucket`.** Without it, S3 returns 403 instead of 404 for a key that does not exist, so even when an object merely does not exist, the result is a refusal (`Refused`) instead of `NotFound` or false. `verify` and `materialize` also use a listing of the member keys (ListObjectsV2).
- **Members are held in memory.** When sending and when verifying, each member is read whole into memory, one at a time. A large model uses that much memory. Members over 5 GiB are refused (there is no multipart upload).
- **There is no delete operation.** Deleting unneeded objects and retention periods are managed by a human with the bucket's features (lifecycle and so on).
- **There is one time limit per request.** Each request is given the operation's remaining time, and once the limit has passed, no further request is sent. In real communication, the socket limit is reset to the remaining time before connecting, sending, the start of the response, and each chunk of the body, and in addition a watcher closes the socket at the deadline, so even a peer that sends one byte at a time slowly cannot extend the limit. However, the limit does not apply to DNS name resolution before connecting, so an operation can take longer than the limit.
- Consistency assumptions: reads and listings immediately after a write are up to date (AWS S3 has had strong consistency since December 2020). The store honours conditional writes with `If-None-Match: *` (AWS S3 has supported it since August 2024). On an S3-compatible store that ignores this header, another writer writing at the same time can overwrite a key. Keys are determined by content, so normally the bytes are the same, but a corrupt leftover member could be "repaired" by an overwrite.
- HTTP proxy environment variables are not used. Redirects are not followed (a wrong region is `Refused`). If the Mac's clock is far off, S3 refuses the signature (`RequestTimeTooSkewed`, `Refused`).
- The protection of credentials is a logical separation within the same macOS user. Processes running as the same user (including agents) can read the secret files.
- Requests to and transfers from the bucket incur the provider's charges. The factory's budget does not count this cost.

### Real-connection test (done by a human)

Confirmation on a real bucket is run by a human, after a human has decided to send objects outside the Mac. The test is not selected by default, and runs only when `network` is given explicitly and all of the following environment variables are set. In the environment variables, write only the endpoint, bucket, region and the **names** of the secrets (do not write credential values; the values are read from the SecretProvider in [section 3](#3-credentials-placed-by-a-human)).

| Environment variable | Content |
|---|---|
| `FACTORY_S3_TEST_ENDPOINT` | The endpoint URL (`https`, or `http` to loopback) |
| `FACTORY_S3_TEST_BUCKET` | The bucket name |
| `FACTORY_S3_TEST_REGION` | The region |
| `FACTORY_S3_TEST_ACCESS_KEY_ID_SECRET` | The name of the secret for the access key id |
| `FACTORY_S3_TEST_SECRET_ACCESS_KEY_SECRET` | The name of the secret for the secret access key |
| `FACTORY_S3_TEST_ADDRESSING` (optional) | `path` (default) or `virtual` |
| `FACTORY_S3_TEST_PROJECT` (optional) | The root of the project where the secrets are placed (default: this checkout) |

For developers: the test is `test_v07_network_round_trip_on_a_real_store` in `tests/unit/test_v07_s3_objectstore.py`, run with `uv run pytest -m network tests/unit/test_v07_s3_objectstore.py`.

- The test writes one small object under `factory-v07-network-test/<乱数>/` and confirms `put`→`exists`→`verify`→`materialize`. It does not delete, so a human removes the written object from the bucket.
- It does not run if `FACTORY_NO_NETWORK` is set. It is not selected by the normal checks (a selection that excludes `network`).

## 7. What it does not connect to

- Acceptance evaluation, holdout labels, pinning the evaluator, freezing candidates and verifying digests stay local ([design 19](../../../design/19-ports-and-plugins.md) §5). Bytes taken out of the bucket always have their digest recomputed locally.
- It does not connect to the control ledger (jobs, budget, audit) or to issuing and revoking permits. The adapter's modules do not import the code of the control ledger, budget, permits or acceptance evaluation (confirmed by tests).
- It does not connect to the MLflow Registry or the management console either.

## 8. Verification status

| Item | Status |
|---|---|
| Conformance tests of the ObjectStore port (timeout, duplicates, lost responses, corrupt bytes, basics) | Confirmed with the fake S3 (path style and virtual-host style) |
| Refusal of bytes corrupted in transit, extra keys, missing members, fake manifests | Confirmed with the fake S3 |
| Credentials not appearing in display, exceptions, logs or environment variables; no child process started | Confirmed with the fake S3 |
| Selection via the composition root's configuration, and `put`→`exists`→`verify`→`materialize` | Confirmed with the fake S3 |
| Reproduction of AWS's published SigV4 example | Confirmed |
| The part that actually communicates (`HttpTransport`) | Confirmed with loopback `http` (round trip, and timeout against a peer that sends slowly). HTTPS is **unverified** |
| Behaviour on real AWS S3 and MinIO | **Unverified** (the real-connection test is written but has not been run) |
| Use from the factory's existing processing (freezing candidates and so on) | **None** ([section 1](#1-position)) |
