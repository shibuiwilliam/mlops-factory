<!-- translation-of: docs/user/runbooks/isolated-profile.md sha256:a784cc8146761829064f7be90543b54a38f284b5404d2d6fef51f280b41fc579 -->
> English translation of [docs/user/runbooks/isolated-profile.md](../../../user/runbooks/isolated-profile.md). The Japanese original is canonical; if they differ, the original is right.

# Operating the isolated profile (isolated) (Q02)

Runs the candidate's code in a container of Docker Desktop (a Linux VM). The design and its limits are in [14-threat-model](../../design/14-threat-model.md). **native is not isolation** (it is logical separation under the same UID). What isolated protects is only the candidate's code; the agent itself runs on the host. (For developers: the decision is in [ADR-0062](../../../dev/adr/0062-security-and-isolation.md))

## Prerequisites

- Docker Desktop is running (`docker version` returns a Server). The operator manages the VM. Neither the Docker socket nor `DOCKER_HOST` is given to the candidate or the agent.
- Only anomaly_demo is in scope. Other cases are refused with `case_not_supported`.
- This check has the `isolated` marker and runs only when `-m isolated` is given (it is not part of the usual full run. It is not part of `make check` either).

## Image names, versions, creation and deletion

| Item | Value |
|---|---|
| Public image fetched (once) | `python:3.12-slim@sha256:af4e85f1cac90dd3771e47292ea7c8a9830abfabbe4faa5c53f158854c2e819d` (Python 3.12.7, Debian bookworm, about 150 MB). Pinned by digest. The tag is a record for humans |
| Image this project creates | `mlops-factory-isolated-anomaly:<12桁>` (currently `59f75cf1a48f`, about 529 MB). `<12桁>` is the beginning of the digest of the base, the closure of `uv.lock`, the fetch script and the commit settings; if any of them changes, the tag is different |
| container | `mlops-factory-isolated-run-<hex>` (created for each run, and `docker rm -f` after it ends). The one for build is `mlops-factory-isolated-build-<hex>` |
| Identification | Every object has the label `org.mlops-factory.isolated=1` and the name prefix `mlops-factory-isolated`. Only objects that satisfy both are deleted |
| Location | The storage of Docker Desktop (outside this directory). No image is created in the project's `.factory/` |

```bash
uv run --frozen python -m mlops_factory.isolation.image status   # 現在のspec・image・wheelのsha256・自分のimage一覧（無ければ終了1）
uv run --frozen python -m mlops_factory.isolation.image build    # 無ければ作る（pipのためnetworkを使う、唯一の用途）
uv run --frozen python -m mlops_factory.isolation.image remove   # このprojectのcontainerとimageだけを削除
```

`build` uses neither a Dockerfile nor the build cache. It creates a build container from the base image, fetches the closure of `uv.lock` (numpy, pandas, scikit-learn, skops, pydantic, pyyaml and their dependencies) one by one with `pip download --only-binary=:all: --no-deps`, checks that the names and versions match the lock and that platform-independent wheels match the sha256 in `uv.lock`, records every sha256 to `/opt/mlops-factory/wheels.lock.json`, installs them offline (`pip check`), commits, and deletes the build container.

Manual deletion (when `remove` cannot be used):

```bash
docker rm -f $(docker ps -a --filter label=org.mlops-factory.isolated=1 -q)   # 無ければ引数なしでエラーになるだけ
docker image rm mlops-factory-isolated-anomaly:59f75cf1a48f
docker image rm python:3.12-slim        # 取得した公開image。他のprojectが使っていなければ（使っている場合は残す）
```

`remove` does not delete the public base image (because others use it).

## Runtime restrictions

`--network none`, `--read-only`, `/tmp` is a 16 MiB `noexec,nosuid,nodev` tmpfs, `--cap-drop ALL`, `no-new-privileges`, `--ipc none`, PID 64, CPU 1, RAM 768 MiB (no swap), `nofile` 256, non-root (65534:65534), no logging driver, and only two read-only mounts: `/candidate` (the verified bundle, code and runner) and `/input` (`records.json` with features only). The time is 120 seconds by default; stdout is limited to number of lines × 512 B + 4 KiB (killed if exceeded); stderr is discarded, keeping only the count and the hash.

Before starting, `docker inspect` is matched against the requirements above, and if even one differs, the container is **deleted without being started** (`container_config`). The candidate's output is a single strict JSON array, and unless every item matches the frozen output schema, it is refused with `output_schema`/`coverage`.

## Evaluation

`isolation.evaluate.evaluate_isolated`: the entry is the acceptance intake (the same checks, the same quota). The evaluator reads the holdout only once and builds the requests from the features only; the candidate infers inside the container; **after** the predictions are stored, the labels are decrypted and matched, and the G01 gate recomputes the metrics. The result is not an `EvaluationReport` and does not become current evidence (`evidence=False`). Running the formal acceptance evaluation in a container requires a change to `evaluation/acceptance.py`. (For developers: a requirement of ADR-0062)

## Checks

```bash
FACTORY_NO_NETWORK=1 uv run --frozen pytest -q tests/security/test_q02_isolated.py tests/scenarios/test_x16_malicious_candidate.py -m isolated  # 開発者向け
```

When Docker is not available, it **fails rather than skipping** (not being able to check is not treated as success). When run, each check creates a container and deletes it before finishing (if one is left, it fails). What to check when it fails: `docker ps -a --filter label=org.mlops-factory.isolated=1`.

## Limits (not hidden)

- The behaviour inside the container was confirmed from the settings of `docker inspect` and from results observed by the candidate (an exploratory probe). The contents of the seccomp profile, whether a user namespace is used, and the kernel's enforcement of each option have not been independently demonstrated.
- VM escape, the host administrator and the Docker daemon are trusted.
- `uv.lock` resolves only for macOS, so the Linux wheels rely on pinned versions and recording the sha256 on first use (trust on first use). No vulnerability database is consulted.
