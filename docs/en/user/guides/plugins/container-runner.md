<!-- translation-of: docs/user/guides/plugins/container-runner.md sha256:a11eb29cbca33cde2c95189703e3b8dde9267dfb2593ff4f1c98b9f87d2874a3 -->
> English translation of [docs/user/guides/plugins/container-runner.md](../../../../user/guides/plugins/container-runner.md). The Japanese original is canonical; if they differ, the original is right.

# The container ComputeRunner (Docker on this Mac, linux/arm64)

> This guide summarises the preparation and the limits of the adapter that runs control-ledger jobs inside a container on this Mac's Docker (the Linux VM of Docker Desktop, linux/arm64). The specification is §3 (the ComputeRunner port) and §7 (what becomes invalid when changed) of [design 19](../../../design/19-ports-and-plugins.md). **Right now, not a single operation is declared as allowed to run in a container.** Therefore, even if you choose container in the configuration, it is refused with a reason ([section 2](#2-choosing-done-by-a-human)). The adapter itself has been checked on this Mac with real containers.

## 1. Position

- It provides the same port as the local ComputeRunner (`submit`, `poll`, `cancel`, `collect`, `reap`), by running inside a container. Job state, budget and the kill switch stay in the local control ledger.
- For each job, one **supervising process** runs locally. The control ledger records the pid of this process, so `factory stop`, the kill switch and `factory reconcile` work on container jobs just as they do on local jobs.
- It does not connect to acceptance evaluation, holdout, issuing and revoking permits, the Registry, or the management console.
- The default remains the local ComputeRunner as before. If there is no configuration file, nothing changes.

## 2. Choosing (done by a human)

The operations allowed to run in a container are declared explicitly in the code. **Right now the list is empty** (no operation is declared). Which operations to run in a container is a human decision. `pipeline.repro` uses the project's working location and the data tree, so it cannot run in a container, and the configuration check refuses it with a reason.

After operations are declared, choose it in the configuration file `.factory/operator/compute_runner.yaml`.

```yaml
schema_version: factory.compute-runner/v1
kind: container
image:
  ref: mlops-factory-compute:<spec>
  digest: "sha256:<image の内容の digest>"   # `image status` が示す値を写す
operations: [<宣言された操作の名前>]
mount_source: true        # 工場のソースコードを読取り専用で見せる
# docker_host: unix:///…  # 省略すると、CLI が解決した unix の socket を使う
```

- The configuration file must not be a link, must be owned by you, and must have permissions that others cannot write. Configuration error messages do not quote input values.
- The Docker endpoint is `unix://` only. The caller's `DOCKER_HOST` and `DOCKER_CONTEXT` are not used. Before running, it confirms that the daemon is Linux and has the same arch as the image.

## 3. Preparing the image (done by a human; uses the network once)

```bash
uv run python -m mlops_factory.adapters.container.image build    # 作る（base image の取得と pip に network を使う）
uv run python -m mlops_factory.adapters.container.image status   # ref と digest を示す
uv run python -m mlops_factory.adapters.container.image remove   # 消す
```

- The base image `python:3.12-slim` is pinned by digest (linux/arm64).
- Dependencies are exported from the Linux arm64 resolution in `uv.lock`, and installed with pip checking the hash of every line (`--require-hashes`).
- The default image contains only the core dependencies. Operations that use torch, xgboost or lightgbm do not run in this image.
- What this adapter creates in Docker carries the label `org.mlops-factory.compute=1` and the name prefix `mlops-factory-compute-`. It removes only things that have both, and does not touch other containers or images (it does not prune either).

## 4. Restrictions inside the container

- The job runs as uid 65534 without any capabilities. There is no network, and the root file system is read-only.
- The job can see only the input `/job/in` (read-only) and the output `/job/out` (with `mount_source: true`, the factory's source code is also visible, read-only). `/tmp` is a 256 MiB tmpfs.
- The watcher inside the container (root, with only the kill capability) cannot be stopped by the job. If the supervising process goes away, the watcher stops the job (10 seconds by default).
- The names of the host paths that are mount sources are visible to the job through `/proc/self/mountinfo`. Only the names are visible; the job cannot enter them.

## 5. What is checked locally

- After the container is gone, the supervising process examines the output and then moves it to the local `out/`. Links, special files, nesting that is too deep, and reserved names (names that differ only in upper/lower case or in Unicode normalization are treated as the same name) are job failures.
- The output size is also measured during the run, and the job is stopped if it exceeds the limit (`compute_resource`).
- Success is recorded only after the digest of the result manifest is checked locally.
- Even if the job itself ends with the exit code that the supervising process uses, it is recorded as a job error (`implementation_bug`).

## 6. Limits and assumptions

- It has been run only on this Mac (Apple silicon, Docker Desktop, linux/arm64). Other archs, OSes and execution platforms have not been checked.
- The stage cache key includes the OS, the arch and the digest of the container image. Records from local macOS runs and records from container runs do not match each other.
- In cases such as the supervising process being killed, the job is lost (recorded as a platform failure). A stopped container is removed by the next `reap`.
- The output size can exceed the limit by as much as can be written between measurements.
- The memory of the Docker Desktop VM is not counted toward the RSS target of this Mac's profile.

For developers: the checks are `tests/integration/test_v09_container_runner.py` (marker `isolated`, run only when given explicitly; if Docker or the image is absent, it fails rather than skips) and `tests/unit/test_v09_environment_facts.py`.
