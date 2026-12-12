"""V09-S1: a stage cache record never matches across different environments.

The stage cache key (schema v3 since V09) carries this machine's operating system and architecture in its
environment facts, and a run outside this machine (the container runner, V09) adds the digest of its
execution target, which names the image by its CONTENT digest. The checks below compute real keys over a tmp
project with the fraud case's real pipeline spec and params (placeholder code and input bytes), write a real
stage cache record and look it up from other environments:

- macOS arm64, macOS x86_64 and Linux aarch64 hosts give three keys, and a record made on one is a miss
  (`key_changed`) on the others; the same host gives the same key again (a hit: the positive control);
- a container run's key differs from every local key, a container of another image differs, and one image
  under two tags is one environment (same key);
- the key is the v2 document with a new schema name and exactly two more facts (`os`, `arch`): this states
  what V09 changed in a local key (every earlier record misses, accepted);
- the container runner's `env_digest` is the digest of its target, and it refuses a request that names
  another environment before it touches Docker.

No container runs here (the Docker CLI is a stub that fails the test if called).
"""

from __future__ import annotations

import contextlib
import os
import platform
import shutil
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.adapters.container import compute as ccompute
from mlops_factory.adapters.container.compute import ContainerComputeRunner
from mlops_factory.adapters.container.docker import Docker
from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.contracts.manifests import ContainerImage, ExecutionTarget
from mlops_factory.contracts.pipeline_spec import stage_cache_key_from_files
from mlops_factory.control.executor import Operation
from mlops_factory.control.ledger import Ledger
from mlops_factory.orchestration import stagecache as sc
from mlops_factory.orchestration.spec import load_params_doc, load_spec, normalise_params
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import ComputeLimits, ComputeRequest
from mlops_factory.ports.errors import CorruptData, Refused, Unsupported
from mlops_factory.profiles import get_profile

ROOT = Path(__file__).resolve().parents[2]
CASE = "fraud_demo"
STAGE = "train"
IMAGE_A = ContainerImage(ref="mlops-factory-compute:aaaaaaaaaaaa", digest=digest_bytes(b"v09 image a"))
IMAGE_B = ContainerImage(ref="mlops-factory-compute:bbbbbbbbbbbb", digest=digest_bytes(b"v09 image b"))
HOSTS = {
    "darwin-arm64": ("Darwin", "arm64"),
    "darwin-x86_64": ("Darwin", "x86_64"),
    "linux-arm64": ("Linux", "aarch64"),
}


def _project(dest: Path) -> None:
    """The fraud case's real pipeline spec and params; every code path and input is a placeholder file."""
    (dest / "pipelines" / CASE).mkdir(parents=True)
    for name in ("pipeline.yaml", "params.yaml"):
        shutil.copyfile(ROOT / "pipelines" / CASE / name, dest / "pipelines" / CASE / name)
    spec = load_spec(dest, CASE)
    code = {p for st in spec.stages for p in spec.code_paths(st.name)}
    paths = code | {i for st in spec.stages for i in st.inputs if not i.startswith("sha256:")}
    for rel in sorted(paths):
        if any(other.startswith(rel + "/") for other in paths):
            (dest / rel).mkdir(parents=True, exist_ok=True)
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / rel).write_bytes(b"v09-placeholder:" + rel.encode())
    (dest / ".python-version").write_text("3.12\n")


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(platform, "python_version", lambda: "3.12.0")
    monkeypatch.setattr(platform, "python_implementation", lambda: "CPython")
    root = tmp_path / "proj"
    _project(root)
    return root


def _host(monkeypatch: pytest.MonkeyPatch, host: str) -> None:
    system, machine = HOSTS[host]
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)


def _key(root: Path, env_digest: str | None = None) -> str:
    spec, doc = load_spec(root, CASE), load_params_doc(root, CASE)
    threads = dict(get_profile("lite").thread_env)
    return sc.StageCache(root, CASE).key(spec, STAGE, doc, threads=threads, env_digest=env_digest)


def _container(image: ContainerImage) -> str:
    return sc.environment_digest(ExecutionTarget(kind="container", os="linux", arch="arm64", image=image))


def _record(root: Path, key: str) -> list[str]:
    """Write the stage's declared outputs and record them under `key`; return the declared outputs."""
    outputs = sorted(load_spec(root, CASE).stage(STAGE).outputs)
    for rel in outputs:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(b"v09 output " + rel.encode())
    sc.StageCache(root, CASE).record(STAGE, key, outputs)
    return outputs


def test_v09_s1_os_and_arch_separate_local_keys_and_a_record_from_another_host_misses(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = {}
    for host in HOSTS:
        _host(monkeypatch, host)
        keys[host] = _key(project)
        assert _key(project) == keys[host], f"{host}: the key is not stable"
    assert len(set(keys.values())) == 3, keys

    _host(monkeypatch, "darwin-arm64")
    outputs = _record(project, keys["darwin-arm64"])
    cache = sc.StageCache(project, CASE)
    assert cache.lookup(STAGE, _key(project), outputs).hit  # positive control: same host, same key
    for host in ("darwin-x86_64", "linux-arm64"):
        _host(monkeypatch, host)
        found = cache.lookup(STAGE, _key(project), outputs)
        assert (found.hit, found.reason) == (False, sc.KEY_CHANGED), host


def test_v09_s1_a_container_key_never_matches_a_local_key_or_another_image(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _host(monkeypatch, "darwin-arm64")
    local = _key(project)
    in_a, in_b = _key(project, _container(IMAGE_A)), _key(project, _container(IMAGE_B))
    assert len({local, in_a, in_b}) == 3
    # the tag is informative: one image under another tag is the same environment
    retagged = IMAGE_A.model_copy(update={"ref": "mlops-factory-compute:retagged"})
    assert _key(project, _container(retagged)) == in_a
    # another OS or architecture of the target is another environment, with the same image digest
    other_arch = ExecutionTarget(
        kind="remote", os="linux", arch="x86_64", image=IMAGE_A, endpoint_id="lab-gpu"
    )
    same_arch = other_arch.model_copy(update={"arch": "arm64"})
    assert sc.environment_digest(other_arch) != sc.environment_digest(same_arch) != _container(IMAGE_A)

    outputs = _record(project, in_a)
    cache = sc.StageCache(project, CASE)
    assert cache.lookup(STAGE, in_a, outputs).hit  # positive control
    for other in (local, in_b):
        found = cache.lookup(STAGE, other, outputs)
        assert (found.hit, found.reason) == (False, sc.KEY_CHANGED)
    sc.StageCache(project, CASE).record(STAGE, local, outputs)
    found = cache.lookup(STAGE, in_a, outputs)  # a local record is no hit for the container either
    assert (found.hit, found.reason) == (False, sc.KEY_CHANGED)


def test_v09_s1_the_local_key_document_is_schema_v3_with_the_os_and_arch_facts(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What V09 changed in a local key, stated as the document it digests."""
    spec = load_spec(project, CASE)
    threads = dict(get_profile("lite").thread_env)
    v2_environment = {
        "python": "3.12.0",
        "implementation": "CPython",
        "python_version_file": digest_file(project / ".python-version"),
        "threads": dict(sorted(threads.items())),
    }
    base = stage_cache_key_from_files(
        spec, STAGE, project, normalise_params(spec, STAGE, load_params_doc(project, CASE))
    )
    for host, (os_name, arch) in {
        "darwin-arm64": ("darwin", "arm64"),
        "linux-arm64": ("linux", "arm64"),
    }.items():
        _host(monkeypatch, host)
        facts = sc.StageCache(project, CASE).environment_facts(threads)
        assert facts == {**v2_environment, "os": os_name, "arch": arch}
        expected = {
            "schema": "factory.stage-cache.key/v3",
            "stage_key": base,
            "outputs": sorted(spec.stage(STAGE).outputs),
            "environment": facts,
        }
        assert _key(project) == digest_json(expected)
        assert _key(project, _container(IMAGE_A)) == digest_json(
            {**expected, "runner_environment": _container(IMAGE_A)}
        )


def test_v09_s1_a_local_target_has_no_environment_digest_and_a_bad_digest_is_refused(project: Path) -> None:
    with pytest.raises(sc.StageCacheError):
        sc.environment_digest(ExecutionTarget(kind="local", os="darwin", arch="arm64"))
    with pytest.raises(sc.StageCacheError):
        _key(project, "not-a-digest")


# ----------------------------------------------------------------------------- the runner's environment


class NoDocker(Docker):
    """Fails the test if the runner calls Docker."""

    calls: list[list[str]]

    def __init__(self) -> None:
        super().__init__(binary="/nonexistent/docker")
        self.calls = []

    def run(self, args: Any, **kw: Any) -> Any:
        self.calls.append(list(args))
        raise AssertionError(f"docker was called: {list(args)[:2]}")


OPS = {"train": Operation("v09.train", frozenset({"seed"}), result_manifest=True)}
LIMITS = ComputeLimits(wall_seconds=60, rss_bytes=1 << 30)


def _runner(tmp_path: Path, image: ContainerImage = IMAGE_A) -> tuple[ContainerComputeRunner, NoDocker]:
    docker = NoDocker()
    return ContainerComputeRunner(FactoryPaths(tmp_path), OPS, image=image, docker=docker), docker


def _job(tmp_path: Path, job_id: str) -> None:
    with contextlib.closing(Ledger(FactoryPaths(tmp_path).control_db)) as led:
        job, _ = led.submit_job(
            "train", f"v09-{job_id}", {"args": {"seed": 1}, "positional": []}, actor="v09"
        )
        led.conn.execute("UPDATE jobs SET job_id=? WHERE job_id=?", (job_id, job.job_id))
        led.transition(job_id, "reserved", expected_version=0, actor="v09", reason="test")


def _request(job_id: str, **update: Any) -> ComputeRequest:
    base = ComputeRequest(job_id=job_id, operation="train", args={"seed": 1}, limits=LIMITS)
    return base.model_copy(update=update)


def test_v09_s1_the_container_runner_names_its_image_environment_and_refuses_another(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = tmp_path / "state"
    state.mkdir()
    runner, docker = _runner(state)
    other, _ = _runner(state, IMAGE_B)
    assert runner.target.image == IMAGE_A and (runner.target.os, runner.target.arch) == ("linux", "arm64")
    assert runner.env_digest == _container(IMAGE_A) != other.env_digest
    _host(monkeypatch, "darwin-arm64")
    assert _key(project, runner.env_digest) != _key(project)  # the key of its runs is not a local key

    _job(state, "j-env")
    with pytest.raises(Refused, match="env_digest"):
        runner.submit(_request("j-env", env_digest=other.env_digest), timeout_s=5)
    with pytest.raises(Unsupported, match="heartbeat"):
        runner.submit(
            _request("j-env", limits=LIMITS.model_copy(update={"heartbeat_timeout_s": 5.0})), timeout_s=5
        )
    with pytest.raises(Refused, match="input"):
        runner.submit(_request("j-env", inputs={"x.csv": digest_bytes(b"x")}), timeout_s=5)
    inputs = FactoryPaths(state).jobs / "j-env" / "in"
    inputs.mkdir(parents=True)
    (inputs / "x.csv").write_bytes(b"other bytes")
    with pytest.raises(CorruptData, match="digest"):
        runner.submit(_request("j-env", inputs={"x.csv": digest_bytes(b"x")}), timeout_s=5)
    assert docker.calls == []
    assert runner.poll("j-env", timeout_s=5).state == "reserved"  # nothing was started or recorded


def test_v09_s1_container_settings_pin_the_image_by_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pydantic import ValidationError

    from mlops_factory.adapters.container.compute import ContainerSettings

    doc = {
        "schema_version": "factory.compute-runner/v1",
        "kind": "container",
        "image": {"ref": IMAGE_A.ref, "digest": IMAGE_A.digest},
        "operations": ["train"],
    }
    # no registered production operation is declared container-capable today; `pipeline.repro` is refused
    with pytest.raises(ValidationError, match="not declared to run in a container"):
        ContainerSettings.model_validate(doc)
    with pytest.raises(
        ValidationError, match=r"pipeline\.repro cannot run in a container: it runs a case pipeline"
    ):
        ContainerSettings.model_validate({**doc, "operations": ["pipeline.repro"]})
    monkeypatch.setattr(ccompute, "CONTAINER_OPERATIONS", frozenset({"train"}))
    settings = ContainerSettings.model_validate(doc)
    (tmp_path / "src").mkdir()
    runner = ContainerComputeRunner.from_settings(FactoryPaths(tmp_path), settings, OPS, docker=NoDocker())
    assert runner.env_digest == _container(IMAGE_A) and runner.source == (tmp_path / "src").resolve()
    sock = ContainerSettings.model_validate({**doc, "docker_host": "unix:///var/run/docker.sock"})
    assert (
        ContainerComputeRunner.from_settings(FactoryPaths(tmp_path), sock, OPS).docker.host
        == sock.docker_host
    )
    off = ContainerSettings.model_validate({**doc, "mount_source": False})
    assert (
        ContainerComputeRunner.from_settings(FactoryPaths(tmp_path), off, OPS, docker=NoDocker()).source
        is None
    )
    for bad in (
        {**doc, "image": {"ref": IMAGE_A.ref}},  # no digest: a tag alone is not a pin
        {**doc, "image": {"ref": IMAGE_A.ref, "digest": "sha256:short"}},
        {**doc, "operations": ["train", "train"]},
        {**doc, "endpoint": "https://example.invalid"},
        {**doc, "docker_host": "tcp://127.0.0.1:2375"},  # a local unix socket only
    ):
        with pytest.raises(ValidationError):
            ContainerSettings.model_validate(bad)


def test_v09_s1_a_refused_submit_leaves_no_spec_so_a_correct_one_is_not_blocked(tmp_path: Path) -> None:
    """A request unlike the job is refused by the local runner's checks BEFORE anything is written: no
    container spec exists afterwards (the spec is written by the executor's start, after every check)."""
    from mlops_factory.adapters.container.supervise import spec_path
    from mlops_factory.ports.errors import IdempotencyConflict

    state = tmp_path / "state"
    state.mkdir()
    runner, docker = _runner(state)
    _job(state, "j-poison")
    with pytest.raises(IdempotencyConflict):
        runner.submit(_request("j-poison", args={"seed": 2}), timeout_s=5)
    assert not spec_path(FactoryPaths(state).jobs / "j-poison").exists() and docker.calls == []
    with contextlib.closing(Ledger(FactoryPaths(state).control_db)) as led:
        job = led.get_job("j-poison")
        assert (job.state, job.job_token) == ("reserved", None)


def test_v09_s1_the_supervisors_own_exits_are_recorded_by_their_meaning(tmp_path: Path) -> None:
    """75 (the lease ran out) is `infrastructure_transient`, 76 (the backstop) is `timeout`, 143 after a
    cancel request is `cancelled`; 143 without one and the job's own codes stay `implementation_bug`."""
    from mlops_factory.adapters.container.docker import DockerUnavailable
    from mlops_factory.adapters.container.supervise import EXIT_BACKSTOP, EXIT_LEASE, EXIT_STOPPED

    class NoDaemon(Docker):
        def run(self, args: Any, **kw: Any) -> Any:
            raise DockerUnavailable("no daemon in a unit test")

    runner = ContainerComputeRunner(FactoryPaths(tmp_path), OPS, image=IMAGE_A, docker=NoDaemon(binary="/x"))
    expected = {
        "lease": (EXIT_LEASE, False, "infrastructure_transient"),
        "backstop": (EXIT_BACKSTOP, False, "timeout"),
        "stopped": (EXIT_STOPPED, True, "cancelled"),
        "plain143": (EXIT_STOPPED, False, "implementation_bug"),
        "own124": (124, False, "implementation_bug"),
    }
    with contextlib.closing(Ledger(FactoryPaths(tmp_path).control_db)) as led:
        executor = runner.new_executor(led, lambda: False)
        for job_id, (code, cancel, failure) in expected.items():
            _job(tmp_path, job_id)
            job = led.get_job(job_id)
            job = led.transition(job_id, "running", expected_version=job.version, actor="v09", reason="test")
            if cancel:
                led.update_fields(job_id, expected_version=job.version, actor="v09", cancel_requested=1)
            outcome = executor._finish(job_id, code, None, {})
            assert outcome.failure_class == failure, job_id
            assert led.get_job(job_id).failure_class == failure


def test_v09_s1_a_docker_context_that_is_not_a_local_socket_is_refused(tmp_path: Path) -> None:
    from mlops_factory.adapters.container.docker import DockerEndpointRefused

    class TcpContext(Docker):
        def run(self, args: Any, **kw: Any) -> Any:
            import subprocess

            assert list(args)[:2] == ["context", "inspect"]
            return subprocess.CompletedProcess(list(args), 0, b"tcp://192.0.2.1:2376\n", b"")

    with pytest.raises(DockerEndpointRefused):
        TcpContext(binary="/nonexistent/docker").endpoint()
    runner = ContainerComputeRunner(
        FactoryPaths(tmp_path), OPS, image=IMAGE_A, docker=TcpContext(binary="/x")
    )
    with pytest.raises(Unsupported, match="unix socket"):
        runner._daemon()
    with pytest.raises(DockerEndpointRefused):
        Docker(host="tcp://127.0.0.1:2375")


def _deep_tree(root: Path, levels: int) -> None:
    """`levels` directories of 40 characters below `root` (made by directory descriptors: the path is far
    longer than macOS's 1024 bytes), a 1 KiB file at level 10, a link and a FIFO at the bottom."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    for level in range(levels):
        os.mkdir("d" * 40, dir_fd=fd)
        child = os.open("d" * 40, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
        os.close(fd)
        fd = child
        if level == 10:
            wfd = os.open("data.bin", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd)
            os.write(wfd, b"x" * 1024)
            os.close(wfd)
    os.symlink("/etc", "evil", dir_fd=fd)
    os.mkfifo("pipe", dir_fd=fd)
    os.close(fd)


def test_v09_s1_the_output_walk_has_no_path_limit_and_unlinks_what_it_finds(tmp_path: Path) -> None:
    """The host's walk of a job's outputs uses directory descriptors: a link and a FIFO 80 levels down (a
    path of ~3300 bytes) are found and unlinked, never followed; the tree is cut into pieces within the
    bounds (`renameat` to the top), so a second walk finds nothing wrong; every byte is counted."""
    from mlops_factory.adapters.container import supervise as sv

    root = tmp_path / "payload"
    root.mkdir()
    _deep_tree(root, 80)
    look = sv.scan_outputs(root, unlink=False)
    assert look.problem is not None and "nest deeper" in look.problem
    assert sv.check_outputs(root) is not None
    again = sv.scan_outputs(root, unlink=False)
    assert (again.problem, again.total) == (None, 1024)
    assert not [p for p in tmp_path.iterdir() if p.name != "payload"]  # nothing was created through a link


def test_v09_s1_names_are_compared_as_apfs_compares_them(tmp_path: Path) -> None:
    from mlops_factory.adapters.container import supervise as sv

    for name in ("Payload", "payload", "QUARANTINE.json", "quarantine.json", "Quarantine.Json"):
        assert sv.entry_problem(tmp_path, [name]) is not None, name
        assert sv.name_problem([f"{name}/x" if "json" not in name.lower() else name]) is not None, name
    (tmp_path / "Result.json").mkdir()
    assert sv.entry_problem(tmp_path, ["Result.json"]) is not None  # a directory, and not the exact name
    (tmp_path / "Result.json").rmdir()
    (tmp_path / "result.json").write_text("{}")
    assert sv.entry_problem(tmp_path, ["result.json"]) is None
    assert sv.name_problem(["RESULT.json"]) is not None and sv.name_problem(["A.bin", "a.bin"]) is not None
    assert sv.name_problem(["model.bin", "sub/metrics.json"]) is None
