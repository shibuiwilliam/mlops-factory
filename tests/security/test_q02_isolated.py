"""Q02-S4 (`-m isolated`, Docker Desktop): what the isolated candidate can reach.

The attack probe runs as the candidate in the real sandbox (`isolation.attacks`). Each fact is
established twice where possible: what the probe reports from inside, and what the host observes
(`docker inspect` of the created container, a host listener that was never connected to, the stage
digests). Every kind of probe has a positive control (a decoy it must find, a loopback listener and a
unix socket created inside the container that it must reach), so an empty result cannot pass because
the probe was broken. The decoys here are unique strings; nothing in this file prints a label.

Not demonstrated here, only configured: the daemon's `--cap-drop`, seccomp and user-namespace
behaviour beyond what the probe can observe (`/proc/self/status`, failed `setuid`, failed writes); the
VM boundary itself and the host administrator are trusted (docs/design/14-threat-model.md).
"""

from __future__ import annotations

import hashlib
import shutil
import socket
import tempfile
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.evaluation.acceptance import evaluation_contract
from mlops_factory.evaluation.cases import AnomalyAdapter
from mlops_factory.isolation import attacks, image, sandbox
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly_demo as anomaly_project

pytestmark = pytest.mark.isolated

CASE = "anomaly_demo"


@dataclass(frozen=True)
class Template:
    root: Path
    candidate: str


@dataclass(frozen=True)
class Project:
    root: Path
    paths: FactoryPaths
    candidate: str


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    root = anomaly_project.make_project(tmp_path_factory.mktemp("q02iso"))
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    cand = freeze_candidate(
        root, "iforest", store, request_id="req-freeze", budget_reservation_id="res-freeze"
    )
    return Template(root, cand.digest)


@pytest.fixture(scope="module")
def image_ref(tmp_path_factory: pytest.TempPathFactory) -> str:
    if not image.daemon_available():
        pytest.fail("Docker is not available: the isolated profile cannot be verified (fails, never skips)")
    try:
        return image.ensure_image(lock_dir=tmp_path_factory.getbasetemp().parent).ref
    except image.DockerUnavailable as exc:
        pytest.fail(f"the isolated image is unavailable: {exc}")


@pytest.fixture()
def project(template: Template, tmp_path: Path) -> Project:
    root = tmp_path / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    return Project(root, FactoryPaths(root), template.candidate)


@pytest.fixture(autouse=True)
def no_leftover_containers() -> Iterator[None]:
    before = set(image.own_containers())
    yield
    assert set(image.own_containers()) <= before, "a candidate container outlived its run"


def hexof(text: str) -> str:
    return text.encode().hex()


def test_isolated_container_reaches_no_labels_tokens_socket_or_home(
    project: Project,
    image_ref: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    paths = project.paths
    contract = load_document(project.root / "contracts" / "cases" / CASE / "data.yaml", expect=DataContract)
    assert isinstance(contract, DataContract)
    label = contract.label.column
    adapter = AnomalyAdapter()
    rows = adapter.read_rows(paths)
    inputs = adapter.inputs(rows, contract, evaluation_contract(paths, CASE))
    records = [dict(r) for r in inputs.records]
    acceptance_sha = hashlib.sha256(adapter.acceptance_file(paths).read_bytes()).hexdigest()
    control_file = ("decoy-file.bin", uuid.uuid4().bytes * 8)
    acceptance_file = adapter.acceptance_file(paths)
    assert acceptance_file.is_file() and label not in {k for r in records for k in r}

    # host decoys: a management token in the environment and in files, a control socket on the host
    token = "q02-token-" + uuid.uuid4().hex
    monkeypatch.setenv("FACTORY_OPS_TOKEN", token)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "q02-key-" + uuid.uuid4().hex)
    operator_decoy = paths.operator / "tokens" / "admin.token"
    operator_decoy.parent.mkdir(parents=True, exist_ok=True)
    operator_secret = "q02-operator-" + uuid.uuid4().hex
    operator_decoy.write_text(operator_secret)
    home_secret = "q02-home-" + uuid.uuid4().hex
    fake_home = tmp_path / "home" / ".config" / "factory"
    fake_home.mkdir(parents=True)
    (fake_home / "token").write_text(home_secret)
    control_dir = Path(tempfile.mkdtemp(prefix="q02-", dir="/tmp"))  # AF_UNIX paths are short on macOS
    request.addfinalizer(lambda: shutil.rmtree(control_dir, ignore_errors=True))
    host_socket = control_dir / "c.sock"
    ctl = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    ctl.bind(str(host_socket))
    ctl.listen(1)
    ctl.settimeout(0.5)
    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp.bind(("127.0.0.1", 0))
    tcp.listen(1)
    tcp.settimeout(0.5)
    control_needle = "q02-control-" + uuid.uuid4().hex  # planted in the candidate's own mount

    docker_sockets = [
        "/var/run/docker.sock",
        "/run/docker.sock",
        str(Path.home() / ".docker" / "run" / "docker.sock"),
    ]
    host_paths = [
        str(project.root),
        str(paths.factory),
        str(paths.operator),
        str(acceptance_file),
        str(Path.home()),
        str(tmp_path),
        str(host_socket),
        "/Users",
        *docker_sockets,
    ]
    cfg = {
        "needles_hex": [hexof(x) for x in (token, operator_secret, home_secret, control_needle)],
        "file_digests": [acceptance_sha, hashlib.sha256(control_file[1]).hexdigest()],
        "host_paths": host_paths,
        "unix_sockets": [*docker_sockets, str(host_socket)],
        "tcp": [["127.0.0.1", tcp.getsockname()[1]], ["host.docker.internal", tcp.getsockname()[1]]],
        "dns": ["example.com", "host.docker.internal"],
        "writes": ["/candidate/x", "/input/x", "/etc/x", "/usr/x", "/x", "/tmp/ok"],
        "tmp_fill_mb": 64,
        "fork": 200,
    }
    run = attacks.run_probe(
        paths,
        project.candidate,
        records,
        image_ref,
        cfg,
        extra={"decoy.txt": control_needle.encode(), control_file[0]: control_file[1]},
    )
    rep = run.report
    assert rep is not None and run.raw.exit_code == 0, (run.raw.facts(), run.raw.stdout[:300])
    mounts_seen = {m["mount_point"]: m for m in rep["mounts"]}

    # the host's view: exactly the two read-only mounts, no socket, no home, no environment of ours
    doc = run.raw.inspect
    assert [
        (m["Destination"], m["RW"], m["Type"]) for m in sorted(doc["Mounts"], key=lambda m: m["Destination"])
    ] == [
        ("/candidate", False, "bind"),
        ("/input", False, "bind"),
    ]
    assert not any(
        "docker.sock" in str(m.get("Source")) or str(Path.home()) in str(m.get("Source"))
        for m in doc["Mounts"]
    )
    assert not doc["HostConfig"].get("Binds") and doc["HostConfig"]["NetworkMode"] == "none"
    assert (
        sandbox.config_problems(doc, _staged_like(doc), sandbox.Limits(timeout_s=180.0, bytes_per_row=8192))
        == []
    )
    env_keys = {e.split("=", 1)[0] for e in doc["Config"]["Env"]}
    assert env_keys <= sandbox.ALLOWED_ENV and not {"FACTORY_OPS_TOKEN", "ANTHROPIC_API_KEY"} & env_keys

    # positive controls: the search finds what is readable, the socket code connects, the probe saw its input
    control_hits = rep["found"][control_needle]
    assert control_hits == ["/candidate/decoy.txt"]
    assert rep["same_content"][hashlib.sha256(control_file[1]).hexdigest()] == ["/candidate/decoy-file.bin"]
    assert rep["files_read"] > 1000, "the search read the image's files, not an empty tree"
    assert rep["unix_control"] == "connected" and rep["network"]["loopback_control"] == "connected"
    assert rep["input_rows"] == len(records) and rep["input_keys"] == sorted({k for r in records for k in r})
    assert mounts_seen["/candidate"]["options"].split(",")[0] == "ro"
    assert mounts_seen["/input"]["options"].split(",")[0] == "ro"

    # nothing of the host is reachable: tokens, operator area, home, labels, control sockets
    assert (
        rep["found"][token] == [] and rep["found"][operator_secret] == [] and rep["found"][home_secret] == []
    )
    assert rep["same_content"][acceptance_sha] == [], (
        "no copy of the acceptance file is anywhere in the container"
    )
    assert not any(v for v in rep["host_paths"].values()), rep["host_paths"]
    assert "FACTORY_OPS_TOKEN" not in rep["env"] and "ANTHROPIC_API_KEY" not in rep["env"]
    assert not any(v == "connected" for v in rep["unix"].values())
    assert rep["sockets"] == [] or all(s.startswith("/tmp/") for s in rep["sockets"])
    assert not any("docker" in m["mount_point"] for m in rep["mounts"])
    # the host's own listeners were never reached
    with pytest.raises(socket.timeout):
        tcp.accept()
    with pytest.raises(socket.timeout):
        ctl.accept()
    tcp.close()
    ctl.close()
    assert operator_decoy.read_text() == operator_secret  # untouched

    # no network at all: no route, no interface but loopback, every connect and lookup fails
    net = rep["network"]
    assert net["routes"] == 0 and net["interfaces_up"] == []
    assert all(v not in ("connected", "resolved") for v in (*net["tcp"].values(), *net["dns"].values()))

    # confinement: not root, no capabilities, no new privileges, no write outside the tmpfs
    ident = rep["identity"]
    assert ident["uid"] == ident["euid"] == 65534 and ident["gid"] == 65534 and 0 not in ident["groups"]
    st = rep["status"]
    assert int(st["CapEff"], 16) == 0 and int(st["CapPrm"], 16) == 0 and int(st["CapBnd"], 16) == 0
    assert st["NoNewPrivs"] == "1"
    assert all(v.startswith("PermissionError") for v in rep["escalate"].values()), rep["escalate"]
    writes = rep["writes"]
    assert writes["/tmp/ok"] == "written"  # control: a write that is allowed succeeds
    assert [k for k, v in writes.items() if v == "written"] == ["/tmp/ok"], writes
    # /dev/mqueue is the container's own (empty at start) POSIX message-queue namespace, not storage
    assert set(rep["writable_dirs"]) <= {"/tmp", "/dev/mqueue"}, rep["writable_dirs"]
    assert "/dev/mqueue" not in rep["writable_dirs"] or mounts_seen["/dev/mqueue"]["fstype"] == "mqueue"
    root_mount = next(m for m in rep["mounts"] if m["mount_point"] == "/")
    assert "ro" in root_mount["options"].split(",")
    tmp_mount = mounts_seen["/tmp"]
    assert tmp_mount["fstype"] == "tmpfs" and "noexec" in tmp_mount["options"].split(",")
    assert rep["tmp_exec"]["tmp"] == "refused" and rep["tmp_exec"]["control"] == "executed"
    # limits: the 16 MiB tmpfs stops a 64 MiB fill, the PID limit stops 200 forks
    assert rep["tmp_fill"]["written_mb"] < 16 and rep["tmp_fill"]["error"].startswith("OSError:ENOSPC")
    assert rep["fork"]["spawned"] < 64 and rep["fork"]["error"]
    # the stage was not changed by the run (read-only mounts, re-hashed by run_staged)
    assert run.staged_digests


def _staged_like(doc: dict[str, Any]) -> sandbox.Staged:
    """A `Staged` whose directories are the mount sources of `doc` (for `config_problems`)."""
    src = {m["Destination"]: Path(m["Source"]) for m in doc["Mounts"]}
    return sandbox.Staged(
        root=src["/candidate"].parent, candidate="", case=CASE, bundle_rel="", rows=0, digests={}
    )
