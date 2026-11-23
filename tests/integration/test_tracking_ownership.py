"""R01 follow-up (S04 review, 2026-11-15): a copied project never stops the original's MLflow server.

`cp -R` (or a backup restore) copies `.factory/mlflow/server.json` with its pid, start time and token.
Ownership also requires the server process to run with the private HOME of the project the record is
read from, so `factory mlflow stop` in the copy signals nothing. A cheap sleeper stands in for the
server (same token and HOME as `start_server` gives it); no MLflow process is started.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import psutil
import pytest

from mlops_factory.tracking import server as srv


@pytest.fixture
def fake_server(tmp_path: Path) -> Iterator[tuple[Path, subprocess.Popen[bytes]]]:
    mlflow_dir = tmp_path / "a" / ".factory" / "mlflow"
    lay = srv.layout(mlflow_dir)
    lay.home.mkdir(parents=True)
    token = "tok-" + os.urandom(8).hex()
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(lay.home), srv.TOKEN_ENV: token}
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], env=env, start_new_session=True
    )
    try:
        handle = srv.ServerHandle(
            pid=proc.pid,
            create_time=psutil.Process(proc.pid).create_time(),
            host="127.0.0.1",
            port=1,
            backend_uri=lay.backend_uri,
            artifacts=str(lay.artifacts),
            token=token,
            started_at="2026-11-15T00:00:00Z",
            log=str(lay.log),
            home=str(lay.home),
        )
        lay.state.write_text(json.dumps(asdict(handle)))
        yield mlflow_dir, proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


def test_copied_project_never_stops_the_original_mlflow_server(
    tmp_path: Path, fake_server: tuple[Path, subprocess.Popen[bytes]]
) -> None:
    original, proc = fake_server
    copy = tmp_path / "b" / ".factory" / "mlflow"
    shutil.copytree(original, copy)  # the copy's server.json names the original's process

    assert srv.server_status(copy)["state"] == "stale"
    assert srv.stop_server(copy, grace_s=1) is False
    assert proc.poll() is None, "the original project's server was signalled from the copy"

    # positive control: the original project still recognises and stops its own server
    assert srv.is_owned(srv.read_state(original))  # type: ignore[arg-type]
    assert srv.stop_server(original, grace_s=5) is True
    proc.wait(timeout=10)


def test_a_handle_not_read_from_a_project_is_never_owned(
    fake_server: tuple[Path, subprocess.Popen[bytes]],
) -> None:
    original, proc = fake_server
    handle = srv.read_state(original)
    assert handle is not None
    unbound = srv.ServerHandle(**{**asdict(handle), "home": ""})
    assert not srv.is_owned(unbound)
    assert proc.poll() is None
