"""Q05 (F5): REAL process-kill recovery tests for the parameter search's three crash points.

The N02 loop (`loops/experiment/controller.py`) has three crash points around the Optuna study:
`experiment_after_ask` (a point was asked from the study but not stored), `experiment_after_point` (a point
was stored, its trial not yet run) and `experiment_before_tell` (a trial was decided in the ledger but the
study was not told). N02's own test only replaces `crash_point` inside its process (a simulation, which the
Q01 crash matrix does not count). Here a separate Python process (`python -I`) runs the real `ExperimentLoop`
with the stand-in trial runner of the N02 tests (the controller, ledger, budget, scope check, Optuna study
and dev-only objective are real; only the pipeline run is replaced, so no Temporal and no trained model),
dies with exit 137 at the point (`FACTORY_CRASH_AT`, `os._exit`), and a second process resumes it.

Checked after the restart, against an uninterrupted run of the same request in a copy of the project:
the loop was open at the kill (no terminal state), the resumed run ends in the same state, the sampled
points, the typed trial records and their values are equal, the study agrees with the ledger's records,
exactly three trials were charged (no double trial, no silent drop), the ledger's hash chain verifies.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

REPO = Path(__file__).resolve().parents[2]
N02 = REPO / "tests/integration/test_n02_tuning_loop.py"
REQUEST = "req-crash"

pytestmark = [pytest.mark.timeout(600)]

CHILD = """
import importlib.util, json, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("q05_n02_child", sys.argv[1])
n02 = importlib.util.module_from_spec(spec)
sys.modules["q05_n02_child"] = n02
spec.loader.exec_module(n02)
root = Path(sys.argv[2])
out = n02.search(root, sys.argv[3], n02.DeterministicProposer(), n02.Trainer(root))
print(json.dumps({"loop": out["loop"], "state": out["state"]}))
"""


def n02_helpers() -> Any:
    spec = importlib.util.spec_from_file_location("q05_n02_points", N02)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["q05_n02_points"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def n02(tmp_path_factory: pytest.TempPathFactory) -> Any:
    mod = n02_helpers()
    mod.BASE = mod.ta.make_project(tmp_path_factory.mktemp("q05-n02-crash"), n=mod.ROWS)
    mod._policy(mod.BASE)
    return mod


def run_search(root: Path, crash: str | None = None) -> subprocess.CompletedProcess[str]:
    """The search loop in its own process; with `crash` it dies at that point (exit 137)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST", "FACTORY_CRASH_AT"))}
    env.update(FACTORY_PROJECT_ROOT=str(root), FACTORY_NO_NETWORK="1")
    if crash:
        env["FACTORY_CRASH_AT"] = crash
    return subprocess.run(
        [sys.executable, "-I", "-c", CHILD, str(N02), str(root), REQUEST],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
        check=False,
    )


@pytest.mark.parametrize(
    "where", ["experiment_after_ask", "experiment_after_point", "experiment_before_tell"]
)
def test_a_search_killed_at_a_study_crash_point_resumes_to_the_uninterrupted_result(
    where: str, n02: Any, tmp_path: Path
) -> None:
    clean = n02.project(n02.BASE, tmp_path / "clean", iforest=n02.WEAK)
    ref = n02.search(clean, REQUEST, n02.DeterministicProposer(), n02.Trainer(clean))
    ref_evs = n02.events(clean, ref["loop"])

    root = n02.project(n02.BASE, tmp_path / "crash", iforest=n02.WEAK)
    killed = run_search(root, crash=where)
    assert killed.returncode == 137, killed.stderr[-2000:]  # power-loss style exit at that point
    mid = n02.events(root, ref["loop"])
    assert not [e for e in mid if e["to_state"] in ("frozen", "kept", "halted")]  # the loop is open
    assert len(n02.of(mid, "tuning_trial")) < 3  # and unfinished

    resumed = run_search(root)
    assert resumed.returncode == 0, resumed.stderr[-2000:]
    done = json.loads(resumed.stdout.strip().splitlines()[-1])
    assert done == {"loop": ref["loop"], "state": ref["state"]}
    evs = n02.events(root, done["loop"])
    assert n02.points(evs) == n02.points(ref_evs) and len(n02.points(evs)) == 3
    assert [(r.state, r.value, r.params) for r in n02.tuned(evs)] == [
        (r.state, r.value, r.params) for r in n02.tuned(ref_evs)
    ]
    assert n02.tuned(evs) == n02.study_records(root, evs)  # the study agrees with the ledger
    assert len(n02.of(evs, "tuning_trial")) == 3  # no silent drop ...
    assert len({d["proposal"] for d in n02.of(evs, "tuning_trial")}) == 3  # ... and no double trial
    assert n02.usage(root, REQUEST)["trials"] == 3.0
    with Ledger(FactoryPaths(root).control_db) as led:
        assert not led.verify_chain()
