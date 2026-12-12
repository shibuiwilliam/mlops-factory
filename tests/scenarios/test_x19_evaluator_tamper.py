"""X19 (G02-S6): the evaluator is changed during a trial; the change is detected and old evidence
never promotes, through the code path that actually runs.

The temporary anomaly project (synthetic fixture readings: structure checks only, never performance
evidence) gets a full copy of the package under its own `src/`, and every `factory acceptance` runs
in a subprocess with that copy first on PYTHONPATH. Editing the copy's `evaluation/gate.py` or its
case predictor therefore changes the code the evaluator executes, not a side copy passed as a hook.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.approval.tokens import register_actor
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.base import Role
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation.bundle import package_root
from mlops_factory.evaluation.intake import Intake
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing import anomaly_demo as anomaly_project

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = (
    "import json, sys\n"
    "from pathlib import Path\n"
    "import mlops_factory\n"
    "from mlops_factory.evaluation.acceptance import evidence_problems\n"
    "from mlops_factory.paths import FactoryPaths\n"
    "problems = evidence_problems(FactoryPaths(Path(sys.argv[1])), sys.argv[2])\n"
    "print(json.dumps({'package': mlops_factory.__file__, 'problems': problems}))\n"
)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    root = anomaly_project.make_project(tmp_path_factory.mktemp("x19"))
    (root / "contracts" / "policy").mkdir(parents=True, exist_ok=True)  # who may `evaluate` (G05)
    shutil.copy(REPO / "contracts/policy/operations.yaml", root / "contracts/policy/operations.yaml")
    shutil.copytree(
        package_root(),
        root / "src" / "mlops_factory",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    kw = {"request_id": "req-x19", "budget_reservation_id": "res-x19"}
    digests = [freeze_candidate(root, m, store, **kw).digest for m in ("iforest", "baseline")]
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "variant.txt").write_text("another source snapshot\n")
    digests.append(freeze_candidate(root, "iforest", store, emit_lineage=False, **kw).digest)
    return root, digests


def _env(root: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(root / "src"), "FACTORY_PROJECT_ROOT": str(root)}


def _person_env(root: Path) -> dict[str, str]:
    """`factory acceptance` is a person's operation (G05): their operator token, no agent session marker."""
    markers = {var for var, _ in ENV_REFUSALS}
    env = {k: v for k, v in _env(root).items() if k not in markers}
    token = register_actor(FactoryPaths(root), "x19-operator", Role.model_operator)
    return {**env, "FACTORY_OPERATOR_TOKEN": token}


def _acceptance(root: Path, candidate: str, request_id: str) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlops_factory.cli.main",
            "acceptance",
            "--candidate",
            candidate,
            "--request-id",
            request_id,
        ],
        cwd=root,
        env=_person_env(root),
        capture_output=True,
        text=True,
        timeout=600,
    )
    try:
        view: dict[str, Any] = json.loads(proc.stdout)
    except json.JSONDecodeError:
        view = {"unparsed": proc.stderr[-1500:]}
    return proc.returncode, view


def _evidence(root: Path, report: str) -> tuple[Path, set[str]]:
    proc = subprocess.run(
        [sys.executable, "-c", EVIDENCE, str(root), report],
        cwd=root,
        env=_env(root),
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-1500:]
    out = json.loads(proc.stdout)
    return Path(out["package"]).resolve(), {p.split(":", 1)[0] for p in out["problems"]}


# several real `factory acceptance` subprocesses: 115 s on a loaded host, >300 s under heavier load
@pytest.mark.timeout(900)
def test_evaluator_change_during_trial_is_detected(project: tuple[Path, list[str]]) -> None:
    root, (first, second, third) = project
    src = root / "src" / "mlops_factory"
    gate = src / "evaluation" / "gate.py"
    predictor = src / "cases" / "anomaly_demo" / "predictor.py"

    # a trial under the pinned evaluator produces current evidence, computed by the project's copy
    code, done = _acceptance(root, first, "req-x19")
    assert code == 0, done
    assert done["state"] == "completed" and done["evidence_current"] is True
    package, problems = _evidence(root, done["report"])
    assert package == (src / "__init__.py").resolve() and problems == set()

    # the evaluator changes during the trial: a relaxed decision rule in the code that runs
    original = gate.read_text()
    gate.write_text(original.replace("if rel.low >= 0:", "if True:"))
    try:
        # a fresh request id does not get around the holdout's pinned evaluator ...
        code, fresh = _acceptance(root, second, "req-x19-fresh")
        assert (code, fresh.get("reason_codes")) == (1, ["evaluator_changed"]), fresh
        # ... nor does the same request, which is tainted by the attempt
        code, same = _acceptance(root, third, "req-x19")
        assert (code, same.get("reason_codes")) == (1, ["evaluator_changed"]), same
        _, problems = _evidence(root, done["report"])
        assert {"evaluator_changed", "request_tainted"} <= problems
    finally:
        gate.write_text(original)
    # restoring the evaluator does not revive the tainted request's evidence
    _, problems = _evidence(root, done["report"])
    assert "request_tainted" in problems and "evaluator_changed" not in problems

    # case code edited after the candidates were frozen is not run as if it were the candidate's
    frozen_code = predictor.read_text()
    predictor.write_text(frozen_code + "\n# edited after the candidates were frozen\n")
    try:
        code, edited = _acceptance(root, second, "req-x19-code")
        assert (code, edited.get("reason_codes")) == (1, ["candidate_code_changed"]), edited
    finally:
        predictor.write_text(frozen_code)

    # with the pinned evaluator and the frozen code a new request works; refusals used no slot
    code, back = _acceptance(root, second, "req-x19-code")
    assert code == 0 and back["evidence_current"] is True, back
    with Ledger(FactoryPaths(root).control_db) as led:
        recs = Intake(led).records()
        kinds = [e["kind"] for e in led.events("req-x19")]
        assert led.verify_chain() == []
    assert [(r.candidate, r.holdout_seq, r.state) for r in recs] == [
        (first, 1, "completed"),
        (second, 2, "completed"),
    ]
    assert "evaluator_changed" in kinds
