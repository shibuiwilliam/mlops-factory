"""J03 (unit): the deterministic workflow, its idempotency key, the ledger mirror, reconcile, the bridge.

J03-S4: the workflow source is parsed and fails the lint on time, randomness, I/O, subprocess and network
        (the lint is itself checked against bad sources); the history of a real run on a local dev server
        replays against the workflow, and a source-mutated (non-deterministic) workflow fails the replay.
Also here (the J03-S1/S3 logic that does not need a worker): `workflow_id_for` properties, the request
digest conflict logic of `start_pipeline`, the retry policy of the stage activity, the mirror's
idempotency, the reconcile matrix and its read-only guarantee, the kill switch bridge, the worker record.

The replay test starts a REAL local `temporal` dev server (free high ports, tmp dir, killed in a
finalizer); a missing binary fails it explicitly.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import importlib.util
import random
import socket
import sqlite3
import subprocess
import sys
import types
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psutil
import pytest
from temporalio import activity
from temporalio.client import Client, WorkflowExecutionStatus, WorkflowHistory
from temporalio.exceptions import ApplicationError
from temporalio.service import RPCError, RPCStatusCode
from temporalio.worker import Replayer, UnsandboxedWorkflowRunner, Worker
from temporalio.workflow import NondeterminismError

from mlops_factory.canonical import digest_json
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration import reconcile as rec
from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.ledger import (
    LedgerNotMigrated,
    facts_by_run,
    facts_by_workflow,
    mirror_outcome,
    open_readonly,
    unfinished_workflows,
    workflow_events,
)
from mlops_factory.orchestration.payloads import (
    PayloadRefused,
    StageRequest,
    StageResult,
    ensure_value_safe,
    guarded_data_converter,
)
from mlops_factory.orchestration.workflows import (
    CHECK_KILL_SWITCH,
    LOAD_PLAN,
    MEMO_ATTEMPT,
    MEMO_CASE,
    MEMO_DIGEST,
    RECORD_OUTCOME,
    WORKFLOW_NAME,
    CasePipelineWorkflow,
    OutcomeRecord,
    PipelineConflict,
    PipelinePlan,
    PipelineRequest,
    PipelineResult,
    identity_doc,
    request_digest,
    start_pipeline,
    topological_order,
    workflow_id_for,
    workflow_id_of,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.tracking.env import merge_no_proxy

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_PY = ROOT / "src/mlops_factory/orchestration/workflows.py"
STAGES = ["validate", "split", "features", "train", "predict_dev"]
DEPENDS = {
    "validate": [],
    "split": ["validate"],
    "features": ["split"],
    "train": ["features"],
    "predict_dev": ["train"],
}


def _digest(tag: str) -> str:
    return str(digest_json({"tag": tag}))


def _request(**kw: Any) -> PipelineRequest:
    base: dict[str, Any] = {
        "case": "fixture",
        "input_digest": _digest("input"),
        "params_digest": _digest("params"),
        "code_digest": _digest("code"),
    }
    return PipelineRequest.model_validate({**base, **kw})


# ============================================================================= J03-S4: determinism lint

FORBIDDEN_MODULES = {
    "time",
    "random",
    "os",
    "uuid",
    "subprocess",
    "socket",
    "ssl",
    "http",
    "urllib",
    "requests",
    "httpx",
    "aiohttp",
    "shutil",
    "tempfile",
    "threading",
    "secrets",
    "sqlite3",
    "psutil",
    "pathlib",
}
FORBIDDEN_CALLS = {"open", "uuid4", "uuid1", "input", "print", "exec", "eval", "__import__", "hash"}
FORBIDDEN_ATTRS = {"now", "utcnow", "today", "time", "sleep_until"}


def _unordered_iteration(node: ast.AST) -> str | None:
    """`for x in set(...)`, `for k in d.keys()`, a set literal or comprehension: iteration order that is
    not part of the program (string hashing is randomised per process). `sorted(...)` makes it one."""
    it: ast.AST | None = None
    if isinstance(node, ast.For | ast.comprehension):
        it = node.iter
    if it is None:
        return None
    if isinstance(it, ast.Set | ast.SetComp):
        return "iteration over a set literal"
    if isinstance(it, ast.Call):
        fn = it.func
        if isinstance(fn, ast.Name) and fn.id in ("set", "frozenset"):
            return f"iteration over {fn.id}(...)"
        if isinstance(fn, ast.Attribute) and fn.attr == "keys":
            return "iteration over .keys()"
    return None


def nondeterminism_findings(source: str) -> list[str]:
    """What in `source` is not allowed in workflow code: imports of clock, randomness, I/O, process and
    network modules, calls to `open`/`uuid4`/`hash`/..., `datetime.now()`-style attributes, iteration over
    a set or `dict.keys()` that is not wrapped in `sorted(...)`."""
    out: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out += [f"import {a.name}" for a in node.names if a.name.split(".")[0] in FORBIDDEN_MODULES]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_MODULES:
                out.append(f"from {node.module} import ...")
            for a in node.names:
                if a.name in FORBIDDEN_CALLS | {"now", "utcnow"}:
                    out.append(f"from {node.module} import {a.name}")
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name in FORBIDDEN_CALLS:
                out.append(f"call {name}()")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            out.append(f"attribute .{node.attr}")
        why = _unordered_iteration(node)
        if why:
            out.append(why)
    return out


PASSTHROUGH_ALLOWED = {
    "temporalio.client",
    "mlops_factory.canonical",
    "mlops_factory.contracts.base",
    "mlops_factory.orchestration.activities",
    "mlops_factory.orchestration.payloads",
}


def passthrough_findings(source: str, root: Path = ROOT) -> list[str]:
    """What a workflow module imports under `imports_passed_through()` (outside the sandbox's checks):

    - the module must be on `PASSTHROUGH_ALLOWED` (an unknown module there is a way around the sandbox);
    - for an `mlops_factory.orchestration.*` module, each imported FUNCTION is parsed and linted with the
      same rules as the workflow.

    The limit, stated: classes, constants and non-orchestration modules (the canonical JSON helpers,
    pydantic, temporalio) are allowed by name but their bodies are not followed, and a function's own
    callees are not followed. The determinism of those is covered by the replay tests, not by this lint."""
    out: list[str] = []
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.With):
            continue
        if not any("imports_passed_through" in ast.unparse(item.context_expr) for item in node.items):
            continue
        for stmt in ast.walk(node):
            if not isinstance(stmt, ast.ImportFrom) or not stmt.module:
                continue
            if stmt.module not in PASSTHROUGH_ALLOWED:
                out.append(f"passthrough import of {stmt.module} is not allowed")
                continue
            if not stmt.module.startswith("mlops_factory.orchestration."):
                continue
            module_src = (root / "src" / (stmt.module.replace(".", "/") + ".py")).read_text()
            functions = {n.name: n for n in ast.parse(module_src).body if isinstance(n, ast.FunctionDef)}
            for alias in stmt.names:
                fn_node = functions.get(alias.name)
                if fn_node is not None:
                    out += [f"{alias.name}: {f}" for f in nondeterminism_findings(ast.unparse(fn_node))]
    return out


def test_the_workflow_source_has_no_clock_randomness_io_subprocess_or_network() -> None:
    assert nondeterminism_findings(WORKFLOWS_PY.read_text()) == []
    assert passthrough_findings(WORKFLOWS_PY.read_text()) == []


def test_the_passthrough_lint_follows_orchestration_functions_and_refuses_unknown_modules(
    tmp_path: Path,
) -> None:
    src = WORKFLOWS_PY.read_text()
    unknown = src.replace(
        "    from temporalio.client import Client",
        "    from mlops_factory.control.ledger import Ledger\n    from temporalio.client import Client",
        1,
    )
    assert unknown != src and passthrough_findings(unknown)  # an unknown passthrough module
    # a followed function (`stage_activity_options`) that is not deterministic is found
    fake = tmp_path / "src/mlops_factory/orchestration"
    fake.mkdir(parents=True)
    (fake / "activities.py").write_text(
        "import time\n\n\ndef stage_activity_options(profile):\n    return {'t': time.time()}\n"
        "\n\ndef RUN_STAGE_ACTIVITY():\n    pass\n"
    )
    (fake / "payloads.py").write_text("")
    found = passthrough_findings(src, root=tmp_path)
    assert any(f.startswith("stage_activity_options:") for f in found), found


@pytest.mark.parametrize(
    "bad",
    [
        "x = hash('a')\n",
        "for k in set(items):\n    pass\n",
        "for k in {1, 2}:\n    pass\n",
        "for k in d.keys():\n    pass\n",
        "x = [k for k in d.keys()]\n",
        "x = [k for k in frozenset(a)]\n",
    ],
)
def test_the_lint_flags_hash_and_unordered_iteration(bad: str) -> None:
    assert nondeterminism_findings(bad), bad


def test_the_lint_accepts_sorted_iteration() -> None:
    assert (
        nondeterminism_findings(
            "for k in sorted(set(items)):\n    pass\nfor k in sorted(d.keys()):\n    pass\n"
        )
        == []
    )


@pytest.mark.parametrize(
    "bad",
    [
        "import time\n",
        "import random\n",
        "import os\n",
        "from os import path\n",
        "import uuid\n",
        "import subprocess\n",
        "import socket\n",
        "import urllib.request\n",
        "import httpx\n",
        "from pathlib import Path\n",
        "from uuid import uuid4\n",
        "x = open('f')\n",
        "x = uuid.uuid4()\n",
        "x = datetime.now()\n",
        "x = datetime.datetime.utcnow()\n",
        "from datetime import datetime\nx = datetime.today()\n",
        "x = time.time()\n",
        "print('x')\n",
    ],
)
def test_the_lint_flags_each_forbidden_construct(bad: str) -> None:
    assert nondeterminism_findings("import hashlib\n" + bad), bad


def test_the_lint_accepts_what_the_workflow_does_use() -> None:
    ok = "import asyncio, hashlib, re\nfrom datetime import timedelta\nx = timedelta(seconds=1)\n"
    assert nondeterminism_findings(ok) == []


# ============================================================================= retry policy (J02 rule)

ACTIVITY_CALLS = {"execute_activity", "start_activity", "execute_local_activity", "start_local_activity"}


def activity_call_problems(source: str) -> list[str]:
    """Every activity call must carry `retry_policy=<not None>` or spread `stage_activity_options(...)`; the
    stage activity call must spread the options and not set its own retry policy afterwards."""
    problems = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
        if name not in ACTIVITY_CALLS:
            continue
        spread = any(
            kw.arg is None and "stage_activity_options" in ast.unparse(kw.value) for kw in node.keywords
        )
        explicit = [kw for kw in node.keywords if kw.arg == "retry_policy"]
        has_policy = spread or any(
            not (isinstance(kw.value, ast.Constant) and kw.value.value is None) for kw in explicit
        )
        target = ast.unparse(node.args[0]) if node.args else ""
        if not has_policy:
            problems.append(f"line {node.lineno}: {target} has no retry policy")
        if target == "RUN_STAGE_ACTIVITY" and (not spread or explicit):
            problems.append(f"line {node.lineno}: the stage activity must use stage_activity_options only")
    return problems


def test_every_activity_call_has_a_retry_policy_and_the_stage_never_retries() -> None:
    src = WORKFLOWS_PY.read_text()
    assert activity_call_problems(src) == []
    stage_calls = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call) and n.args and ast.unparse(n.args[0]) == "RUN_STAGE_ACTIVITY"
    ]
    assert len(stage_calls) == 1  # exactly one stage call site
    for profile in ("lite", "standard", "extended"):
        opts = act.stage_activity_options(profile)
        assert opts["retry_policy"].maximum_attempts == 1
        assert opts["cancellation_type"] == act.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED
        assert opts["heartbeat_timeout"] > timedelta(0) and opts["start_to_close_timeout"] > timedelta(0)


@pytest.mark.parametrize(
    "mutation",
    [
        ("**stage_activity_options(req.profile)", "retry_policy=RetryPolicy(maximum_attempts=5)"),
        ("**stage_activity_options(req.profile)", "start_to_close_timeout=SHORT_TIMEOUT"),
        (
            "**stage_activity_options(req.profile),",
            "**stage_activity_options(req.profile), retry_policy=SHORT_RETRY,",
        ),
        (
            "retry_policy=SHORT_RETRY,\n                )\n            except ActivityError as exc:",
            "retry_policy=None,\n                )\n            except ActivityError as exc:",
        ),
    ],
)
def test_the_retry_lint_catches_a_stage_with_attempts_above_one_or_a_missing_policy(
    mutation: tuple[str, str],
) -> None:
    old, new = mutation
    src = WORKFLOWS_PY.read_text()
    assert old in src, "the mutation no longer applies to workflows.py: update this test"
    assert activity_call_problems(src.replace(old, new, 1)), mutation


def test_the_idempotent_activities_may_retry_but_a_stage_may_not() -> None:
    from mlops_factory.orchestration import workflows as wf

    assert wf.SHORT_RETRY.maximum_attempts == 3
    assert act.STAGE_RETRY_POLICY.maximum_attempts == 1


# ============================================================================= workflow_id_for


def _id(**kw: Any) -> str:
    base: dict[str, Any] = {
        "case": "anomaly_demo",
        "input_digest": _digest("a"),
        "params_digest": _digest("b"),
        "code_digest": _digest("c"),
    }
    return str(workflow_id_for(**{**base, **kw}))


def test_workflow_id_is_stable_and_differs_per_every_identity_part() -> None:
    base = _id()
    assert base == _id()
    variants = {
        _id(case="fraud_demo"),
        _id(input_digest=_digest("other")),
        _id(params_digest=_digest("other")),
        _id(code_digest=_digest("other")),  # edited stage code is a new workflow
        _id(profile="standard"),
        _id(budget_scopes=["profile:lite"]),
        _id(budget_scopes=["profile:lite", "session:claude"]),
    }
    assert base not in variants and len(variants) == 7
    assert _id(input_digest=_digest("b"), params_digest=_digest("a")) != base  # not symmetric
    assert _id(budget_scopes=["session:claude", "profile:lite"]) == _id(
        budget_scopes=["profile:lite", "session:claude"]
    )


def test_the_request_id_and_the_attempt_are_not_part_of_the_identity() -> None:
    a, b, c = _request(request_id="req-a"), _request(request_id="req-b"), _request(attempt=9)
    assert workflow_id_of(a) == workflow_id_of(b) == workflow_id_of(c) == workflow_id_of(_request())
    assert request_digest(a) == request_digest(b) == request_digest(c)


def test_the_conflict_digest_is_exactly_the_identity_the_id_covers() -> None:
    req = _request(profile="standard", budget_scopes=["profile:lite"])
    # every field of the identity changes the digest ...
    changes: tuple[dict[str, Any], ...] = (
        {"input_digest": _digest("x")},
        {"params_digest": _digest("x")},
        {"code_digest": _digest("x")},
        {"profile": "extended"},
        {"budget_scopes": []},
        {"case": "fraud_demo"},
    )
    for change in changes:
        assert request_digest(_request(**{**req.model_dump(), **change})) != request_digest(req), change
    # ... and nothing else does, so a conflict can only mean a forged or colliding start
    for noise in ({"request_id": "req-1"}, {"attempt": 5}):
        assert request_digest(_request(**{**req.model_dump(), **noise})) == request_digest(req), noise
    assert workflow_id_of(req) != workflow_id_of(_request())
    assert request_digest(req) == digest_json(
        identity_doc(
            req.case, req.input_digest, req.params_digest, req.code_digest, req.profile, req.budget_scopes
        )
    )


def test_workflow_id_is_bounded_valid_and_free_of_collisions_over_thousands_of_inputs() -> None:
    rng = random.Random(20261121)
    cases = [
        "anomaly_demo",
        "fraud_demo",
        "forecast_demo",
        "recommendation_demo",
        "vision_demo",
        "nlp_demo",
        "fixture",
        "a" * 20,
    ]
    seen: dict[str, tuple[Any, ...]] = {}
    for n in range(4000):
        parts = (
            rng.choice(cases),
            _digest(f"i{rng.random()}{n}"),
            _digest(f"p{rng.random()}{n}"),
            _digest(f"c{rng.random()}{n}"),
            rng.choice(["lite", "standard", "extended"]),
            tuple(rng.sample(["profile:lite", "session:claude", "profile:standard"], rng.randint(0, 3))),
        )
        wid = workflow_id_for(*parts)
        norm = (*parts[:5], tuple(sorted(parts[5])))
        assert len(wid) <= 64 and wid.startswith(f"pipeline-{parts[0]}-")
        assert wid not in seen or seen[wid] == norm, "collision"
        seen[wid] = norm
        StageRequest(case="fixture", stage="train", workflow_id=wid)  # the id is a valid SafeId ...
        ensure_value_safe({"workflow_id": wid})  # ... and passes the payload guard (no hex run, no words)
    assert len(seen) >= 3990  # a few random draws repeat the same scope subset; the ids still never collide


@pytest.mark.parametrize(
    "change",
    [
        {"case": "Anomaly"},
        {"case": "a" * 21},
        {"case": ""},
        {"case": "a-b"},
        {"input_digest": "sha256:abc"},
        {"params_digest": "not-a-digest"},
        {"code_digest": "sha256:" + "z" * 64},
    ],
)
def test_workflow_id_refuses_an_invalid_part(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        _id(**change)


def test_topological_order_follows_dependencies_and_refuses_cycles() -> None:
    assert topological_order(STAGES, DEPENDS) == STAGES
    assert topological_order(["b", "a", "c"], {"b": ["a"], "c": []}) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        topological_order(["a", "b"], {"a": ["b"], "b": ["a"]})
    with pytest.raises(ValueError):
        topological_order(["a"], {"a": ["ghost"]})


def test_the_workflow_models_cross_the_payload_guard_and_refuse_raw_content() -> None:
    conv = guarded_data_converter().payload_converter
    plan = PipelinePlan(order=STAGES, depends_on=DEPENDS, spec_digest=_digest("s"), request_current=True)  # type: ignore[arg-type]
    for model in (_request(), plan):
        [payload] = conv.to_payloads([model])
        assert conv.from_payloads([payload], [type(model)]) == [model]
    with pytest.raises(Exception):  # an unknown field (a place for raw data) is refused by the model
        PipelineRequest.model_validate({**_request().model_dump(), "text": "hello world"})
    with pytest.raises(PayloadRefused):
        conv.to_payloads([{"sms_body": "win a prize"}])


# ============================================================================= start_pipeline (409 logic)


class _Desc:
    def __init__(self, status: WorkflowExecutionStatus, run_id: str, memo: dict[str, Any]) -> None:
        self.status = status
        self.run_id = run_id
        self._memo = memo

    async def memo(self) -> dict[str, Any]:
        return dict(self._memo)


class _Handle:
    def __init__(self, world: _World, wid: str, run_id: str | None) -> None:
        self.world, self.wid, self.run_id = world, wid, run_id

    async def describe(self) -> _Desc:
        entry = self.world.runs.get(self.wid)
        if entry is None:
            raise RPCError("not found", RPCStatusCode.NOT_FOUND, b"")
        return _Desc(entry["status"], entry["run_id"], entry["memo"])

    async def result(self, **_: Any) -> PipelineResult:
        return self.world.runs[self.wid]["result"]


class _World:
    """A tiny fake Temporal: workflow id -> latest run. Every start is recorded."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.starts: list[dict[str, Any]] = []
        self.steal_with: dict[str, Any] | None = None

    def get_workflow_handle(self, wid: str, *, run_id: str | None = None, result_type: Any = None) -> _Handle:
        return _Handle(self, wid, run_id)

    async def start_workflow(self, name: str, arg: PipelineRequest, **kw: Any) -> Any:
        assert name == WORKFLOW_NAME
        self.starts.append({"arg": arg, **kw})
        wid = kw["id"]
        existing = self.runs.get(wid)
        if existing is not None and existing["status"] == WorkflowExecutionStatus.RUNNING:
            return types.SimpleNamespace(result_run_id=existing["run_id"])  # USE_EXISTING
        memo = self.steal_with or kw["memo"]
        self.runs[wid] = {
            "status": WorkflowExecutionStatus.RUNNING,
            "run_id": f"run-{len(self.starts)}",
            "memo": memo,
            "result": None,
        }
        return types.SimpleNamespace(result_run_id=self.runs[wid]["run_id"])

    def seed(
        self, wid: str, status: WorkflowExecutionStatus, memo: dict[str, Any], result: Any = None
    ) -> None:
        self.runs[wid] = {"status": status, "run_id": "run-0", "memo": memo, "result": result}


def _finished(
    req: PipelineRequest, wid: str, state: str, attempt: int = 1, reason: str | None = None
) -> PipelineResult:
    return PipelineResult(
        workflow_id=wid,
        case=req.case,
        request_digest=request_digest(req),
        attempt=attempt,
        state=state,  # type: ignore[arg-type]
        reason=reason or ("completed" if state == "succeeded" else "kill_switch"),  # type: ignore[arg-type]
        stages=dict.fromkeys(STAGES, "ran" if state == "succeeded" else "pending"),  # type: ignore[arg-type]
    )


def _memo(req: PipelineRequest, attempt: int = 1) -> dict[str, Any]:
    return {MEMO_DIGEST: request_digest(req), MEMO_ATTEMPT: attempt, MEMO_CASE: req.case}


def test_a_new_request_starts_one_workflow_with_the_digest_as_memo() -> None:
    world, req = _World(), _request()
    out = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    assert out.disposition == "started" and out.workflow_id == workflow_id_of(req)
    [start] = world.starts
    assert start["memo"] == {MEMO_DIGEST: request_digest(req), MEMO_ATTEMPT: 1, MEMO_CASE: "fixture"}
    assert start["id_conflict_policy"].name == "USE_EXISTING"


def test_the_same_request_while_running_returns_the_same_run_and_starts_nothing() -> None:
    world, req = _World(), _request()
    first = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    again = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    assert again.disposition == "existing_running" and again.run_id == first.run_id
    assert len(world.starts) == 1


def test_a_forged_start_with_another_identity_under_the_same_id_is_refused_with_409() -> None:
    """The id is derived from the identity, so this can only be an explicit, forged or colliding id."""
    world, req = _World(), _request()
    wid = workflow_id_of(req)
    asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    other = _request(profile="standard")
    with pytest.raises(PipelineConflict) as err:
        asyncio.run(start_pipeline(world, other, workflow_id=wid))  # type: ignore[arg-type]
    assert err.value.http_status == 409 and err.value.code == "request_conflict"
    assert len(world.starts) == 1


def test_the_same_identity_with_another_request_id_is_the_same_run_and_never_a_conflict() -> None:
    world = _World()
    first = asyncio.run(start_pipeline(world, _request(request_id="req-a")))  # type: ignore[arg-type]
    second = asyncio.run(start_pipeline(world, _request(request_id="req-b")))  # type: ignore[arg-type]
    third = asyncio.run(start_pipeline(world, _request(attempt=4)))  # type: ignore[arg-type]
    assert first.workflow_id == second.workflow_id == third.workflow_id
    assert second.disposition == third.disposition == "existing_running" and second.run_id == first.run_id
    assert len(world.starts) == 1


def test_a_different_profile_or_scope_or_code_is_a_different_workflow_not_a_409() -> None:
    world = _World()
    ids = set()
    for change in (
        {},
        {"profile": "standard"},
        {"budget_scopes": ["profile:lite"]},
        {"code_digest": _digest("v2")},
    ):
        out = asyncio.run(start_pipeline(world, _request(**change)))  # type: ignore[arg-type]
        assert out.disposition == "started"
        ids.add(out.workflow_id)
    assert len(ids) == 4 and len(world.starts) == 4


@pytest.mark.parametrize("status", [WorkflowExecutionStatus.RUNNING, WorkflowExecutionStatus.COMPLETED])
def test_a_conflict_is_refused_whatever_the_state_of_the_existing_workflow(
    status: WorkflowExecutionStatus,
) -> None:
    world, req = _World(), _request()
    wid = "pipeline-fixture-1"
    world.seed(wid, status, _memo(_request(profile="extended")), _finished(req, wid, "succeeded"))
    with pytest.raises(PipelineConflict):
        asyncio.run(start_pipeline(world, req, workflow_id=wid))  # type: ignore[arg-type]
    assert world.starts == []


def test_an_existing_workflow_without_a_request_digest_is_not_adopted() -> None:
    world, req = _World(), _request()
    world.seed("foreign", WorkflowExecutionStatus.RUNNING, {})
    with pytest.raises(PipelineConflict):
        asyncio.run(start_pipeline(world, req, workflow_id="foreign"))  # type: ignore[arg-type]
    assert world.starts == []


def test_a_start_that_lost_a_race_to_a_different_request_is_refused() -> None:
    world, req = _World(), _request()
    world.steal_with = _memo(
        _request(profile="extended")
    )  # the run that exists afterwards is another request's
    with pytest.raises(PipelineConflict):
        asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]


def test_a_finished_success_is_returned_and_never_run_again() -> None:
    world, req = _World(), _request()
    wid = workflow_id_of(req)
    world.seed(wid, WorkflowExecutionStatus.COMPLETED, _memo(req), _finished(req, wid, "succeeded"))
    out = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    assert out.disposition == "existing_finished" and world.starts == []


def test_a_stopped_workflow_resumes_as_a_new_run_with_a_higher_attempt() -> None:
    world, req = _World(), _request()
    wid = workflow_id_of(req)
    world.seed(wid, WorkflowExecutionStatus.COMPLETED, _memo(req, 3), _finished(req, wid, "stopped", 3))
    out = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    assert out.disposition == "resumed" and out.attempt == 4
    [start] = world.starts
    assert start["arg"].attempt == 4 and start["memo"][MEMO_ATTEMPT] == 4


@pytest.mark.parametrize(
    ("status", "state", "reason"),
    [
        (WorkflowExecutionStatus.COMPLETED, "failed", "stage_failed"),
        (WorkflowExecutionStatus.COMPLETED, "failed", "activity_failed"),
        (WorkflowExecutionStatus.FAILED, None, None),
        (WorkflowExecutionStatus.TERMINATED, None, None),
        (WorkflowExecutionStatus.TIMED_OUT, None, None),
    ],
)
def test_a_genuine_failure_is_a_typed_existing_failed_and_needs_the_controller_to_retry(
    status: WorkflowExecutionStatus, state: str | None, reason: str | None
) -> None:
    world, req = _World(), _request()
    wid = workflow_id_of(req)
    result = _finished(req, wid, state, reason=reason) if state else None
    world.seed(wid, status, _memo(req), result)
    out = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]
    assert out.disposition == "existing_failed" and world.starts == []  # never `existing_finished`
    assert out.state == (state or status.name.lower()) and out.reason == reason
    again = asyncio.run(start_pipeline(world, req, retry_failed=True))  # type: ignore[arg-type]
    assert again.disposition == "resumed" and again.attempt == 2 and len(world.starts) == 1


def test_a_run_that_lost_its_worker_is_resumable_by_a_normal_start() -> None:
    world, req = _World(), _request()
    wid = workflow_id_of(req)
    lost = _finished(req, wid, "failed", 2, reason="worker_lost")
    world.seed(wid, WorkflowExecutionStatus.COMPLETED, _memo(req, 2), lost)
    out = asyncio.run(start_pipeline(world, req))  # type: ignore[arg-type]  # no retry_failed
    assert out.disposition == "resumed" and out.attempt == 3 and len(world.starts) == 1


def test_a_cancelled_run_is_resumable_and_only_success_is_existing_finished() -> None:
    world, req = _World(), _request()
    wid = workflow_id_of(req)
    world.seed(wid, WorkflowExecutionStatus.CANCELED, _memo(req))
    assert asyncio.run(start_pipeline(world, req)).disposition == "resumed"  # type: ignore[arg-type]
    for status, state in (
        (WorkflowExecutionStatus.COMPLETED, "stopped"),
        (WorkflowExecutionStatus.COMPLETED, "cancelled"),
    ):
        world2 = _World()
        world2.seed(wid, status, _memo(req), _finished(req, wid, state))
        assert asyncio.run(start_pipeline(world2, req)).disposition == "resumed"  # type: ignore[arg-type]


# ============================================================================= the ledger mirror


def _ledger(tmp_path: Path) -> Ledger:
    return Ledger(FactoryPaths(tmp_path).ensure().control_db)


def _record(event: str, **kw: Any) -> OutcomeRecord:
    base: dict[str, Any] = {
        "workflow_id": "pipeline-fixture-1",
        "case": "fixture",
        "request_digest": _digest("r"),
        "attempt": 1,
        "event": event,
    }
    return OutcomeRecord.model_validate({**base, **kw})


def _stage_result(stage: str = "train", status: str = "ran") -> StageResult:
    return StageResult(
        case="fixture",
        stage=stage,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        reason="executed" if status == "ran" else "cache_hit",
        cache_key=_digest("k"),
        cache="recorded" if status == "ran" else "hit",
        output_digests={".factory/work/fixture/model/model.json": _digest("m")},
        trained=status == "ran" and stage == "train",
    )


def test_a_redelivered_result_is_recorded_once_and_a_new_delivery_is_a_new_fact(tmp_path: Path) -> None:
    with _ledger(tmp_path) as led:
        rec_ = _record("stage", stage="train", stage_result=_stage_result(), request_id="req-7")
        assert mirror_outcome(led, rec_, "wf:run-1:5", "run-1") is True
        before = led.conn.execute("SELECT count(*) FROM events").fetchone()[0]
        assert mirror_outcome(led, rec_, "wf:run-1:5", "run-1") is False  # the lost-response redelivery
        assert led.conn.execute("SELECT count(*) FROM events").fetchone()[0] == before
        assert mirror_outcome(led, rec_, "wf:run-2:5", "run-2") is True  # a resumed run is a new run
        events = workflow_events(led, "pipeline-fixture-1")
        assert [e["kind"] for e in events] == ["stage_recorded", "stage_recorded"]
        d = events[0]["detail"]
        assert d["stage"] == "train" and d["trained"] is True and d["status"] == "ran"
        assert d["run_id"] == "run-1" and d["request_id"] == "req-7"  # request_id is metadata, recorded
        assert d["cache_key"] == _digest("k") and list(d["output_digests"].values()) == [_digest("m")]
        assert led.verify_chain() == []


def test_a_mirror_failure_leaves_neither_the_dedupe_row_nor_the_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _ledger(tmp_path) as led:

        def boom(*a: Any, **k: Any) -> int:
            raise RuntimeError("disk full")

        monkeypatch.setattr(Ledger, "_append_event", boom)
        with pytest.raises(RuntimeError):
            mirror_outcome(led, _record("started"), "wf:run-1:1")
        monkeypatch.undo()
        assert led.conn.execute("SELECT count(*) FROM outbox").fetchone()[0] == 0  # one transaction
        assert mirror_outcome(led, _record("started"), "wf:run-1:1") is True  # so the retry records it


def test_facts_are_keyed_by_run_so_the_end_of_run_one_never_describes_run_two(tmp_path: Path) -> None:
    with _ledger(tmp_path) as led:
        mirror_outcome(led, _record("started"), "a:1:1", "run-1")
        mirror_outcome(
            led,
            _record("stage", stage="validate", stage_result=_stage_result("validate")),
            "a:1:2",
            "run-1",
        )
        assert unfinished_workflows(tmp_path) == ["pipeline-fixture-1"]
        mirror_outcome(led, _record("finished", state="stopped", reason="kill_switch"), "a:1:3", "run-1")
        assert unfinished_workflows(tmp_path) == []
        by_run = facts_by_run(led)
        assert by_run[("pipeline-fixture-1", "run-1")].finished_state == "stopped"
        assert ("pipeline-fixture-1", "run-2") not in by_run  # run 2 has mirrored nothing yet
        mirror_outcome(led, _record("started", attempt=2), "a:2:1", "run-2")  # the resume
        by_run = facts_by_run(led)
        assert by_run[("pipeline-fixture-1", "run-1")].finished_state == "stopped"  # still its own end
        assert by_run[("pipeline-fixture-1", "run-2")].finished_state is None
        fact = facts_by_workflow(led)["pipeline-fixture-1"]
        assert fact.run_id == "run-2" and fact.started and fact.finished_state is None
        assert fact.stages == {} and fact.attempts == [1, 2]
        assert unfinished_workflows(tmp_path) == ["pipeline-fixture-1"]


# ============================================================================= reconcile


NOW = datetime(2026, 11, 21, 12, 0, 0, tzinfo=UTC)  # the injected clock of every reconcile test


class _Pending:
    def __init__(self, age_s: float | None) -> None:
        self.activity_type = types.SimpleNamespace(name="factory.pipeline.run_stage")
        self._age = age_s
        self.last_heartbeat_time = types.SimpleNamespace(
            ToDatetime=lambda tzinfo=None: NOW - timedelta(seconds=self._age or 0)
        )

    def HasField(self, name: str) -> bool:
        return name == "last_heartbeat_time" and self._age is not None


class _Raw:
    def __init__(self, pending: list[_Pending], task_attempt: int | None) -> None:
        self.pending_activities = pending
        self.pending_workflow_task = types.SimpleNamespace(attempt=task_attempt)
        self._task = task_attempt

    def HasField(self, name: str) -> bool:
        return name == "pending_workflow_task" and self._task is not None


class _RecDesc(_Desc):
    def __init__(
        self, status: Any, run_id: str, memo: dict[str, Any], pending: list[_Pending], task: int | None
    ) -> None:
        super().__init__(status, run_id, memo)
        self.raw_description = _Raw(pending, task)


class _Listed:
    def __init__(self, wid: str, status: Any, age_s: float) -> None:
        self.id, self.run_id, self.status = wid, f"run-{wid}", status
        self.start_time = NOW - timedelta(seconds=age_s)


class _RecHandle:
    def __init__(self, client: _RecClient, wid: str) -> None:
        self.client, self.wid = client, wid

    async def describe(self) -> _RecDesc:
        w = self.client.flows[self.wid]
        return _RecDesc(w["status"], f"run-{self.wid}", w["memo"], w.get("pending", []), w["task"])

    async def result(self, **_: Any) -> PipelineResult:
        return self.client.flows[self.wid]["result"]

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"reconcile must not call handle.{name}()")  # cancel, terminate, signal, ...


class _RecClient:
    """A fake Temporal for reconcile. Anything but listing, describing and reading a result is a failure."""

    def __init__(self) -> None:
        self.flows: dict[str, dict[str, Any]] = {}

    def add(
        self,
        wid: str,
        status: WorkflowExecutionStatus,
        *,
        case: str = "fixture",
        result: Any = None,
        pending: list[_Pending] | None = None,
        memo: bool = True,
        age_s: float = 3600.0,
        task_attempt: int | None = None,
    ) -> None:
        self.flows[wid] = {
            "status": status,
            "memo": {MEMO_DIGEST: _digest(wid), MEMO_CASE: case} if memo else {},
            "result": result,
            "pending": pending or [],
            "age": age_s,
            "task": task_attempt,
        }

    async def list_workflows(self, query: str | None = None) -> AsyncIterator[_Listed]:
        for wid, w in self.flows.items():
            yield _Listed(wid, w["status"], w["age"])

    def get_workflow_handle(
        self, wid: str, *, run_id: str | None = None, result_type: Any = None
    ) -> _RecHandle:
        return _RecHandle(self, wid)

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"reconcile must not call client.{name}()")  # start_workflow, ...


def _outcome(wid: str, state: str) -> PipelineResult:
    return PipelineResult(
        workflow_id=wid,
        case="fixture",
        request_digest=_digest(wid),
        attempt=1,
        state=state,  # type: ignore[arg-type]
        reason="completed",
        stages=dict.fromkeys(STAGES, "ran"),  # type: ignore[arg-type]
    )


def _mirror(
    led: Ledger,
    wid: str,
    *,
    finished: str | None = None,
    case: str = "fixture",
    run: str | None = None,
    attempt: int = 1,
) -> None:
    """Mirror a start (and an end) into the ledger as run `run` (default: the fake Temporal's run id)."""
    run = run or f"run-{wid}"
    base = {"workflow_id": wid, "case": case, "request_digest": _digest(wid), "attempt": attempt}
    mirror_outcome(led, OutcomeRecord.model_validate({**base, "event": "started"}), f"{wid}:{run}:1", run)
    if finished:
        rec_ = OutcomeRecord.model_validate(
            {**base, "event": "finished", "state": finished, "reason": "completed"}
        )
        mirror_outcome(led, rec_, f"{wid}:{run}:9", run)


def _active_job(led: Ledger, name: str, *, alive: bool, case: str = "fixture") -> str:
    job, _ = led.submit_job(
        act.OPERATION_NAME, f"{case}:train:{name}:1", {"positional": ["train"]}, actor="t", case_id=case
    )
    job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t", reason="r")
    fields: dict[str, Any] = {}
    if alive:
        me = psutil.Process()
        fields = {"pid": me.pid, "pid_create_time": me.create_time()}
    else:
        fields = {"pid": 2**22 + 12345, "pid_create_time": 1.0}
    led.transition(job.job_id, "running", expected_version=job.version, actor="t", reason="r", **fields)
    return str(job.job_id)


def _worker_record(tmp_path: Path, *, alive: bool) -> None:
    factory = FactoryPaths(tmp_path).factory
    if alive:
        me = psutil.Process()
        wk.write_record(factory, wk.WorkerRecord(me.pid, me.create_time(), "127.0.0.1:1", "q", "now"))
    else:
        wk.write_record(factory, wk.WorkerRecord(2**22 + 999, 1.0, "127.0.0.1:1", "q", "now"))


R, C, F = WorkflowExecutionStatus.RUNNING, WorkflowExecutionStatus.COMPLETED, WorkflowExecutionStatus.FAILED


def _reconcile(tmp_path: Path, client: _RecClient) -> rec.ReconcileReport:
    return asyncio.run(rec.reconcile_workflows(tmp_path, client, now=NOW))  # type: ignore[arg-type]


def _kinds(report: rec.ReconcileReport) -> dict[str, str]:
    return {f.subject_id: f.kind for f in report.findings}


def test_reconcile_classifies_every_discrepancy_by_cause(tmp_path: Path) -> None:
    _worker_record(tmp_path, alive=False)
    client = _RecClient()
    with _ledger(tmp_path) as led:
        # worker_lost: running, ledger has the start, the worker's record is dead, its stage job is orphaned
        client.add("wf-lost", R, pending=[_Pending(5.0)])
        _mirror(led, "wf-lost")
        _active_job(led, "lost", alive=True)
        # orphan_workflow: running, the ledger never heard of it
        client.add("wf-orphan", R, case="other")
        # ledger_ahead: the ledger recorded an end, the workflow still runs
        client.add("wf-ledger-ahead", R, case="third")
        _mirror(led, "wf-ledger-ahead", finished="succeeded", case="third")
        # workflow_ahead: the workflow completed, the ledger never recorded the end (lost response)
        client.add("wf-wf-ahead", C, result=_outcome("wf-wf-ahead", "succeeded"))
        _mirror(led, "wf-wf-ahead")
        # workflow_ahead: terminated with no ledger end
        client.add("wf-terminated", F)
        _mirror(led, "wf-terminated")
        # ledger_ahead: the two disagree on the end
        client.add("wf-mismatch", C, result=_outcome("wf-mismatch", "failed"))
        _mirror(led, "wf-mismatch", finished="succeeded")
        # consistent: both recorded the same end
        client.add("wf-ok", C, result=_outcome("wf-ok", "succeeded"))
        _mirror(led, "wf-ok", finished="succeeded")
        # ledger_ahead: a started workflow that Temporal does not know
        _mirror(led, "wf-missing")
        # orphan_ledger_job: an active stage job for a case with no running workflow
        _active_job(led, "orphan", alive=False, case="nowhere")
    report = _reconcile(tmp_path, client)
    assert _kinds(report) == {
        "wf-lost": rec.WORKER_LOST,
        "wf-orphan": rec.ORPHAN_WORKFLOW,
        "wf-ledger-ahead": rec.LEDGER_AHEAD,
        "wf-wf-ahead": rec.WORKFLOW_AHEAD,
        "wf-terminated": rec.WORKFLOW_AHEAD,
        "wf-mismatch": rec.LEDGER_AHEAD,
        "wf-ok": rec.CONSISTENT,
        "wf-missing": rec.LEDGER_AHEAD,
        next(f.subject_id for f in report.findings if f.subject == "job"): rec.ORPHAN_LEDGER_JOB,
    }
    by_id = {f.subject_id: f for f in report.findings}
    assert set(by_id["wf-lost"].causes) == {"worker_not_alive", "orphan_subprocess"}
    assert by_id["wf-lost"].detail["jobs"][0]["state"] == "running"
    assert by_id["wf-orphan"].causes == ("no_ledger_record", "worker_not_alive")
    assert by_id["wf-wf-ahead"].causes == ("ledger_missing_end",)
    assert by_id["wf-terminated"].causes == ("workflow_ended_failed",)
    assert by_id["wf-mismatch"].causes == ("state_mismatch",)
    assert by_id["wf-missing"].causes == ("workflow_missing",)
    job = next(f for f in report.findings if f.subject == "job")
    assert job.causes == ("no_running_workflow",) and job.case == "nowhere"
    assert report.counts() == {
        rec.CONSISTENT: 1,
        rec.WORKER_LOST: 1,
        rec.LEDGER_AHEAD: 3,
        rec.WORKFLOW_AHEAD: 2,
        rec.ORPHAN_WORKFLOW: 1,
        rec.ORPHAN_LEDGER_JOB: 1,
        rec.PENDING_MIRROR: 0,
        rec.WORKFLOW_TASK_FAILING: 0,
    }
    assert report.as_dict()["ok"] is False and "report only" in report.as_dict()["advice"]


def test_the_heartbeat_staleness_bound_is_the_stage_heartbeat_timeout_with_a_numeric_boundary(
    tmp_path: Path,
) -> None:
    """A heartbeat 59 s old is alive, 61 s old is stale (an injected clock, a live worker); the bound is
    the 60 s heartbeat timeout of the stage activity, not a number invented here."""
    assert timedelta(seconds=rec.HEARTBEAT_STALE_S) == act.stage_activity_options()["heartbeat_timeout"]
    _worker_record(tmp_path, alive=True)
    client = _RecClient()
    with _ledger(tmp_path) as led:
        client.add("wf-a", R, pending=[_Pending(3.0)])
        _mirror(led, "wf-a")
    for age, kind, causes in (
        (3.0, rec.CONSISTENT, ()),
        (59.0, rec.CONSISTENT, ()),
        (60.0, rec.CONSISTENT, ()),  # exactly the timeout is not yet past it
        (61.0, rec.WORKER_LOST, ("heartbeat_stale",)),  # beats stopped while a worker is alive
        (400.0, rec.WORKER_LOST, ("heartbeat_stale",)),
    ):
        client.flows["wf-a"]["pending"] = [_Pending(age)]
        report = _reconcile(tmp_path, client)
        assert (report.findings[0].kind, report.findings[0].causes) == (kind, causes), age


def _just_resumed(tmp_path: Path, *, age_s: float, alive: bool) -> tuple[_RecClient, rec.ReconcileReport]:
    """Run 1 of the id ended `stopped` in the ledger; Temporal's newest run (run 2) has mirrored nothing."""
    _worker_record(tmp_path, alive=alive)
    client = _RecClient()
    client.add("wf-r", R, age_s=age_s)
    client.flows["wf-r"]["memo"][MEMO_ATTEMPT] = 2
    with _ledger(tmp_path) as led:
        _mirror(led, "wf-r", finished="stopped", run="run-the-first", attempt=1)
    return client, _reconcile(tmp_path, client)


def test_a_just_resumed_workflow_is_pending_mirror_not_ledger_ahead(tmp_path: Path) -> None:
    client, report = _just_resumed(tmp_path, age_s=5, alive=True)
    assert _kinds(report) == {"wf-r": rec.PENDING_MIRROR}  # NOT ledger_ahead (run 1's end is not run 2's)
    assert report.discrepancies == [] and report.as_dict()["ok"] is True  # not an error
    assert report.findings[0].detail["earlier_run_ledger_state"] == "stopped"
    # once run 2 mirrors its start it is a plain running workflow again
    with _ledger(tmp_path) as led:
        _mirror(led, "wf-r", run="run-wf-r", attempt=2)
    assert _kinds(_reconcile(tmp_path, client)) == {"wf-r": rec.CONSISTENT}


def test_a_just_resumed_workflow_with_a_dead_worker_is_worker_lost(tmp_path: Path) -> None:
    _client, report = _just_resumed(tmp_path, age_s=5, alive=False)
    assert _kinds(report) == {"wf-r": rec.WORKER_LOST}
    assert report.findings[0].causes == ("worker_not_alive", "pending_mirror")


def test_a_run_that_never_mirrors_is_pending_within_the_grace_and_an_orphan_after_it(tmp_path: Path) -> None:
    for age, kind in ((5, rec.PENDING_MIRROR), (rec.MIRROR_GRACE_S - 1, rec.PENDING_MIRROR)):
        _c, report = _just_resumed(tmp_path / f"a{age}", age_s=age, alive=True)
        assert _kinds(report) == {"wf-r": kind}, age
    _c, report = _just_resumed(tmp_path / "late", age_s=rec.MIRROR_GRACE_S + 1, alive=True)
    assert _kinds(report) == {"wf-r": rec.ORPHAN_WORKFLOW}
    assert report.findings[0].causes == ("no_ledger_record",) and report.discrepancies
    # a brand new workflow the ledger never heard of: same grace
    fresh = _RecClient()
    _worker_record(tmp_path / "empty", alive=True)
    fresh.add("wf-new", R, age_s=10)
    assert _kinds(_reconcile(tmp_path / "empty", fresh)) == {"wf-new": rec.PENDING_MIRROR}


def test_a_workflow_whose_task_keeps_failing_is_never_consistent(tmp_path: Path) -> None:
    _worker_record(tmp_path, alive=True)
    client = _RecClient()
    with _ledger(tmp_path) as led:
        client.add("wf-t", R, pending=[_Pending(2.0)], task_attempt=1)
        _mirror(led, "wf-t")
    assert _kinds(_reconcile(tmp_path, client)) == {"wf-t": rec.CONSISTENT}  # a first attempt is normal
    client.flows["wf-t"]["task"] = 4
    report = _reconcile(tmp_path, client)
    assert _kinds(report) == {"wf-t": rec.WORKFLOW_TASK_FAILING}
    assert report.discrepancies and report.findings[0].detail["workflow_task_attempt"] == 4
    # also before its first mirror (the payload-refusal case: the workflow never got to mirror anything)
    client2 = _RecClient()
    client2.add("wf-u", R, age_s=4, task_attempt=3)
    assert _kinds(_reconcile(tmp_path / "other", client2)) == {"wf-u": rec.WORKFLOW_TASK_FAILING}


def test_a_failed_run_whose_heartbeat_timed_out_is_classified_worker_lost(tmp_path: Path) -> None:
    _worker_record(tmp_path, alive=True)
    client = _RecClient()
    lost = _outcome("wf-l", "failed").model_copy(update={"reason": "worker_lost"})
    client.add("wf-l", C, result=lost)
    genuine = _outcome("wf-g", "failed").model_copy(update={"reason": "stage_failed"})
    client.add("wf-g", C, result=genuine)
    with _ledger(tmp_path) as led:
        _mirror(led, "wf-l", finished="failed")
        _mirror(led, "wf-g", finished="failed")
    report = _reconcile(tmp_path, client)
    assert _kinds(report) == {"wf-l": rec.WORKER_LOST, "wf-g": rec.CONSISTENT}  # a real failure is no loss
    lost_finding = next(f for f in report.findings if f.subject_id == "wf-l")
    assert lost_finding.causes == ("heartbeat_timeout_after_worker_loss",)


def test_reconcile_opens_the_ledger_read_only_and_refuses_an_unmigrated_one(tmp_path: Path) -> None:
    db = FactoryPaths(tmp_path).ensure().control_db
    plain = sqlite3.connect(db)
    plain.execute("CREATE TABLE unrelated(x)")
    plain.commit()
    plain.close()
    before = db.read_bytes()
    with pytest.raises(LedgerNotMigrated):
        _reconcile(tmp_path, _RecClient())
    assert db.read_bytes() == before  # nothing was created, migrated or written
    with _ledger(tmp_path / "ok") as led:
        led.record("flag", "x", "set", "t")
    with open_readonly(FactoryPaths(tmp_path / "ok").control_db) as ro:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro.conn.execute(
                "INSERT INTO flags(name, value, set_by, reason, updated_at) VALUES ('a','b','c','d','e')"
            )
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro.conn.execute("DELETE FROM outbox")


def test_reconcile_for_cli_reports_an_unreadable_or_unmigrated_ledger_as_a_line_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_connect(address: str) -> _RecClient:
        return _RecClient()

    monkeypatch.setattr(rec, "temporal_address", lambda root: "127.0.0.1:1")
    monkeypatch.setattr(wk, "connect", fake_connect)
    db = FactoryPaths(tmp_path).ensure().control_db
    db.write_bytes(b"this is not a sqlite database" * 200)
    [line] = rec.reconcile_for_cli(tmp_path)
    assert line == "workflows: not checked (ledger unreadable: DatabaseError)"
    db.unlink()
    plain = sqlite3.connect(db)
    plain.execute("CREATE TABLE t(x)")
    plain.commit()
    plain.close()
    [line] = rec.reconcile_for_cli(tmp_path)
    assert line.startswith("workflows: not checked (ledger needs migration")


def test_reconcile_with_an_empty_ledger_and_no_workflows_is_clean_and_creates_no_database(
    tmp_path: Path,
) -> None:
    report = _reconcile(tmp_path, _RecClient())
    assert report.findings == [] and report.as_dict()["ok"] is True
    assert not FactoryPaths(tmp_path).control_db.exists()


def test_reconcile_never_starts_cancels_or_writes_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fake client fails on any call but list/describe/result; stage execution and executor starts
    are replaced by failures; the ledger (events, jobs, flags) is byte-for-byte what it was."""
    from mlops_factory.control.executor import Executor

    def forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError("reconcile started or changed something")

    monkeypatch.setattr(act, "run_stage_sync", forbidden)
    monkeypatch.setattr(Executor, "start", forbidden)
    monkeypatch.setattr(Executor, "stop_job", forbidden)
    monkeypatch.setattr(act, "reap_token_processes", forbidden)
    monkeypatch.setattr(wk, "start_detached", forbidden)
    _worker_record(tmp_path, alive=False)
    client = _RecClient()
    with _ledger(tmp_path) as led:
        client.add("wf-lost", R)
        _mirror(led, "wf-lost")
        _active_job(led, "lost", alive=True)
        client.add("wf-done", C, result=_outcome("wf-done", "succeeded"))
        _mirror(led, "wf-done")

        def snapshot() -> tuple[Any, Any, Any]:
            return (
                tuple(led.conn.execute("SELECT count(*), max(hash) FROM events").fetchone()),
                [(j.job_id, j.state, j.version) for j in led.jobs()],
                led.conn.execute("SELECT count(*) FROM outbox").fetchone()[0],
            )

        before = snapshot()
    report = _reconcile(tmp_path, client)
    assert {f.kind for f in report.discrepancies} == {rec.WORKER_LOST, rec.WORKFLOW_AHEAD}
    with _ledger(tmp_path) as led:
        assert (
            tuple(led.conn.execute("SELECT count(*), max(hash) FROM events").fetchone()),
            [(j.job_id, j.state, j.version) for j in led.jobs()],
            led.conn.execute("SELECT count(*) FROM outbox").fetchone()[0],
        ) == before


def test_the_factory_reconcile_hook_reports_not_checked_when_no_server_runs(tmp_path: Path) -> None:
    assert rec.temporal_address(tmp_path) is None
    [line] = rec.reconcile_for_cli(tmp_path)
    assert line.startswith("workflows: not checked") and "no supervised Temporal server" in line


# ============================================================================= worker pieces


def test_the_worker_record_names_only_a_process_whose_pid_and_start_time_match(tmp_path: Path) -> None:
    factory = FactoryPaths(tmp_path).factory
    assert wk.worker_status(factory) == {"state": "stopped"} and not wk.worker_alive(factory)
    _worker_record(tmp_path, alive=True)
    st = wk.worker_status(factory)
    assert st["state"] == "running" and st["rss_bytes"] > 0 and wk.worker_alive(factory)
    assert wk.record_path(factory).stat().st_mode & 0o777 == 0o600
    me = psutil.Process()
    wk.write_record(factory, wk.WorkerRecord(me.pid, me.create_time() - 5, "a:1", "q", "t"))  # a reused pid
    assert wk.worker_status(factory)["state"] == "stale" and not wk.worker_alive(factory)
    assert wk.stop_worker(factory) is False  # nothing is signalled, the stale record is removed
    assert wk.read_record(factory) is None
    assert psutil.Process().is_running()  # the test process was not touched


def test_stop_worker_signals_only_the_recorded_process(tmp_path: Path) -> None:
    factory = FactoryPaths(tmp_path).factory
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        p = psutil.Process(victim.pid)
        wk.write_record(factory, wk.WorkerRecord(victim.pid, p.create_time(), "a:1", "q", "t"))
        assert wk.stop_worker(factory, grace_s=10) is True
        assert victim.wait(timeout=10) is not None and bystander.poll() is None
        assert wk.read_record(factory) is None
    finally:
        for proc in (victim, bystander):
            proc.kill()
            proc.wait()


class _BridgeHandle:
    def __init__(self, client: _BridgeClient, wid: str, run_id: str | None) -> None:
        self.client, self.wid, self.run_id = client, wid, run_id

    async def describe(self) -> Any:
        if self.wid not in self.client.status:
            raise RPCError("not found", RPCStatusCode.NOT_FOUND, b"")
        return types.SimpleNamespace(status=self.client.status[self.wid], run_id="run-1")

    async def cancel(self) -> None:
        self.client.cancelled.append((self.wid, self.run_id))


class _BridgeClient:
    def __init__(self) -> None:
        self.status: dict[str, Any] = {}
        self.cancelled: list[tuple[str, str | None]] = []
        self.listed: list[str] = []  # what Temporal's own (lagging) list shows as running

    def get_workflow_handle(self, wid: str, *, run_id: str | None = None) -> _BridgeHandle:
        return _BridgeHandle(self, wid, run_id)

    async def list_workflows(self, query: str | None = None) -> AsyncIterator[Any]:
        for wid in self.listed:
            yield types.SimpleNamespace(id=wid)


def test_the_bridge_cancels_running_workflows_once_per_run_only_while_the_switch_is_set(
    tmp_path: Path,
) -> None:
    client = _BridgeClient()
    with _ledger(tmp_path) as led:
        for wid in ("wf-run", "wf-closed", "wf-unknown", "wf-done"):
            _mirror(led, wid, finished="succeeded" if wid == "wf-done" else None)
        budget = Budget(led)
        client.status = {
            "wf-run": WorkflowExecutionStatus.RUNNING,
            "wf-closed": WorkflowExecutionStatus.COMPLETED,
        }
        bridge = wk.KillSwitchBridge(tmp_path, client)  # type: ignore[arg-type]

        assert asyncio.run(bridge.tick()) == [] and client.cancelled == []  # switch not set: untouched
        budget.set_flag(STOP_FLAG, "1", actor="t", reason="test")
        assert asyncio.run(bridge.tick()) == ["wf-run"]
        assert client.cancelled == [("wf-run", "run-1")]  # only the running one, on its current run
        assert bridge.last_reason == "kill_switch"
        assert asyncio.run(bridge.tick()) == [] and len(client.cancelled) == 1  # once per run
        budget.set_flag(STOP_FLAG, "0", actor="t", reason="resume")
        assert asyncio.run(bridge.tick()) == []
        budget.set_flag(STOP_FLAG, "1", actor="t", reason="again")
        assert asyncio.run(bridge.tick()) == ["wf-run"]  # a new stop after a resume cancels again


def _garbage_ledger(tmp_path: Path) -> None:
    FactoryPaths(tmp_path).ensure().control_db.write_bytes(b"\x00garbage, not a database " * 300)


def test_the_bridge_fails_safe_after_n_unreadable_reads_instead_of_crashing_or_ignoring(
    tmp_path: Path,
) -> None:
    """A garbage control.sqlite: the kill switch is unknown. Below the limit nothing happens (no crash);
    at the limit the running workflows are cancelled (reason `kill_switch_unreadable`), found through
    Temporal's own list because the ledger cannot name them."""
    _garbage_ledger(tmp_path)
    client = _BridgeClient()
    client.status = {"wf-live": WorkflowExecutionStatus.RUNNING}
    client.listed = ["wf-live"]
    bridge = wk.KillSwitchBridge(tmp_path, client, unreadable_limit=3)  # type: ignore[arg-type]
    assert asyncio.run(bridge.tick()) == [] and asyncio.run(bridge.tick()) == []
    assert client.cancelled == [] and bridge.last_reason is None
    assert asyncio.run(bridge.tick()) == ["wf-live"]  # the third consecutive unreadable read
    assert bridge.last_reason == "kill_switch_unreadable"
    assert client.cancelled == [("wf-live", "run-1")]
    assert asyncio.run(bridge.tick()) == []  # once per run


def test_one_good_read_resets_the_unreadable_count(tmp_path: Path) -> None:
    db = FactoryPaths(tmp_path).ensure().control_db
    client = _BridgeClient()
    client.status = {"wf-live": WorkflowExecutionStatus.RUNNING}
    client.listed = ["wf-live"]
    bridge = wk.KillSwitchBridge(tmp_path, client, unreadable_limit=3)  # type: ignore[arg-type]
    db.write_bytes(b"garbage" * 500)
    asyncio.run(bridge.tick())
    asyncio.run(bridge.tick())
    db.unlink()  # unreadable twice, then a missing ledger (no switch set): the count starts over
    assert asyncio.run(bridge.tick()) == []
    db.write_bytes(b"garbage" * 500)
    assert asyncio.run(bridge.tick()) == [] and asyncio.run(bridge.tick()) == []
    assert client.cancelled == []


def test_the_bridge_loop_survives_an_unreadable_ledger(tmp_path: Path) -> None:
    _garbage_ledger(tmp_path)
    client = _BridgeClient()
    bridge = wk.KillSwitchBridge(tmp_path, client, interval=0.02, unreadable_limit=2)  # type: ignore[arg-type]

    async def go() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(bridge.run(stop))
        await asyncio.sleep(0.3)
        stop.set()
        await asyncio.wait_for(task, 5)  # the loop did not raise sqlite3.DatabaseError

    asyncio.run(go())
    assert bridge.last_reason == "kill_switch_unreadable"


def test_a_long_held_write_lock_on_the_ledger_does_not_stop_the_bridge_reading(tmp_path: Path) -> None:
    """The bridge reads read-only and never waits for a writer, so a writer that holds the lock for a long
    time (a migration, a stuck process) neither blocks the stop nor looks like an unreadable ledger."""
    import time

    client = _BridgeClient()
    client.status = {"wf-run": WorkflowExecutionStatus.RUNNING}
    with _ledger(tmp_path) as led:
        _mirror(led, "wf-run")
        Budget(led).set_flag(STOP_FLAG, "1", actor="t", reason="stop")
    holder = sqlite3.connect(FactoryPaths(tmp_path).control_db, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")  # the write lock, held for the whole test
    try:
        bridge = wk.KillSwitchBridge(tmp_path, client, unreadable_limit=1)  # type: ignore[arg-type]
        t0 = time.monotonic()
        assert asyncio.run(bridge.tick()) == ["wf-run"]
        assert time.monotonic() - t0 < 3.0 and bridge.last_reason == "kill_switch"  # read, not "unreadable"
    finally:
        holder.execute("ROLLBACK")
        holder.close()


class _Tracker:
    def __init__(self, ids: list[str]) -> None:
        self.ids = list(ids)

    def active(self) -> list[str]:
        return sorted(self.ids)


def test_a_graceful_shutdown_cancels_exactly_the_running_stage_workflows_and_waits_for_them(
    tmp_path: Path,
) -> None:
    client = _BridgeClient()
    client.status = {"wf-mine": WorkflowExecutionStatus.RUNNING, "wf-other": WorkflowExecutionStatus.RUNNING}
    tracker = _Tracker(["wf-mine"])
    handle_cancel = _BridgeHandle.cancel

    async def cancel_then_finish(self: _BridgeHandle) -> None:
        await handle_cancel(self)
        # the stage's cancel path runs, the activity ends, then the workflow completes
        await asyncio.sleep(0.3)
        tracker.ids.clear()
        self.client.status[self.wid] = WorkflowExecutionStatus.COMPLETED

    bridge = wk.KillSwitchBridge(tmp_path, client)  # type: ignore[arg-type]
    _BridgeHandle.cancel = cancel_then_finish  # type: ignore[method-assign]
    try:
        ids = asyncio.run(bridge.drain(tracker, 10))  # type: ignore[arg-type]
    finally:
        _BridgeHandle.cancel = handle_cancel  # type: ignore[method-assign]
    assert ids == ["wf-mine"] and client.cancelled == [("wf-mine", "run-1")]  # not the other workflow
    assert client.status["wf-mine"] == WorkflowExecutionStatus.COMPLETED  # waited until it had ended
    idle = wk.KillSwitchBridge(tmp_path, _BridgeClient())  # type: ignore[arg-type]
    assert asyncio.run(idle.drain(_Tracker([]), 5)) == []  # type: ignore[arg-type]


def test_the_worker_runs_one_activity_at_a_time_and_registers_workflow_and_activities(tmp_path: Path) -> None:
    class _Client:
        pass

    captured: dict[str, Any] = {}

    def fake_worker(client: Any, **kw: Any) -> Any:
        captured.update(kw)
        return object()

    import mlops_factory.orchestration.worker as module

    original = module.Worker
    module.Worker = fake_worker  # type: ignore[assignment,misc]
    tracker = wk.ActiveStages()
    try:
        module.build_worker(_Client(), tmp_path, tracker=tracker)  # type: ignore[arg-type]
    finally:
        module.Worker = original  # type: ignore[misc]
    assert captured["max_concurrent_activities"] == 1  # one training at a time
    assert 1 <= captured["max_concurrent_workflow_tasks"] <= 8
    assert (
        captured["workflows"][0] is CasePipelineWorkflow and len(captured["workflows"]) == 3
    )  # + batch, job
    names = {getattr(a, "__temporal_activity_definition").name for a in captured["activities"]}
    # the pipeline's four activities, plus the J05 batch activities sharing the one slot
    assert {act.RUN_STAGE_ACTIVITY, LOAD_PLAN, CHECK_KILL_SWITCH, RECORD_OUTCOME} <= names
    assert len(names) == len(captured["activities"]) and len(names) > 4
    # a graceful shutdown has a margin to report the cancelled stage (the drain does the cancelling)
    assert captured["graceful_shutdown_timeout"] > timedelta(0)
    assert captured["interceptors"] == [tracker]  # the worker knows which workflows it runs a stage for
    assert captured["max_heartbeat_throttle_interval"] <= timedelta(seconds=5)  # a cancel arrives promptly


def test_a_second_worker_refuses_on_the_lock_before_it_connects_or_polls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from filelock import FileLock

    factory = FactoryPaths(tmp_path).factory
    connected: list[str] = []

    async def fake_connect(address: str) -> Any:
        connected.append(address)
        raise ConnectionRefusedError("no server in this test")

    monkeypatch.setattr(wk, "connect", fake_connect)
    first = FileLock(str(wk.worker_lock_path(factory)))
    first.acquire()  # the running worker's lock
    try:
        with pytest.raises(wk.WorkerError) as err:
            asyncio.run(wk.serve(tmp_path, "127.0.0.1:1"))
        assert err.value.code == wk.WORKER_ALREADY_RUNNING == "worker_already_running"
        assert connected == [] and wk.read_record(factory) is None  # it never connected, never registered
    finally:
        first.release()
    with pytest.raises(ConnectionRefusedError):  # without the lock held, serve goes on to connect
        asyncio.run(wk.serve(tmp_path, "127.0.0.1:1"))
    assert connected == ["127.0.0.1:1"]
    # the lock is released again when serve ends, even by an error: another worker may start
    probe = FileLock(str(wk.worker_lock_path(factory)))
    probe.acquire(timeout=0)
    probe.release()


def test_concurrent_start_detached_calls_spawn_exactly_one_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check "is a worker alive" and the spawn are one step under the start lock: of two calls released
    at once by a barrier, one spawns and the other sees that worker and refuses."""
    import threading
    import time

    spawned: list[int] = []
    factory = FactoryPaths(tmp_path).factory

    def slow_spawn(root: Path, address: str, queue: str, timeout_s: float) -> wk.WorkerRecord:
        spawned.append(1)
        time.sleep(0.6)  # a worker takes a while to start and to record itself
        me = psutil.Process()
        record = wk.WorkerRecord(me.pid, me.create_time(), address, queue, "now")
        wk.write_record(factory, record)
        return record

    monkeypatch.setattr(wk, "_spawn_and_wait", slow_spawn)
    barrier = threading.Barrier(2)
    outcomes: list[Any] = []

    def go() -> None:
        barrier.wait()
        try:
            outcomes.append(wk.start_detached(tmp_path, "127.0.0.1:1"))
        except wk.WorkerError as exc:
            outcomes.append(exc)

    threads = [threading.Thread(target=go) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(spawned) == 1  # exactly one spawn
    assert sorted(type(o).__name__ for o in outcomes) == ["WorkerError", "WorkerRecord"]
    refused = next(o for o in outcomes if isinstance(o, wk.WorkerError))
    assert refused.code == wk.WORKER_ALREADY_RUNNING


def test_start_detached_refuses_when_a_worker_is_alive_and_spawns_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _worker_record(tmp_path, alive=True)

    def forbidden(*a: Any, **k: Any) -> Any:
        raise AssertionError("a process was spawned")

    monkeypatch.setattr(subprocess, "Popen", forbidden)
    with pytest.raises(wk.WorkerError) as err:
        wk.start_detached(tmp_path, "127.0.0.1:1")
    assert err.value.code == wk.WORKER_ALREADY_RUNNING


# ======================================================================== J03-S4: replay on a real server


def _free_ports(n: int) -> list[int]:
    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        while len(ports) < n:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
            if p in rt.TEMPORAL_DEFAULT_PORTS:
                s.close()
                continue
            socks.append(s)
            ports.append(p)
    finally:
        for s in socks:
            s.close()
    return ports


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    try:
        rt.resolve_binary(rt.layout_for(ROOT / ".factory").tools)
    except rt.TemporalRuntimeError as exc:
        pytest.fail(f"J03 replay tests need the `temporal` CLI (Homebrew) on PATH: {exc}", pytrace=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("no_proxy", merge_no_proxy(None))
    mp.setenv("NO_PROXY", merge_no_proxy(None))
    factory = tmp_path_factory.mktemp("j03-unit-temporal") / ".factory"
    factory.mkdir(parents=True)
    grpc_port, ui_port = _free_ports(2)
    try:
        yield rt.start_server(factory, grpc_port=grpc_port, ui_port=ui_port).address
    finally:
        with contextlib.suppress(Exception):
            rt.stop_server(factory, grace_s=5)
        handle = rt.read_state(rt.layout_for(factory))
        if handle is not None:
            for p in rt._owned_processes(handle):
                with contextlib.suppress(psutil.Error):
                    p.kill()
        mp.undo()


class _Stub:
    """The activities the workflow calls, answered without any project: a plan, a cleared switch, and
    stage results that are `hit` for the first two stages and `ran` for the rest."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    @activity.defn(name=LOAD_PLAN)
    async def load_plan(self, req: PipelineRequest) -> PipelinePlan:
        self.calls.append("load_plan")
        return PipelinePlan(
            order=STAGES, depends_on=DEPENDS, spec_digest=_digest("spec"), request_current=True
        )  # type: ignore[arg-type]

    @activity.defn(name=CHECK_KILL_SWITCH)
    async def check_kill_switch(self) -> bool:
        self.calls.append("kill_switch")
        return False

    @activity.defn(name=RECORD_OUTCOME)
    async def record_outcome(self, rec_: OutcomeRecord) -> bool:
        self.calls.append(f"record:{rec_.event}")
        return True

    @activity.defn(name=act.RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        self.calls.append(f"stage:{req.stage}")
        hit = req.stage in ("validate", "split")
        return StageResult(
            case=req.case,
            stage=req.stage,
            status="hit" if hit else "ran",
            reason="cache_hit" if hit else "executed",
            cache_key=_digest(req.stage),
            cache="hit" if hit else "recorded",
            output_digests={f".factory/work/fixture/{req.stage}.json": _digest("o" + req.stage)},
            trained=req.stage == "train",
        )


async def _record_history(address: str, queue: str, stub: _Stub) -> tuple[WorkflowHistory, PipelineResult]:
    client = await Client.connect(address, data_converter=guarded_data_converter())
    worker = Worker(
        client,
        task_queue=queue,
        workflows=[CasePipelineWorkflow],
        activities=[stub.run_stage, stub.load_plan, stub.check_kill_switch, stub.record_outcome],
        max_concurrent_activities=1,
    )
    req = _request(params_digest=_digest(queue))
    async with worker:
        out = await start_pipeline(client, req, task_queue=queue)
        handle = client.get_workflow_handle(out.workflow_id, result_type=PipelineResult)
        result = await asyncio.wait_for(handle.result(), 60)
        return await handle.fetch_history(), result


@pytest.fixture(scope="module")
def recorded(server: str, tmp_path_factory: pytest.TempPathFactory) -> tuple[str, PipelineResult, _Stub]:
    stub = _Stub()
    history, result = asyncio.run(_record_history(server, "j03-replay", stub))
    path = tmp_path_factory.mktemp("j03-history") / "history.json"
    path.write_text(history.to_json())
    return str(path), result, stub


class _UnreadableStub(_Stub):
    """The ledger cannot be read: the kill switch check and the end-of-run mirror both fail."""

    @activity.defn(name=CHECK_KILL_SWITCH)
    async def check_kill_switch(self) -> bool:
        self.calls.append("kill_switch")
        raise ApplicationError("[ledger_unreadable]", type="StageFailure", non_retryable=True)

    @activity.defn(name=RECORD_OUTCOME)
    async def record_outcome(self, rec_: OutcomeRecord) -> bool:
        self.calls.append(f"record:{rec_.event}")
        if rec_.event == "finished":
            raise ApplicationError("[ledger_unreadable]", type="StageFailure", non_retryable=True)
        return True


class _HangingUnreadableStub(_UnreadableStub):
    """A stage that runs until it is cancelled, on a ledger that cannot be read."""

    def __init__(self) -> None:
        super().__init__()
        self.running = asyncio.Event()

    @activity.defn(name=act.RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        self.calls.append(f"stage:{req.stage}")
        self.running.set()
        while True:
            await asyncio.sleep(0.1)
            activity.heartbeat()


async def _run_stub(
    address: str, queue: str, stub: _Stub, *, cancel_after_stage: bool = False
) -> PipelineResult:
    client = await Client.connect(address, data_converter=guarded_data_converter())
    worker = Worker(
        client,
        task_queue=queue,
        workflows=[CasePipelineWorkflow],
        activities=[stub.run_stage, stub.load_plan, stub.check_kill_switch, stub.record_outcome],
        max_concurrent_activities=1,
        max_heartbeat_throttle_interval=timedelta(seconds=1),
        default_heartbeat_throttle_interval=timedelta(seconds=1),
    )
    async with worker:
        out = await start_pipeline(client, _request(params_digest=_digest(queue)), task_queue=queue)
        handle = client.get_workflow_handle(out.workflow_id, result_type=PipelineResult)
        if cancel_after_stage:
            await asyncio.wait_for(stub.running.wait(), 30)  # type: ignore[attr-defined]
            await handle.cancel()
        return await asyncio.wait_for(handle.result(), 60)


def test_an_unreadable_kill_switch_stops_the_run_before_any_stage_and_survives_a_failing_mirror(
    server: str,
) -> None:
    """Fail safe at a stage boundary: the switch cannot be read, so no stage starts; the run ends `stopped`
    with reason `kill_switch_unreadable` even though the ledger mirror of the end fails too."""
    stub = _UnreadableStub()
    result = asyncio.run(_run_stub(server, "j03-unreadable", stub))
    assert (result.state, result.reason) == ("stopped", "kill_switch_unreadable")
    assert not [c for c in stub.calls if c.startswith("stage:")]  # not one stage was started
    assert "record:finished" in stub.calls and result.stage_results == {}


def test_a_cancelled_run_on_an_unreadable_ledger_is_stopped_with_that_reason(server: str) -> None:
    """The bridge's fail-safe cancel (and a plain cancel) while the ledger is unreadable: the running stage
    is cancelled, the workflow asks the switch, cannot read it, and ends `stopped`, not crashed."""

    class _Gate(_HangingUnreadableStub):
        @activity.defn(name=CHECK_KILL_SWITCH)
        async def check_kill_switch(self) -> bool:
            self.calls.append("kill_switch")
            if "stage:validate" in self.calls:  # the first boundary check passes; later ones are unreadable
                raise ApplicationError("[ledger_unreadable]", type="StageFailure", non_retryable=True)
            return False

    gate = _Gate()
    result = asyncio.run(_run_stub(server, "j03-cancel-unreadable", gate, cancel_after_stage=True))
    assert (result.state, result.reason) == ("stopped", "kill_switch_unreadable")
    assert result.stages["validate"] == "cancelled" and result.failed_stage == "validate"


def _load_history(path: str) -> WorkflowHistory:
    return WorkflowHistory.from_json("pipeline-replay", Path(path).read_text())


def test_the_workflow_interprets_the_spec_in_order_and_records_hits_as_cache_hits(
    recorded: tuple[str, PipelineResult, _Stub],
) -> None:
    _path, result, stub = recorded
    assert result.state == "succeeded" and result.reason == "completed"
    assert result.stages == {
        "validate": "hit",
        "split": "hit",
        "features": "ran",
        "train": "ran",
        "predict_dev": "ran",
    }
    assert result.cache_hits == 2 and result.training_runs == 1  # a hit is never a new training
    assert not result.stage_results["validate"].trained and result.stage_results["validate"].cache == "hit"
    # strictly sequential, a kill switch check before each stage, the mirror after each outcome
    stage_calls = [c for c in stub.calls if c.startswith("stage:")]
    assert stage_calls == [f"stage:{s}" for s in STAGES]
    order = [c for c in stub.calls if c != "load_plan"]
    expected = ["record:started"]
    for s in STAGES:
        expected += ["kill_switch", f"stage:{s}", "record:stage"]
    assert order == [*expected, "record:finished"]


def test_the_recorded_history_replays_against_the_current_workflow(
    recorded: tuple[str, PipelineResult, _Stub],
) -> None:
    history = _load_history(recorded[0])
    asyncio.run(
        Replayer(workflows=[CasePipelineWorkflow], data_converter=guarded_data_converter()).replay_workflow(
            history
        )
    )
    types_ = {
        e.activity_task_scheduled_event_attributes.activity_type.name: (
            e.activity_task_scheduled_event_attributes.retry_policy.maximum_attempts
        )
        for e in history.events
        if e.HasField("activity_task_scheduled_event_attributes")
    }
    assert types_[act.RUN_STAGE_ACTIVITY] == 1  # what the server was told: never retried
    text = Path(recorded[0]).read_text()
    assert "/Users/" not in text and "sms" not in text.lower()


_MODULES = 0


def _load_variant(tmp_path: Path, source: str) -> type:
    """The workflow class of a (mutated) copy of workflows.py, loaded from a file."""
    global _MODULES
    _MODULES += 1
    name = f"j03_variant_{_MODULES}"
    path = tmp_path / f"{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.CasePipelineWorkflow  # type: ignore[no-any-return]


def _replay_variant(history: WorkflowHistory, cls: type) -> None:
    asyncio.run(
        Replayer(
            workflows=[cls],
            workflow_runner=UnsandboxedWorkflowRunner(),
            data_converter=guarded_data_converter(),
        ).replay_workflow(history)
    )


def test_a_copy_of_the_source_replays_but_non_deterministic_mutations_fail_the_replay(
    recorded: tuple[str, PipelineResult, _Stub], tmp_path: Path
) -> None:
    source = WORKFLOWS_PY.read_text()
    history = _load_history(recorded[0])
    _replay_variant(history, _load_variant(tmp_path, source))  # the harness itself accepts the real code

    started = '            await mirror("started")\n'
    kill_check = (
        "                state = await kill_switch_state()\n"
        '                if state != "clear":\n'
        '                    return await stop_now(unreadable=state == "unreadable")\n'
    )
    stage_mirror = '                await mirror("stage", stage=name, stage_result=res)\n'
    for needle in (started, kill_check, stage_mirror):
        assert needle in source, "workflows.py changed: update the mutations of this test"
    sleep = "            await workflow.sleep(timedelta(seconds=1))\n"
    conditional = (
        "            if workflow.now().year > 2000:\n"
        "                await workflow.sleep(timedelta(seconds=1))\n"
    )
    mutations = {
        "the kill switch check before a stage is dropped": source.replace(kill_check, "", 1),
        "an extra timer is started": source.replace(started, started + sleep, 1),
        "the mirror after a stage is skipped": source.replace(stage_mirror, "", 1),
        "a new timer behind a condition": source.replace(started, started + conditional, 1),
    }
    for label, mutated in mutations.items():
        assert mutated != source, label
        with pytest.raises(NondeterminismError):
            _replay_variant(history, _load_variant(tmp_path, mutated))


def test_a_real_workflow_whose_task_keeps_failing_is_reported_by_reconcile(
    server: str, tmp_path: Path
) -> None:
    """On the real server: a workflow whose code raises fails its workflow task again and again, so it
    sits RUNNING and makes no progress. Reconcile (reading the real describe response) must not call it
    consistent."""
    source = WORKFLOWS_PY.read_text()
    started = '            await mirror("started")\n'
    assert started in source
    broken = _load_variant(
        tmp_path, source.replace(started, started + '            raise RuntimeError("bug")\n', 1)
    )
    queue = "j03-task-failing"
    stub = _Stub()
    _worker_record(tmp_path, alive=True)

    async def go() -> rec.ReconcileReport:
        client = await Client.connect(server, data_converter=guarded_data_converter())
        worker = Worker(
            client,
            task_queue=queue,
            workflows=[broken],
            workflow_runner=UnsandboxedWorkflowRunner(),
            activities=[stub.run_stage, stub.load_plan, stub.check_kill_switch, stub.record_outcome],
        )
        async with worker:
            out = await start_pipeline(client, _request(params_digest=_digest(queue)), task_queue=queue)
            handle = client.get_workflow_handle(out.workflow_id)
            for _ in range(150):
                report = await rec.reconcile_workflows(tmp_path, client)
                mine = [f for f in report.findings if f.subject_id == out.workflow_id]
                if mine and mine[0].kind == rec.WORKFLOW_TASK_FAILING:
                    await handle.terminate()
                    return report
                await asyncio.sleep(0.2)
            await handle.terminate()
            raise AssertionError(f"never reported as failing: {[f.as_dict() for f in report.findings]}")

    report = asyncio.run(go())
    mine = [f for f in report.findings if f.kind == rec.WORKFLOW_TASK_FAILING]
    assert len(mine) == 1 and mine[0].detail["workflow_task_attempt"] >= rec.TASK_FAILING_ATTEMPTS
    assert report.discrepancies  # an error, not a quiet "consistent"
