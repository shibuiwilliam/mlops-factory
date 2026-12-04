"""P03 (design 19 §2-§3 and §6, ADR-0079): the ports, their in-memory fakes and the conformance kit.

- P03-S1: the ports depend on the kernel only (standard-library type modules, pydantic,
  `mlops_factory.contracts`, `mlops_factory.canonical`), sit in their own layer of the P02 table, and hold no
  implementation: only Protocols, value types, exceptions and constants. Checked on the AST of every file
  (lazy imports, defaults and annotations included) and on the imported objects; each checker is shown to
  catch each kind of breach. The facts the ports restate about today's code are compared with that code.
- P03-S2: every port has a conformance suite covering timeout (also "applied, then timed out"), duplicate
  submission (also across a restart), lost response, cancel and corrupt bytes, or a stated reason why one
  does not apply, matching the port's docstring. Each suite passes against its fake, and a fake broken in
  exactly one promise fails that promise's check with the expected message.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib
import inspect
import pkgutil
import re
import sys
import types
import typing
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from mlops_factory import layout, objects
from mlops_factory import ports as ports_pkg
from mlops_factory.control import executor, ledger
from mlops_factory.harness import claude_adapter
from mlops_factory.ports import agent, compute, registry, serving, state_store, tracking
from mlops_factory.ports.common import PROMISES
from mlops_factory.release.controller import ControllerConfig
from mlops_factory.runtime import router
from mlops_factory.testing.kits.ports import conformance
from mlops_factory.testing.kits.ports.conformance import SUITES, NotApplicable, run_check, run_suite
from mlops_factory.testing.kits.ports.fakes import FAKES, UPSTREAMS, FakeAgentProviderToday, FakeObjectStore

ROOT = Path(__file__).resolve().parents[2]
PORTS_DIR = ROOT / "src" / "mlops_factory" / "ports"
PACKAGE = "mlops_factory.ports"
MLFLOW_ADAPTER = ROOT / "src" / "mlops_factory" / "tracking" / "mlflow_adapter.py"

# standard-library modules a port may import: types and annotations only, none that does I/O
TYPE_ONLY_STDLIB = frozenset({"__future__", "typing", "collections.abc", "pathlib", "enum", "datetime"})
THIRD_PARTY = frozenset({"pydantic"})
KERNEL = ("mlops_factory.contracts", "mlops_factory.canonical")
# the only calls a constant, a default or an annotation may contain (type constraints and literals)
CONSTANT_CALLS = frozenset({"frozenset", "Field", "StringConstraints"})
# the only imported callables a ports module may hold (they build annotations or declare protocols)
IMPORTED_CALLABLES = frozenset({"Field", "StringConstraints", "runtime_checkable"})
VALUE_BASES = frozenset({"FactoryModel", "BaseModel"})
EXCEPTION_BASES = frozenset({"Exception"})


# ============================================================================== the static checker


def _under(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def _module_name(path: Path) -> str:
    rel = path.relative_to(PORTS_DIR).with_suffix("")
    parts = [p for p in rel.parts if p != "__init__"]
    return ".".join([PACKAGE, *parts])


def _imports(tree: ast.AST, module: str, is_package: bool) -> list[tuple[str, int]]:
    """(imported module, line) of every import in the tree, relative imports resolved."""
    package = module if is_package else module.rpartition(".")[0]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(a.name, node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                name = ".".join([*base, node.module] if node.module else base)
            else:
                name = node.module or ""
            out.append((name, node.lineno))
    return out


def import_problems(source: str, module: str, *, is_package: bool = False) -> list[str]:
    """Imports outside the kernel: anything but type-only stdlib, pydantic, the kernel and the ports."""
    problems = []
    for name, line in _imports(ast.parse(source), module, is_package):
        top = name.split(".")[0]
        if _under(name, PACKAGE) or any(_under(name, k) for k in KERNEL) or top in THIRD_PARTY:
            continue
        if name in TYPE_ONLY_STDLIB:
            continue
        kind = "standard-library module" if top in sys.stdlib_module_names else "module"
        problems.append(f"{module}:{line} imports the {kind} {name}, outside the kernel")
    return problems


def _calls(node: ast.AST) -> list[str]:
    names = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            names.append(f.id if isinstance(f, ast.Name) else ast.unparse(f))
        elif isinstance(n, ast.Lambda | ast.NamedExpr | ast.Await | ast.Yield | ast.YieldFrom):
            names.append(type(n).__name__.lower())
    return names


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _is_ellipsis(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis
    )


def _constant_problems(where: str, *nodes: ast.AST | None) -> list[str]:
    """A constant, a default or an annotation that computes anything but a type constraint."""
    bad = [c for node in nodes if node is not None for c in _calls(node) if c not in CONSTANT_CALLS]
    return [f"{where}: computes {bad} (only {sorted(CONSTANT_CALLS)} may be called)"] if bad else []


def _signature_nodes(fn: ast.FunctionDef) -> list[ast.AST | None]:
    a = fn.args
    params = [
        *a.posonlyargs,
        *a.args,
        *a.kwonlyargs,
        *([a.vararg] if a.vararg else []),
        *([a.kwarg] if a.kwarg else []),
    ]
    return [*[p.annotation for p in params], *a.defaults, *a.kw_defaults, fn.returns]


def implementation_problems(sources: dict[str, str]) -> list[str]:
    """Statements that are not a Protocol, a value type, an exception, a constant, an import or a docstring.

    Defaults, annotations (with their validators) and class keywords are checked like constants. `sources`
    maps module name -> source, so a class may derive from a ports class of another module."""
    trees = {m: ast.parse(s) for m, s in sources.items()}
    kinds: dict[str, str] = {}
    pending = [n for t in trees.values() for n in t.body if isinstance(n, ast.ClassDef)]
    for _ in range(len(pending) + 1):  # resolve bases defined in other ports modules
        for node in pending:
            bases = {ast.unparse(b) for b in node.bases}
            if "Protocol" in bases:
                kinds[node.name] = "protocol"
            elif bases & VALUE_BASES or any(kinds.get(b) == "value" for b in bases):
                kinds[node.name] = "value"
            elif bases & EXCEPTION_BASES or any(kinds.get(b) == "exception" for b in bases):
                kinds[node.name] = "exception"
    problems = []
    for module, tree in trees.items():
        for stmt in tree.body:
            where = f"{module}:{stmt.lineno}"
            if _is_docstring(stmt) or isinstance(stmt, ast.Import | ast.ImportFrom):
                continue
            if isinstance(stmt, ast.Assign):
                problems += _constant_problems(where, stmt.value)
                continue
            if isinstance(stmt, ast.AnnAssign):
                problems += _constant_problems(where, stmt.annotation, stmt.value)
                continue
            if isinstance(stmt, ast.TypeAlias):
                problems += _constant_problems(where, stmt.value)
                continue
            if not isinstance(stmt, ast.ClassDef):
                problems.append(f"{where}: a {type(stmt).__name__} at module level is implementation")
                continue
            kind = kinds.get(stmt.name)
            if kind is None:
                problems.append(f"{where}: class {stmt.name} is not a Protocol, a value type or an exception")
                continue
            for deco in stmt.decorator_list:
                if ast.unparse(deco) != "runtime_checkable" or kind != "protocol":
                    problems.append(f"{where}: class {stmt.name} has the decorator {ast.unparse(deco)}")
            if stmt.keywords:
                problems.append(f"{where}: class {stmt.name} has class keywords")
            for member in stmt.body:
                mwhere = f"{module}:{member.lineno} ({stmt.name})"
                if _is_docstring(member) or (kind == "exception" and isinstance(member, ast.Pass)):
                    continue
                if kind == "value" and isinstance(member, ast.AnnAssign):
                    problems += _constant_problems(mwhere, member.annotation, member.value)
                    continue
                if kind == "value" and isinstance(member, ast.Assign):
                    problems += _constant_problems(mwhere, member.value)
                    continue
                if kind == "protocol" and isinstance(member, ast.FunctionDef):
                    body = [b for b in member.body if not _is_docstring(b)]
                    if member.decorator_list or len(body) != 1 or not _is_ellipsis(body[0]):
                        problems.append(f"{mwhere}: method {member.name} has a body (a port declares only)")
                    problems += _constant_problems(f"{mwhere} {member.name}", *_signature_nodes(member))
                    continue
                problems.append(f"{mwhere}: a {kind} class may not hold a {type(member).__name__}")
    return problems


def _ports_sources() -> dict[str, str]:
    return {_module_name(p): p.read_text() for p in sorted(PORTS_DIR.rglob("*.py"))}


def _imported_names(source: str) -> set[str]:
    return {
        a.asname or a.name.split(".")[0]
        for n in ast.walk(ast.parse(source))
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in n.names
    }


def runtime_problems(module: types.ModuleType, imported: set[str]) -> tuple[dict[str, set[str]], list[str]]:
    """Classify every public name of an imported ports module; anything that is not a port, a value type,
    an exception, a constant or an annotation helper is a problem. Imported names are checked too: a ports
    module may hold imported classes and typing forms, but no imported function (a re-exported helper)."""
    seen: dict[str, set[str]] = {"protocol": set(), "value": set(), "exception": set(), "constant": set()}
    problems = []
    for name, obj in vars(module).items():
        if name.startswith("_") or inspect.ismodule(obj):
            continue
        if name in imported:
            helper = name in IMPORTED_CALLABLES or type(obj).__module__ in ("typing", "typing_extensions")
            if callable(obj) and not inspect.isclass(obj) and not helper:
                problems.append(f"{module.__name__}.{name}: an imported {type(obj).__name__} ({obj!r})")
            continue  # imported classes, typing forms, constants and the annotation helpers
        if inspect.isclass(obj) and getattr(obj, "_is_protocol", False):
            kind = "protocol"
        elif inspect.isclass(obj) and issubclass(obj, BaseModel):
            kind = "value"
        elif inspect.isclass(obj) and issubclass(obj, BaseException):
            kind = "exception"
        elif isinstance(obj, str | int | float | tuple | frozenset | dict | list):
            kind = "constant"
        elif typing.get_origin(obj) in (typing.Literal, typing.Annotated, types.UnionType, typing.Union):
            kind = "constant"  # a closed value type or a constrained alias
        else:
            problems.append(f"{module.__name__}.{name} is {obj!r}: not a port, value, exception or constant")
            continue
        if inspect.isclass(obj) and not _under(obj.__module__, PACKAGE):
            problems.append(f"{module.__name__}.{name} is defined in {obj.__module__}")
        seen[kind].add(name)
    return seen, problems


# ============================================================================== P03-S1


def test_p03_s1_ports_import_only_the_kernel() -> None:
    sources = _ports_sources()
    assert len(sources) == 13, sorted(sources)  # __init__, common, errors and the ten port modules
    problems = []
    for module, source in sources.items():
        problems += import_problems(source, module, is_package=module == PACKAGE)
    assert not problems, "\n".join(problems)
    used = {n for m, s in sources.items() for n, _ in _imports(ast.parse(s), m, m == PACKAGE)}
    factory = {n for n in used if _under(n, "mlops_factory") and not _under(n, PACKAGE)}
    assert factory == {"mlops_factory.contracts.base", "mlops_factory.contracts.manifests"}, factory


@pytest.mark.parametrize(
    ("source", "module", "expected"),
    [
        ("import os\n", "mlops_factory.ports.x", "standard-library module os"),
        ("import socket\n", "mlops_factory.ports.x", "standard-library module socket"),
        ("from mlops_factory.control.ledger import Ledger\n", "mlops_factory.ports.x", "control.ledger"),
        ("from ..objects import put\n", "mlops_factory.ports.x", "module mlops_factory.objects"),
        ("import mlflow\n", "mlops_factory.ports.x", "module mlflow"),
        (
            "class P:\n    def f(self) -> None:\n        import subprocess\n",
            "mlops_factory.ports.x",
            "subprocess",
        ),
    ],
)
def test_p03_s1_the_import_check_catches_a_dependency_outside_the_kernel(
    source: str, module: str, expected: str
) -> None:
    problems = import_problems(source, module)
    assert len(problems) == 1 and expected in problems[0], problems


def test_p03_s1_ports_hold_no_implementation() -> None:
    problems = implementation_problems(_ports_sources())
    assert not problems, "\n".join(problems)


PROTO = "from typing import Protocol\nclass P(Protocol):\n"
VALUE = "from pydantic import BaseModel\nclass V(BaseModel):\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def helper() -> int:\n    return 1\n", "FunctionDef at module level"),
        ("if True:\n    X = 1\n", "If at module level"),
        ("X = sorted([2, 1])\n", "computes ['sorted']"),
        ("F = lambda: 1\n", "computes ['lambda']"),
        ("X: Annotated[int, AfterValidator(check)] = 1\n", "computes ['AfterValidator']"),
        (PROTO + "    def f(self) -> int:\n        return 1\n", "method f has a body"),
        (PROTO + "    @property\n    def f(self) -> int: ...\n", "method f has a body"),
        (PROTO + "    def f(self, x: int = compute()) -> int: ...\n", "computes ['compute']"),
        (PROTO + "    def f(self, *, x: int = len('ab')) -> int: ...\n", "computes ['len']"),
        (PROTO + "    def f(self, x: Annotated[int, BeforeValidator(g)]) -> int: ...\n", "BeforeValidator"),
        (PROTO + "    def f(self) -> Annotated[int, PlainValidator(g)]: ...\n", "PlainValidator"),
        (
            VALUE + "    x: int\n    def double(self) -> int:\n        return 2 * self.x\n",
            "may not hold a FunctionDef",
        ),
        (VALUE + "    x: list[int] = Field(default_factory=lambda: [1])\n", "computes ['lambda']"),
        (VALUE + "    x: Annotated[int, AfterValidator(check)] = 0\n", "computes ['AfterValidator']"),
        (VALUE + "    x: int = int('3')\n", "computes ['int']"),
        (
            "class E(Exception):\n    def __str__(self) -> str:\n        return 'e'\n",
            "may not hold a FunctionDef",
        ),
        ("class Store:\n    pass\n", "not a Protocol, a value type or an exception"),
        ("from pydantic import BaseModel\nclass V(BaseModel, metaclass=M):\n    x: int\n", "class keywords"),
        (
            "from dataclasses import dataclass\nfrom pydantic import BaseModel\n"
            "@dataclass\nclass V(BaseModel):\n    x: int\n",
            "has the decorator dataclass",
        ),
    ],
)
def test_p03_s1_the_implementation_check_catches_code(source: str, expected: str) -> None:
    problems = implementation_problems({"mlops_factory.ports.x": source})
    assert len(problems) == 1 and expected in problems[0], problems


def test_p03_s1_every_public_name_is_a_protocol_value_type_exception_or_constant() -> None:
    modules = [ports_pkg] + [
        importlib.import_module(m.name) for m in pkgutil.iter_modules(ports_pkg.__path__, PACKAGE + ".")
    ]
    assert len(modules) == 13
    seen: dict[str, set[str]] = {"protocol": set(), "value": set(), "exception": set(), "constant": set()}
    problems = []
    for module in modules:
        assert module.__file__ is not None
        found, bad = runtime_problems(module, _imported_names(Path(module.__file__).read_text()))
        problems += bad
        for kind, names in found.items():
            seen[kind] |= names
    assert not problems, "\n".join(problems)
    assert seen["protocol"] == set(ports_pkg.PORTS), seen["protocol"]
    assert len(seen["exception"]) == 14, seen["exception"]
    assert len(seen["value"]) >= 25, seen["value"]


def test_p03_s1_the_runtime_check_catches_a_re_exported_helper() -> None:
    module = types.ModuleType("mlops_factory.ports.x")
    source = "from mlops_factory.canonical import digest_json\nfrom pydantic import Field\nLIMIT = 3\n"
    exec(compile(source, "<ports.x>", "exec"), module.__dict__)
    _seen, problems = runtime_problems(module, _imported_names(source))
    assert len(problems) == 1 and "digest_json" in problems[0], problems
    module.helper = lambda: 1  # a function defined in the module
    _seen, problems = runtime_problems(module, _imported_names(source))
    assert any(p.startswith("mlops_factory.ports.x.helper is") for p in problems), problems


def test_p03_s1_ports_have_their_own_layer_that_imports_only_the_kernel() -> None:
    """layout.LAYERS (P02) places `ports` in a layer of its own that may import the kernel only; the users of
    the ports (application, periphery, and the ML layer where ML adapters live) may import it, the kernel and
    the domain may not (design 19 §2: kernel <- domain <- application -> ports <- adapters)."""
    layer_of = dict(layout.LAYERS)
    may = {layer: frozenset(targets) for layer, targets in layout.LAYER_MAY_IMPORT}
    assert "ports" in layer_of, "layout.LAYERS needs a row for `ports`"
    ports_layer, kernel = layer_of["ports"], layer_of["contracts"]
    assert layer_of["canonical"] == kernel and ports_layer not in (kernel, layer_of["control"])
    assert may[ports_layer] == {kernel, ports_layer}
    for user in ("orchestration", "console", "cases"):  # application, periphery, ML
        assert ports_layer in may[layer_of[user]], user
    for non_user in ("contracts", "control"):  # kernel, domain
        assert ports_layer not in may[layer_of[non_user]], non_user


def test_p03_s1_every_port_operation_takes_a_time_limit() -> None:
    assert len(ports_pkg.PORTS) == 10
    for name in ports_pkg.PORTS:
        port = getattr(ports_pkg, name)
        assert getattr(port, "_is_protocol", False) and getattr(port, "_is_runtime_protocol", False), name
        methods = [m for m, v in vars(port).items() if inspect.isfunction(v) and not m.startswith("_")]
        assert methods, name
        for method in methods:
            params = inspect.signature(getattr(port, method)).parameters
            assert "timeout_s" in params, f"{name}.{method} has no time limit"
            assert params["timeout_s"].kind is inspect.Parameter.KEYWORD_ONLY, f"{name}.{method}"
            assert params["timeout_s"].default is inspect.Parameter.empty, f"{name}.{method}: a default limit"


def _class_fields(path: Path, cls: str) -> set[str]:
    """The annotated fields of a class, read from the source (the module is not imported)."""
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return {s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}


def _module_constant(path: Path, name: str) -> Any:
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == name)
    return ast.literal_eval(node.value)


def test_p03_s1_port_facts_agree_with_the_current_implementation(tmp_path: Path) -> None:
    """The ports restate facts of today's code (they may not import it); these must not drift."""
    # the ledger and the budget
    assert typing.get_args(state_store.JobState) == ledger.JOB_STATES
    assert state_store.TERMINAL_JOB_STATES == ledger.TERMINAL
    assert dict(state_store.JOB_TRANSITIONS) == ledger.JOB_TRANSITIONS
    to_ledger = {"result": "result_json"}
    assert {to_ledger.get(f, f) for f in state_store.JobFields.model_fields} <= ledger.JOB_FIELDS
    # the executor: the request carries the payload Operation.argv reads, the limits are executor.Limits
    limits = {f.name for f in dataclasses.fields(executor.Limits)} - {"poll_seconds"}
    renamed = {"heartbeat_timeout_s": "heartbeat_timeout"}
    assert {renamed.get(f, f) for f in compute.ComputeLimits.model_fields} == limits
    assert {"args", "positional"} <= set(compute.ComputeRequest.model_fields)
    assert "token" not in compute.ComputeRequest.model_fields  # the runner makes the token, as today
    assert set(typing.get_args(compute.ComputeState)) == set(ledger.JOB_STATES) - {"planned"}
    # the tracking adapter: TrialUpdate has the fields of TrialRecord; tags and resource names are today's
    assert set(tracking.TrialUpdate.model_fields) == _class_fields(MLFLOW_ADAPTER, "TrialRecord") - {
        "schema_version"
    }
    assert set(tracking.DatasetRef.model_fields) == _class_fields(MLFLOW_ADAPTER, "DatasetRef")
    assert _module_constant(MLFLOW_ADAPTER, "TAG_TRIAL") == tracking.TRIAL_KEY_TAG
    assert _module_constant(MLFLOW_ADAPTER, "TAG_CANDIDATE") == registry.CANDIDATE_KEY_TAG
    assert set(tracking.RESOURCE_METRICS) == set(
        _module_constant(MLFLOW_ADAPTER, "RESOURCE_METRICS").values()
    )
    # the agent adapter: the request has ClaudeRequest's fields (its timeout is the call's timeout_s)
    assert typing.get_args(agent.AgentErrorClass) == typing.get_args(claude_adapter.ErrorClass)
    # minus the timeout (the call's timeout_s) and the OS boundary's wrapper the dev loop sets (G10: not a
    # field of the agent call; agents.adapter.Boundary carries it)
    claude_fields = {f.name for f in dataclasses.fields(claude_adapter.ClaudeRequest)} - {
        "timeout_seconds",
        "argv_prefix",
        "extra_env",
    }
    assert set(agent.AgentRequest.model_fields) == claude_fields
    # serving: the route and retained releases of router.publish_route, the Blue/Green ports
    assert set(serving.RetainedRelease.model_fields) == set(router.RetainedRelease.model_fields)
    route_doc = set(router.RouteDoc.model_fields) - {"schema_version", "written_at"}
    assert set(serving.Route.model_fields) == route_doc
    assert [int(UPSTREAMS[s].rsplit(":", 1)[1]) for s in ("blue", "green")] == list(ControllerConfig.ports)
    # the digest scheme the kit states (and the fake uses) is the one of objects.py
    src = tmp_path / "src"
    files = {}
    for rel, data in conformance.OBJECT.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(data)
        files[rel] = src / rel
    today = objects.put(tmp_path / "store", files, meta=conformance.OBJECT_META)
    assert today == conformance.object_digest(conformance.OBJECT, conformance.OBJECT_META)
    assert FakeObjectStore().put(files, meta=conformance.OBJECT_META, timeout_s=1.0) == today


# ============================================================================== P03-S2

# the ports whose fakes keep idempotency names (the others are content-addressed, file-state or read-only)
KEYED = ("StateStore", "Orchestrator", "ComputeRunner", "ExperimentTracker", "ModelRegistry", "ServingTarget")
KEYED += ("AgentProvider",)

# what each mutant's failure must say: the promise it breaks, not an incidental error
EXPECTED: dict[tuple[str, str], str] = {
    **{(p, "timeout"): r"(stalled \w+|a call that does not answer in time): returned" for p in SUITES},
    ("ObjectStore", "duplicate"): "put is not addressed by its content",
    ("ObjectStore", "lost_response"): "an applied put cannot be confirmed",
    ("ObjectStore", "corrupt"): "verify of corrupt bytes: returned",
    ("StateStore", "duplicate"): "submit is not idempotent",
    ("StateStore", "lost_response"): "re-sending a submit whose response was lost created a second job",
    ("StateStore", "cancel"): "a planned job was not cancelled at once",
    ("StateStore", "corrupt"): "a tampered audit event was not detected",
    ("Orchestrator", "duplicate"): "started a second run",
    ("Orchestrator", "lost_response"): "re-sending a start whose response was lost started a second run",
    ("Orchestrator", "cancel"): "a late result was accepted",
    ("Orchestrator", "corrupt"): "does not match its digest: returned",
    ("ComputeRunner", "duplicate"): "submit of a started job launched twice",
    ("ComputeRunner", "lost_response"): "poll does not confirm the start",
    ("ComputeRunner", "cancel"): "cancel left it running",
    ("ComputeRunner", "corrupt"): "collect of corrupt outputs: returned",
    ("ExperimentTracker", "duplicate"): "ensure_experiment made a second one",
    ("ExperimentTracker", "lost_response"): "find_runs does not confirm the run",
    ("ModelRegistry", "duplicate"): "ensure_version created a second version",
    ("ModelRegistry", "lost_response"): "a second version was created",
    ("ServingTarget", "duplicate"): "start of a running slot launched twice",
    ("ServingTarget", "lost_response"): "find does not confirm the start",
    ("ServingTarget", "cancel"): "a stopped slot is still ready",
    ("ServingTarget", "corrupt"): "a corrupt candidate started",
    ("DataSource", "duplicate"): "a held copy was downloaded again",
    ("DataSource", "lost_response"): "fetched twice",
    ("DataSource", "corrupt"): "differ from the lock: returned",
    ("SecretProvider", "duplicate"): "asking twice changed the secret",
    ("SecretProvider", "lost_response"): "unexpected NotFound",
    ("AgentProvider", "duplicate"): "the same call_id called the agent twice",
    ("AgentProvider", "lost_response"): "called the agent again",
    ("AgentProvider", "cancel"): r"the cancelled call ended with \[AgentResult\(.*error_class='timeout'",
    ("AgentProvider", "corrupt"): "an answer off the schema was passed on",
    ("StateStore", "volatile_keys"): "submit is not idempotent",
    ("Orchestrator", "volatile_keys"): "started a second run",
    ("ComputeRunner", "volatile_keys"): "submit of a started job launched twice",
    ("ExperimentTracker", "volatile_keys"): "ensure_run created a second run",
    ("ModelRegistry", "volatile_keys"): "ensure_version created a second version",
    ("ServingTarget", "volatile_keys"): "start of a running slot launched twice",
    ("AgentProvider", "volatile_keys"): "the same call_id called the agent twice",
}


def test_p03_s2_every_port_has_a_suite_and_a_fake_covering_every_promise() -> None:
    assert set(SUITES) == set(FAKES) == set(ports_pkg.PORTS)
    for name, suite in SUITES.items():
        assert suite.port == name and tuple(suite.promises) == PROMISES, name
        doc = inspect.getdoc(getattr(ports_pkg, name)) or ""
        for promise, check in suite.promises.items():
            stated = f"`{promise}`: not applicable" in doc
            assert f"`{promise}`" in doc, f"{name}'s docstring does not state its `{promise}` promise"
            if isinstance(check, NotApplicable):
                assert stated and check.reason, f"{name}.{promise}: N/A in the kit but not in the docstring"
            else:
                assert not stated and callable(check), f"{name}.{promise}"
        for promise in ("timeout", "duplicate", "lost_response"):  # re-sending is safe on every port
            assert not isinstance(suite.promises[promise], NotApplicable), f"{name}.{promise}"
    applicable = {
        p: sum(not isinstance(s.promises[p], NotApplicable) for s in SUITES.values()) for p in PROMISES
    }
    assert applicable == {"timeout": 10, "duplicate": 10, "lost_response": 10, "cancel": 5, "corrupt": 7}
    mutants = [
        (p, m) for p, s in SUITES.items() for m, c in s.promises.items() if not isinstance(c, NotApplicable)
    ]
    assert set(EXPECTED) == {*mutants, *((p, "volatile_keys") for p in KEYED)}


def _applicable() -> list[tuple[str, str]]:
    return [
        (port, promise)
        for port, suite in SUITES.items()
        for promise, check in suite.promises.items()
        if not isinstance(check, NotApplicable)
    ]


def _check(port: str, promise: str) -> Callable[[Any, Path], None]:
    if promise == "basics":
        return SUITES[port].basics
    check = SUITES[port].promises["duplicate" if promise == "volatile_keys" else promise]
    assert not isinstance(check, NotApplicable)
    return check


@pytest.mark.parametrize(
    ("port", "promise"),
    [*_applicable(), *[(p, "basics") for p in SUITES]],
    ids=lambda v: str(v),
)
def test_p03_s2_the_fake_passes_its_conformance_check(port: str, promise: str, tmp_path: Path) -> None:
    run_check(_check(port, promise), FAKES[port](), tmp_path)


@pytest.mark.parametrize(
    ("port", "mutation"),
    [*_applicable(), *[(p, "volatile_keys") for p in KEYED]],
    ids=lambda v: str(v),
)
def test_p03_s2_a_fake_broken_in_one_promise_fails_its_check(
    port: str, mutation: str, tmp_path: Path
) -> None:
    """Each mutation fails the check of the promise it breaks, with that promise's message; `volatile_keys`
    (idempotency names kept in memory only) fails the duplicate check, which re-sends across a restart."""
    broken = FAKES[port](broken=mutation)
    with pytest.raises(AssertionError, match=EXPECTED[(port, mutation)]):
        run_check(_check(port, mutation), broken, tmp_path)


def test_p03_s2_the_timeout_bound_is_tight() -> None:
    assert pytest.approx(0.5) == conformance.TIMEOUT_BOUND_S
    assert conformance.TIMEOUT_BOUND_S < 1.0 and conformance.SHORT_S * 10 <= conformance.TIMEOUT_BOUND_S
    slow = re.compile("timed out after")

    def blocks() -> None:
        import time

        time.sleep(conformance.TIMEOUT_BOUND_S + 0.1)
        raise ports_pkg.PortTimeout("late")

    with pytest.raises(AssertionError, match=slow):
        conformance.times_out(blocks, "a call that blocks past the bound")


def test_p03_s2_run_suite_reports_failures_and_missing_capabilities(tmp_path: Path) -> None:
    for port, suite in SUITES.items():
        report = run_suite(suite, FAKES[port], tmp_path / port)
        assert (report.failures, report.unsupported) == ([], []), port
    report = run_suite(SUITES["DataSource"], lambda: FAKES["DataSource"](broken="corrupt"), tmp_path / "b")
    assert [f.split(":")[0] for f in report.failures] == ["DataSource.corrupt"], report
    # an adapter like today's claude_adapter (no replay, no cancel by id) is reported, not passed
    today = run_suite(SUITES["AgentProvider"], FakeAgentProviderToday, tmp_path / "today")
    assert today.failures == [], today.failures
    assert [u.split(":")[0] for u in today.unsupported] == [
        "AgentProvider.duplicate",
        "AgentProvider.lost_response",
        "AgentProvider.cancel",
    ]
