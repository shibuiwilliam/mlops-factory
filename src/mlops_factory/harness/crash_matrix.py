"""Crash matrix and recovery evidence (Q01, docs/dev/adr/0061-crash-matrix.md).

    m = crash_matrix(root)                  # every crash point of the code -> the tests that kill there
    m.gaps                                  # crash points without such a test (and unresolved points)
    scenarios = catalog_matrix(root)        # X01-X22 -> collected, non-skipped test node ids (or pending)
    run = run_scenarios(root, ["X01"])      # runs the mapped tests, writes recovery evidence per scenario

**Crash points** are found statically in `src/mlops_factory` (the module that defines the mechanism,
`control.crash`, is the mechanism, not a point):

- a call of `control.crash.crash_point(<name>)` whose argument is a string literal, a module constant
  (also imported from another module), or a parameter of the enclosing function that a call in the same
  module passes a constant for (`crash_mid=CRASH_MID_CHUNK`);
- a read of a `FACTORY_CRASH_AT*` environment variable compared with a string literal (the child-side
  point `FACTORY_CRASH_AT_CHILD=after_result` of the W04 test processes).

A name in a docstring or a comment is not code and never counts. A `crash_point(...)` call whose name
cannot be resolved is reported as unresolved (a gap), never skipped.

**Recovery tests** are found statically in `tests/**/test_*.py`. A test kills the process at a point
when the point's name reaches a `FACTORY_CRASH_AT*` environment setting of a process the test starts:
the setting is in the test itself (`env["FACTORY_CRASH_AT"] = ...`, a dict literal, `setenv`), or the
test calls a helper, method or fixture of its module that sets the variable from one of its parameters
(followed through helpers), and the test passes the name - a literal, a constant (also imported from
the code), a `parametrize` value (a `pytest.param` marked skip/xfail does not count) or a local name
bound to one. It counts as a recovery test only if, after that point in the test, another non-trivial
call (a restart, a reconcile, a state read) and an `assert` at or after it follow (a setting in the test
itself needs two later calls: the crashing run and the restart). Tests that are skipped statically
(`skip`/`skipif`/`xfail` marks, `pytestmark`, the explicit-only markers of
`EXPLICIT_ONLY_MARKERS`, or `pytest.skip`/`xfail`/`importorskip` calls in the body) do not count.
Tests that only replace `crash_point` in their own process (`monkeypatch.setattr(..., "crash_point",
...)`) are listed as `simulated` and do not count either: they do not kill a process. These rules are a
static reading: they cannot prove that an assertion checks the recovered state;
the run (below) records what the tests did.

**Catalog** (`tests/scenarios/catalog.yaml`): every entry of a mapped scenario must name an existing
test file/function, not be skipped statically and be collected by pytest (`--collect-only`). A scenario
without tests is `pending` with its owner task (a problem once that task is `done`); one with
`remaining` tasks is `partial`. Neither is ever reported as passed.

**Runner**: `run_scenarios` runs the selected scenarios' tests in one pytest process (`-n workers`) with
this module as a plugin (`-p mlops_factory.harness.crash_matrix --crash-matrix-report=PATH`), and writes
one content-addressed JSON document per scenario (`recovery-<id>-<sha256 prefix>.json`, canonical JSON)
and one for the run under `<evidence root>/.factory/evidence/Q01/`: status, per-test outcome and duration,
the recovery times a test recorded with `record_property` (numeric properties named `*_s` that mention
recover/reconcile/rollback), and the command that reproduces it. A scenario is `passed` only if every
entry matched at least one test and every matched test passed; skipped/xfailed/xpassed tests make it
`incomplete`, an unmatched entry `missing`. Every document states the delivery semantics: at-least-once
on a single host, converged into one logical result by idempotency keys and reconciliation
(`exactly_once: false`); a passed scenario is evidence for this local setup only.

Output holds ids, counts, durations and digests; never test output, inputs or labels (the pytest output
tail goes to a log file next to the evidence).
"""

from __future__ import annotations

import ast
import builtins
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from mlops_factory.canonical import canonical_bytes, digest_bytes
from mlops_factory.contracts.tasks import EXPLICIT_ONLY_MARKERS

CRASH_MODULE = "mlops_factory.control.crash"
CRASH_FUNC = "crash_point"
PRIMARY_ENV = "FACTORY_CRASH_AT"
CRASH_ENVS = ("FACTORY_CRASH_AT", "FACTORY_CRASH_AT_CHILD")
EXPLICIT_ONLY = EXPLICIT_ONLY_MARKERS
SKIP_MARKS = ("skip", "skipif", "xfail")
RUNTIME_SKIPS = ("skip", "xfail", "importorskip")
EVIDENCE_TASK = "Q01"
SCENARIO_SCHEMA = "factory.recovery_evidence/v1"
RUN_SCHEMA = "factory.recovery_run/v1"
MATRIX_SCHEMA = "factory.crash_matrix/v1"
CATALOG = "tests/scenarios/catalog.yaml"
PACKAGE_DIR = "src/mlops_factory"
TESTS_DIR = "tests"
REPORT_OPTION = "--crash-matrix-report"
DELIVERY: dict[str, Any] = {
    "guarantee": "at-least-once",
    "convergence": "idempotency keys and reconciliation into one logical result",
    "scope": "single host (local test processes)",
    "exactly_once": False,
    "note": "a passed scenario is evidence for this local setup, not a distributed-systems guarantee",
}
# value methods of a crashed process's result (str/bytes/dict): not a restart or a state read
_TRIVIAL_METHODS = frozenset(
    {
        "decode",
        "encode",
        "strip",
        "rstrip",
        "lstrip",
        "splitlines",
        "split",
        "startswith",
        "endswith",
        "lower",
        "upper",
        "format",
        "join",
        "replace",
        "items",
        "keys",
        "values",
        "get",
    }
)
_BUILTINS = frozenset(dir(builtins))
_RECOVERY_WORDS = ("recover", "reconcile", "rollback")


# ----------------------------------------------------------------------------- AST helpers


@dataclass
class _Module:
    rel: str
    name: str
    tree: ast.Module
    consts: dict[str, str]
    imports: dict[str, tuple[str, str | None]]
    text: str
    _parents: dict[int, ast.AST] | None = None

    @property
    def parents(self) -> dict[int, ast.AST]:
        if self._parents is None:
            self._parents = {id(c): n for n in ast.walk(self.tree) for c in ast.iter_child_nodes(n)}
        return self._parents

    @property
    def mentions_crash(self) -> bool:
        """Cheap pre-filter: code that calls `crash_point` or reads/sets a `FACTORY_CRASH_AT*` variable
        names it (or `CRASH_ENV`), so a module without the word `crash` has neither."""
        return "crash" in self.text.lower()


def _package_of(name: str, is_init: bool) -> str:
    return name if is_init else name.rpartition(".")[0]


def _parse(path: Path, root: Path, name: str) -> _Module:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(path))
    consts: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
            if isinstance(stmt.value.value, str):
                for t in stmt.targets:
                    if isinstance(t, ast.Name):
                        consts[t.id] = stmt.value.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            consts[stmt.target.id] = stmt.value.value
    imports: dict[str, tuple[str, str | None]] = {}
    package = _package_of(name, path.name == "__init__.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    imports[a.asname] = (a.name, None)
                else:
                    top = a.name.split(".")[0]
                    imports[top] = (top, None)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join([*parts, *([base] if base else [])])
            for a in node.names:
                imports[a.asname or a.name] = (base, a.name)
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    return _Module(rel=rel, name=name, tree=tree, consts=consts, imports=imports, text=text)


class _Resolver:
    """Resolves expressions to the strings they can stand for (literals and module constants)."""

    def __init__(self, modules: Mapping[str, _Module]) -> None:
        self.consts = {n: m.consts for n, m in modules.items()}
        self.imports = {n: m.imports for n, m in modules.items()}

    def _attr(self, module: str, name: str, depth: int = 0) -> frozenset[str]:
        consts = self.consts.get(module, {})
        if name in consts:
            return frozenset({consts[name]})
        imp = self.imports.get(module, {}).get(name)
        if imp is not None and imp[1] is not None and depth < 4:
            return self._attr(imp[0], imp[1], depth + 1)
        return frozenset()

    def module_ref(self, mod: _Module, expr: ast.expr) -> str | None:
        """The dotted module an expression names (`acceptance`, `controller_module`, `a.b.c`)."""
        if isinstance(expr, ast.Name):
            imp = mod.imports.get(expr.id)
            if imp is None:
                return None
            base, attr = imp
            if attr is None:
                return base
            dotted = f"{base}.{attr}" if base else attr
            return dotted if dotted in self.consts else None
        if isinstance(expr, ast.Attribute):
            base_mod = self.module_ref(mod, expr.value)
            if base_mod is None:
                return None
            return f"{base_mod}.{expr.attr}"
        return None

    def strings(
        self, mod: _Module, expr: ast.expr | None, bindings: Mapping[str, frozenset[str]] | None = None
    ) -> frozenset[str]:
        if expr is None:
            return frozenset()
        if isinstance(expr, ast.Constant):
            return frozenset({expr.value}) if isinstance(expr.value, str) else frozenset()
        if isinstance(expr, ast.Name):
            if bindings is not None and expr.id in bindings:
                return bindings[expr.id]
            if expr.id in mod.consts:
                return frozenset({mod.consts[expr.id]})
            imp = mod.imports.get(expr.id)
            if imp is not None and imp[1] is not None:
                return self._attr(imp[0], imp[1])
            return frozenset()
        if isinstance(expr, ast.Attribute):
            base = self.module_ref(mod, expr.value)
            return self._attr(base, expr.attr) if base else frozenset()
        return frozenset()


def _enclosing_function(mod: _Module, node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    cur = mod.parents.get(id(node))
    while cur is not None:
        if isinstance(cur, ast.FunctionDef | ast.AsyncFunctionDef):
            return cur
        cur = mod.parents.get(id(cur))
    return None


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    a = fn.args
    return [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]


def _positional(fn: ast.FunctionDef | ast.AsyncFunctionDef, *, method: bool) -> list[str]:
    names = [p.arg for p in (*fn.args.posonlyargs, *fn.args.args)]
    static = any(_mark_name(d) == "staticmethod" for d in fn.decorator_list)
    return names[1:] if method and not static and names else names


def _mark_name(expr: ast.expr) -> str:
    """The last name of a decorator or mark expression (`pytest.mark.skipif(...)` -> `skipif`)."""
    if isinstance(expr, ast.Call):
        expr = expr.func
    if isinstance(expr, ast.Attribute):
        return expr.attr
    if isinstance(expr, ast.Name):
        return expr.id
    return ""


def _is_mark(expr: ast.expr) -> bool:
    """`pytest.mark.<x>` or `mark.<x>` (called or not)."""
    if isinstance(expr, ast.Call):
        expr = expr.func
    return (
        isinstance(expr, ast.Attribute)
        and isinstance(expr.value, ast.Attribute | ast.Name)
        and (expr.value.attr if isinstance(expr.value, ast.Attribute) else expr.value.id) == "mark"
    )


def _docstring_ids(tree: ast.AST) -> set[int]:
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            first = body[0].value if body and isinstance(body[0], ast.Expr) else None
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                out.add(id(first))
    return out


# ----------------------------------------------------------------------------- crash points (code)


@dataclass(frozen=True)
class CrashSite:
    file: str
    line: int
    function: str


@dataclass(frozen=True)
class CrashPoint:
    name: str
    env: str
    sites: tuple[CrashSite, ...]

    @property
    def key(self) -> str:
        return self.name if self.env == PRIMARY_ENV else f"{self.env}={self.name}"


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    detail: str


def _module_files(root: Path, package_dir: str) -> dict[str, Path]:
    base = (root / package_dir).resolve()
    src = base.parent
    out: dict[str, Path] = {}
    for path in sorted(base.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(src).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out[".".join(parts)] = path
    return out


def _load_package(root: Path, package_dir: str) -> dict[str, _Module]:
    return {name: _parse(path, root, name) for name, path in _module_files(root, package_dir).items()}


def _is_crash_call(res: _Resolver, mod: _Module, call: ast.Call) -> bool:
    f = call.func
    if isinstance(f, ast.Name):
        return mod.imports.get(f.id) == (CRASH_MODULE, CRASH_FUNC)
    if isinstance(f, ast.Attribute) and f.attr == CRASH_FUNC:
        return res.module_ref(mod, f.value) == CRASH_MODULE
    return False


def _param_values(
    res: _Resolver, mod: _Module, fn: ast.FunctionDef | ast.AsyncFunctionDef, param: str
) -> set[str]:
    """Constants passed for `param` of `fn` by calls in the same module (keyword, or positional to `fn`)."""
    out: set[str] = set()
    positional = _positional(fn, method=False)
    for node in ast.walk(mod.tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg == param:
                out |= res.strings(mod, kw.value)
        callee = node.func.id if isinstance(node.func, ast.Name) else None
        if callee == fn.name and param in positional:
            i = positional.index(param)
            if i < len(node.args) and not any(isinstance(a, ast.Starred) for a in node.args[: i + 1]):
                out |= res.strings(mod, node.args[i])
    return out


def _env_read(res: _Resolver, mod: _Module, node: ast.AST) -> str | None:
    """The `FACTORY_CRASH_AT*` variable an expression reads (`os.environ.get(X)`, `os.getenv(X)`,
    `os.environ[X]`), or None."""
    key: ast.expr | None = None
    if isinstance(node, ast.Call):
        f = node.func
        is_get = isinstance(f, ast.Attribute) and f.attr == "get" and _is_environ(f.value)
        is_getenv = (isinstance(f, ast.Attribute) and f.attr == "getenv") or (
            isinstance(f, ast.Name) and f.id == "getenv"
        )
        if is_get or is_getenv:
            key = node.args[0] if node.args else None
    elif isinstance(node, ast.Subscript) and _is_environ(node.value):
        key = node.slice
    if key is None:
        return None
    hit = [v for v in res.strings(mod, key) if v in CRASH_ENVS]
    return hit[0] if hit else None


def _is_environ(expr: ast.expr) -> bool:
    return (isinstance(expr, ast.Attribute) and expr.attr == "environ") or (
        isinstance(expr, ast.Name) and expr.id == "environ"
    )


def _compared(res: _Resolver, mod: _Module, scope: ast.AST, target: ast.AST | str) -> set[str]:
    """String constants compared (`==`, `in`) with `target` (a node, or a local name) inside `scope`."""
    out: set[str] = set()
    for node in ast.walk(scope):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        hit = any(
            (s is target) or (isinstance(target, str) and isinstance(s, ast.Name) and s.id == target)
            for s in sides
        )
        if not hit or not all(isinstance(op, ast.Eq | ast.In) for op in node.ops):
            continue
        for s in sides:
            if isinstance(s, ast.Tuple | ast.List | ast.Set):
                for e in s.elts:
                    out |= res.strings(mod, e)
            elif s is not target and not (
                isinstance(target, str) and isinstance(s, ast.Name) and s.id == target
            ):
                out |= res.strings(mod, s)
    return out


def scan_crash_points(
    root: Path, package_dir: str = PACKAGE_DIR, *, package: Mapping[str, _Module] | None = None
) -> tuple[list[CrashPoint], list[Finding]]:
    """Every crash point of the code (see the module docstring) and the calls that could not be resolved."""
    modules = dict(package) if package is not None else _load_package(root, package_dir)
    res = _Resolver(modules)
    sites: dict[tuple[str, str], list[CrashSite]] = {}
    findings: list[Finding] = []

    def add(env: str, name: str, mod: _Module, node: ast.AST) -> None:
        fn = _enclosing_function(mod, node)
        site = CrashSite(mod.rel, getattr(node, "lineno", 0), fn.name if fn else "<module>")
        sites.setdefault((env, name), []).append(site)

    for mod in modules.values():
        if mod.name == CRASH_MODULE or not mod.mentions_crash:
            continue
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Call) and _is_crash_call(res, mod, node):
                arg = node.args[0] if node.args else None
                names = set(res.strings(mod, arg))
                if not names and isinstance(arg, ast.Name):
                    fn = _enclosing_function(mod, node)
                    if fn is not None and arg.id in _params(fn):
                        names = _param_values(res, mod, fn, arg.id)
                if not names:
                    findings.append(Finding(mod.rel, node.lineno, "crash_point argument not resolvable"))
                for n in sorted(names):
                    add(PRIMARY_ENV, n, mod, node)
                continue
            env = _env_read(res, mod, node)
            if env is None:
                continue
            parent = mod.parents.get(id(node))
            names = set()
            if isinstance(parent, ast.Compare):
                names = _compared(res, mod, parent, node)
            elif isinstance(parent, ast.Assign | ast.NamedExpr | ast.AnnAssign):
                targets = parent.targets if isinstance(parent, ast.Assign) else [parent.target]
                scope: ast.AST = _enclosing_function(mod, node) or mod.tree
                for t in targets:
                    if isinstance(t, ast.Name):
                        names |= _compared(res, mod, scope, t.id)
            if not names:
                findings.append(
                    Finding(
                        mod.rel, getattr(node, "lineno", 0), f"{env} read without a resolvable point name"
                    )
                )
            for n in sorted(names):
                add(env, n, mod, node)
    points = [
        CrashPoint(name=n, env=e, sites=tuple(sorted(set(s), key=lambda x: (x.file, x.line))))
        for (e, n), s in sorted(sites.items())
    ]
    return points, findings


# ----------------------------------------------------------------------------- recovery tests


@dataclass(frozen=True)
class Injection:
    """A test that starts a process with `env=<name>` (statically)."""

    nodeid: str
    env: str
    name: str
    line: int
    recovery_checked: bool
    skip: str | None

    @property
    def key(self) -> str:
        return self.name if self.env == PRIMARY_ENV else f"{self.env}={self.name}"

    @property
    def counts(self) -> bool:
        return self.recovery_checked and self.skip is None


@dataclass
class _Func:
    node: ast.FunctionDef | ast.AsyncFunctionDef
    cls: str | None
    nested: bool
    fixture: bool
    inj_consts: set[tuple[str, str]] = field(default_factory=set)
    inj_params: dict[str, set[str]] = field(default_factory=dict)
    signature: list[str] = field(default_factory=list)


@dataclass
class TestsScan:
    injections: list[Injection]
    simulated: dict[str, set[str]]  # point key -> node ids that replace crash_point in-process
    findings: list[Finding]


def _setters(res: _Resolver, mod: _Module, scope: ast.AST) -> list[tuple[str, ast.expr, int]]:
    """(env, value expression, line) of every `FACTORY_CRASH_AT*` setting inside `scope`."""
    out: list[tuple[str, ast.expr, int]] = []

    def env_of(expr: ast.expr | None) -> str | None:
        hit = [v for v in res.strings(mod, expr) if v in CRASH_ENVS] if expr is not None else []
        return hit[0] if hit else None

    for node in ast.walk(scope):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values, strict=True):
                if (e := env_of(k)) is not None:
                    out.append((e, v, node.lineno))
        elif isinstance(node, ast.Assign | ast.AugAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Subscript) and (e := env_of(t.slice)) is not None:
                    out.append((e, node.value, node.lineno))
        elif isinstance(node, ast.Call):
            f = node.func
            if (
                isinstance(f, ast.Attribute)
                and f.attr in ("setenv", "putenv", "setdefault")
                and len(node.args) >= 2
                and (e := env_of(node.args[0])) is not None
            ):
                out.append((e, node.args[1], node.lineno))
            for kw in node.keywords:
                if kw.arg in CRASH_ENVS:
                    out.append((kw.arg, kw.value, node.lineno))
    return out


def _functions(mod: _Module) -> list[_Func]:
    out: list[_Func] = []

    def visit(node: ast.AST, cls: str | None, nested: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, child.name, nested)
            elif isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                fixture = any(_mark_name(d) == "fixture" for d in child.decorator_list)
                f = _Func(child, cls if not nested else None, nested, fixture)
                f.signature = _positional(child, method=cls is not None and not nested)
                out.append(f)
                visit(child, None, True)
            else:
                visit(child, cls, nested)

    visit(mod.tree, None, False)
    return out


def _names_in(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Parameters of `fn` and of the functions nested in it."""
    out = set(_params(fn))
    for node in ast.walk(fn):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node is not fn:
            out |= set(_params(node))
    return out


def _callees(c: ast.Call, by_name: Mapping[str, list[_Func]], fixtures: Mapping[str, _Func]) -> list[_Func]:
    f = c.func
    if isinstance(f, ast.Name):
        hits = [x for x in by_name.get(f.id, []) if x.cls is None]
        if f.id in fixtures and fixtures[f.id] not in hits:
            hits.append(fixtures[f.id])
        return hits
    if isinstance(f, ast.Attribute):
        return [x for x in by_name.get(f.attr, []) if x.cls is not None or x.nested]
    return []


def _arg_for(c: ast.Call, g: _Func, param: str) -> ast.expr | None:
    for kw in c.keywords:
        if kw.arg == param:
            return kw.value
    if param in g.signature:
        i = g.signature.index(param)
        if i < len(c.args) and not any(isinstance(a, ast.Starred) for a in c.args[: i + 1]):
            return c.args[i]
    return None


def _analyse_helpers(res: _Resolver, mod: _Module, funcs: list[_Func]) -> None:
    """Which helpers set a crash variable, from a constant or from one of their parameters (fixpoint)."""
    by_name: dict[str, list[_Func]] = {}
    for f in funcs:
        by_name.setdefault(f.node.name, []).append(f)
    fixtures = {f.node.name: f for f in funcs if f.fixture}
    for f in funcs:
        names = _names_in(f.node)
        for env, value, _line in _setters(res, mod, f.node):
            vals = res.strings(mod, value)
            if vals:
                f.inj_consts |= {(env, v) for v in vals}
            elif isinstance(value, ast.Name) and value.id in names:
                f.inj_params.setdefault(value.id, set()).add(env)
        if f.fixture:  # a fixture that returns a starter: calls through it map to the starter's signature
            for node in ast.walk(f.node):
                if (
                    isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
                    and node is not f.node
                    and any(p in f.inj_params for p in _params(node))
                ):
                    f.signature = _positional(node, method=False)
                    break
    changed = True
    while changed:
        changed = False
        for f in funcs:
            names = _names_in(f.node)
            for c in (n for n in ast.walk(f.node) if isinstance(n, ast.Call)):
                for g in _callees(c, by_name, fixtures):
                    if g is f:
                        continue
                    if not g.inj_consts <= f.inj_consts:
                        f.inj_consts |= g.inj_consts
                        changed = True
                    for p, envs in g.inj_params.items():
                        arg = _arg_for(c, g, p)
                        if arg is None:
                            continue
                        if isinstance(arg, ast.Name) and arg.id in names:
                            have = f.inj_params.setdefault(arg.id, set())
                            if not envs <= have:
                                have |= envs
                                changed = True
                        else:
                            new = {(e, v) for e in envs for v in res.strings(mod, arg)}
                            if not new <= f.inj_consts:
                                f.inj_consts |= new
                                changed = True


def _parametrize(res: _Resolver, mod: _Module, decorators: Sequence[ast.expr]) -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {}
    for d in decorators:
        if not (isinstance(d, ast.Call) and _mark_name(d) == "parametrize" and len(d.args) >= 2):
            continue
        first = d.args[0]
        if isinstance(first, ast.List | ast.Tuple):
            argnames = [s for e in first.elts for s in res.strings(mod, e)]
        else:
            argnames = [n.strip() for s in res.strings(mod, first) for n in s.split(",") if n.strip()]
        values = d.args[1]
        if not isinstance(values, ast.List | ast.Tuple):
            continue
        for v in values.elts:
            if isinstance(v, ast.Call) and _mark_name(v) == "param":
                marks = [kw.value for kw in v.keywords if kw.arg == "marks"]
                flat = [m for x in marks for m in (x.elts if isinstance(x, ast.List | ast.Tuple) else [x])]
                if any(_mark_name(m) in SKIP_MARKS or _mark_name(m) in EXPLICIT_ONLY for m in flat):
                    continue  # a skipped variant checks nothing
                items: list[ast.expr] = list(v.args)
            elif len(argnames) > 1 and isinstance(v, ast.Tuple | ast.List):
                items = list(v.elts)
            else:
                items = [v]
            for name, item in zip(argnames, items, strict=False):
                out.setdefault(name, set()).update(res.strings(mod, item))
    return {k: frozenset(v) for k, v in out.items()}


def _bindings(
    res: _Resolver, mod: _Module, fn: ast.FunctionDef | ast.AsyncFunctionDef
) -> dict[str, frozenset[str]]:
    out: dict[str, set[str]] = {k: set(v) for k, v in _parametrize(res, mod, fn.decorator_list).items()}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            vals = res.strings(mod, node.value)
            if vals:
                out.setdefault(node.targets[0].id, set()).update(vals)
        elif (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.List | ast.Tuple | ast.Set)
        ):
            for e in node.iter.elts:
                out.setdefault(node.target.id, set()).update(res.strings(mod, e))
    return {k: frozenset(v) for k, v in out.items()}


def _marks(exprs: Iterable[ast.expr]) -> list[str]:
    out = []
    for e in exprs:
        for m in e.elts if isinstance(e, ast.List | ast.Tuple) else [e]:
            if _is_mark(m):
                out.append(_mark_name(m))
    return out


def _module_marks(mod: _Module) -> list[str]:
    out: list[str] = []
    for stmt in mod.tree.body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets
        ):
            out += _marks([stmt.value])
    return out


def _skip_reason(
    mod: _Module, fn: ast.FunctionDef | ast.AsyncFunctionDef, cls: ast.ClassDef | None
) -> str | None:
    """Why a test does not run in the default selection (static), or None."""
    marks = _module_marks(mod) + _marks(fn.decorator_list) + (_marks(cls.decorator_list) if cls else [])
    for m in marks:
        if m in SKIP_MARKS:
            return f"marked {m}"
        if m in EXPLICIT_ONLY:
            return f"explicit-only marker {m} (runs only with -m)"
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in RUNTIME_SKIPS
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pytest"
        ):
            return f"may skip at run time (pytest.{node.func.attr} at line {node.lineno})"
    return None


def _nontrivial(c: ast.Call) -> bool:
    f = c.func
    if isinstance(f, ast.Name):
        return f.id not in _BUILTINS
    if isinstance(f, ast.Attribute):
        return f.attr not in _TRIVIAL_METHODS
    return True


def _recovery_checked(fn: ast.FunctionDef | ast.AsyncFunctionDef, after: int, calls_needed: int) -> bool:
    """After line `after`: at least `calls_needed` non-trivial calls, and an assert at or after the last."""
    calls = sorted(
        n.lineno for n in ast.walk(fn) if isinstance(n, ast.Call) and n.lineno > after and _nontrivial(n)
    )
    if len(calls) < calls_needed:
        return False
    need = calls[calls_needed - 1]
    return any(
        isinstance(n, ast.Assert) and n.lineno > after and (n.end_lineno or n.lineno) >= need
        for n in ast.walk(fn)
    )


def _tests(mod: _Module) -> Iterator[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]]:
    for stmt in mod.tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef) and stmt.name.startswith("test"):
            yield f"{mod.rel}::{stmt.name}", stmt, None
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef) and item.name.startswith("test"):
                    yield f"{mod.rel}::{stmt.name}::{item.name}", item, stmt


def _is_simulated(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(fn):
        if (
            isinstance(node, ast.Call)
            and _mark_name(node) == "setattr"
            and any(isinstance(a, ast.Constant) and a.value == CRASH_FUNC for a in node.args)
        ):
            return True
    return False


def scan_tests(
    root: Path,
    points: Sequence[CrashPoint],
    *,
    tests_dir: str = TESTS_DIR,
    package_dir: str = PACKAGE_DIR,
    package: Mapping[str, _Module] | None = None,
) -> TestsScan:
    """The process-kill injections of every test module (see the module docstring)."""
    modules = dict(package) if package is not None else _load_package(root, package_dir)
    known = {p.key for p in points}
    injections: list[Injection] = []
    simulated: dict[str, set[str]] = {}
    findings: list[Finding] = []
    for path in sorted((root / tests_dir).rglob("test_*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            mod = _parse(path, root, "")
        except SyntaxError as exc:
            findings.append(Finding(path.as_posix(), exc.lineno or 0, "syntax error"))
            continue
        if not mod.mentions_crash:
            continue
        res = _Resolver({**modules, "": mod})
        funcs = _functions(mod)
        _analyse_helpers(res, mod, funcs)
        by_name: dict[str, list[_Func]] = {}
        for f in funcs:
            by_name.setdefault(f.node.name, []).append(f)
        fixtures = {f.node.name: f for f in funcs if f.fixture}
        docs = _docstring_ids(mod.tree)
        for nodeid, fn, cls in _tests(mod):
            skip = _skip_reason(mod, fn, cls)
            bind = _bindings(res, mod, fn)
            found: set[tuple[str, str, int, int]] = set()  # env, name, line, calls needed
            for env, value, line in _setters(res, mod, fn):
                for v in res.strings(mod, value, bind):
                    found.add((env, v, line, 2))
            for c in (n for n in ast.walk(fn) if isinstance(n, ast.Call)):
                for g in _callees(c, by_name, fixtures):
                    end = c.end_lineno or c.lineno
                    for env, v in g.inj_consts:
                        found.add((env, v, end, 1))
                    for p, envs in g.inj_params.items():
                        for v in res.strings(mod, _arg_for(c, g, p), bind):
                            for env in envs:
                                found.add((env, v, end, 1))
            for p in _params(fn):  # fixtures the test requests that crash a process themselves
                if p in fixtures:
                    for env, v in fixtures[p].inj_consts:
                        found.add((env, v, fn.lineno, 1))
            best: dict[tuple[str, str], Injection] = {}
            for env, v, line, need in sorted(found):
                inj = Injection(nodeid, env, v, line, _recovery_checked(fn, line, need), skip)
                prev = best.get((env, v))
                if prev is None or (inj.recovery_checked and not prev.recovery_checked):
                    best[(env, v)] = inj
            injections += best.values()
            if _is_simulated(fn):
                for node in ast.walk(fn):
                    if id(node) in docs or not isinstance(node, ast.Constant | ast.Name | ast.Attribute):
                        continue
                    for v in res.strings(mod, node, bind):
                        if v in known:
                            simulated.setdefault(v, set()).add(nodeid)
    return TestsScan(injections=injections, simulated=simulated, findings=findings)


# ----------------------------------------------------------------------------- collection


def collect_node_ids(
    root: Path,
    targets: Sequence[str],
    *,
    markexpr: str | None = None,
    strict: bool = True,
    timeout_s: float = 600.0,
) -> set[str]:
    """Node ids pytest collects for `targets` (a `--collect-only` child process in `root`). With
    `strict`, a collection error raises; otherwise the ids that were collected are returned."""
    from mlops_factory.harness.tasks import child_env

    if not targets:
        return set()
    argv = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    argv += [*(["-m", markexpr] if markexpr else []), *sorted(set(targets))]
    proc = subprocess.run(argv, cwd=root, env=child_env(), capture_output=True, text=True, timeout=timeout_s)
    ids = {line.strip() for line in proc.stdout.splitlines() if "::" in line and not line.startswith(" ")}
    if strict and proc.returncode not in (0, 5):
        raise RuntimeError(f"pytest --collect-only exited {proc.returncode}: {proc.stdout[-1500:]}")
    return ids


def matches(entry: str, nodeid: str) -> bool:
    """A catalog entry (file, file::test, file::Class::test) covers a collected node id."""
    return nodeid == entry or nodeid.startswith(entry + "::") or nodeid.startswith(entry + "[")


# ----------------------------------------------------------------------------- the matrix


@dataclass
class PointCoverage:
    point: CrashPoint
    recovery_tests: list[str]
    weak_tests: list[tuple[str, str]]
    simulated_tests: list[str]


@dataclass
class CrashMatrix:
    points: list[PointCoverage]
    unresolved: list[Finding]
    unknown: list[Injection]  # tests that set a crash variable to a name no code defines

    @property
    def gaps(self) -> list[str]:
        out = [pc.point.key for pc in self.points if not pc.recovery_tests]
        out += [f"unresolved {f.file}:{f.line} ({f.detail})" for f in self.unresolved]
        return out

    def coverage(self, key: str) -> PointCoverage | None:
        return next((pc for pc in self.points if pc.point.key == key), None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MATRIX_SCHEMA,
            "points": [
                {
                    "point": pc.point.key,
                    "env": pc.point.env,
                    "name": pc.point.name,
                    "sites": [f"{s.file}:{s.line} ({s.function})" for s in pc.point.sites],
                    "recovery_tests": pc.recovery_tests,
                    "not_counted": [{"test": t, "why": why} for t, why in pc.weak_tests],
                    "simulated_in_process": pc.simulated_tests,
                }
                for pc in self.points
            ],
            "gaps": self.gaps,
            "unresolved": [f"{f.file}:{f.line} {f.detail}" for f in self.unresolved],
            "unknown_injections": sorted({f"{i.nodeid} sets {i.key}" for i in self.unknown}),
        }


def crash_matrix(
    root: Path,
    *,
    package_dir: str = PACKAGE_DIR,
    tests_dir: str = TESTS_DIR,
    collected: set[str] | None = None,
) -> CrashMatrix:
    """Crash points of the code mapped to the tests that kill a process there and check the restart.

    With `collected` (node ids from `collect_node_ids`), a recovery test pytest does not collect does
    not count."""
    package = _load_package(root, package_dir)
    points, unresolved = scan_crash_points(root, package_dir, package=package)
    scan = scan_tests(root, points, tests_dir=tests_dir, package=package)
    by_key: dict[str, list[Injection]] = {}
    for inj in scan.injections:
        by_key.setdefault(inj.key, []).append(inj)
    out = []
    for p in points:
        good, weak = [], []
        for inj in sorted(by_key.get(p.key, []), key=lambda i: i.nodeid):
            why = inj.skip or (None if inj.recovery_checked else "no restart and assertion after the crash")
            if why is None and collected is not None and not any(matches(inj.nodeid, n) for n in collected):
                why = "not collected by pytest"
            if why is None:
                good.append(inj.nodeid)
            else:
                weak.append((inj.nodeid, why))
        out.append(PointCoverage(p, sorted(set(good)), weak, sorted(scan.simulated.get(p.key, set()))))
    keys = {p.key for p in points}
    unknown = [i for i in scan.injections if i.key not in keys]
    return CrashMatrix(points=out, unresolved=[*unresolved, *scan.findings], unknown=unknown)


# ----------------------------------------------------------------------------- the catalog


@dataclass
class EntryCheck:
    entry: str
    exists: bool
    skip: str | None
    explicit_only: tuple[str, ...]
    collected: int | None


@dataclass
class ScenarioMap:
    id: str
    title: str
    owner_task: str
    tier: str
    status: str  # mapped | partial | pending | broken
    entries: list[EntryCheck]
    remaining: list[str]
    owner_status: str | None
    problems: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "owner_task": self.owner_task,
            "status": self.status,
            "owner_status": self.owner_status,
            "remaining": self.remaining,
            "entries": [
                {
                    "entry": e.entry,
                    "exists": e.exists,
                    "skip": e.skip,
                    "explicit_only": list(e.explicit_only),
                    "collected": e.collected,
                }
                for e in self.entries
            ],
            "problems": self.problems,
        }


def load_catalog(root: Path, catalog: Path | None = None) -> dict[str, dict[str, Any]]:
    data = yaml.safe_load((catalog or root / CATALOG).read_text(encoding="utf-8"))
    return {str(k): dict(v) for k, v in dict(data["scenarios"]).items()}


def _task_status(root: Path, task: str) -> str | None:
    p = root / "tasks" / f"{task}.yaml"
    if not p.is_file():
        return None
    doc = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return str(doc.get("status")) if doc.get("status") is not None else None


def _static_entry(root: Path, entry: str) -> EntryCheck:
    file, _, rest = entry.partition("::")
    path = root / file
    if not path.is_file():
        return EntryCheck(entry, False, None, (), None)
    mod = _parse(path, root, "")
    module_marks = _module_marks(mod)
    explicit = tuple(m for m in module_marks if m in EXPLICIT_ONLY)
    skip = next((f"module marked {m}" for m in module_marks if m in SKIP_MARKS), None)
    if not rest:
        return EntryCheck(entry, any(True for _ in _tests(mod)), skip, explicit, None)
    name = rest.split("[")[0]
    for nodeid, fn, cls in _tests(mod):
        if nodeid == f"{file}::{name}" or nodeid.startswith(f"{file}::{name}::"):
            marks = _marks(fn.decorator_list) + (_marks(cls.decorator_list) if cls else [])
            explicit += tuple(m for m in marks if m in EXPLICIT_ONLY)
            why = _skip_reason(mod, fn, cls)
            if why is not None and why.startswith("explicit-only"):
                why = None  # reported in `explicit_only`; runnable with -m
            return EntryCheck(entry, True, skip or why, tuple(sorted(set(explicit))), None)
    return EntryCheck(entry, False, None, (), None)


def catalog_matrix(
    root: Path, *, catalog: Path | None = None, collected: set[str] | None = None
) -> list[ScenarioMap]:
    """Each catalog scenario with its entries checked (see the module docstring)."""
    out = []
    for sid, s in load_catalog(root, catalog).items():
        tests = [str(t) for t in (s.get("tests") or [])]
        owner = str(s.get("owner_task") or "")
        remaining = [str(t) for t in (s.get("remaining") or [])]
        owner_status = _task_status(root, owner) if owner else None
        problems: list[str] = []
        entries: list[EntryCheck] = []
        if not tests:
            status = "pending"
            if not owner:
                problems.append("pending without an owner task")
            elif owner_status == "done":
                problems.append(f"owner {owner} is done but the scenario has no tests")
        else:
            status = "partial" if remaining else "mapped"
            for t in tests:
                e = _static_entry(root, t)
                if collected is not None and e.exists:
                    e.collected = sum(1 for n in collected if matches(t, n))
                entries.append(e)
                if not e.exists:
                    problems.append(f"{t}: no such test")
                elif e.skip:
                    problems.append(f"{t}: {e.skip}")
                elif e.collected == 0:
                    problems.append(f"{t}: not collected by pytest")
        if problems and status != "pending":
            status = "broken"
        elif problems:
            status = "pending_overdue"
        out.append(
            ScenarioMap(
                id=sid,
                title=str(s.get("title", "")),
                owner_task=owner,
                tier=str(s.get("tier", "")),
                status=status,
                entries=entries,
                remaining=remaining,
                owner_status=owner_status,
                problems=problems,
            )
        )
    return out


# ----------------------------------------------------------------------------- pytest plugin (runner)

_RUN: dict[str, dict[str, Any]] = {}


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, bool | int | float):
        return value
    return str(value)[:200]


def pytest_addoption(parser: Any) -> None:
    parser.addoption(
        REPORT_OPTION, default=None, help="write per-test outcomes, durations and properties here"
    )


def pytest_runtest_logreport(report: Any) -> None:
    rec = _RUN.setdefault(
        report.nodeid, {"outcome": None, "duration_s": 0.0, "properties": {}, "reason": None}
    )
    rec["duration_s"] = round(rec["duration_s"] + float(getattr(report, "duration", 0.0) or 0.0), 4)
    for k, v in getattr(report, "user_properties", []) or []:
        rec["properties"][str(k)[:100]] = _json_safe(v)
    prev = rec["outcome"]
    if report.failed:
        rec["outcome"] = "failed" if report.when == "call" else "error"
    elif report.skipped:
        if prev not in ("failed", "error"):
            xfail = hasattr(report, "wasxfail")
            rec["outcome"] = "xfailed" if xfail else "skipped"
            longrepr = getattr(report, "longrepr", None)
            why = report.wasxfail if xfail else (longrepr[2] if isinstance(longrepr, tuple) else longrepr)
            rec["reason"] = str(why)[:200]
    elif report.when == "call" and prev is None:
        rec["outcome"] = "xpassed" if hasattr(report, "wasxfail") else "passed"


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    path = session.config.getoption(REPORT_OPTION, default=None)
    if path and not hasattr(session.config, "workerinput"):  # the controller only (xdist)
        Path(path).write_text(json.dumps({"exitstatus": int(exitstatus), "tests": _RUN}), encoding="utf-8")


# ----------------------------------------------------------------------------- runner and evidence


@dataclass
class RecoveryRun:
    summary: dict[str, Any]
    summary_path: Path
    scenario_paths: dict[str, Path]
    scenarios: dict[str, dict[str, Any]]


def evidence_dir(evidence_root: Path) -> Path:
    return evidence_root / ".factory" / "evidence" / EVIDENCE_TASK


def write_document(directory: Path, prefix: str, doc: Mapping[str, Any]) -> tuple[Path, str]:
    """Write `doc` as canonical JSON named by its content digest; returns (path, digest)."""
    data = canonical_bytes(doc)
    digest = digest_bytes(data)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{prefix}-{digest[7:19]}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return path, digest


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


def _recovery_times(props: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in props.items()
        if k.endswith("_s")
        and any(w in k for w in _RECOVERY_WORDS)
        and (v is None or isinstance(v, int | float))
    }


def scenario_status(
    pending: bool, tests: Mapping[str, str], missing: Sequence[str], remaining: Sequence[str]
) -> str:
    """passed only if every entry matched and every matched test passed (see the module docstring)."""
    if pending:
        return "pending"
    if any(o in ("failed", "error") for o in tests.values()):
        return "failed"
    if missing or not tests:
        return "missing"
    if any(o != "passed" for o in tests.values()):
        return "incomplete"
    return "partial" if remaining else "passed"


def run_scenarios(
    root: Path,
    scenarios: Sequence[str] | None = None,
    *,
    workers: int = 4,
    evidence_root: Path | None = None,
    catalog: Path | None = None,
    markexpr: str | None = None,
    timeout_s: float = 3600.0,
) -> RecoveryRun:
    """Run the selected catalog scenarios (all by default) and write their recovery evidence."""
    from mlops_factory.harness.tasks import child_env

    cat = load_catalog(root, catalog)
    selected = list(scenarios) if scenarios else list(cat)
    unknown = [s for s in selected if s not in cat]
    if unknown:
        raise ValueError(f"unknown scenario(s): {', '.join(unknown)}")
    entries = sorted({str(t) for s in selected for t in (cat[s].get("tests") or [])})
    out_dir = evidence_dir(evidence_root or root)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # one unknown node id would stop the whole pytest run: run only entries pytest collects (by file);
    # the others are reported as missing
    files = sorted({e.partition("::")[0] for e in entries if (root / e.partition("::")[0]).is_file()})
    collected = collect_node_ids(root, files, markexpr=markexpr, strict=False, timeout_s=timeout_s)
    entries = [e for e in entries if any(matches(e, n) for n in collected)]
    results: dict[str, Any] = {}
    exit_code: int | None = None
    argv: list[str] = []
    log_path: Path | None = None
    if entries:
        with tempfile.TemporaryDirectory(prefix="q01-run-") as tmp:
            report = Path(tmp) / "report.json"
            argv = [sys.executable, "-m", "pytest", "-q", "-p", "mlops_factory.harness.crash_matrix"]
            argv += [f"{REPORT_OPTION}={report}"]
            if workers > 1:
                argv += ["-n", str(workers)]
            if markexpr:
                argv += ["-m", markexpr]
            argv += entries
            proc = subprocess.run(
                argv, cwd=root, env=child_env(), capture_output=True, text=True, timeout=timeout_s
            )
            exit_code = proc.returncode
            if report.is_file():
                results = dict(json.loads(report.read_text(encoding="utf-8")).get("tests", {}))
            log_path = out_dir / "logs" / f"recovery-run-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text((proc.stdout + proc.stderr)[-8000:], encoding="utf-8")
    ended = time.time()
    run_info = {
        "started_at": _iso(started),
        "ended_at": _iso(ended),
        "wall_s": round(ended - started, 3),
        "pytest_exit": exit_code,
        "workers": workers,
        "markexpr": markexpr,
        "selected": selected,
    }
    paths: dict[str, Path] = {}
    docs: dict[str, dict[str, Any]] = {}
    refs: dict[str, dict[str, Any]] = {}
    for sid in selected:
        s = cat[sid]
        tests = [str(t) for t in (s.get("tests") or [])]
        remaining = [str(t) for t in (s.get("remaining") or [])]
        rows: list[dict[str, Any]] = []
        outcomes: dict[str, str] = {}
        missing = []
        for t in tests:
            hits = sorted(n for n in results if matches(t, n))
            if not hits:
                missing.append(t)
            for n in hits:
                r = results[n]
                outcome = str(r.get("outcome") or "error")
                outcomes[n] = outcome
                rows.append(
                    {
                        "nodeid": n,
                        "entry": t,
                        "outcome": outcome,
                        "duration_s": r.get("duration_s"),
                        "recovery_s": _recovery_times(r.get("properties") or {}),
                        "properties": r.get("properties") or {},
                        "reason": r.get("reason"),
                    }
                )
        status = scenario_status(not tests, outcomes, missing, remaining)
        owner = str(s.get("owner_task") or "")
        doc: dict[str, Any] = {
            "schema_version": SCENARIO_SCHEMA,
            "task": EVIDENCE_TASK,
            "scenario": sid,
            "title": str(s.get("title", "")),
            "owner_task": owner,
            "tier": str(s.get("tier", "")),
            "status": status,
            "pending_owner": owner if not tests else None,
            "checks": tests,
            "missing": missing,
            "remaining": remaining,
            "tests": rows,
            "tests_passed": sum(1 for o in outcomes.values() if o == "passed"),
            "tests_matched": len(outcomes),
            "duration_s": round(sum(float(r["duration_s"] or 0.0) for r in rows), 3),
            "recovery_s": {f"{r['nodeid']}::{k}": v for r in rows for k, v in r["recovery_s"].items()},
            "reproduce": (
                [
                    f"uv run --frozen pytest -q {' '.join(tests)}",
                    f"uv run --frozen factory scenarios matrix --run --scenario {sid}",
                ]
                if tests
                else []
            ),
            "delivery": DELIVERY,
            "run": run_info,
        }
        path, digest = write_document(out_dir, f"recovery-{sid}", doc)
        paths[sid], docs[sid] = path, doc
        refs[sid] = {"status": status, "evidence": digest, "file": path.name}
    counts: dict[str, int] = {}
    for r in refs.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {
        "schema_version": RUN_SCHEMA,
        "task": EVIDENCE_TASK,
        "run": run_info,
        "argv": [a if not a.startswith(REPORT_OPTION) else REPORT_OPTION + "=<tmp>" for a in argv[1:]],
        "counts": dict(sorted(counts.items())),
        "scenarios": refs,
        "pending": {
            sid: str(cat[sid].get("owner_task") or "") for sid, r in refs.items() if r["status"] == "pending"
        },
        "log": None if log_path is None else log_path.relative_to(out_dir).as_posix(),
        "delivery": DELIVERY,
    }
    summary_path, _ = write_document(out_dir, "recovery-run", summary)
    return RecoveryRun(summary=summary, summary_path=summary_path, scenario_paths=paths, scenarios=docs)


# ----------------------------------------------------------------------------- CLI


def _root() -> Path:
    from mlops_factory.paths import ProjectRootError, find_project_root

    try:
        return find_project_root()
    except ProjectRootError as exc:
        typer.echo(f"scenarios matrix: project boundary error: {exc}", err=True)
        raise typer.Exit(3) from exc


def _collect_targets(root: Path, m: CrashMatrix | None, cat: Mapping[str, Mapping[str, Any]]) -> list[str]:
    files = {str(t).partition("::")[0] for s in cat.values() for t in (s.get("tests") or [])}
    if m is not None:
        for pc in m.points:
            files |= {t.partition("::")[0] for t in pc.recovery_tests}
    return sorted(f for f in files if (root / f).exists())


def matrix_cmd(
    run: Annotated[
        bool, typer.Option("--run", help="run the selected scenarios and write recovery evidence")
    ] = False,
    scenario: Annotated[
        list[str] | None,
        typer.Option("--scenario", "-s", help="scenario id to run (repeatable; default all)"),
    ] = None,
    workers: Annotated[int, typer.Option("--workers", "-n", help="pytest-xdist workers for --run")] = 4,
    markexpr: Annotated[
        str | None, typer.Option("--markexpr", "-m", help="pytest -m expression for --run (e.g. isolated)")
    ] = None,
    collect: Annotated[bool, typer.Option("--collect/--no-collect", help="check pytest collection")] = True,
    evidence_root: Annotated[
        Path | None,
        typer.Option(
            "--evidence-root", help="write evidence under <dir>/.factory/evidence/Q01 (default: the project)"
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="print one JSON object")] = False,
) -> None:
    """Crash points -> recovery tests, catalog scenarios -> tests; with --run, recovery evidence (Q01).

    Exit 1 when a crash point has no recovery test, a scenario entry is broken, or (with --run) a
    selected scenario did not pass; pending scenarios are reported with their owner, never as passed."""
    root = _root()
    cat = load_catalog(root)
    matrix = crash_matrix(root)
    collected = collect_node_ids(root, _collect_targets(root, matrix, cat)) if collect else None
    if collected is not None:
        matrix = crash_matrix(root, collected=collected)
    scenarios = catalog_matrix(root, collected=collected)
    result: RecoveryRun | None = None
    if run:
        result = run_scenarios(
            root, scenario or None, workers=workers, markexpr=markexpr, evidence_root=evidence_root
        )
    bad = bool(matrix.gaps or matrix.unknown) or any(s.problems for s in scenarios)
    if result is not None:
        bad = bad or any(
            r["status"] not in ("passed", "pending") for r in result.summary["scenarios"].values()
        )
    if as_json:
        out: dict[str, Any] = {
            "crash_matrix": matrix.as_dict(),
            "catalog": [s.as_dict() for s in scenarios],
            "delivery": DELIVERY,
        }
        if result is not None:
            out["run"] = {**result.summary, "summary_file": str(result.summary_path)}
        typer.echo(json.dumps(out, sort_keys=True, ensure_ascii=False))
    else:
        typer.echo(f"crash points: {len(matrix.points)}  gaps: {len(matrix.gaps)}")
        for pc in matrix.points:
            site = pc.point.sites[0]
            typer.echo(
                f"  {pc.point.key:<34} {site.file}:{site.line}  recovery tests: {len(pc.recovery_tests)}"
                f"  simulated: {len(pc.simulated_tests)}"
            )
            for t in pc.recovery_tests:
                typer.echo(f"      {t}")
        for g in matrix.gaps:
            typer.echo(f"  GAP {g}")
        for i in matrix.unknown:
            typer.echo(f"  UNKNOWN {i.nodeid} sets {i.key} (no such crash point)")
        typer.echo(f"catalog: {len(scenarios)} scenarios")
        for s in scenarios:
            extra = f" owner {s.owner_task} ({s.owner_status})" if s.status.startswith("pending") else ""
            typer.echo(f"  {s.id}  {s.status:<15}{extra}  {'; '.join(s.problems)}")
        if result is not None:
            typer.echo(f"run: {result.summary['counts']}  wall {result.summary['run']['wall_s']} s")
            for sid, ref in result.summary["scenarios"].items():
                typer.echo(f"  {sid}  {ref['status']:<11} {ref['file']}")
            typer.echo(
                "delivery: at-least-once on a single host, converged by idempotency and reconciliation"
            )
            typer.echo(f"evidence: {result.summary_path}")
    if bad:
        raise typer.Exit(1)


__all__ = [
    "CRASH_ENVS",
    "DELIVERY",
    "CrashMatrix",
    "CrashPoint",
    "CrashSite",
    "EntryCheck",
    "Finding",
    "Injection",
    "PointCoverage",
    "RecoveryRun",
    "ScenarioMap",
    "TestsScan",
    "catalog_matrix",
    "collect_node_ids",
    "crash_matrix",
    "evidence_dir",
    "load_catalog",
    "matches",
    "matrix_cmd",
    "run_scenarios",
    "scan_crash_points",
    "scan_tests",
    "scenario_status",
    "write_document",
]


if __name__ == "__main__":  # pragma: no cover - `python -m mlops_factory.harness.crash_matrix [--run]`
    typer.run(matrix_cmd)
