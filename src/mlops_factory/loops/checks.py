"""The harness's own checks inside the development loop (H04).

- fast checks, scoped to the change: ruff format and ruff lint on the Python files changed inside
  the task's allowed paths, and the type check (ty, I11/ADR-0078) on the changed files under `src/`.
  The type check needs the project's configuration (`[tool.ty]` in pyproject.toml, or ty.toml): when
  there is none, it FAILS with the item `<check>:no_config` instead of being skipped, so deleting the
  configuration cannot switch the type check off silently. The kind `mypy` is the type-check kind's
  word in contract v1 and in harness versions recorded before I11; it runs ty as well (mypy is no
  longer a dependency). The whole test suite is not a fast check: it is the milestone's regression
  task (ADR-0033), so an unrelated failure elsewhere never blocks a feature task's loop. A
  `pytest` kind exists for a caller that wants a fixed test target as a fast check;
- the task's target scenarios: `harness.tasks.verify` (H01), whose evidence is re-judged;
- the diff check: files changed since the loop started must lie inside the allowed paths.

Failures become *items*: check names, exit codes, file paths, lint/type rule codes, scenario ids
and node ids. Output text is never parsed into items beyond machine-readable fields (ruff's JSON
`filename`/`code`, `Would reformat:` paths, ty's concise `path:line:col: error[rule] ...` path and rule),
so items carry no data, labels or messages. The
failure signature is the digest of (kind, items) and drives the same-failure rule.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
import tomllib
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.tasks import OFFLINE_MARKER_EXPR
from mlops_factory.harness.evidence import EvidenceRecord, judge
from mlops_factory.harness.tasks import NOT_STARTED_EXIT, child_env, ty_env
from mlops_factory.loops.prompt import safe, safe_node
from mlops_factory.pathrules import match_any
from mlops_factory.snapshot import take_snapshot

MAX_ITEMS = 50
# ty's concise output: `path:line:col: error[rule] message` (a warning fails too: error-on-warning)
TY_DIAGNOSTIC = re.compile(r"^(?P<path>[^:\n]+\.pyi?):\d+:\d+: (?:error|warning)\[(?P<code>[a-z0-9-]+)\] ")
# the longest ty 1.0.0 rule name has 50 characters; a cut code (`~`) would not be a rule code
TYPE_RULE_CHARS = 64
TYPE_CHECK_KINDS = frozenset({"ty", "mypy"})
NO_CONFIG = "no_config"
NO_CONFIG_EXIT = 2


# tests the fast checks never run: real network, real agents, Docker containers (ADR-0058, ADR-0059, G06)
OFFLINE_MARKERS = OFFLINE_MARKER_EXPR


@dataclass(frozen=True)
class CheckResult:
    name: str
    applicable: bool
    exit_code: int | None
    duration_seconds: float
    items: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.applicable and self.exit_code != 0

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "applicable": self.applicable,
            "exit_code": self.exit_code,
            "duration_seconds": round(self.duration_seconds, 3),
            "items": len(self.items),
        }


@dataclass(frozen=True)
class FastCheck:
    """One fast check. `kind` selects a built-in runner; nothing here takes a shell string."""

    name: str
    kind: Literal["ruff-format", "ruff-lint", "ty", "mypy", "pytest"]
    args: tuple[str, ...] = ()

    def run(self, root: Path, changed_py: list[str], timeout: float) -> CheckResult:
        t0 = time.perf_counter()
        if self.kind in ("ruff-format", "ruff-lint"):
            if not changed_py:
                return CheckResult(self.name, False, None, 0.0)
            ruff = shutil.which("ruff", path=str(Path(sys.executable).parent)) or "ruff"
            if self.kind == "ruff-format":
                argv = [ruff, "format", "--check", "--no-cache", *changed_py]
            else:
                argv = [ruff, "check", "--no-cache", "--output-format", "json", *changed_py]
        elif self.kind in TYPE_CHECK_KINDS:
            targets = [p for p in changed_py if p.startswith("src/")]
            if not targets:
                return CheckResult(self.name, False, None, 0.0)
            if not has_type_check_config(root):
                # a failure, never a skip: removing the configuration must not switch the check off
                items = [f"{self.name}:{NO_CONFIG}"]
                return CheckResult(self.name, True, NO_CONFIG_EXIT, time.perf_counter() - t0, items)
            argv = ty_argv(targets)
        else:
            targets = [a for a in self.args if (root / a).exists()]
            if not targets:
                return CheckResult(self.name, False, None, 0.0)
            argv = [sys.executable, "-m", "pytest", "-q", "-m", OFFLINE_MARKERS, *targets]
        try:
            with _environment(self.kind) as env:
                proc = subprocess.run(
                    argv,
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=max(timeout, 1.0),
                )
            code, out = proc.returncode, proc.stdout
        except subprocess.TimeoutExpired:
            code, out = 124, ""
        except OSError:  # the tool could not be started (e.g. not installed): `<name>:exit 127`, no crash
            code, out = NOT_STARTED_EXIT, ""
        items = _items(self, root, code, out)
        return CheckResult(self.name, True, code, time.perf_counter() - t0, items)


def check_env(kind: str) -> dict[str, str]:
    """The environment of a fast check. A `pytest` check writes no bytecode (H08): the loop refuses
    any bytecode that is new since its last own verify run, so a test run's `__pycache__` would be
    blamed on Claude and block the next attempt (ADR-0056). Verify runs (`harness.tasks.verify`) keep
    `child_env`; the loop re-scans after them."""
    return child_env({"PYTHONDONTWRITEBYTECODE": "1"} if kind == "pytest" else None)


def _environment(kind: str) -> AbstractContextManager[dict[str, str]]:
    """ty runs without any user-level configuration (`harness.tasks.ty_env`); the others in `check_env`."""
    return ty_env() if kind in TYPE_CHECK_KINDS else nullcontext(check_env(kind))


def _items(check: FastCheck, root: Path, code: int, out: str) -> list[str]:
    if code == 0:
        return []
    found: set[str] = set()
    if check.kind == "ruff-lint":
        try:
            for d in json.loads(out or "[]"):
                rel = _rel(root, str(d.get("filename", "")))
                found.add(f"{check.name}:{safe(rel)}:{safe(d.get('code') or 'syntax', 20)}")
        except (ValueError, AttributeError, TypeError):
            found = set()
    elif check.kind == "ruff-format":
        for line in out.splitlines():
            if line.startswith("Would reformat: "):
                found.add(f"{check.name}:{safe(line.removeprefix('Would reformat: ').strip())}")
    elif check.kind in TYPE_CHECK_KINDS:
        for line in out.splitlines():
            m = TY_DIAGNOSTIC.match(line)
            if m:
                rel = _rel(root, str(root / m.group("path")))  # ty prints paths relative to the root
                found.add(f"{check.name}:{safe(rel)}:{safe(m.group('code'), TYPE_RULE_CHARS)}")
    items = sorted(found)[:MAX_ITEMS]
    return items or [f"{check.name}:exit {code}"]


def failure_items(check: FastCheck, root: Path, exit_code: int, output: str) -> list[str]:
    """The identifier-only items of a failed fast check (public for tests)."""
    return _items(check, root, exit_code, output)


def ty_argv(targets: list[str]) -> list[str]:
    """The type check of the changed files: the project's ty (next to the interpreter), concise output."""
    ty = shutil.which("ty", path=str(Path(sys.executable).parent)) or "ty"
    return [ty, "check", "--output-format", "concise", *targets]


def has_type_check_config(root: Path) -> bool:
    """True when the project configures ty: a `ty.toml`, or a `[tool.ty]` table in pyproject.toml.

    An unreadable pyproject.toml is not a configuration (the check then fails, it is not skipped)."""
    if (root / "ty.toml").is_file():
        return True
    try:
        data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    tool = data.get("tool", {})
    return isinstance(tool, dict) and isinstance(tool.get("ty"), dict)


def _rel(root: Path, filename: str) -> str:
    try:
        return Path(filename).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(filename).name


DEFAULT_FAST_CHECKS: tuple[FastCheck, ...] = (
    FastCheck("ruff-format", "ruff-format"),
    FastCheck("ruff-lint", "ruff-lint"),
    FastCheck("ty", "ty"),
)


# ----------------------------------------------------------------------------- snapshot diff


def snapshot_files(root: Path) -> dict[str, str]:
    """{path: sha256} of the project's source snapshot (the H01/ADR-0001 enumeration)."""
    return {f["path"]: f["sha256"] for f in take_snapshot(root).files}


def changed_paths(baseline: dict[str, str], current: dict[str, str]) -> list[str]:
    return sorted(p for p in baseline.keys() | current.keys() if baseline.get(p) != current.get(p))


def changed_python(root: Path, changed: list[str], allowed: list[str]) -> list[str]:
    return [p for p in changed if p.endswith(".py") and (root / p).is_file() and match_any(p, allowed)]


def outside(changed: list[str], allowed: list[str]) -> list[str]:
    return [p for p in changed if not match_any(p, allowed)]


# ----------------------------------------------------------------------------- failures


def failure(kind: str, items: list[str], attempt: int) -> dict[str, Any]:
    items = sorted({safe(i) for i in items})[:MAX_ITEMS] or [f"{kind}:unspecified"]
    return {
        "kind": kind,
        "attempt": attempt,
        "items": items,
        "signature": digest_json({"kind": kind, "items": items}),
    }


def scenario_items(record: EvidenceRecord) -> tuple[bool, list[str]]:
    """Re-judge the verify evidence (never trust its `status` field) and list what failed."""
    status, _ = judge(
        record.commands,
        record.scenarios,
        require_scenarios=True,
        protected_mismatch=record.protected_mismatch,
    )
    ok = status == "pass" and record.status == "pass"
    items = [f"command:{c.name}:exit {c.exit_code}" for c in record.commands if c.exit_code != 0]
    for s in record.scenarios:
        if s.tests_matched == 0:
            items.append(f"scenario:{s.id}:no test ran")
        items += [f"scenario:{s.id}:not passed:{safe_node(n)}" for n in s.not_passed]
        items += [f"scenario:{s.id}:unmatched:{safe_node(c)}" for c in s.unmatched_checks]
    items += [f"protected digest changed:{p}" for p in record.protected_mismatch]
    if not record.scenarios:
        items.append("scenario:none")
    return ok, items
