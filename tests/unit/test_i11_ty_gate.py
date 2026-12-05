"""I11 (M13): ty is the type check of `factory check` and of the development loop; mypy is removed.

I11-S1  `factory check` runs ty (with the project's `[tool.ty]`) and ruff's annotation rules (ANN001-ANN003,
        ANN2xx, in the ruff-lint step), and fails on a type error: the real ty and ruff run on a small
        project with the project's own rules, only the schema step is replaced. mypy is in neither the gate
        nor the development loop: the loop's default type check is ty, the kind `mypy` (contract v1's word
        for the type-check kind, kept unchanged) runs ty too, and mypy is neither a dependency nor configured.
I11-S2  Without a type-check configuration (`[tool.ty]` in pyproject.toml, or ty.toml), the loop's type check
        fails with the item `<check>:no_config` (it was skipped while mypy had no configuration), both as a
        single fast check and through the real development loop with the scripted fake Claude, whose correct
        code then never completes the task; `factory check` fails the same way. The items stay identifier-only
        (a ty rule name of 50 characters is kept whole by the loop and by the trace grammar).
I11-S3  The byte-pinned files (I10-S3: `code_deps` of the pipelines, the evaluator bundle, `cases/**`) keep
        their bytes of commit 0735158, except uv.lock: it differs from 0735158 only by the ty pin and the
        removal of mypy and of the packages only mypy needed, and it has the digest recorded below. The human
        decision and what it invalidates (every stage cache key, as uv.lock is a common code dependency of
        every pipeline; the provenance check of the fixed candidates) are recorded in the hand-off of
        2026-12-01, and the invalidated stages are derived from the pipelines here.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import typer
import yaml

from mlops_factory.cli import main as cli
from mlops_factory.contracts.tasks import VerifyCommand
from mlops_factory.harness import trace as tr
from mlops_factory.harness.tasks import NOT_STARTED_EXIT, _argv, child_env, ty_env, verify
from mlops_factory.loops.checks import (
    DEFAULT_FAST_CHECKS,
    FastCheck,
    failure,
    failure_items,
    has_type_check_config,
)
from mlops_factory.loops.dev import LoopConfig, run_loop
from mlops_factory.loops.factory.taskset import FastCheckSpec
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.testing import accepted_pins
from mlops_factory.testing.kits import loops as tk

ROOT = Path(__file__).resolve().parents[2]
MODULE = "src/pkg/mod.py"
GOOD = "def label(n: int) -> str:\n    return str(n)\n"
TYPE_ERROR = (
    "def label(n: int) -> str:\n    return n\n"  # ty 1.0.0: invalid-explicit-return; mypy: return-value
)
UNANNOTATED = "def label(n):\n    return str(n)\n"  # ty: nothing; ruff: ANN001, ANN201
LONGEST_TY_RULE = "invalid-implicit-return-in-function-with-stub-body"  # 50 characters, ty 1.0.0

# S3: uv.lock after I11 (I10's ty pin, then mypy removed under the human decision of 2026-12-01)
LOCK = "uv.lock"
LOCK_SHA256_AFTER_I11 = "8dba25352f1eabed27139ff215d059314b739e86020be167976e33a836195d49"
# M15 (G15, the user's decision of 2026-12-05): `mcp>=2.3,<3` for the broker, and what it brings in. The
# lock then differs from I11's by exactly these packages and the project's own dependency on mcp.
LOCK_SHA256_AFTER_G15 = "a61d9fdd0171f7e46304133c9ea88f482c4a50bfafe142b740d42a49dc1a8ac6"
# the commit whose uv.lock is the G15 lock (pushed): I11's own check reads that lock from git, so V09's change
# below does not blur it
G15_LOCK_COMMIT = "af0763f"
# V09 (M17, the user's decision of 2026-12-05): Linux arm64 added to the lock with no version change; the
# macOS resolution is identical (test_the_v09_lock_keeps_the_macos_resolution)
LOCK_SHA256_AFTER_V09 = "27750f715a7ec6043e267dadb81eb2543904e9430fb4384ef2bba879635ed8a2"
G15_ADDED = {"mcp", "mcp-types", "pyjwt", "sse-starlette"}
LOCK_ADDED = {"ty", *G15_ADDED}
LOCK_REMOVED = {"mypy", "ast-serialize", "librt", "pathspec"}  # mypy and what only mypy needed
DECISION = ROOT / "docs" / "dev" / "handoff" / "2026-12-01-m13-m14.md"
INVALIDATED = (
    "the stage cache key of every stage of every pipeline (uv.lock is in common_code_deps)",
    "the provenance check of the fixed candidates (bench/repro.py compares their recorded uv.lock digest)",
)
# what I11 edits: none of it may be byte-pinned
I11_FILES = (
    "src/mlops_factory/cli/main.py",
    "src/mlops_factory/harness/tasks.py",
    "src/mlops_factory/harness/trace.py",
    "src/mlops_factory/loops/checks.py",
    "src/mlops_factory/loops/factory/taskset.py",
    "src/mlops_factory/testing/kits/loops.py",
    "pyproject.toml",
)


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _toml_list(values: list[str]) -> str:
    return json.dumps(values)  # plain ASCII strings: a JSON array is a TOML array


def _config(*, ty: bool = True) -> str:
    """A pyproject.toml with the project's ruff rules and, when `ty`, its ty rules (interpreter: this one)."""
    real = _pyproject()["tool"]
    lint = real["ruff"]["lint"]
    text = '[project]\nname = "i11-fixture"\nversion = "0"\n\n'
    text += f'[tool.ruff]\nline-length = {real["ruff"]["line-length"]}\ntarget-version = "py312"\n\n'
    text += (
        f"[tool.ruff.lint]\nselect = {_toml_list(lint['select'])}\nignore = {_toml_list(lint['ignore'])}\n\n"
    )
    text += "[tool.ruff.lint.per-file-ignores]\n"
    text += "".join(f'"{k}" = {_toml_list(v)}\n' for k, v in lint["per-file-ignores"].items())
    if ty:
        rules = real["ty"]["rules"]
        text += f'\n[tool.ty.environment]\npython-version = "3.12"\npython = {json.dumps(sys.prefix)}\n'
        text += '\n[tool.ty.src]\ninclude = ["src"]\n\n[tool.ty.terminal]\nerror-on-warning = true\n'
        text += "\n[tool.ty.rules]\n" + "".join(f'{k} = "{v}"\n' for k, v in rules.items())
    return text


def _project(base: Path, module: str, *, ty: bool = True) -> Path:
    root = base / "proj"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "pyproject.toml").write_text(_config(ty=ty), encoding="utf-8")
    (root / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / MODULE).write_text(module, encoding="utf-8")
    (root / "tests" / "test_nothing.py").write_text(
        "def test_ok() -> None:\n    assert True\n", encoding="utf-8"
    )
    return root


Ran = dict[str, tuple[int, str]]


def _gate(monkeypatch: pytest.MonkeyPatch, root: Path, **options: Any) -> tuple[int, Ran, list[str]]:
    """`factory check` on `root`: ruff and ty run for real, the schema and pytest steps are recorded only.
    Returns the exit code, {step: (exit code, output)} of the real runs and the names of all steps."""
    real_run = cli._run_check
    ran: Ran = {}
    names: list[str] = []

    def run(name: str, argv: list[str], where: Path) -> tuple[str, int, float, str]:
        names.append(name)
        assert "mypy" not in " ".join(argv), argv
        if name in ("schema-drift", "pytest-fast"):
            return name, 0, 0.0, ""
        out = real_run(name, argv, where)
        ran[name] = (out[1], out[3])
        return out

    monkeypatch.setattr(cli, "_root", lambda: root)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_run_check", run)
    with pytest.raises(typer.Exit) as exc:
        cli.check(**{"workers": "1", "static": True, "fast": False, **options})
    return exc.value.exit_code, ran, names


@pytest.fixture(autouse=True)
def _outside_agent_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """The loop's human decisions refuse inside an agent session (G05); the tests may be run from one."""
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)


# ======================================================================================================= S1


def test_factory_check_runs_ty_and_fails_on_a_type_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, TYPE_ERROR)
    code, ran, names = _gate(monkeypatch, root)
    assert names == ["ruff-format", "ruff-lint", "ty", "schema-drift"]
    assert code == cli.EXIT_FAIL
    assert ran["ty"][0] == 1 and f"{MODULE}:2:12: error[invalid-explicit-return]" in ran["ty"][1]
    assert ran["ruff-lint"][0] == 0 and ran["ruff-format"][0] == 0
    assert re.search(r"^\[FAIL\] ty ", capsys.readouterr().out, re.M)

    (root / MODULE).write_text(GOOD, encoding="utf-8")
    code, ran, _ = _gate(monkeypatch, root)
    assert code == 0 and {name: c for name, (c, _) in ran.items()} == dict.fromkeys(ran, 0)
    assert set(ran) == {"ruff-format", "ruff-lint", "ty"}


def test_factory_check_runs_the_annotation_rules_which_ty_does_not_have(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, UNANNOTATED)
    code, ran, _ = _gate(monkeypatch, root)
    assert code == cli.EXIT_FAIL
    assert ran["ty"][0] == 0  # ty accepts an unannotated function
    lint_code, lint_out = ran["ruff-lint"]
    assert lint_code == 1 and "ANN001" in lint_out and "ANN201" in lint_out
    lint = _pyproject()["tool"]["ruff"]["lint"]
    assert {"ANN001", "ANN002", "ANN003", "ANN2"} <= set(lint["select"]) and "ANN401" not in lint["select"]


def test_the_gate_steps_and_the_fast_option(monkeypatch: pytest.MonkeyPatch) -> None:
    issued: list[tuple[str, list[str]]] = []

    def record(name: str, argv: list[str], where: Path) -> tuple[str, int, float, str]:
        issued.append((name, list(argv)))
        return name, 0, 0.0, ""

    monkeypatch.setattr(cli, "_run_check", record)
    for static, fast in ((False, False), (True, False), (False, True)):
        issued.clear()
        with pytest.raises(typer.Exit):
            cli.check(workers="2", static=static, fast=fast)
        assert not any("mypy" in tok for _, argv in issued for tok in argv)
        names = [n for n, _ in issued]
        assert ("ty" in names) is not fast
        if not fast:
            argv = dict(issued)["ty"]
            assert Path(argv[0]).name == "ty" and argv[1:] == ["check", "--output-format", "concise"]
            assert names.index("ty") == names.index("ruff-lint") + 1  # the position mypy had


def test_mypy_is_not_in_the_development_loop(tmp_path: Path) -> None:
    assert [c.kind for c in DEFAULT_FAST_CHECKS] == ["ruff-format", "ruff-lint", "ty"]
    assert LoopConfig().fast_checks == DEFAULT_FAST_CHECKS
    assert FastCheckSpec(name="ty", kind="ty").kind == "ty"  # a harness version may name the ty check
    # the kind `mypy` (contract v1, and harness versions recorded before I11) runs ty: ty's rule, not mypy's
    root = _project(tmp_path, TYPE_ERROR)
    legacy = FastCheck("mypy", "mypy").run(root, [MODULE], 120)
    assert legacy.failed and legacy.items == [f"mypy:{MODULE}:invalid-explicit-return"]
    # a task's verify command of kind `mypy` runs ty as well
    argv = _argv(VerifyCommand(name="types", kind="mypy", args=["src"]), None)
    assert Path(argv[0]).name == "ty" and argv[1:] == ["check", "src"]


def test_mypy_is_neither_a_dependency_nor_configured() -> None:
    project = _pyproject()
    names = {re.split(r"[\s<>=!~;\[]", r, maxsplit=1)[0].lower() for r in project["dependency-groups"]["dev"]}
    assert "mypy" not in names and "ty" in names
    assert "mypy" not in project["tool"]
    lock = tomllib.loads((ROOT / LOCK).read_text(encoding="utf-8"))
    assert "mypy" not in {p["name"] for p in lock["package"]}
    assert not (ROOT / "mypy.ini").exists() and not (ROOT / ".mypy.ini").exists()
    assert has_type_check_config(ROOT)


# ======================================================================================================= S2


def test_the_loop_type_check_fails_without_its_configuration(tmp_path: Path) -> None:
    root = _project(tmp_path, TYPE_ERROR)
    check = FastCheck("ty", "ty")
    found = check.run(root, [MODULE], 120)
    assert (found.applicable, found.exit_code, found.items) == (
        True,
        1,
        [f"ty:{MODULE}:invalid-explicit-return"],
    )
    (root / MODULE).write_text(GOOD, encoding="utf-8")
    assert (check.run(root, [MODULE], 120).applicable, check.run(root, [MODULE], 120).failed) == (True, False)

    # the configuration removed: correct code still fails, with the reason as its item (never a skip)
    (root / "pyproject.toml").write_text(_config(ty=False), encoding="utf-8")
    assert not has_type_check_config(root)
    missing = check.run(root, [MODULE], 120)
    assert (missing.applicable, missing.failed, missing.exit_code) == (True, True, 2)
    assert missing.items == ["ty:no_config"]
    assert failure("fast", missing.items, 1)["items"] == ["ty:no_config"]
    assert not check.run(root, [], 120).applicable  # nothing under src/ changed: nothing to check

    # ty.toml is a configuration too; a broken pyproject.toml or a non-table `tool.ty` is none
    (root / "ty.toml").write_text('[environment]\npython-version = "3.12"\n', encoding="utf-8")
    assert has_type_check_config(root) and not check.run(root, [MODULE], 120).failed
    (root / "ty.toml").unlink()
    for text in ("[tool.ty\n", "[tool]\nty = 1\n"):
        (root / "pyproject.toml").write_text(text, encoding="utf-8")
        assert not has_type_check_config(root)
        assert FastCheck("types", "mypy").run(root, [MODULE], 120).items == ["types:no_config"]


def _without_ty_config(root: Path) -> None:
    pyproject = root / "pyproject.toml"
    text = re.sub(r"(?ms)^\[tool\.ty[^\]]*\]\n.*?(?=^\[|\Z)", "", pyproject.read_text(encoding="utf-8"))
    pyproject.write_text(text, encoding="utf-8")
    assert not has_type_check_config(root)


def test_the_development_loop_does_not_complete_without_a_type_check_configuration(tmp_path: Path) -> None:
    correct = [{"write": {"src/impl/core.py": tk.core()}}] * 2
    root = tk.make_project(tmp_path / "missing")
    _without_ty_config(root)
    shim = tk.fake_claude(tmp_path / "missing", correct)

    res = run_loop(root, "T01", tk.config(shim))

    assert (res.state, res.reason) == ("waiting_human", "same_failure_twice"), res
    fixing = [e["detail"]["failure"] for e in tk.events(root, res.loop_id) if e["to_state"] == "fixing"]
    assert [(f["kind"], f["items"]) for f in fixing] == [("fast", ["ty:no_config"])] * 2
    assert {f["signature"] for f in res.failures} == {failure("fast", ["ty:no_config"], 1)["signature"]}
    assert "ty:no_config" in tk.calls(shim)[1]["prompt"]  # the fix prompt names the reason
    assert "done" not in tk.states(root, res.loop_id)
    assert not (root / "tasks" / "evidence" / "T01.json").exists()

    # the same task and code with a configuration: done
    ok_root = tk.make_project(tmp_path / "configured")
    pyproject = ok_root / "pyproject.toml"
    if not has_type_check_config(ok_root):
        pyproject.write_text(pyproject.read_text(encoding="utf-8") + "\n[tool.ty]\n", encoding="utf-8")
    ok = run_loop(ok_root, "T01", tk.config(tk.fake_claude(tmp_path / "configured", correct[:1])))
    assert (ok.state, ok.reason) == ("done", None), ok


def test_factory_check_fails_without_a_type_check_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _project(tmp_path, GOOD, ty=False)
    code, ran, names = _gate(monkeypatch, root)
    assert code == cli.EXIT_FAIL
    assert "ty" not in names and "ty" not in ran  # not run, and not skipped as a pass either
    out = capsys.readouterr().out
    assert re.search(r"^\[FAIL\] ty ", out, re.M) and "no type-check configuration" in out


def test_type_check_items_are_identifiers_and_keep_long_rule_names(tmp_path: Path) -> None:
    secret = "RAW-SMS-7f3a call 555-0100"
    output = (
        f"src/pkg/mod.py:3:5: error[{LONGEST_TY_RULE}] {secret}\n"
        f"src/pkg/mod.py:9:1: warning[possibly-missing-attribute] {secret}\n"
        f"{tmp_path}/src/pkg/abs.py:1:1: error[invalid-explicit-return] {secret}\n"
        "error[io] not a diagnostic of a file\n"
        "Found 3 diagnostics\n"
    )
    for check in (FastCheck("ty", "ty"), FastCheck("mypy", "mypy")):
        name = check.name
        items = failure_items(check, tmp_path, 1, output)
        assert items == [
            f"{name}:src/pkg/abs.py:invalid-explicit-return",
            f"{name}:src/pkg/mod.py:{LONGEST_TY_RULE}",
            f"{name}:src/pkg/mod.py:possibly-missing-attribute",
        ]
        assert all(tr.item(i) == i for i in items), items  # the trace keeps them whole
        assert not any(w in i for i in items for w in ("RAW", "555"))
        assert tr.item(f"{name}:no_config") == f"{name}:no_config"
    assert failure_items(FastCheck("ty", "ty"), tmp_path, 2, "error[io] nothing\n") == ["ty:exit 2"]
    assert tr.item("ty:exit 2") == "ty:exit_2"


# --------------------------------------------------- review of I11: user-level configuration, a missing tool


def _hostile_home(base: Path) -> Path:
    """A HOME whose user-level files would switch ty off: a ty configuration ignoring every rule, and global
    git ignore files excluding every Python file (both kinds of user configuration ty 1.0.0 reads)."""
    home = base / "home"
    (home / ".config" / "ty").mkdir(parents=True)
    (home / ".config" / "ty" / "ty.toml").write_text('[rules]\nall = "ignore"\n', encoding="utf-8")
    (home / ".config" / "git").mkdir()
    (home / ".config" / "git" / "ignore").write_text("*.py\n", encoding="utf-8")
    (home / "excludes").write_text("*.py\n", encoding="utf-8")
    (home / ".gitconfig").write_text(f"[core]\n\texcludesFile = {home / 'excludes'}\n", encoding="utf-8")
    return home


def _use_home(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    monkeypatch.setenv("HOME", str(home))  # child_env passes HOME on
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    monkeypatch.setenv("TY_CONFIG_FILE", str(home / ".config" / "ty" / "ty.toml"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(home / ".gitconfig"))


def _git_init(root: Path) -> None:
    subprocess.run(["git", "init", "-q", str(root)], check=True, capture_output=True, timeout=60)


def test_a_user_level_configuration_cannot_switch_the_type_check_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path, TYPE_ERROR)
    _git_init(root)  # the global git ignore files apply inside a repository
    home = _hostile_home(tmp_path)
    ty = shutil.which("ty", path=str(Path(sys.executable).parent))
    assert ty is not None
    # the hazard is real: with this HOME, ty in the plain child environment passes the type error
    for argv in ([ty, "check", "--output-format", "concise"], [ty, "check", MODULE]):
        exposed = subprocess.run(
            argv, cwd=root, env=child_env({"HOME": str(home)}), capture_output=True, text=True, timeout=120
        )
        assert exposed.returncode == 0, exposed.stdout + exposed.stderr
    with ty_env() as env:
        assert env["HOME"] == env["XDG_CONFIG_HOME"] != str(home) and not list(Path(env["HOME"]).iterdir())
        assert not any(k.startswith("TY_") for k in env)

    _use_home(monkeypatch, home)
    # the development loop's type check, of either kind word
    for check in (FastCheck("ty", "ty"), FastCheck("mypy", "mypy")):
        found = check.run(root, [MODULE], 120)
        assert (found.exit_code, found.items) == (1, [f"{check.name}:{MODULE}:invalid-explicit-return"])
    # the gate (project mode, where the git ignore files would drop every file)
    code, ran, _ = _gate(monkeypatch, root)
    assert code == cli.EXIT_FAIL and ran["ty"][0] == 1 and "invalid-explicit-return" in ran["ty"][1]


def _types_task(tmp_path: Path) -> Path:
    spec = tk.task_spec(verify_commands=[{"name": "types", "kind": "mypy", "args": ["src/impl"]}])
    root = tk.make_project(tmp_path, spec)
    pyproject = root / "pyproject.toml"
    if not has_type_check_config(root):
        pyproject.write_text(pyproject.read_text(encoding="utf-8") + "\n[tool.ty]\n", encoding="utf-8")
    (root / "src" / "impl" / "core.py").write_text(TYPE_ERROR, encoding="utf-8")
    return root


def test_a_verify_command_of_kind_mypy_runs_ty_without_user_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _types_task(tmp_path / "t")
    _use_home(monkeypatch, _hostile_home(tmp_path))
    (command,) = verify(root, "T01").record.commands
    assert Path(command.argv[0]).name == "ty" and command.argv[1:] == ["check", "src/impl"]
    assert command.exit_code == 1 and "invalid-explicit-return" in command.output_tail


def test_a_missing_tool_is_a_failed_check_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _project(tmp_path / "p", TYPE_ERROR)
    verify_root = _types_task(tmp_path / "t")
    missing = str(tmp_path / "no-such-dir" / "tool")
    real_which = shutil.which

    def which(name: str, *args: Any, **kwargs: Any) -> str | None:  # only ty and ruff are missing (not git)
        return missing if name in ("ty", "ruff") else real_which(name, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", which)
    for check in (
        FastCheck("ty", "ty"),
        FastCheck("ruff-lint", "ruff-lint"),
        FastCheck("ruff-format", "ruff-format"),
    ):
        result = check.run(root, [MODULE], 30)
        assert (result.applicable, result.failed, result.exit_code) == (True, True, NOT_STARTED_EXIT)
        assert (
            result.items == [f"{check.name}:exit 127"]
            and tr.item(result.items[0]) == f"{check.name}:exit_127"
        )
    name, code, _, out = cli._run_check("ty", [missing, "check"], root)
    assert (name, code) == ("ty", NOT_STARTED_EXIT) and out.startswith("not started: tool")
    gate_code, ran, _ = _gate(monkeypatch, root)
    assert gate_code == cli.EXIT_FAIL
    assert ran == {n: (NOT_STARTED_EXIT, ran[n][1]) for n in ("ruff-format", "ruff-lint", "ty")}
    (command,) = verify(verify_root, "T01").record.commands
    assert command.exit_code == NOT_STARTED_EXIT and "not started: tool" in command.output_tail


# ======================================================================================================= S3


def _i10() -> ModuleType:
    """I10's pinned-file helpers (the set of pinned files and the bytes at commit 0735158)."""
    spec = importlib.util.spec_from_file_location(
        "i10_ty_advisory", ROOT / "tests/unit/test_i10_ty_advisory.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _packages(text: str) -> dict[str, dict[str, Any]]:
    return {p["name"]: p for p in tomllib.loads(text)["package"]}


def test_the_pinned_files_are_unchanged_except_the_lock() -> None:
    i10 = _i10()
    pinned = sorted(i10.pinned_files())
    assert LOCK in pinned
    golden = i10.blobs_at(i10.PINNED_AT, pinned)
    changed = [p for p in pinned if golden[p] is None or _sha((ROOT / p).read_bytes()) != _sha(golden[p])]
    # besides the lock, only the changes recorded with their exact digest as a human decision (M17)
    assert [p for p in changed if not accepted_pins.accepted(p, (ROOT / p).read_bytes())] == [LOCK]
    assert _sha((ROOT / LOCK).read_bytes()) == LOCK_SHA256_AFTER_V09  # I11's lock, G15's mcp, V09's Linux
    assert set(I11_FILES).isdisjoint(pinned)


def test_the_lock_differs_from_0735158_only_by_the_ty_pin_and_the_mypy_removal() -> None:
    i10 = _i10()
    before_text = i10.blobs_at(i10.PINNED_AT, [LOCK])[LOCK]
    assert before_text is not None
    before = _packages(before_text.decode())
    g15 = i10.blobs_at(G15_LOCK_COMMIT, [LOCK])[LOCK]
    assert g15 is not None and _sha(g15) == LOCK_SHA256_AFTER_G15
    after = _packages(g15.decode())
    assert set(after) - set(before) == LOCK_ADDED
    assert set(before) - set(after) == LOCK_REMOVED
    differ = sorted(n for n in set(before) & set(after) if before[n] != after[n])
    assert differ == ["mlops-factory"]
    old, new = before["mlops-factory"], after["mlops-factory"]

    def dev(entry: dict[str, Any]) -> tuple[list[Any], list[Any]]:
        return entry["dev-dependencies"]["dev"], entry["metadata"]["requires-dev"]["dev"]

    without = {k: v for k, v in new.items() if k not in ("dev-dependencies", "metadata")}
    # G15: the project's own dependencies gained mcp, and nothing else
    without["dependencies"] = [d for d in without["dependencies"] if d["name"] != "mcp"]
    assert without == {k: v for k, v in old.items() if k not in ("dev-dependencies", "metadata")}
    for old_list, new_list in zip(dev(old), dev(new), strict=True):
        assert [d for d in old_list if d["name"] != "mypy"] == [d for d in new_list if d["name"] != "ty"]
        assert {d["name"] for d in new_list} - {d["name"] for d in old_list} == {"ty"}


def test_the_human_decision_and_what_it_invalidates_are_recorded() -> None:
    row = next(line for line in DECISION.read_text(encoding="utf-8").splitlines() if "I10・I11" in line)
    for words in ("mypyを依存から削除", "`uv.lock`が変わり", "stage cache", "候補の由来", "受容"):
        assert words in row, words
    # the evaluator's files and the cases are not covered by the decision (S3's first test keeps them)
    assert "評価器の構成fileとcaseのpackageの変更は、この承認に含まれない" in row
    # the stage caches it invalidates: every stage of every pipeline has uv.lock among its code dependencies
    specs = sorted((ROOT / "pipelines").glob("*/pipeline.yaml"))
    assert specs
    for spec in specs:
        doc = yaml.safe_load(spec.read_text(encoding="utf-8"))
        common = doc.get("common_code_deps") or []
        assert all(LOCK in common or LOCK in (stage.get("code_deps") or []) for stage in doc["stages"]), spec
    # the fixed candidates' provenance: the reproduction compares the candidate's recorded lock digest
    repro = (ROOT / "src/mlops_factory/bench/repro.py").read_text(encoding="utf-8")
    assert '"candidate_uv_lock", candidate.get("uv_lock")' in repro and "uv.lock" in INVALIDATED[1]


def test_ty_is_installed_next_to_the_interpreter() -> None:
    assert shutil.which("ty", path=str(Path(sys.executable).parent)) is not None


def _macos_files(entry: dict[str, Any]) -> list[tuple[str, str]]:
    """The macOS and platform-independent wheels and the sdist of a lock entry (url name, hash)."""
    files = [
        (w["url"].rsplit("/", 1)[1], w.get("hash", ""))
        for w in entry.get("wheels", [])
        if "linux" not in w["url"].rsplit("/", 1)[1]
    ]
    if entry.get("sdist"):
        files.append(("sdist", entry["sdist"].get("hash", "")))
    return sorted(files)


# the two environments the lock resolved before V09: what each of them installs must not change
_DARWIN = [
    {
        "sys_platform": "darwin",
        "platform_machine": machine,
        "platform_system": "Darwin",
        "os_name": "posix",
        "python_version": "3.12",
        "python_full_version": "3.12.9",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
        "extra": "",
    }
    for machine in ("arm64", "x86_64")
]


def _edges(entry: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Every dependency edge of a lock entry: (section, name, marker), sorted."""
    out = [("dependencies", d["name"], d.get("marker", "")) for d in entry.get("dependencies", [])]
    for section in ("optional-dependencies", "dev-dependencies"):
        for group, deps in entry.get(section, {}).items():
            out.extend((f"{section}.{group}", d["name"], d.get("marker", "")) for d in deps)
    return sorted(out)


def _per_mac(marker: str) -> tuple[bool, ...]:
    """Whether the marker holds on each Mac (Apple silicon, Intel); an empty marker always holds."""
    from packaging.markers import Marker

    return tuple(not marker or Marker(marker).evaluate(env) for env in _DARWIN)


def macos_install_problems(before: dict[str, dict[str, Any]], after: dict[str, dict[str, Any]]) -> list[str]:
    """Why `after` would install something else on a Mac than `before` (empty when nothing changes there)."""
    problems = [f"{n} left the lock" for n in sorted(set(before) - set(after))]
    added = set(after) - set(before)
    for name in sorted(set(before) & set(after)):
        if before[name]["version"] != after[name]["version"]:
            problems.append(f"{name}: version changed")
        if _macos_files(before[name]) != _macos_files(after[name]):
            problems.append(f"{name}: macOS wheels or sdist changed")
        old = {(sec, dep): _per_mac(m) for sec, dep, m in _edges(before[name])}
        new = {(sec, dep): _per_mac(m) for sec, dep, m in _edges(after[name]) if dep not in added}
        if new != old:
            problems.append(f"{name}: what a Mac installs through its dependencies changed")
        for _sec, dep, marker in _edges(after[name]):
            if dep in added and any(_per_mac(marker)):
                problems.append(f"{name} -> {dep} (added) holds on a Mac: {marker!r}")
    return problems


def test_the_v09_lock_keeps_the_macos_resolution() -> None:
    """V09 added Linux arm64 to the lock with no version change. Per Mac (Apple silicon and Intel, by marker
    evaluation): no package left, no version changed, every package keeps its macOS wheels and sdist with
    their hashes, every edge between packages the lock had before holds on exactly the same Macs, and no edge
    into an added package (the CUDA build torch resolves to on Linux aarch64) holds on any Mac."""
    i10 = _i10()
    g15 = i10.blobs_at(G15_LOCK_COMMIT, [LOCK])[LOCK]
    assert g15 is not None and _sha(g15) == LOCK_SHA256_AFTER_G15
    before = _packages(g15.decode())
    now_text = (ROOT / LOCK).read_text(encoding="utf-8")
    after = _packages(now_text)
    assert set(after) - set(before), "the Linux-only packages of torch's Linux build"
    assert sum(len(_edges(e)) for e in before.values()) > 100  # the comparison has edges to compare
    assert macos_install_problems(before, after) == []
    markers = tomllib.loads(now_text)["resolution-markers"]
    assert "platform_machine == 'aarch64' and sys_platform == 'linux'" in markers
    assert len(markers) == 3


def test_the_v09_lock_check_catches_a_change_for_a_mac() -> None:
    """The two mutations of the V09 review fail the check: torch widened from Apple silicon to every Mac, and
    an edge into an added package whose marker also holds on a Mac."""
    torch = {"name": "torch", "version": "2.9.0"}
    old = {
        "mlops-factory": {
            "name": "mlops-factory",
            "version": "0",
            "dependencies": [{"name": "torch", "marker": "platform_machine == 'arm64'"}],
        },
        "torch": torch,
    }
    widened = {
        **old,
        "mlops-factory": {
            **old["mlops-factory"],
            "dependencies": [{"name": "torch", "marker": "sys_platform == 'darwin'"}],
        },
    }
    assert macos_install_problems(old, widened)
    linux_only = {
        **old,
        "torch": {
            **torch,
            "dependencies": [
                {"name": "triton", "marker": "platform_machine == 'aarch64' and sys_platform == 'linux'"}
            ],
        },
        "triton": {"name": "triton", "version": "3"},
    }
    assert macos_install_problems(old, linux_only) == []
    leaky = {
        **linux_only,
        "torch": {
            **torch,
            "dependencies": [
                {"name": "triton", "marker": "platform_machine == 'aarch64' or sys_platform == 'darwin'"}
            ],
        },
    }
    assert macos_install_problems(old, leaky)
