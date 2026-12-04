"""A short preflight before a long verification: the static checks and the document tests (I06, ADR-0078).

Usage (from the project root; nothing uses the network):

    make preflight                                         # WORKERS=auto
    uv run --frozen python scripts/dev/preflight.py --workers 4
    uv run --frozen python scripts/dev/preflight.py --list # the selected tests, runs nothing

It runs two steps, one after the other, and always both (a failure of the first does not hide the
second):

1. `factory check --static`: format, lint, types and schema; no pytest.
2. pytest over the document tests of `tests/unit`, with the offline markers and the child environment
   that `factory verify` gives its children.

The document tests are derived, not listed by hand (`derive`): every file of `tests/unit` that matches a
guard glob (`GUARD_GLOBS`) is selected whole; in the other files, a test is selected when its code (not a
comment or a docstring) names a document tree or a document file (`DOC_READ`), directly or through a
module-level constant, helper or fixture, unless it reaches code that runs the console toolchain
(`CONSOLE_RUN`: one Vitest run takes about the whole preflight budget; verify and the regression still
run those tests). A new test that reads the documents is picked up without editing this script.

**This is not a verification.** It writes no evidence, records nothing in the ledger and does not change
a task's state; `make verify TASK=<ID>` is still required. It only finds the cheap failures (a document
test, a lint error) before a run that takes tens of minutes.

The number of skipped selected tests is printed at the end (from a JUnit report pytest writes into a
temporary directory outside the project), and the skipped tests of guard files are named: a skipped test
checked nothing.

Exit codes: 0 both steps passed; 1 a step failed; 2 a usage error (argparse); 3 nothing was selected (the
derivation is broken); 130 interrupted.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path

# the same environment `factory verify` and `factory check` give their children (FACTORY_NO_NETWORK=1)
from mlops_factory.harness.tasks import child_env

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = "tests/unit"
# equal to mlops_factory.contracts.tasks.OFFLINE_MARKER_EXPR (tests/unit/test_i06_preflight.py); the script
# imports nothing from the project but the child environment
MARKERS = "not network and not real_claude and not real_codex and not real_opencode and not isolated"

# Code reads the documents when (matched against the code with comments and docstrings removed, so a
# document named only in prose does not select a test):
# - its text names a `layout` constant of a document place, a top-level document, the materials map or the
#   Makefile (`DOC_NAMES`);
# - a path built with `/` or `joinpath` from the repository root has a `docs` or `tasks` component
#   (`"docs"`, `"docs/dev/..."`, `"tasks/*.yaml"`). The root is a constant (an upper-case name such as
#   `ROOT` or `REPO`) or an expression of `__file__`; a path from anything else (`tmp_path`, a `root`
#   parameter, `paths.lineage`) is a fixture tree or a store, not the repository's documents;
# - a string outside such a path is a `docs/...` or `tasks/...` path ("docs/dev/PLAN.md" in a list);
# - it calls a reader of the task definitions (`TASK_READERS`) on the repository root, or starts `make`
#   (an argv whose first element is "make").
DOC_NAMES = re.compile(
    r"\b(?:DOCS(?:_USER|_DEV|_DESIGN)?|PLAN_INDEX|PLAN_DIR|STATUS_DOC|TRACEABILITY_DOC|ADR_DIR|HANDOFF_DIR"
    r"|REPORT_DIR|REPORT_CARDS_DIR|USER_GUIDES_DIR|USER_RUNBOOKS_DIR|DATA_CARDS_DIR|HUMAN_DECISIONS"
    r"|VERIFICATION_REPORT|RESEARCH_REPORT)\b"
    r"|\b(?:README|CLAUDE|MLOPS_FACTORY|ARCHITECTURE|DEVELOPMENT)\.md\b"
    r"|\bmaterials\.(?:yaml|md|load|MAP_PATH)\b"
    r"|[\"']Makefile[\"']"
)
DOC_PART = re.compile(r"(?:docs|tasks)(?:/.*)?")
TASK_READERS = frozenset({"load_task", "load_tasks", "all_tasks"})

# Code runs the console toolchain: it calls `run_vitest` or `require_toolchain`, or starts a process whose
# argv begins with "npm" or "npx". Outside the guard files, a test that reaches such code is not a
# preflight test even when it also reads a document: one Vitest run of a console copy takes about a
# minute, the whole budget of the preflight. `make verify` and the regression still run it.
CONSOLE_CALLS = frozenset({"run_vitest", "require_toolchain"})
CONSOLE_ARGV0 = frozenset({"npm", "npx"})

# always selected: the tests whose whole purpose is the documents and the plan
GUARD_GLOBS = (
    "test_k*.py",
    "test_docs*.py",
    "test_m*_plan.py",
    "test_materials.py",
    "test_architecture_boundaries.py",
    "test_h1*_foundation.py",
)

EXIT_USAGE = 2  # argparse: a usage error
EXIT_NOTHING_SELECTED = 3

NOT_EVIDENCE = (
    "preflight is NOT a verification: it writes no evidence and changes no task state; "
    "`make verify TASK=<ID>` is still required."
)

# (step name, argv, root) -> exit code
Runner = Callable[[str, list[str], Path], int]


def derive(root: Path) -> list[str]:
    """The document tests of `tests/unit` as pytest targets relative to `root`, in sorted file order.

    A guard file is a whole target. In any other file, a test is a target when its code reads the
    documents, directly or through a module-level name (a constant, a helper or a fixture) whose code does,
    and it does not reach code that runs the console toolchain (`CONSOLE_RUN`) in the same way; a file
    whose tests are all targets is one target. A file that does not parse is a whole target
    (pytest then reports why).
    """
    selected: list[str] = []
    for path in sorted((root / TEST_DIR).glob("test_*.py")):
        rel = path.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(path.name, g) for g in GUARD_GLOBS):
            selected.append(rel)
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            selected.append(rel)
            continue
        tests, chosen = _document_tests(tree)
        if chosen and chosen == set(tests):
            selected.append(rel)
        else:
            selected += [f"{rel}::{name}" for name in tests if name in chosen]
    return selected


def _strip_docstrings(tree: ast.Module) -> None:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            text = first.value if isinstance(first, ast.Expr) else None
            if isinstance(text, ast.Constant) and isinstance(text.value, str):
                node.body[0] = ast.Pass()


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
        targets = [node.target]
    return [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]


def _called(node: ast.Call) -> str:
    func = node.func
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _used_names(node: ast.AST) -> set[str]:
    """Names the code uses: variables, parameters (fixtures) and `usefixtures("name")` arguments."""
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    used |= {a.arg for n in ast.walk(node) if isinstance(n, ast.arguments) for a in (*n.posonlyargs, *n.args)}
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and _called(call) == "usefixtures":
            used |= {a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
    return used


def _path_parts(node: ast.expr) -> tuple[ast.expr, list[ast.expr]] | None:
    """(base, parts) of `base / a / b` or `base.joinpath(a, b)`; None for any other expression."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        inner = _path_parts(node.left)
        base, parts = inner if inner else (node.left, [])
        return base, [*parts, node.right]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "joinpath":
        inner = _path_parts(node.func.value)
        base, parts = inner if inner else (node.func.value, [])
        return base, [*parts, *node.args]
    return None


def _is_doc_part(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and bool(DOC_PART.fullmatch(node.value))
    )


def _repository_root(base: ast.expr) -> bool:
    if isinstance(base, ast.Name):
        return base.id.isupper()
    if isinstance(base, ast.Attribute) and base.attr.isupper():
        return True
    return "__file__" in ast.unparse(base)


def _reads_documents(stmt: ast.stmt) -> bool:
    if DOC_NAMES.search(ast.unparse(stmt)):
        return True
    elsewhere: set[int] = set()  # the string parts of paths that do not start at the repository root
    for node in ast.walk(stmt):
        if isinstance(node, (ast.BinOp, ast.Call)) and (path := _path_parts(node)):
            base, parts = path
            if not _repository_root(base):
                elsewhere |= {id(p) for p in parts}
    for node in ast.walk(stmt):
        if _is_doc_part(node) and "/" in str(getattr(node, "value", "")) and id(node) not in elsewhere:
            return True  # "docs/dev/PLAN.md", "tasks/*.yaml" as a string
        if isinstance(node, (ast.BinOp, ast.Call)) and (path := _path_parts(node)):
            base, parts = path
            if _repository_root(base) and any(_is_doc_part(p) for p in parts):
                return True
        if isinstance(node, ast.Call):
            if _called(node) in TASK_READERS and (not node.args or _repository_root(node.args[0])):
                return True
            argv = node.args[0] if node.args else None
            if isinstance(argv, (ast.List, ast.Tuple)) and argv.elts:
                first = argv.elts[0]
                if isinstance(first, ast.Constant) and first.value == "make":
                    return True
    return False


def _runs_console(stmt: ast.stmt) -> bool:
    for node in ast.walk(stmt):
        if isinstance(node, ast.Call):
            if _called(node) in CONSOLE_CALLS:
                return True
            argv = node.args[0] if node.args else None
            if isinstance(argv, (ast.List, ast.Tuple)) and argv.elts:
                first = argv.elts[0]
                if isinstance(first, ast.Constant) and first.value in CONSOLE_ARGV0:
                    return True
    return False


def _reaching(defs: list[tuple[list[str], ast.stmt]], found_in: Callable[[ast.stmt], bool]) -> set[str]:
    """The module-level names whose code satisfies `found_in`, directly or through other such names."""
    found = {n for names, stmt in defs if found_in(stmt) for n in names}
    # follow module-level names (helpers calling helpers, fixtures of fixtures) until nothing changes
    while more := {n for names, stmt in defs if _used_names(stmt) & found for n in names} - found:
        found |= more
    return found


def _autouse(stmt: ast.stmt) -> bool:
    return isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
        isinstance(d, ast.Call) and any(k.arg == "autouse" for k in d.keywords) for d in stmt.decorator_list
    )


def _document_tests(tree: ast.Module) -> tuple[list[str], set[str]]:
    """(the test names of the module, the test names that are document tests)."""
    _strip_docstrings(tree)
    defs = [(names, stmt) for stmt in tree.body if (names := _bound_names(stmt))]
    tests = [
        stmt.name
        for stmt in tree.body
        if (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test"))
        or (isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"))
    ]
    reads, runs = _reaching(defs, _reads_documents), _reaching(defs, _runs_console)
    # what every test of the module uses: `pytestmark` and the autouse fixtures
    shared = {"pytestmark"} | {n for names, stmt in defs if _autouse(stmt) for n in names}
    if shared & reads:
        reads |= set(tests)
    if shared & runs:
        runs |= set(tests)
    return tests, (reads - runs) & set(tests)


def steps(workers: str, files: Sequence[str], report: Path) -> list[tuple[str, list[str]]]:
    py = sys.executable
    return [
        ("static", [py, "-m", "mlops_factory.cli.main", "check", "--static"]),
        (
            "doc-tests",
            [py, "-m", "pytest", "-q", "-n", workers, "-m", MARKERS, f"--junitxml={report}", *files],
        ),
    ]


def skipped_tests(report: Path) -> list[str] | None:
    """`module::test` of every skipped test in the JUnit report pytest wrote; None when there is none."""
    try:
        cases = ET.parse(report).getroot().iter("testcase")  # noqa: S314  (written by the pytest run started here)
    except (OSError, ET.ParseError):
        return None
    return [
        f"{case.get('classname', '')}::{case.get('name', '')}"
        for case in cases
        if case.find("skipped") is not None
    ]


def in_guard_file(test: str) -> bool:
    """Whether a `classname::name` of the report is in a guard file (its module part is test_*)."""
    module = next((part for part in test.partition("::")[0].split(".") if part.startswith("test_")), "")
    return bool(module) and any(fnmatch.fnmatch(f"{module}.py", g) for g in GUARD_GLOBS)


def say(line: str) -> None:
    # flushed, so that the lines keep their place among the output of the child processes
    print(line, flush=True)


def run_subprocess(name: str, argv: list[str], root: Path) -> int:
    return subprocess.run(argv, cwd=root, env=child_env(), check=False).returncode


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = ROOT,
    runner: Runner = run_subprocess,
    out: Callable[[str], None] = say,
) -> int:
    parser = argparse.ArgumentParser(description="static checks and document tests; not a verification")
    parser.add_argument("--workers", default="auto", help="pytest-xdist workers for the document tests")
    parser.add_argument("--list", action="store_true", help="print the selected test targets and run nothing")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # a usage error (2) or --help (0)
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    files = derive(root)
    if args.list:
        for f in files:
            out(f)
        return 0 if files else EXIT_NOTHING_SELECTED
    if not files:
        out(f"preflight: no document test was selected under {TEST_DIR} (the derivation is broken)")
        return EXIT_NOTHING_SELECTED

    out(NOT_EVIDENCE)
    n_files = len({f.partition("::")[0] for f in files})
    out(f"preflight: {len(files)} document test targets in {n_files} files (`--list` prints them)")
    results: list[tuple[str, int]] = []
    with tempfile.TemporaryDirectory(prefix="preflight-") as tmp:
        report = Path(tmp) / "doc-tests.xml"  # outside the project; removed at the end
        try:
            for name, cmd in steps(args.workers, files, report):
                out(f"preflight: running {name}")
                results.append((name, runner(name, cmd, root)))
        except KeyboardInterrupt:
            out("preflight: interrupted")
            out(NOT_EVIDENCE)
            return 130
        skipped = skipped_tests(report)
    for name, code in results:
        out(f"[{'ok  ' if code == 0 else 'FAIL'}] {name:<10} exit={code}")
    if skipped is None:
        out("preflight: the number of skipped tests is unknown (pytest wrote no report)")
    else:
        out(f"preflight: {len(skipped)} selected tests were skipped (a skipped test checked nothing)")
        guarded = [t for t in skipped if in_guard_file(t)]
        if guarded:
            shown = ", ".join(guarded[:5]) + (" ..." if len(guarded) > 5 else "")
            out(f"preflight: {len(guarded)} skipped tests are in guard files: {shown}")
    out(NOT_EVIDENCE)
    return 0 if all(code == 0 for _, code in results) else 1


if __name__ == "__main__":
    sys.exit(main())
