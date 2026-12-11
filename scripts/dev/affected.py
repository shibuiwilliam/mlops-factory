"""Run only the tests that a change affects (H21, ADR-0089 decision 4). A development shortcut.

Usage (from the project root; nothing uses the network):

    make test-changed                                    # changes against HEAD, plus untracked files
    make test-changed BASE=main                          # changes against a revision, plus untracked
    uv run --frozen python scripts/dev/affected.py --list          # selected tests and why, runs nothing
    make test-changed DIRECT=1                           # --direct: the narrower set for the edit loop
    uv run --frozen python scripts/dev/affected.py src/... docs/...   # these paths, whatever git says

The selection leans to more tests: when a rule cannot tell, it selects more, and a kind of change that no
rule knows selects every test.

- **Python under `src/` or `scripts/`**: an `ast` import graph (absolute and relative imports, imports inside
  functions and inside code strings that a child process runs, module names in strings,
  `import_module(f"mlops_factory.x.{...}")`, `case_module`, script paths, `factory`/`make` command lines). A
  test is selected when it depends on the changed module directly or transitively, when its source mentions
  the module's dotted name or file path, or when it walks the source tree. A module no test is found for
  selects everything.
- **`docs/**`, `*.md`, `tasks/**/*.{yaml,json}`**: the document tests preflight derives, and the tests that
  mention the path or one of its directories.
- **`contracts/`, `assets/`, `pipelines/`, `plugins/`**: the tests that mention the file or its directory, and
  the tests that depend on a source module that does.
- **`console/`**: the tests that mention the console.
- **`tests/**/test_*.py`**: the file itself (and tests that mention it or walk the tests). A `conftest.py`,
  any other file under `tests/`, `pyproject.toml`, `uv.lock`, a Makefile change beyond comments, and every
  unknown kind of file: everything.

A test that lists files with `git ls-files` walks the whole repository. A changed test file whose tests all
carry a marker the offline expression excludes is named in the output: those tests did not run.

**`--direct`** is narrower, for the edit loop: only tests that import a changed module directly, name it
(dotted name or path) in a string or are the changed test, plus the document tests for a document change. It
does not follow transitive imports, walk trees or select everything; a change that would, is named in the
output, and selecting nothing exits 5.

The graph is static: a test that reaches a module only through a name built at run time can be missed.
**This is not a verification.** It writes no evidence, records nothing in the ledger and does not change a
task's state; `make verify TASK=<ID>` and the regression are still required.

Exit codes: pytest's own (0 passed, 1 failed, 5 nothing was collected, or `--direct` selected nothing); 0
also when nothing changed; 2 a usage error (an unknown revision, a path outside the project); 130
interrupted.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath
from types import ModuleType

SCRIPTS_DEV = Path(__file__).resolve().parent
ROOT = SCRIPTS_DEV.parents[1]


def _load_preflight() -> ModuleType:
    # scripts/dev is not a package; preflight owns the derivation of the document tests and the markers
    spec = importlib.util.spec_from_file_location("affected_preflight", SCRIPTS_DEV / "preflight.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preflight = _load_preflight()

NOT_EVIDENCE = (
    "test-changed is NOT a verification: it writes no evidence and changes no task state; "
    "`make verify TASK=<ID>` and the regression are still required."
)

NARROWER = (
    "test-changed --direct is narrower than the default: only direct imports, names in strings, changed "
    "tests and document tests. Run it without --direct before a verification."
)

PACKAGE = "mlops_factory"
CLI_MODULE = "mlops_factory.cli.main"
CASES_PACKAGE = "mlops_factory.cases"
EVERYTHING_FILES = frozenset({"pyproject.toml", "uv.lock"})
DATA_DIRS = ("contracts", "assets", "pipelines", "plugins")
# file names too common to identify one file when a test names only the file
GENERIC_NAMES = frozenset({"__init__.py", "main.py", "cli.py", "base.py", "README.md"})
MODULE_STRING = re.compile(rf"{PACKAGE}(?:\.\w+)+(?::\w+)?")
MODULE_HEAD = re.compile(rf"{PACKAGE}(?:\.\w+)+\.")  # the constant start of f"mlops_factory.x.{name}"
PATH_STRING = re.compile(r"[\w.\-]+(?:/[\w.\-]+)*/?")
WALKERS = frozenset({"rglob", "glob", "iterdir", "walk", "take_snapshot"})
PROGRAMS = frozenset({"factory", "make"})  # argv[0] of a command line that reaches the CLI
# markers the offline expression excludes: "not network and not real_claude ..."
EXCLUDED_MARKS = frozenset(re.findall(r"\bnot (\w+)", preflight.MARKERS))
# an import statement in a code string that does not parse (a template, a fragment of an f-string)
IMPORT_LINE = re.compile(
    r"(?:^|;)[ \t]*(?:from[ \t]+(mlops_factory[\w.]*)[ \t]+import[ \t]+(\([^)]*\)?|[^\n;#]+)"
    r"|import[ \t]+([\w.][\w. \t,]*))",
    re.MULTILINE,
)
EXIT_NOTHING_RAN = 5  # pytest's own "no tests were collected"
EXIT_USAGE = 2

# (argv, root) -> exit code
Runner = Callable[[list[str], Path], int]


# --- facts of one Python file ----------------------------------------------------------------------------


@dataclass
class Facts:
    text: str = ""
    imports: set[str] = field(default_factory=set)  # dotted names, not yet resolved against the project
    prefixes: set[str] = field(default_factory=set)  # every module below these is imported
    strings: set[str] = field(default_factory=set)  # string constants and `a / "b" / "c"` paths
    walks: set[str] = field(default_factory=set)  # repository directories it enumerates ("" is the root)
    parsed: bool = True


def _constant(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def facts_of(text: str, package: Sequence[str], rel: str = "") -> Facts:
    """What one file imports, names and walks. `package` is the dotted package of its relative imports and
    `rel` its project-relative path (what `__file__` is)."""
    facts = Facts(text=text)
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        facts.parsed = False
        return facts
    facts.walks = _walked(tree, rel)
    inner: set[int] = set()  # the nodes of a path chain already read from its outermost node
    for node in ast.walk(tree):
        if id(node) in inner:
            continue
        if isinstance(node, ast.Import):
            facts.imports.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = list(package[: max(len(package) - node.level + 1, 0)]) if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            if module:
                facts.imports.add(module)
                # a name imported from a package is a submodule when such a module exists (resolved later)
                facts.imports.update(f"{module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            facts.strings.add(node.value)
            if MODULE_STRING.fullmatch(node.value):
                facts.imports.add(node.value.partition(":")[0])
            elif "import" in node.value and PACKAGE in node.value:
                _add_code(facts, node.value)
        elif isinstance(node, ast.JoinedStr):
            head = _constant(node.values[0]) if node.values else None
            if head and len(node.values) > 1 and MODULE_HEAD.fullmatch(head):
                facts.prefixes.add(head.rstrip("."))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            inner |= _add_path(facts, node)
        elif isinstance(node, ast.Call):
            _add_call(facts, node)
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            words = [_constant(e) for e in node.elts]
            if words[0] in PROGRAMS or (words[0] == "uv" and "factory" in words):
                facts.imports.add(CLI_MODULE)
    return facts


def _add_code(facts: Facts, code: str) -> None:
    """What a string of Python (`python -c`, a child script) imports and names. A string that does not parse
    is read line by line for its import statements."""
    source = textwrap.dedent(code)
    child = facts_of(source, [])
    if child.parsed:
        facts.imports |= child.imports
        facts.prefixes |= child.prefixes
        facts.strings |= child.strings
        return
    for module, names, plain in IMPORT_LINE.findall(source):
        if module:
            facts.imports.add(module)
            words = (n.split() for n in names.strip("() \t\n").split(","))
            facts.imports.update(f"{module}.{w[0]}" for w in words if w and w[0].isidentifier())
        facts.imports.update(w[0] for n in plain.split(",") if (w := n.split()))


def _add_path(facts: Facts, node: ast.BinOp) -> set[int]:
    """Add the paths `base / "a" / x / "b"` spells: "a" (what it starts with below the base) and "b" (a file
    named after a variable part), never each component alone. Returns the ids of the nodes consumed."""
    split = preflight._path_parts(node)
    assert split is not None  # a `/` expression always splits
    base, parts = split
    runs: list[list[str]] = [[]]
    if (first := _constant(base)) is not None:
        runs[0].append(first)
    for part in parts:
        text = _constant(part)
        if text is None:
            runs.append([])
        else:
            runs[-1].append(text)
    facts.strings.update("/".join(run) for run in runs if run)
    consumed = {id(base), *(id(p) for p in parts if _constant(p) is not None)}
    left = node.left
    while isinstance(left, ast.BinOp) and isinstance(left.op, ast.Div):
        consumed.add(id(left))
        left = left.left
    if _constant(base) is None:
        consumed.discard(id(base))  # an expression of its own, e.g. `load("a.yaml") / "b"`
    return consumed


def _add_call(facts: Facts, node: ast.Call) -> None:
    name = preflight._called(node)
    if name == "case_module":
        packages = [_constant(k.value) for k in node.keywords if k.arg == "package"]
        facts.prefixes.add(next((p for p in packages if p), CASES_PACKAGE))
    elif name == "joinpath":
        parts = [_constant(a) for a in node.args]
        if parts and all(p is not None for p in parts):
            facts.strings.add("/".join(p for p in parts if p is not None))


def _walked(tree: ast.Module, rel: str) -> set[str]:
    """The repository directories the code enumerates: the receiver of rglob/glob/iterdir and the argument
    of os.walk/take_snapshot, when it is built from `__file__`, a module-level path constant or an unknown
    upper-case name (taken as the root). Paths from variables such as `tmp_path` are fixture trees."""
    constants: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            constants[stmt.targets[0].id] = stmt.value
    found: set[str] = set()
    for node in ast.walk(tree):
        if _constant(node) == "ls-files":
            found.add("")  # `git ls-files` lists the repository, whatever pathspec follows
        if not isinstance(node, ast.Call):
            continue
        name = preflight._called(node)
        if name not in WALKERS:
            continue
        func = node.func
        pattern = None
        if name == "take_snapshot" or (name == "walk" and _is_name(func, "os")):
            target = node.args[0] if node.args else None
        elif isinstance(func, ast.Attribute) and name != "walk":
            target = func.value
            pattern = _constant(node.args[0]) if node.args else None
        else:
            continue
        base = _repository_path(target, constants, rel, set()) if target is not None else None
        if base is None:
            continue
        for part in (pattern or "").split("/")[:-1]:  # the fixed directories at the start of a glob
            if any(c in part for c in "*?["):
                break
            base = f"{base}/{part}" if base else part
        found.add(base)
    return found


def _is_name(func: ast.expr, name: str) -> bool:
    return isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == name


def _repository_path(node: ast.expr, constants: dict[str, ast.expr], rel: str, seen: set[str]) -> str | None:
    """The project-relative directory an expression stands for, or None when it is not one. A part that is
    not a constant ends the path (the walk covers what is below the known start)."""
    if isinstance(node, ast.Name):
        if node.id in constants and node.id not in seen:
            return _repository_path(constants[node.id], constants, rel, seen | {node.id})
        return "" if node.id.isupper() else None
    if "__file__" in ast.unparse(node) and not isinstance(node, ast.BinOp):
        here = PurePosixPath(rel).parents  # parents[0] is the directory of the file
        match = re.search(r"parents\[(\d+)\]", ast.unparse(node))
        up = int(match.group(1)) if match else ast.unparse(node).count(".parent") - 1
        return here[up].as_posix().removeprefix(".") if 0 <= up < len(here) else ""
    if split := preflight._path_parts(node):
        head, parts = split
        path = _repository_path(head, constants, rel, seen)
        if path is None:
            return None
        for part in parts:
            named = constants.get(part.id) if isinstance(part, ast.Name) else None
            text = _constant(part if named is None else named)
            if text is None:
                break
            path = f"{path}/{text}" if path else text
        return path.rstrip("/")
    return None


def excluded_marks(text: str) -> set[str]:
    """The excluding markers of a test file when every one of its tests carries one (module `pytestmark`,
    class or function decorators, module-level marker aliases); empty when at least one test can run."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    aliases: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            aliases.update({t.id: stmt.value for t in stmt.targets if isinstance(t, ast.Name)})

    def marks(node: ast.expr) -> set[str]:
        if isinstance(node, (ast.List, ast.Tuple)):
            return {m for e in node.elts for m in marks(e)}
        if isinstance(node, ast.Call):
            node = node.func
        if isinstance(node, ast.Name):
            value = aliases.get(node.id)
            return marks(value) if value is not None and not isinstance(value, ast.Name) else set()
        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "pytest.mark":
            return {node.attr} & EXCLUDED_MARKS
        return set()

    found: set[str] = set()
    runnable = False
    todo = [(stmt, marks(aliases["pytestmark"]) if "pytestmark" in aliases else set()) for stmt in tree.body]
    while todo:
        stmt, inherited = todo.pop()
        if isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            own = inherited.union(*(marks(d) for d in stmt.decorator_list))
            todo += [(inner, own) for inner in stmt.body]
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test"):
            own = inherited.union(*(marks(d) for d in stmt.decorator_list))
            found |= own
            runnable = runnable or not own
    return set() if runnable else found


# --- the project -----------------------------------------------------------------------------------------


def module_of(path: str) -> str | None:
    """The dotted name of a Python file under `src/` or `scripts/`; None for any other path."""
    pure = PurePosixPath(path)
    if pure.suffix != ".py" or len(pure.parts) < 2 or pure.parts[0] not in ("src", "scripts"):
        return None
    parts = list(pure.with_suffix("").parts)
    if parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or None


class Project:
    """The Python files of one tree and what depends on what."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._names: dict[frozenset[str], tuple[set[str], dict[str, str]]] = {}

    def _read(self, path: Path) -> Facts:
        rel = path.relative_to(self.root)
        parts = list(rel.with_suffix("").parts)
        if parts[0] == "src":
            parts = parts[1:]
        package = parts[:-1]  # for `__init__.py` too: its own package
        return facts_of(path.read_text(encoding="utf-8", errors="replace"), package, rel.as_posix())

    def _python(self, top: str) -> list[Path]:
        return sorted(p for p in (self.root / top).rglob("*.py") if "__pycache__" not in p.parts)

    @cached_property
    def modules(self) -> dict[str, Facts]:
        """Product and script modules by dotted name."""
        found: dict[str, Facts] = {}
        for top in ("src", "scripts"):
            for path in self._python(top):
                name = module_of(path.relative_to(self.root).as_posix())
                if name:
                    found[name] = self._read(path)
        return found

    @cached_property
    def tests(self) -> dict[str, Facts]:
        """Test files by path."""
        return {
            p.relative_to(self.root).as_posix(): self._read(p)
            for p in self._python("tests")
            if p.name.startswith("test_")
        }

    @cached_property
    def conftests(self) -> dict[str, Facts]:
        """`conftest.py` files by the directory they apply to."""
        return {
            p.parent.relative_to(self.root).as_posix(): self._read(p)
            for p in self._python("tests")
            if p.name == "conftest.py"
        }

    def _known(self, extra: frozenset[str]) -> tuple[set[str], dict[str, str]]:
        """(every module name, with `extra` for deleted ones; script stem -> script module)."""
        if extra not in self._names:
            known = set(self.modules) | extra
            # a script is also importable by its stem once its directory is on sys.path
            stems = {m.rpartition(".")[2]: m for m in sorted(known) if m.startswith("scripts.")}
            self._names[extra] = (known, stems)
        return self._names[extra]

    def resolve(self, facts: Facts, extra: Iterable[str] = ()) -> set[str]:
        """The project modules a file imports, with their parent packages (importing runs them)."""
        known, stems = self._known(frozenset(extra))
        names = {stems.get(n, n) for n in facts.imports}
        for prefix in facts.prefixes:
            names.add(prefix)
            names.update(m for m in known if m.startswith(prefix + "."))
        # a script named by path ("scripts/dev/x.py", or "x.py" next to a directory constant)
        for text in facts.strings:
            if text.endswith(".py"):
                names.update(
                    m
                    for stem, m in stems.items()
                    if text == f"{stem}.py" or text.endswith(m.replace(".", "/") + ".py")
                )
        found: set[str] = set()
        for name in names:
            parts = name.split(".")
            found.update(p for i in range(len(parts)) if (p := ".".join(parts[: i + 1])) in known)
        return found

    def dependents(self, changed: set[str]) -> set[str]:
        """`changed` and every module that imports one of them, directly or transitively."""
        importers: dict[str, set[str]] = {}
        for name, facts in self.modules.items():
            parent = name.rpartition(".")[0]
            for target in self.resolve(facts, changed) | ({parent} if parent else set()):
                if target != name:
                    importers.setdefault(target, set()).add(name)
        found, todo = set(changed), list(changed)
        while todo:
            for name in importers.get(todo.pop(), ()):
                if name not in found:
                    found.add(name)
                    todo.append(name)
        return found

    @cached_property
    def _test_imports(self) -> dict[str, tuple[Facts, ...]]:
        # a test also depends on what the conftest files above it import
        return {
            test: (facts, *(c for d, c in self.conftests.items() if test.startswith(d + "/")))
            for test, facts in self.tests.items()
        }

    def tests_importing(self, modules: set[str], changed: set[str]) -> list[str]:
        return [
            test
            for test, chain in self._test_imports.items()
            if any(self.resolve(f, changed) & modules for f in chain)
        ]


# --- selection -------------------------------------------------------------------------------------------


@dataclass
class Selection:
    reasons: dict[str, list[str]] = field(default_factory=dict)  # target -> why
    everything: list[str] = field(default_factory=list)  # why every test is selected
    uncovered: list[str] = field(default_factory=list)  # `--direct`: what it leaves out

    def add(self, target: str, reason: str) -> None:
        why = self.reasons.setdefault(target, [])
        if reason not in why:
            why.append(reason)

    def merged(self) -> dict[str, list[str]]:
        """Targets in order; a node id of a file that is selected whole is folded into the file."""
        out: dict[str, list[str]] = {}
        for target in sorted(self.reasons):
            file = target.partition("::")[0]
            key = file if file in self.reasons else target
            out.setdefault(key, [])
            out[key] += [r for r in self.reasons[target] if r not in out[key]]
        return out


def _mentions(text: str, needle: str) -> bool:
    return needle in text and bool(re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", text))


def _names_of(path: str) -> list[str]:
    """How a source may write a file: its path, `parent/name` and, when it identifies it, the name."""
    pure = PurePosixPath(path)
    names = [path]
    if len(pure.parts) > 2:
        names.append("/".join(pure.parts[-2:]))
    if pure.name not in GENERIC_NAMES:
        names.append(pure.name)
    return names


def _directories_of(path: str) -> set[str]:
    return {d.as_posix() for d in PurePosixPath(path).parents if d.as_posix() != "."}


def _names_path(facts: Facts, path: str) -> str | None:
    """How the file refers to `path` or to a directory that holds it; None when it does not."""
    for name in _names_of(path):
        if _mentions(facts.text, name) or name in facts.strings:
            return name
    directories = _directories_of(path)
    for text in sorted(facts.strings):
        if PATH_STRING.fullmatch(text) and text.rstrip("/") in directories:
            return text.rstrip("/") + "/"
    return None


class Selector:
    def __init__(
        self, root: Path, makefile_before: Callable[[], str | None] = lambda: None, *, direct: bool = False
    ) -> None:
        self.project = Project(root)
        self.root = root
        self.direct = direct
        self.makefile_before = makefile_before
        self.selection = Selection()

    # --- one changed path ----------------------------------------------------------------------------

    def add(self, path: str) -> None:
        pure = PurePosixPath(path)
        top = pure.parts[0] if len(pure.parts) > 1 else ""
        if path == "Makefile":
            self._makefile()
        elif path in EVERYTHING_FILES:
            self._all(f"{path} changes the build or the test settings", path)
        elif top == "tests":
            self._test_file(path)
        elif top in ("src", "scripts"):
            if pure.suffix == ".py":
                self._module(path)
            else:
                self._all(f"{path} is not Python source; what reads it is unknown", path)
                if self.direct and pure.suffix == ".md":
                    self._document(path)
        else:
            known = False
            if top == "console":
                known = True
                self._console(path)
            if top in DATA_DIRS:
                known = True
                self._data(path)
            if top == "docs" or pure.suffix == ".md":
                known = True
                self._document(path)
            if top == "tasks" and pure.suffix in (".yaml", ".json"):
                known = True
                self._document(path)
            if not known:
                self._all(f"{path} is a kind of change no rule knows", path)

    def _all(self, reason: str, path: str | None = None) -> None:
        """Select everything; `--direct` instead notes what it leaves out and takes the tests naming it."""
        notes = self.selection.uncovered if self.direct else self.selection.everything
        if reason not in notes:
            notes.append(reason)
        if self.direct and path:
            self._naming(path)

    def _module(self, path: str) -> None:
        name = module_of(path)
        if name is None:
            self._all(f"{path} has no module name", path)
            return
        needles = [name, *(n for n in _names_of(path) if "/" in n)]
        if path.startswith("scripts/"):
            needles.append(PurePosixPath(path).name)
        if self.direct:
            self._module_direct(name, needles)
            return
        broken = sorted(m for m, f in self.project.modules.items() if not f.parsed)
        if broken:
            self._all(f"the import graph is incomplete: {broken[0]} does not parse")
        affected = self.project.dependents({name})
        found = False
        for test in self.project.tests_importing(affected, {name}):
            self.selection.add(test, f"imports {name}, directly or transitively")
            found = True
        for test, facts in self.project.tests.items():
            hit = next((n for n in needles if _mentions(facts.text, n) or n in facts.strings), None)
            if hit:
                self.selection.add(test, f"mentions {hit}")
                found = True
        # tests that walk a tree holding the file check it too; they do not count as found
        self._walkers(path)
        if not found:
            self._all(f"no test was found for {name}")

    def _module_direct(self, name: str, needles: list[str]) -> None:
        found = False
        for test, facts in self.project.tests.items():
            if name in self.project.resolve(facts, {name}):
                self.selection.add(test, f"imports {name} directly")
            elif hit := next((n for n in needles if any(_mentions(t, n) for t in facts.strings)), None):
                self.selection.add(test, f"names {hit}")
            else:
                continue
            found = True
        if not found:
            self._all(f"no test imports or names {name} directly")

    def _test_file(self, path: str) -> None:
        name = PurePosixPath(path).name
        if path.startswith("tests/support/") or name == "conftest.py":
            self._all(f"{path} is shared by tests", path)
        elif not (name.startswith("test_") and name.endswith(".py")):
            self._all(f"{path} is test data or a helper", path)
        else:
            if (self.root / path).is_file():
                self.selection.add(path, "the test file changed")
            if self.direct:
                return
            for test, facts in self.project.tests.items():
                if test != path and _mentions(facts.text, name):
                    self.selection.add(test, f"mentions {name}")
            self._walkers(path)

    def _walkers(self, path: str) -> None:
        if self.direct:
            return
        for test, facts in self.project.tests.items():
            for tree in sorted(facts.walks):
                if not tree or path.startswith(tree + "/"):
                    self.selection.add(test, f"walks {tree or 'the repository'} ({path})")
                    break

    def _document(self, path: str) -> None:
        for target in preflight.derive(self.root):
            self.selection.add(target, f"document test ({path})")
        self._naming(path)
        self._walkers(path)

    def _data(self, path: str) -> None:
        self._naming(path)
        self._walkers(path)
        if self.direct:
            return
        # product code that reads the file or its directory: whatever depends on it may see the change
        readers = {m for m, f in self.project.modules.items() if _names_path(f, path)}
        if readers:
            for test in self.project.tests_importing(self.project.dependents(readers), set()):
                self.selection.add(test, f"depends on a module that reads {path}")

    def _naming(self, path: str) -> None:
        for test, facts in self.project.tests.items():
            if self.direct:  # the file itself, in a string
                hit = next((n for n in _names_of(path) if any(_mentions(t, n) for t in facts.strings)), None)
            else:
                hit = _names_path(facts, path)
            if hit:
                self.selection.add(test, f"mentions {hit} ({path})")

    def _console(self, path: str) -> None:
        if self.direct:
            self._naming(path)
            return
        for test, facts in self.project.tests.items():
            if PurePosixPath(test).name.startswith("test_y") or "console" in facts.text.lower():
                self.selection.add(test, f"console test ({path})")

    def _makefile(self) -> None:
        before = self.makefile_before()
        current = self.root / "Makefile"
        if before is not None and current.is_file() and _recipes(before) == _recipes(current.read_text()):
            self._document("Makefile")
        else:
            self._all("Makefile changes more than comments", "Makefile")

    # --- the result ----------------------------------------------------------------------------------

    def result(self, changed: Sequence[str]) -> Selection:
        for path in changed:
            self.add(path)
        if changed and not (self.direct or self.selection.reasons or self.selection.everything):
            self._all("the rules selected no test for a change")
        if self.selection.everything:
            for test in self.project.tests:
                self.selection.add(test, f"everything: {self.selection.everything[0]}")
        return self.selection


def _recipes(makefile: str) -> list[str]:
    """A Makefile without comment lines, blank lines and `##` target descriptions."""
    return [
        re.sub(r"\s+##.*$", "", line).rstrip()
        for line in makefile.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def select(
    root: Path,
    changed: Sequence[str],
    makefile_before: Callable[[], str | None] = lambda: None,
    *,
    direct: bool = False,
) -> Selection:
    return Selector(root, makefile_before, direct=direct).result(changed)


# --- changed files ---------------------------------------------------------------------------------------


def _git(root: Path, *args: str) -> str | None:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    return done.stdout if done.returncode == 0 else None


def changed_files(root: Path, base: str) -> list[str] | None:
    """Files that differ from `base` plus untracked ones (a rename is both names); None when git fails."""
    diff = _git(root, "diff", "--name-only", "--no-renames", "--relative", "-z", base, "--")
    new = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if diff is None or new is None:
        return None
    return sorted({p for p in (diff + new).split("\0") if p})


def explicit_paths(root: Path, paths: Sequence[str]) -> list[str]:
    """Project-relative paths; a directory stands for its files. ValueError for a path outside the root."""
    found: set[str] = set()
    for given in paths:
        path = (root / given).resolve()
        rel = path.relative_to(root.resolve())
        if path.is_dir():
            found.update(
                p.relative_to(root.resolve()).as_posix()
                for p in path.rglob("*")
                if p.is_file() and "__pycache__" not in p.parts
            )
        else:
            found.add(rel.as_posix())
    return sorted(found)


# --- main ------------------------------------------------------------------------------------------------


def say(line: str) -> None:
    print(line, flush=True)


def run_subprocess(argv: list[str], root: Path) -> int:
    return subprocess.run(argv, cwd=root, env=preflight.child_env(), check=False).returncode


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path = ROOT,
    runner: Runner = run_subprocess,
    out: Callable[[str], None] = say,
) -> int:
    parser = argparse.ArgumentParser(description="run the tests a change affects; not a verification")
    parser.add_argument("paths", nargs="*", help="changed paths (default: ask git)")
    parser.add_argument("--base", help="compare the working tree with this revision (default: HEAD)")
    parser.add_argument("--workers", default="auto", help="pytest-xdist workers")
    parser.add_argument("--list", action="store_true", help="print the selected tests and why; run nothing")
    parser.add_argument("--direct", action="store_true", help="narrower: direct imports and names only")
    try:
        args = parser.parse_args(argv)
        if args.paths and args.base:
            parser.error("give paths or --base, not both")
    except SystemExit as exc:  # a usage error (2) or --help (0)
        return exc.code if isinstance(exc.code, int) else EXIT_USAGE

    base = args.base or "HEAD"
    git_failed = False
    if args.paths:
        try:
            changed = explicit_paths(root, args.paths)
        except ValueError:
            out(f"test-changed: a path is outside the project ({root})")
            return EXIT_USAGE
    else:
        found = changed_files(root, base)
        if found is None and args.base:
            out(f"test-changed: git cannot compare with {args.base!r}")
            return EXIT_USAGE
        git_failed = found is None
        changed = found or []

    direct = args.direct and not git_failed  # without a change list there is nothing to narrow
    banner = [NARROWER, NOT_EVIDENCE] if direct else [NOT_EVIDENCE]

    def finish(code: int) -> int:
        for line in [*left_out, *banner]:
            out(line)
        return code

    left_out: list[str] = []
    for line in banner:
        out(line)
    selector = Selector(root, lambda: _git(root, "show", f"{base}:./Makefile"), direct=direct)
    if git_failed:
        selector._all("git cannot tell what changed")
    elif not changed:
        out("test-changed: no changed file; nothing to run")
        return 0
    selection = selector.result(changed)
    targets = selection.merged()
    total = len(selector.project.tests)
    n_files = len({t.partition("::")[0] for t in targets})
    out(f"test-changed: {len(changed)} changed files; {n_files} of {total} test files selected")
    for reason in selection.everything:
        out(f"test-changed: everything is selected: {reason}")
    for reason in selection.uncovered:
        out(f"test-changed: --direct does not cover it, the default may run more: {reason}")
    for path in changed:
        facts = selector.project.tests.get(path)
        if facts and (marks := excluded_marks(facts.text)):
            left_out.append(
                f"test-changed: {path}: all its tests are excluded by the offline markers "
                f"({', '.join(sorted(marks))}); they did NOT run here"
            )
    for line in left_out:
        out(line)
    if args.list:
        for target, reasons in targets.items():
            more = f" (+{len(reasons) - 1} more)" if len(reasons) > 1 else ""
            out(f"{target}  # {reasons[0]}{more}")
        return finish(0)
    if not targets and not selection.everything:
        out("test-changed: no test was run: --direct selected none; run without --direct")
        return finish(EXIT_NOTHING_RAN)

    files = ["tests"] if selection.everything else list(targets)
    command = [sys.executable, "-m", "pytest", "-q", "-n", args.workers, "-m", preflight.MARKERS, *files]
    try:
        code = runner(command, root)
    except KeyboardInterrupt:
        out("test-changed: interrupted")
        return finish(130)
    out(f"test-changed: pytest exit={code}")
    return finish(code)


if __name__ == "__main__":
    sys.exit(main())
