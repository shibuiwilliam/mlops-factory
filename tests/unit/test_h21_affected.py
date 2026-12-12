"""H21 (M23, ADR-0089 decision 4): `make test-changed` runs the tests a change affects.

H21-S1  a change of source selects the tests found by following imports (and mentions of the module), a
        change of documents or task definitions selects the document and plan tests, and a kind of change no
        rule knows selects every test.
H21-S2  the selected tests are shown with their reasons, and no evidence and no ledger record is written.

The rules are checked on small synthetic repository trees in tmp_path; the pytest run is a fake runner
except in one test over a tree that holds one trivial test.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "dev" / "affected.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("h21_affected", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


aff = _load()

PURE = "def test_pure():\n    assert 1 + 1 == 2\n"
TREE = {
    "src/mlops_factory/__init__.py": "",
    "src/mlops_factory/a.py": "def f():\n    from mlops_factory import b  # lazy\n    return b\n",
    "src/mlops_factory/b.py": "VALUE = 1\n",
    "src/mlops_factory/rel.py": "from . import b\n",
    "src/mlops_factory/other.py": "VALUE = 2\n",
    "src/mlops_factory/lonely.py": "VALUE = 3\n",
    "src/mlops_factory/loader.py": (
        "import importlib\n\ndef load(kind):\n"
        '    return importlib.import_module(f"mlops_factory.kinds.{kind}")\n'
    ),
    "src/mlops_factory/reader.py": 'def read(root):\n    return root / "contracts" / "policy" / "p.yaml"\n',
    "src/mlops_factory/kinds/__init__.py": "",
    "src/mlops_factory/kinds/one.py": "VALUE = 4\n",
    "src/mlops_factory/cli/__init__.py": "",
    "src/mlops_factory/cli/main.py": "def cmd():\n    from mlops_factory.a import f\n    f()\n",
    "scripts/dev/tool.py": "VALUE = 5\n",
    "tests/conftest.py": "",
    "tests/support/helper.py": "VALUE = 6\n",
    "tests/unit/test_direct.py": "from mlops_factory import b\n\ndef test_x():\n    assert b\n",
    "tests/unit/test_transitive.py": "from mlops_factory.a import f\n\ndef test_x():\n    assert f\n",
    "tests/unit/test_relative.py": "import mlops_factory.rel\n\ndef test_x():\n    pass\n",
    "tests/integration/test_cli.py": (
        'import sys\n\ndef test_x():\n    assert [sys.executable, "-m", "mlops_factory.cli.main"]\n'
    ),
    "tests/integration/test_make.py": 'def test_x():\n    assert ["make", "-s", "help"]\n',
    "tests/unit/test_mention.py": "# checks src/mlops_factory/other.py by hand\n" + PURE,
    "tests/unit/test_loader.py": "from mlops_factory.loader import load\n\ndef test_x():\n    assert load\n",
    "tests/unit/test_reader.py": "from mlops_factory.reader import read\n\ndef test_x():\n    assert read\n",
    "tests/unit/test_script.py": (
        "from pathlib import Path\n\nHERE = Path(__file__).parents[2]\n"
        'TOOL = HERE / "scripts" / "dev" / "tool.py"\n\ndef test_x():\n    assert TOOL\n'
    ),
    "tests/unit/test_scanner.py": (
        "from pathlib import Path\n\ndef test_x():\n"
        '    assert list((Path(__file__).parents[2] / "src").rglob("*.py"))\n'
    ),
    "tests/unit/test_docs_guard.py": (
        "from pathlib import Path\n\nROOT = Path(__file__).parents[2]\n\ndef test_x():\n"
        '    assert ROOT / "docs/dev/PLAN.md"\n'
    ),
    "tests/unit/test_screen.py": 'SCREEN = "console/src/App.tsx"\n\ndef test_x():\n    pass\n',
    "tests/unit/test_y01_x.py": PURE,
    "tests/unit/test_contract.py": 'PINS = "contracts/pins"\n\ndef test_x():\n    pass\n',
    "tests/unit/test_plugin.py": 'NAME = "plugins/toy"\n\ndef test_x():\n    pass\n',
    "tests/unit/test_pure.py": PURE,
}


def _tree(root: Path, files: dict[str, str] | None = None) -> Path:
    for rel, body in {**TREE, **(files or {})}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return root


def _selected(root: Path, *changed: str, **kwargs) -> tuple[set[str], list[str]]:
    selection = aff.select(root, list(changed), **kwargs)
    everything: list[str] = selection.everything
    return {t.removeprefix("tests/") for t in selection.merged()}, everything


def _all_tests(root: Path) -> set[str]:
    return {p.relative_to(root / "tests").as_posix() for p in (root / "tests").rglob("test_*.py")}


# --- H21-S1: source -------------------------------------------------------------------------------------


def test_a_source_change_follows_direct_lazy_relative_and_cli_imports(tmp_path: Path) -> None:
    got, everything = _selected(_tree(tmp_path), "src/mlops_factory/b.py")
    assert not everything
    assert got == {
        "unit/test_direct.py",
        "unit/test_transitive.py",  # a imports b inside a function
        "unit/test_relative.py",  # `from . import b`
        "integration/test_cli.py",  # `-m mlops_factory.cli.main`, whose command imports a
        "integration/test_make.py",  # a make command line reaches the CLI
        "unit/test_scanner.py",  # walks src/
    }


def test_a_test_that_only_mentions_the_module_is_selected(tmp_path: Path) -> None:
    got, everything = _selected(_tree(tmp_path), "src/mlops_factory/other.py")
    assert not everything
    assert got == {"unit/test_mention.py", "unit/test_scanner.py"}


def test_a_module_name_built_at_run_time_depends_on_its_package(tmp_path: Path) -> None:
    got, _ = _selected(_tree(tmp_path), "src/mlops_factory/kinds/one.py")
    assert got == {"unit/test_loader.py", "unit/test_scanner.py"}


def test_a_script_loaded_by_path_selects_its_test(tmp_path: Path) -> None:
    got, everything = _selected(_tree(tmp_path), "scripts/dev/tool.py")
    assert not everything
    assert got == {"unit/test_script.py"}


def test_a_deleted_module_still_selects_its_importers(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    (root / "src/mlops_factory/b.py").unlink()
    got, everything = _selected(root, "src/mlops_factory/b.py")
    assert not everything
    assert {"unit/test_direct.py", "unit/test_transitive.py", "unit/test_relative.py"} <= got


def test_a_module_no_test_is_found_for_selects_everything(tmp_path: Path) -> None:
    # test_scanner walks src/, which alone is no evidence that the module is tested
    root = _tree(tmp_path)
    got, everything = _selected(root, "src/mlops_factory/lonely.py")
    assert everything == ["no test was found for mlops_factory.lonely"]
    assert got == _all_tests(root)


def test_what_a_conftest_imports_affects_every_test(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"tests/conftest.py": "from mlops_factory import other\n"})
    got, _ = _selected(root, "src/mlops_factory/other.py")
    assert got == _all_tests(root)


def test_a_source_file_that_does_not_parse_selects_everything(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"src/mlops_factory/rel.py": "def (\n"})
    got, everything = _selected(root, "src/mlops_factory/b.py")
    assert "does not parse" in everything[0]
    assert got == _all_tests(root)


# --- H21-S1: documents, data, console, tests -----------------------------------------------------------


@pytest.mark.parametrize("changed", ["docs/dev/PLAN.md", "tasks/H99.yaml", "tasks/evidence/H99.json", "X.md"])
def test_a_document_or_task_change_selects_the_document_tests(tmp_path: Path, changed: str) -> None:
    got, everything = _selected(_tree(tmp_path), changed)
    assert not everything
    assert "unit/test_docs_guard.py" in got
    assert not got & {"unit/test_pure.py", "unit/test_direct.py", "integration/test_cli.py"}


def test_the_document_tests_are_the_ones_preflight_derives(tmp_path: Path) -> None:
    reads = (
        'ROOT = None\n\ndef test_reads():\n    assert ROOT / "tasks/x.yaml"\n\ndef test_other():\n    pass\n'
    )
    root = _tree(tmp_path, {"tests/unit/test_new_reader.py": reads})
    selection = aff.select(root, ["docs/user/x.md"])
    assert set(aff.preflight.derive(root)) <= set(selection.merged())
    assert "tests/unit/test_new_reader.py::test_reads" in selection.merged()
    assert "tests/unit/test_new_reader.py" not in selection.merged()


def test_a_test_of_another_tier_that_names_the_document_is_selected(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"tests/security/test_scan.py": 'DOC = "docs/user/x.md"\n' + PURE})
    got, _ = _selected(root, "docs/user/x.md")
    assert "security/test_scan.py" in got


def test_data_changes_select_mentions_and_readers(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    got, everything = _selected(root, "contracts/policy/p.yaml")
    assert not everything
    assert got == {"unit/test_reader.py"}  # no test names it; a module that reads it is imported by one
    assert _selected(root, "contracts/pins/a.yaml")[0] == {"unit/test_contract.py"}
    assert _selected(root, "plugins/toy/plugin.py")[0] == {"unit/test_plugin.py"}


def test_a_console_change_selects_the_console_tests(tmp_path: Path) -> None:
    got, everything = _selected(_tree(tmp_path), "console/src/other.tsx")
    assert not everything
    assert got == {"unit/test_screen.py", "unit/test_y01_x.py"}


def test_a_changed_test_file_selects_itself(tmp_path: Path) -> None:
    got, everything = _selected(_tree(tmp_path), "tests/unit/test_pure.py")
    assert not everything
    assert got == {"unit/test_pure.py"}


@pytest.mark.parametrize(
    "changed",
    [
        "tests/conftest.py",
        "tests/integration/conftest.py",
        "tests/support/helper.py",
        "tests/scenarios/catalog.yaml",
        "pyproject.toml",
        "uv.lock",
        "fixtures/rows.csv",
        ".claude/settings.json",
        "opencode.json",
        "src/mlops_factory/control/migrations/0001.sql",
    ],
)
def test_shared_and_unknown_changes_select_everything(tmp_path: Path, changed: str) -> None:
    root = _tree(tmp_path)
    got, everything = _selected(root, changed)
    assert everything
    assert got == _all_tests(root)


def test_one_unknown_change_among_known_ones_selects_everything(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    got, everything = _selected(root, "src/mlops_factory/b.py", "fixtures/rows.csv")
    assert everything
    assert got == _all_tests(root)


def test_a_makefile_comment_is_a_document_change_and_a_recipe_is_everything(tmp_path: Path) -> None:
    old = "# old words\nrun:  ## old help\n\techo 1\n"
    root = _tree(tmp_path, {"Makefile": "# new words\n\nrun:  ## new help\n\techo 1\n"})
    got, everything = _selected(root, "Makefile", makefile_before=lambda: old)
    assert not everything
    assert "unit/test_docs_guard.py" in got and "unit/test_pure.py" not in got
    (root / "Makefile").write_text("run:\n\techo 2\n", encoding="utf-8")
    assert _selected(root, "Makefile", makefile_before=lambda: old)[1]
    assert _selected(root, "Makefile")[1], "without the old content the change is unknown"


# --- H21-S2: output, no evidence ------------------------------------------------------------------------


class Recorder:
    def __init__(self, code: int = 0) -> None:
        self.code = code
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], root: Path) -> int:
        self.calls.append(argv)
        return self.code


def _main(root: Path, *args: str, code: int = 0) -> tuple[int, Recorder, list[str]]:
    runner = Recorder(code)
    lines: list[str] = []
    code: int = aff.main(list(args), root=root, runner=runner, out=lines.append)
    return code, runner, lines


def _files(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_list_prints_each_selected_file_with_its_reason_and_runs_nothing(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    before = _files(root)
    code, runner, lines = _main(root, "--list", "src/mlops_factory/b.py")
    assert code == 0 and not runner.calls
    listed = dict(line.split("  # ", 1) for line in lines if line.startswith("tests/"))
    assert listed["tests/unit/test_direct.py"].startswith("imports mlops_factory.b")
    assert listed["tests/unit/test_scanner.py"].startswith("walks src")
    assert "tests/unit/test_pure.py" not in listed
    assert lines[0] == aff.NOT_EVIDENCE and lines[-1] == aff.NOT_EVIDENCE
    assert _files(root) == before, "listing must not write anything"


def test_list_names_every_file_when_everything_is_selected(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    code, runner, lines = _main(root, "--list", "uv.lock")
    assert code == 0 and not runner.calls
    listed = {line.split("  # ")[0] for line in lines if line.startswith("tests/")}
    assert listed == {f"tests/{t}" for t in _all_tests(root)}
    assert any("everything is selected: uv.lock" in line for line in lines)


def test_the_run_is_offline_pytest_over_the_selection_and_returns_its_exit_code(tmp_path: Path) -> None:
    code, runner, lines = _main(_tree(tmp_path), "src/mlops_factory/b.py", code=1)
    assert code == 1
    [argv] = runner.calls
    assert argv[1:7] == ["-m", "pytest", "-q", "-n", "auto", "-m"]
    assert argv[7] == aff.preflight.MARKERS
    assert "tests/unit/test_direct.py" in argv and "tests/unit/test_pure.py" not in argv
    assert lines[-1] == aff.NOT_EVIDENCE
    _, everything, _ = _main(_tree(tmp_path), "--workers", "2", "uv.lock")
    assert everything.calls[0][5] == "2" and everything.calls[0][8:] == ["tests"]


def test_a_real_run_writes_no_evidence_and_no_ledger(tmp_path: Path) -> None:
    root = tmp_path
    (root / "tests" / "unit").mkdir(parents=True)
    (root / "tests" / "unit" / "test_tiny.py").write_text(PURE, encoding="utf-8")
    (root / "tasks").mkdir()
    (root / "tasks" / "H99.yaml").write_text("id: H99\nstatus: todo\n", encoding="utf-8")
    done = aff.main(["--workers", "0", "tests/unit/test_tiny.py"], root=root, out=lambda _line: None)
    assert done == 0
    assert not (root / ".factory").exists()
    assert [p.name for p in (root / "tasks").iterdir()] == ["H99.yaml"]
    assert (root / "tasks" / "H99.yaml").read_text(encoding="utf-8") == "id: H99\nstatus: todo\n"


def _git(root: Path, *args: str) -> None:
    base = [
        "git",
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@example.invalid",
        "-c",
        "core.hooksPath=/dev/null",
    ]
    subprocess.run([*base, "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True)


def test_changed_files_come_from_git_including_untracked_and_both_names_of_a_rename(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "one")
    code, runner, lines = _main(root)
    assert code == 0 and not runner.calls and any("no changed file" in line for line in lines)

    _git(root, "mv", "src/mlops_factory/b.py", "src/mlops_factory/moved.py")
    (root / "tests/unit/test_new.py").write_text(PURE, encoding="utf-8")
    assert aff.changed_files(root, "HEAD") == [
        "src/mlops_factory/b.py",
        "src/mlops_factory/moved.py",
        "tests/unit/test_new.py",
    ]
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "two")
    assert aff.changed_files(root, "HEAD") == []
    assert "src/mlops_factory/b.py" in aff.changed_files(root, "HEAD~1")
    assert _main(root, "--base", "no-such-rev")[0] == aff.EXIT_USAGE
    assert _main(root, "--base", "HEAD~1", "uv.lock")[0] == aff.EXIT_USAGE
    assert _main(root, str(tmp_path.parent))[0] == aff.EXIT_USAGE


def test_when_git_cannot_answer_everything_is_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _tree(tmp_path)
    monkeypatch.setattr(aff, "changed_files", lambda root, base: None)
    code, runner, lines = _main(root)
    assert code == 0 and runner.calls[0][-1] == "tests"
    assert any("git cannot tell" in line for line in lines)


# --- the real repository --------------------------------------------------------------------------------


def test_on_this_repository_a_script_change_selects_the_test_that_loads_it() -> None:
    selection = aff.select(ROOT, ["scripts/dev/affected.py"])
    assert not selection.everything
    assert "tests/unit/test_h21_affected.py" in selection.merged()
    assert len(selection.merged()) < len(list((ROOT / "tests").rglob("test_*.py"))) / 2


def test_make_test_changed_runs_the_script() -> None:
    out = subprocess.run(
        ["make", "-n", "test-changed", "BASE=main"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    assert "scripts/dev/affected.py --workers auto --base main" in out
    help_text = subprocess.run(["make", "-s", "help"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "make test-changed" in help_text.stdout


# --- review findings: code strings, `git ls-files`, excluded tests -------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "\nimport sys\nfrom mlops_factory import other\n",  # a child script
        "\n    import sys\n    from mlops_factory import (\n        other,\n    )\n",  # indented
        "import sys; from mlops_factory import other\n{body} = (\n",  # a template that does not parse
        "if True:\nimport mlops_factory.other as o\n",
        "import os, mlops_factory.other\n(",
    ],
)
def test_an_import_inside_a_code_string_is_followed(tmp_path: Path, code: str) -> None:
    files = {"tests/unit/test_child.py": f"CHILD = {code!r}\n" + PURE}
    got, everything = _selected(_tree(tmp_path, files), "src/mlops_factory/other.py")
    assert not everything
    assert "unit/test_child.py" in got


def test_a_code_string_import_is_followed_transitively_from_a_module_too(tmp_path: Path) -> None:
    files = {
        "src/mlops_factory/spawner.py": 'BOOT = "from mlops_factory.a import f\\nf()\\n"\n',
        "tests/unit/test_spawn.py": "import mlops_factory.spawner\n" + PURE,
    }
    got, _ = _selected(_tree(tmp_path, files), "src/mlops_factory/b.py")
    assert "unit/test_spawn.py" in got


@pytest.mark.parametrize(
    "listing",
    [
        'import subprocess\n\ndef test_x():\n    subprocess.run(["git", "ls-files", "-z"], check=True)\n',
        'def test_x(_git):\n    _git("ls-files", "--cached", "--", "src/")\n',
    ],
)
@pytest.mark.parametrize("changed", ["src/mlops_factory/b.py", "tests/unit/test_pure.py"])
def test_a_test_that_lists_files_with_git_walks_the_repository(
    tmp_path: Path, listing: str, changed: str
) -> None:
    got, _ = _selected(_tree(tmp_path, {"tests/unit/test_listing.py": listing}), changed)
    assert "unit/test_listing.py" in got


def test_on_this_repository_code_strings_and_git_listings_are_followed() -> None:
    forecast = aff.select(ROOT, ["src/mlops_factory/testing/forecast_demo.py"]).merged()
    assert "tests/integration/test_m03_forecast_boosters.py" in forecast
    families = aff.select(ROOT, ["src/mlops_factory/quick/families.py"]).merged()
    assert "tests/unit/test_k15_comment_language.py" in families


PAID = "import pytest\n\npytestmark = [pytest.mark.real_claude]\n\ndef test_paid():\n    pass\n"
BOXED = (
    "import pytest\n\nboxed = pytest.mark.isolated\n\n@boxed\ndef test_a():\n    pass\n\n"
    "@pytest.mark.network\nclass TestB:\n    def test_b(self):\n        pass\n"
)
PARTLY = "import pytest\n\n@pytest.mark.network\ndef test_a():\n    pass\n\ndef test_b():\n    pass\n"


@pytest.mark.parametrize("args", [["--list"], []])
def test_a_changed_test_file_whose_tests_are_all_excluded_is_reported(
    tmp_path: Path, args: list[str]
) -> None:
    files = {
        "tests/integration/test_paid.py": PAID,
        "tests/integration/test_boxed.py": BOXED,
        "tests/integration/test_partly.py": PARTLY,
    }
    root = _tree(tmp_path, files)
    code, _, lines = _main(root, *args, *files, code=5)
    assert code == (0 if args else 5)
    excluded = [line for line in lines if "excluded by the offline markers" in line]
    assert any("test_paid.py" in line and "real_claude" in line for line in excluded)
    assert any("test_boxed.py" in line and "isolated, network" in line for line in excluded)
    assert not any("test_partly.py" in line for line in excluded)


# --- --direct: the narrower selection of the edit loop -------------------------------------------------


def test_direct_selects_only_direct_imports_and_names_in_strings(tmp_path: Path) -> None:
    files = {
        "tests/unit/test_named.py": 'TARGET = "mlops_factory.b.VALUE"\n' + PURE,
        "tests/unit/test_pathed.py": 'SOURCE = "src/mlops_factory/b.py"\n' + PURE,
        "tests/unit/test_comment.py": "# mlops_factory.b\n" + PURE,
        "tests/unit/test_childed.py": 'CHILD = "from mlops_factory import b\\n"\n' + PURE,
    }
    got, everything = _selected(_tree(tmp_path, files), "src/mlops_factory/b.py", direct=True)
    assert not everything
    assert got == {
        "unit/test_direct.py",
        "unit/test_named.py",
        "unit/test_pathed.py",
        "unit/test_childed.py",
    }  # not the transitive, relative or CLI importers, the comment or the tree walker


def test_direct_selects_the_changed_test_and_the_document_tests(tmp_path: Path) -> None:
    root = _tree(tmp_path)
    assert _selected(root, "tests/unit/test_pure.py", direct=True) == ({"unit/test_pure.py"}, [])
    got, _ = _selected(root, "docs/dev/PLAN.md", direct=True)
    assert "unit/test_docs_guard.py" in got and "unit/test_direct.py" not in got
    assert _selected(root, "console/src/App.tsx", direct=True)[0] == {"unit/test_screen.py"}


@pytest.mark.parametrize("changed", ["uv.lock", "tests/conftest.py", "fixtures/rows.csv", "Makefile"])
def test_direct_says_what_it_does_not_cover_and_never_passes_silently(tmp_path: Path, changed: str) -> None:
    code, runner, lines = _main(_tree(tmp_path), "--direct", changed)
    assert code == 5 and not runner.calls
    assert any("--direct does not cover" in line and changed in line for line in lines)
    assert any("no test was run" in line for line in lines)


def test_direct_output_says_it_is_narrower_and_not_a_verification(tmp_path: Path) -> None:
    code, runner, lines = _main(_tree(tmp_path), "--direct", "src/mlops_factory/b.py")
    assert code == 0
    assert "tests/unit/test_direct.py" in runner.calls[0]
    assert "tests/unit/test_transitive.py" not in runner.calls[0]
    for edge in (lines[:2], lines[-2:]):
        assert aff.NARROWER in edge and aff.NOT_EVIDENCE in edge
    assert "narrower" in aff.NARROWER and "NOT a verification" in aff.NOT_EVIDENCE


def test_make_test_changed_passes_direct() -> None:
    def dry(*args: str) -> str:
        return subprocess.run(
            ["make", "-n", "test-changed", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout

    assert "--direct" in dry("DIRECT=1")
    assert "--direct" not in dry() and "--direct" not in dry("DIRECT=0")
