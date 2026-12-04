"""I06 (M13): `make preflight` runs the static checks and the document tests, and is not a verification.

I06-S1  preflight runs `factory check --static` and then pytest over the document tests (always both),
        returns nonzero when either fails, writes no evidence, and says at the start and at the end that it
        is not a verification and that `make verify TASK=<ID>` is still required. The document tests are
        derived from the test sources (a new file that reads the documents is picked up), and the guard
        files are always selected.

The steps are run by a fake runner: nothing here runs the real static checks or the real test suite.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from mlops_factory.contracts.tasks import OFFLINE_MARKER_EXPR

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "dev" / "preflight.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("i06_preflight", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pf = _load()

DOC_TEST = (
    'ROOT = Path(__file__).parents[2]\n\ndef test_x():\n    assert (ROOT / "docs/dev/PLAN.md").read_text()\n'
)
CODE_TEST = "from mlops_factory import canonical\n\ndef test_x():\n    assert canonical.digest_json({})\n"


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    unit = tmp_path / "tests" / "unit"
    unit.mkdir(parents=True)
    for name, body in files.items():
        (unit / name).write_text(body, encoding="utf-8")
    return tmp_path


class Recorder:
    def __init__(self, codes: dict[str, int]) -> None:
        self.codes = codes
        self.calls: list[tuple[str, list[str], Path]] = []

    def __call__(self, name: str, argv: list[str], root: Path) -> int:
        self.calls.append((name, argv, root))
        return self.codes[name]


def _run(tmp_path: Path, codes: dict[str, int], *args: str) -> tuple[int, Recorder, list[str]]:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST, "test_pure_code.py": CODE_TEST})
    runner = Recorder(codes)
    lines: list[str] = []
    code = pf.main(list(args), root=root, runner=runner, out=lines.append)
    return code, runner, lines


# --- derivation -----------------------------------------------------------------------------------------


def test_derive_selects_a_file_that_reads_documents_and_not_one_that_does_not(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST, "test_pure_code.py": CODE_TEST})
    assert pf.derive(root) == ["tests/unit/test_reads_docs.py"]


def test_derive_picks_up_a_newly_added_document_test_without_editing_the_script(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST, "test_pure_code.py": CODE_TEST})
    before = pf.derive(root)
    new = root / "tests" / "unit" / "test_z99_new_guide.py"
    new.write_text('def test_g():\n    assert open("docs/user/guides/x.md").read()\n', encoding="utf-8")
    after = pf.derive(root)
    assert "tests/unit/test_z99_new_guide.py" not in before
    assert after == sorted([*before, "tests/unit/test_z99_new_guide.py"])


@pytest.mark.parametrize(
    "source",
    [
        'p = ROOT / "README.md"',
        'p = ROOT / "CLAUDE.md"',
        'p = ROOT / "ARCHITECTURE.md"',
        'p = ROOT / "MLOPS_FACTORY.md"',
        'p = ROOT / "DEVELOPMENT.md"',
        'p = ROOT / "docs" / "README.md"',
        'p = ROOT / "docs/design/04-cases-data.md"',
        "p = ROOT / layout.ADR_DIR",
        "p = ROOT / PLAN_DIR",
        'p = ROOT / "docs/dev/materials.yaml"',
        "p = materials.load(ROOT)",
        'p = ROOT / "Makefile"',
        'p = sorted(ROOT.glob("tasks/*.yaml"))',
        # a docs or tasks path component next to `/` or in `joinpath`, from any repository base
        'p = Path(__file__).resolve().parents[2] / "docs" / "dev" / "report"',
        'p = ROOT.joinpath("docs", "design", "17-management-console.md")',
        'p = REPO / "docs" / "user"',
        'p = ROOT / "tasks" / "evidence" / "T09.json"',
        'p = ROOT / "tasks" / "I05.yaml"',
        # the readers of the task definitions, and the Makefile run through make
        'spec = load_task(ROOT, "T12")',
        "specs = all_tasks(ROOT)",
        'out = subprocess.run(["make", "-s", "help"], cwd=ROOT)',
    ],
)
def test_derive_recognises_each_kind_of_document_read(tmp_path: Path, source: str) -> None:
    root = _tree(tmp_path, {"test_one.py": f"def test_one():\n    {source}\n"})
    assert pf.derive(root) == ["tests/unit/test_one.py"]


@pytest.mark.parametrize(
    "source",
    [
        "def test_one():\n    p = ROOT / 'src' / 'mlops_factory'\n",
        "def test_one():\n    x = docstring_of(f)\n    README = 1\n",
        # a directory named docs that is not the repository's (a lineage store, a temporary tree)
        "def test_one(tmp_path):\n    p = paths.lineage / 'docs' / 'candidate-v1'\n"
        "    q = tmp_path / 'docs'\n",
        # a document named only in a comment or a docstring
        "def test_one():\n    # see docs/dev/report/m7.md and CLAUDE.md\n    assert 1\n",
        'def test_one():\n    """As docs/design/17-management-console.md says (README.md)."""\n'
        "    assert 1\n",
        '"""Module docstring naming docs/dev/plan/m13.md and the Makefile."""\n\ndef test_one():\n    pass\n',
        # a docs or tasks path under a temporary directory is a fixture tree, not the repository's documents
        "def test_one(tmp_path):\n    p = tmp_path / 'docs/dev/plan/m1.md'\n",
        "def test_one(tmp_path):\n    p = tmp_path.joinpath('docs', 'dev')\n",
        "def test_one(tmp_path):\n    p = tmp_path / 'tasks' / 'T01.yaml'\n",
        "def test_one(tmp_path_factory):\n    p = tmp_path_factory.mktemp('x') / 'docs' / 'user'\n",
        # a path from a parameter or a store is a fixture tree; a task reader on a fixture tree likewise
        "def _report(root):\n    return root / 'docs' / 'dev' / 'report' / 'm13-speed.md'\n"
        "def test_one(tmp_path):\n    assert _report(tmp_path)\n",
        "def test_one(proj):\n    p = proj / 'tasks' / 'T01.yaml'\n    q = world.paths.lineage / 'docs'\n",
        "def test_one(root):\n    spec = load_task(root, 'T01')\n    p = root.joinpath('docs/dev/x.md')\n",
        # a process that is not make, and a word that only contains make
        "def test_one():\n    subprocess.run(['git', 'status'])\n    makefile_like = 1\n",
    ],
)
def test_derive_ignores_tests_whose_code_names_no_document(tmp_path: Path, source: str) -> None:
    root = _tree(tmp_path, {"test_one.py": source})
    assert pf.derive(root) == []


def test_derive_selects_single_tests_of_a_mixed_file_also_through_helpers_and_fixtures(
    tmp_path: Path,
) -> None:
    source = (
        "import pytest\n"
        "DESIGN = ROOT / 'docs' / 'design'\n"
        "def _design_text():\n    return (DESIGN / 'x.md').read_text()\n"
        "def _twice():\n    return _design_text() * 2\n"
        "@pytest.fixture\ndef plan():\n    return (ROOT / 'docs/dev/PLAN.md').read_text()\n"
        "def test_direct():\n    assert (ROOT / 'README.md').read_text()\n"
        "def test_via_constant():\n    assert DESIGN.is_dir()\n"
        "def test_via_helper_of_a_helper():\n    assert _twice()\n"
        "def test_via_fixture(plan):\n    assert plan\n"
        "def test_code_only():\n    assert 1 + 1 == 2\n"
        "class TestDocs:\n    def test_m(self):\n        assert (ROOT / 'CLAUDE.md').read_text()\n"
    )
    root = _tree(tmp_path, {"test_mixed.py": source})
    rel = "tests/unit/test_mixed.py"
    assert pf.derive(root) == [
        f"{rel}::test_direct",
        f"{rel}::test_via_constant",
        f"{rel}::test_via_helper_of_a_helper",
        f"{rel}::test_via_fixture",
        f"{rel}::TestDocs",
    ]


def test_derive_follows_usefixtures_pytestmark_and_autouse_fixtures(tmp_path: Path) -> None:
    fixture = (
        "import pytest\n@pytest.fixture\ndef plan():\n    return (ROOT / 'docs/dev/PLAN.md').read_text()\n"
    )
    marked = fixture + (
        "@pytest.mark.usefixtures('plan')\ndef test_marked():\n    pass\ndef test_plain():\n    assert 1\n"
    )
    module_mark = fixture + "pytestmark = pytest.mark.usefixtures('plan')\ndef test_a():\n    pass\n"
    autouse = (
        "import pytest\n@pytest.fixture(autouse=True)\n"
        "def _docs():\n    assert (ROOT / 'README.md').is_file()\n"
        "def test_a():\n    pass\ndef test_b():\n    pass\n"
    )
    root = _tree(
        tmp_path, {"test_a_marked.py": marked, "test_b_module.py": module_mark, "test_c_auto.py": autouse}
    )
    assert pf.derive(root) == [
        "tests/unit/test_a_marked.py::test_marked",
        "tests/unit/test_b_module.py",
        "tests/unit/test_c_auto.py",
    ]


def test_derive_leaves_out_a_document_test_that_runs_the_console_toolchain(tmp_path: Path) -> None:
    source = (
        "import pytest\n"
        "@pytest.fixture(scope='module')\ndef vitest():\n"
        "    require_toolchain()\n    return run_vitest(CONSOLE)\n"
        "def test_chips(vitest):\n    assert vitest\n    assert (ROOT / 'docs/design/17.md').read_text()\n"
        "def test_design_only():\n    assert (ROOT / 'docs/design/17.md').read_text()\n"
    )
    guard = "def test_screens():\n    require_toolchain()\n    assert (ROOT / 'docs/user/x.md').read_text()\n"
    root = _tree(tmp_path, {"test_y99_screen.py": source, "test_k99_screens_docs.py": guard})
    # the guard file stays whole: a guard is never trimmed
    assert pf.derive(root) == [
        "tests/unit/test_k99_screens_docs.py",
        "tests/unit/test_y99_screen.py::test_design_only",
    ]


def test_a_console_process_is_recognised_by_its_argv_and_not_by_a_word_in_a_string(tmp_path: Path) -> None:
    source = (
        "def _npx_build():\n    subprocess.run(['npx', '--no-install', 'vite', 'build'], check=True)\n"
        "def test_built():\n    _npx_build()\n    assert (ROOT / 'docs/user/console.md').read_text()\n"
        "def test_mentions_npm():\n"
        "    text = (ROOT / 'docs/user/console.md').read_text()\n"
        "    assert 'npm ci --ignore-scripts' in text and 'npx' not in text\n"
    )
    root = _tree(tmp_path, {"test_y98_words.py": source})
    assert pf.derive(root) == ["tests/unit/test_y98_words.py::test_mentions_npm"]


def test_a_file_that_does_not_parse_is_selected_whole(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_broken.py": "def test_x(:\n"})
    assert pf.derive(root) == ["tests/unit/test_broken.py"]


def test_guard_globs_select_document_guards_even_when_the_source_names_no_document(tmp_path: Path) -> None:
    names = [
        "test_k99_new_docs.py",
        "test_docs_extra.py",
        "test_m99_plan.py",
        "test_materials.py",
        "test_architecture_boundaries.py",
        "test_h19_m99_foundation.py",
    ]
    root = _tree(tmp_path, {n: CODE_TEST for n in [*names, "test_a01_other.py", "test_m01_tabular_group.py"]})
    assert pf.derive(root) == sorted(f"tests/unit/{n}" for n in names)


def test_derive_reads_only_test_files_of_tests_unit(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"conftest.py": DOC_TEST, "helpers.py": DOC_TEST, "test_reads_docs.py": DOC_TEST})
    (root / "tests" / "integration").mkdir()
    (root / "tests" / "integration" / "test_docs_int.py").write_text(DOC_TEST, encoding="utf-8")
    assert pf.derive(root) == ["tests/unit/test_reads_docs.py"]


def test_on_the_real_repository_the_guard_set_and_known_document_tests_are_selected() -> None:
    targets = pf.derive(ROOT)
    unit = sorted(p.name for p in (ROOT / "tests" / "unit").glob("test_*.py"))
    guards = [
        n
        for n in unit
        if re.fullmatch(
            r"test_k\w*\.py|test_docs\w*\.py|test_m\w*_plan\.py|test_materials\.py"
            r"|test_architecture_boundaries\.py|test_h1\w*_foundation\.py",
            n,
        )
    ]
    for name in ("test_docs.py", "test_k09_overview_docs.py", "test_m13_m18_plan.py", "test_materials.py"):
        assert name in guards
    # every guard file is a whole target (never trimmed to single tests)
    assert {f"tests/unit/{n}" for n in guards} <= set(targets)
    # tests that read the documents but are in no guard file are found from their code
    assert (
        "tests/unit/test_y13_glossary_sources.py::test_every_source_is_a_heading_that_exists_in_a_design_document"
        in (targets)
        or "tests/unit/test_y13_glossary_sources.py" in targets
    )
    assert any(t.startswith("tests/unit/test_fixtures.py") for t in targets)
    # found by the review of I06: task definitions through load_task, `parents[2] / "docs"`, `make -s help`
    for module, test in (
        ("test_i05_static_check", "test_a_regression_task_runs_the_static_check_and_one_full_pytest_run"),
        ("test_v03_dl_backends", "test_the_measured_constants_are_the_medians_of_the_recorded_runs"),
        ("test_cli_panels", "test_make_help_is_split"),
    ):
        file = f"tests/unit/{module}.py"
        assert f"{file}::{test}" in targets or file in targets, (module, test)
    # a pure code test is not selected, nor the Vitest run of a console test that also reads a document
    assert not any(t.startswith("tests/unit/test_canonical_range.py") for t in targets)
    assert (
        "tests/unit/test_y18_resource_links.py::test_every_heading_label_and_word_of_the_detail_screens_has_its_chip"
        not in (targets)
    )
    # every target names an existing file (and, for a node id, a test defined in it)
    for target in targets:
        file, _, node = target.partition("::")
        assert (ROOT / file).is_file(), target
        if node:
            assert re.search(
                rf"^(?:def|class) {re.escape(node)}\b", (ROOT / file).read_text(encoding="utf-8"), re.M
            )
    files = {t.partition("::")[0] for t in targets}
    assert files < {f"tests/unit/{n}" for n in unit}


# --- running the steps: exit codes and banner ----------------------------------------------------------


@pytest.mark.parametrize(
    ("static", "docs", "expected"),
    [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (2, 0, 1), (0, 5, 1)],
)
def test_exit_code_is_zero_only_when_both_steps_pass_and_both_always_run(
    tmp_path: Path, static: int, docs: int, expected: int
) -> None:
    code, runner, lines = _run(tmp_path, {"static": static, "doc-tests": docs})
    assert code == expected
    assert [c[0] for c in runner.calls] == ["static", "doc-tests"]
    assert any(re.search(rf"static\s+exit={static}\b", line) for line in lines)
    assert any(re.search(rf"doc-tests\s+exit={docs}\b", line) for line in lines)


def test_the_steps_are_the_static_check_and_pytest_over_the_derived_files(tmp_path: Path) -> None:
    _, runner, _ = _run(tmp_path, {"static": 0, "doc-tests": 0}, "--workers", "3")
    (_, static_argv, root1), (_, pytest_argv, root2) = runner.calls
    assert root1 == root2 == tmp_path
    # `factory check --static`: the CLI module with the check command and the flag, never pytest
    assert static_argv[1:] == ["-m", "mlops_factory.cli.main", "check", "--static"]
    assert "pytest" not in static_argv
    # pytest: the offline markers, the requested workers, and exactly the derived files
    assert pytest_argv[1:3] == ["-m", "pytest"]
    assert pytest_argv[pytest_argv.index("-n") + 1] == "3"
    marker = pytest_argv[pytest_argv.index("-m", 3) + 1]
    assert marker == OFFLINE_MARKER_EXPR
    assert pytest_argv[-1:] == ["tests/unit/test_reads_docs.py"]
    # the JUnit report (for the skip count) goes to a temporary directory outside the project
    (report,) = [a.removeprefix("--junitxml=") for a in pytest_argv if a.startswith("--junitxml=")]
    assert not Path(report).is_relative_to(tmp_path)
    assert "tests/unit/test_pure_code.py" not in pytest_argv


@pytest.mark.parametrize("codes", [{"static": 0, "doc-tests": 0}, {"static": 1, "doc-tests": 1}])
def test_the_banner_says_not_a_verification_at_the_start_and_at_the_end(
    tmp_path: Path, codes: dict[str, int]
) -> None:
    _, _, lines = _run(tmp_path, codes)
    for line in (lines[0], lines[-1]):
        assert "NOT a verification" in line
        assert "no evidence" in line
        assert "make verify TASK=<ID>" in line


def test_list_prints_the_selected_files_and_runs_nothing(tmp_path: Path) -> None:
    code, runner, lines = _run(tmp_path, {}, "--list")
    assert code == 0
    assert runner.calls == []
    assert lines == ["tests/unit/test_reads_docs.py"]


def test_an_empty_selection_is_refused_and_runs_nothing(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_pure_code.py": CODE_TEST})
    runner = Recorder({})
    lines: list[str] = []
    assert pf.main([], root=root, runner=runner, out=lines.append) == 3
    assert runner.calls == []
    assert pf.main(["--list"], root=root, runner=runner, out=lines.append) == 3


def test_a_usage_error_has_its_own_exit_code_and_runs_nothing(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST})
    runner = Recorder({})
    assert pf.main(["--no-such-flag"], root=root, runner=runner, out=lambda _line: None) == 2
    assert pf.main(["--workers"], root=root, runner=runner, out=lambda _line: None) == 2
    assert runner.calls == []


JUNIT = """<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest">
<testcase classname="tests.unit.test_k99_docs" name="test_guarded"><skipped message="no console"/></testcase>
<testcase classname="tests.unit.test_y99_screen" name="test_other[a]"><skipped message="x"/></testcase>
<testcase classname="tests.unit.test_y99_screen" name="test_ran"/>
<testcase classname="tests.unit.test_docs.TestX" name="test_failed"><failure message="f"/></testcase>
</testsuite></testsuites>"""


def test_skipped_selected_tests_are_counted_and_those_of_guard_files_named(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST})

    def writes_report(name: str, argv: list[str], r: Path) -> int:
        if name == "doc-tests":
            report = next(a for a in argv if a.startswith("--junitxml=")).removeprefix("--junitxml=")
            Path(report).write_text(JUNIT, encoding="utf-8")
        return 0

    lines: list[str] = []
    assert pf.main([], root=root, runner=writes_report, out=lines.append) == 0
    assert "preflight: 2 selected tests were skipped (a skipped test checked nothing)" in lines
    (guard_line,) = [line for line in lines if "guard files" in line]
    assert guard_line.startswith("preflight: 1 skipped tests are in guard files:")
    assert "tests.unit.test_k99_docs::test_guarded" in guard_line
    assert "test_y99_screen" not in guard_line
    assert "NOT a verification" in lines[-1]


def test_no_skip_is_said_as_zero_and_no_report_as_unknown(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST})

    def clean_report(name: str, argv: list[str], r: Path) -> int:
        if name == "doc-tests":
            report = next(a for a in argv if a.startswith("--junitxml=")).removeprefix("--junitxml=")
            Path(report).write_text(
                '<testsuite><testcase classname="tests.unit.test_docs" name="t"/></testsuite>'
            )
        return 0

    lines: list[str] = []
    assert pf.main([], root=root, runner=clean_report, out=lines.append) == 0
    assert "preflight: 0 selected tests were skipped (a skipped test checked nothing)" in lines
    assert not any("guard files" in line for line in lines)
    lines.clear()
    assert pf.main([], root=root, runner=Recorder({"static": 0, "doc-tests": 1}), out=lines.append) == 1
    assert "preflight: the number of skipped tests is unknown (pytest wrote no report)" in lines


def test_an_interrupt_returns_130_and_still_says_not_a_verification(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST})

    def interrupted(name: str, argv: list[str], r: Path) -> int:
        raise KeyboardInterrupt

    lines: list[str] = []
    assert pf.main([], root=root, runner=interrupted, out=lines.append) == 130
    assert "NOT a verification" in lines[-1]


# --- no evidence --------------------------------------------------------------------------------------


def _digests(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_a_run_writes_nothing_into_the_tree(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_reads_docs.py": DOC_TEST, "test_pure_code.py": CODE_TEST})
    (root / "tasks" / "evidence").mkdir(parents=True)
    (root / "tasks" / "I06.yaml").write_text("status: todo\n", encoding="utf-8")
    before = _digests(root)
    for codes in ({"static": 0, "doc-tests": 0}, {"static": 1, "doc-tests": 1}):
        pf.main([], root=root, runner=Recorder(codes), out=lambda _line: None)
        pf.main(["--list"], root=root, runner=Recorder(codes), out=lambda _line: None)
    assert _digests(root) == before
    assert list((root / "tasks" / "evidence").iterdir()) == []


def test_the_script_imports_nothing_that_writes_evidence_or_task_state() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    project_imports: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mlops_factory"):
            project_imports += [(node.module, a.name) for a in node.names]
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("mlops_factory") for a in node.names), ast.unparse(node)
    # only the child environment of verify: not verify, done, the evidence writer, the ledger or the CLI
    assert project_imports == [("mlops_factory.harness.tasks", "child_env")]
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("write_evidence", "mark_done", "evidence_refs", "open_ledger", "--factory-report"):
        assert forbidden not in source


def test_the_child_environment_is_the_one_verify_gives_its_children(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlops_factory.harness.tasks import child_env

    seen: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> object:
        seen.update(kwargs)
        return type("P", (), {"returncode": 7})()

    monkeypatch.setattr(pf.subprocess, "run", fake_run)
    assert pf.run_subprocess("static", [sys.executable, "-V"], ROOT) == 7
    assert seen["env"] == child_env()
    assert seen["cwd"] == ROOT
    assert seen["env"]["FACTORY_NO_NETWORK"] == "1"  # type: ignore[index]


# --- Makefile -----------------------------------------------------------------------------------------


def _makefile() -> str:
    return (ROOT / "Makefile").read_text(encoding="utf-8")


def test_the_makefile_has_a_phony_preflight_target_that_runs_the_script_with_the_workers() -> None:
    text = _makefile()
    phony = re.search(r"^\.PHONY:(.*)$", text, re.M)
    assert phony is not None and "preflight" in phony.group(1).split()
    target = re.search(r"^preflight:[^\n]*\n((?:\t[^\n]*\n)+)", text, re.M)
    assert target is not None
    recipe = target.group(1).strip().splitlines()
    assert len(recipe) == 1
    assert re.fullmatch(
        r"\$\(UV\) run --frozen python scripts/dev/preflight\.py --workers \$\(WORKERS\)", recipe[0].strip()
    )
    assert re.search(r"^WORKERS \?=", text, re.M)
    assert (ROOT / "scripts" / "dev" / "preflight.py").is_file()


def test_the_help_names_preflight_and_says_it_is_not_a_verification() -> None:
    help_body = re.search(r"^help:\n((?:\t[^\n]*\n)+)", _makefile(), re.M)
    assert help_body is not None
    line = next(ln for ln in help_body.group(1).splitlines() if "make preflight" in ln)
    assert "not a verification" in line
