"""K01 (ADR-0066): the development and the user materials live apart, and the code follows."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mlops_factory import layout

ROOT = Path(__file__).resolve().parents[2]
OLD_DOC_DIRS = ("adr", "plan", "handoff", "report", "guides", "runbooks", "cards")
ROOT_FILES_ALLOWED = {
    "README.md",
    "CLAUDE.md",
    "AGENTS.md",  # G11: OpenAI Codex and OpenCode read it (generated with CLAUDE.md from one source)
    "DEVELOPMENT.md",
    "ARCHITECTURE.md",  # K09: the developers' overview (dev)
    "MLOPS_FACTORY.md",  # K09: the users' overview (user)
    "LICENSE",
    "Makefile",
    "pyproject.toml",
    "uv.lock",
    ".python-version",
    ".gitignore",
    ".dvcignore",
}
ROOT_DIRS_ALLOWED = {
    "src",
    "tests",
    "tasks",
    "contracts",
    "pipelines",
    "assets",
    "fixtures",
    "scripts",
    "docs",
    "console",  # the management console's frontend (M7, ADR-0071)
    "plugins",  # synthetic toy plugins used by the plugin host's tests (P09, ADR-0079); product never imports
    ".claude",
    ".dvc",
}
# directories that exist locally (caches, runtime state, environments, VCS, editor settings) but are
# not materials; the materials map (K03) classifies them
LOCAL_DIRS = {
    ".git",
    ".venv",
    ".factory",
    ".vscode",
    ".idea",
    ".mypy_cache",
    ".ruff_cache",
    ".hypothesis",
    ".pytest_cache",
    "blog",  # git-ignored local article drafts (.gitignore); classified as personal in materials.yaml
}
OLD_REF = re.compile(r"(?<![\w.\-])docs/(adr|plan|handoff|report|cards|guides|runbooks)(?![\w\-])")
# these two discuss the old locations on purpose (the move table)
OLD_REF_EXEMPT = {"docs/dev/plan/m6.md", "docs/dev/adr/0066-separate-dev-and-user-materials.md"}
THIS_FILE = "tests/unit/test_docs_layout.py"


def test_docs_top_level_is_split() -> None:
    children = {p.name for p in (ROOT / "docs").iterdir() if p.name != ".DS_Store"}
    assert {"design", "user", "dev"} <= children, children
    assert children <= {"README.md", "design", "user", "dev"}, f"unexpected under docs/: {children}"
    assert {p.name for p in (ROOT / "docs/user").iterdir()} >= {"guides", "runbooks", "cards"}
    assert {p.name for p in (ROOT / "docs/dev").iterdir() if p.is_dir()} >= {
        "plan",
        "adr",
        "handoff",
        "report",
        "runbooks",
    }


def test_nothing_is_left_at_the_old_locations() -> None:
    for name in OLD_DOC_DIRS:
        assert not (ROOT / "docs" / name).exists(), f"docs/{name} still exists"
    for name in ("PLAN.md", "REPORT.md", "probe_db"):
        assert not (ROOT / name).exists(), f"{name} is still at the top level"
    assert (ROOT / layout.PLAN_INDEX).is_file()
    # the two development runbooks sit under dev, the operating ones under user
    assert {p.name for p in (ROOT / "docs/dev/runbooks").glob("*.md")} == {
        "console-screenshots.md",
        "failure-regression.md",
        "parallel-development.md",
    }
    assert (ROOT / "docs/user/runbooks/operations.md").is_file()


def test_root_and_scripts_are_clean() -> None:
    files = {p.name for p in ROOT.iterdir() if p.is_file() and p.name != ".DS_Store"}
    dirs = {p.name for p in ROOT.iterdir() if p.is_dir()} - LOCAL_DIRS - {"__pycache__"}
    assert files <= ROOT_FILES_ALLOWED, f"unexpected top-level files: {sorted(files - ROOT_FILES_ALLOWED)}"
    assert dirs <= ROOT_DIRS_ALLOWED, f"unexpected top-level directories: {sorted(dirs - ROOT_DIRS_ALLOWED)}"
    scripts = ROOT / "scripts"
    assert {p.name for p in scripts.iterdir() if p.name != ".DS_Store"} == {"dev", "user"}
    assert (scripts / "dev/b02_lock_checks.sh").is_file()
    assert (scripts / "user/case_sample_request.py").is_file()


def test_layout_constants_point_at_existing_locations() -> None:
    must_exist = [
        layout.PLAN_INDEX,
        layout.PLAN_DIR,
        layout.STATUS_DOC,
        layout.TRACEABILITY_DOC,
        layout.ADR_DIR,
        layout.HANDOFF_DIR,
        layout.REPORT_DIR,
        layout.REPORT_CARDS_DIR,
        layout.VERIFICATION_REPORT,
        layout.USER_GUIDES_DIR,
        layout.USER_RUNBOOKS_DIR,
        layout.DATA_CARDS_DIR,
        layout.DOCS_DESIGN,
    ]
    missing = [p for p in must_exist if not (ROOT / p).exists()]
    assert not missing, f"layout constants without a location: {missing}"
    # the bookkeeping globs name the same places (a stale glob would silently change the code digest)
    for glob in layout.BOOKKEEPING:
        base = glob.removesuffix("/**")
        assert (ROOT / base).exists(), f"BOOKKEEPING entry {glob} points at nothing"
    # development places are under docs/dev, use places under docs/user
    for p in (layout.PLAN_DIR, layout.ADR_DIR, layout.HANDOFF_DIR, layout.REPORT_DIR, layout.PLAN_INDEX):
        assert p.startswith(layout.DOCS_DEV + "/"), p
    for p in (layout.USER_GUIDES_DIR, layout.USER_RUNBOOKS_DIR, layout.DATA_CARDS_DIR):
        assert p.startswith(layout.DOCS_USER + "/"), p


def _sources() -> list[Path]:
    out: list[Path] = []
    for top in ("src", "tests", "fixtures", "pipelines", "scripts", ".claude"):
        for p in (ROOT / top).rglob("*"):
            if (
                p.is_file()
                and p.suffix in {".py", ".yaml", ".md", ".sh", ".toml"}
                and "__pycache__" not in p.parts
            ):
                out.append(p)
    out += sorted((ROOT / "tasks").glob("*.yaml"))
    out += [ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "Makefile", ROOT / "pyproject.toml"]
    out += [p for p in (ROOT / "docs").rglob("*.md")]
    return out


def test_no_code_refers_to_an_old_docs_path() -> None:
    stale: list[str] = []
    for p in _sources():
        rel = p.relative_to(ROOT).as_posix()
        if rel in OLD_REF_EXEMPT or rel == THIS_FILE:
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if OLD_REF.search(line):
                stale.append(f"{rel}:{n}: {line.strip()[:100]}")
    assert not stale, "references to the old docs layout:\n" + "\n".join(stale[:20])
    # the markdown files that name PLAN.md say where it is now
    bare = re.compile(r"(?<![\w/.\[\-])(PLAN|REPORT)\.md(?!\]\()")
    offenders = []
    for p in _sources():
        rel = p.relative_to(ROOT).as_posix()
        if (
            p.suffix != ".md"
            or rel in OLD_REF_EXEMPT
            or rel.startswith("docs/dev/adr/")
            or rel.startswith("docs/dev/handoff/")
        ):
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if bare.search(line):
                offenders.append(f"{rel}:{n}")
    assert not offenders, f"bare PLAN.md/REPORT.md (they live under docs/dev/): {offenders[:10]}"


@pytest.mark.parametrize("name", ["PLAN_INDEX", "PLAN_DIR", "STATUS_DOC", "DATA_CARDS_DIR", "REPORT_DIR"])
def test_layout_constants_are_posix_relative(name: str) -> None:
    value = getattr(layout, name)
    assert not value.startswith("/") and ".." not in value and "\\" not in value


def test_generated_status_page_links_resolve_from_its_own_place() -> None:
    """`task done` regenerates the status page; its links (to the plan files and the evidence summaries) are
    computed from where the page lives, so a move of the page cannot leave them broken (found in K01)."""
    from mlops_factory.harness.tasks import status_markdown

    link = re.compile(r"\]\(([^)#\s]+)\)")
    page = ROOT / layout.STATUS_DOC
    broken = [
        t
        for t in link.findall(status_markdown(ROOT))
        if not t.startswith("http") and not (page.parent / t).resolve().exists()
    ]
    assert not broken, broken[:5]


def test_files_that_feed_protected_lists_are_protected() -> None:
    """layout.py builds SHARED_PATHS and the bookkeeping set; the loop kit holds the development loop's fake
    Claude; the materials map decides what a product module may import. A development loop must not be able
    to edit them unnoticed (review of K01-K04)."""
    from mlops_factory.harness.parallel import SHARED_PATHS
    from mlops_factory.loops.protected import protected_overlap

    changed = [
        "src/mlops_factory/layout.py",
        "src/mlops_factory/testing/kits/loops.py",
        "docs/dev/materials.yaml",
    ]
    hit = protected_overlap(ROOT, changed)
    assert hit, "none of the files that feed protected lists is protected"
    for path in changed:
        assert protected_overlap(ROOT, [path]), f"{path} is not in a protected group"
    assert "docs/dev/materials.yaml" in SHARED_PATHS and layout.PLAN_INDEX in SHARED_PATHS
