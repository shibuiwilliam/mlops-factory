"""K09 (M10): ARCHITECTURE.md (developers) and MLOPS_FACTORY.md (users) state facts that exist.

K09-S1  both files exist and have the required `## ` headings (in order). A scan checks that everything they name
        exists: every relative link and `#anchor`, every backticked repository path (a glob must match a file, or be
        a pattern that a code registry names: protected groups, shared paths, materials rules), every dotted module
        and attribute, every `src/mlops_factory/<pkg>`, every `make` target, every `factory ...` command and
        subcommand (and option) of the Typer app, every console screen, every `.factory/...` path component. The
        documents state no counts and no durations (a short list of policy limits is allowed, each with a reason),
        claim no task status, and the prompt examples of MLOPS_FACTORY.md ask for no human-only act. The
        statements about the code (ports, protected groups, the shared paths, states, packages, their
        classification, limits) are compared with the code itself.
K09-S2  docs/dev/materials.yaml classifies the two files (ARCHITECTURE: dev, MLOPS_FACTORY: user) by their own
        rule, which decides before any generic rule; docs/dev/materials.md is what the generator renders;
        MLOPS_FACTORY.md names a development document only on a line that says 開発者向け; README.md,
        DEVELOPMENT.md, docs/README.md and CLAUDE.md lead to both files (README: ARCHITECTURE only on a 開発者向け
        line; docs/README.md: MLOPS_FACTORY in the user part, ARCHITECTURE in the developer part).

Each checker is a small pure function so that the self-checks at the end show that it fails on a doctored input.
Nothing here uses the network or starts a process.
"""

# ruff: noqa: E501  (prose lines of the docstrings and the long literals of the self-checks)

from __future__ import annotations

import fnmatch
import functools
import importlib
import importlib.util
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/mlops_factory"
ARCH = ROOT / "ARCHITECTURE.md"
MLOPS = ROOT / "MLOPS_FACTORY.md"
README = ROOT / "README.md"
DEVELOPMENT = ROOT / "DEVELOPMENT.md"
CLAUDE = ROOT / "CLAUDE.md"
DOCS_MAP = ROOT / "docs/README.md"
OVERVIEW = [ARCH, MLOPS]
DEV_WORD = "開発者向け"


def _load_sibling(name: str) -> Any:
    """Load a sibling test module by path (the suite runs in importlib mode, so it is not importable by name):
    the command, link and prompt helpers of K05, K07 and K08 are reused, not copied."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/unit" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_K05 = _load_sibling("test_k05_m7_docs")
_K07 = _load_sibling("test_k07_m9_docs")
_K08 = _load_sibling("test_k08_m10_docs")
command_problems = _K05.command_problems
command_tree = _K05.command_tree
make_targets = _K05.make_targets
split_alternatives = _K05._split_alternatives
is_placeholder = _K05._placeholder
link_problems = _K07.link_problems
anchor_problems = _K07.anchor_problems
LINK = _K07.LINK
prompt_problems = _K08.prompt_problems
prompt_groups = _K08.prompt_groups
stale_problems = _K08.stale_problems
agent_does_problems = _K08.agent_does_problems
token_deploy_problems = _K08.token_deploy_problems
fenced_acceptance_problems = _K08.fenced_acceptance_problems
LABEL = _K08.LABEL
user_part = _K08.user_part


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


ARCH_HEADINGS = (
    "1 目的と範囲",
    "2 層と依存の向き",
    "3 ディレクトリとプロセス",
    "4 データと証拠の流れ",
    "5 状態機械",
    "6 プロセスとポート",
    "7 保護 path",
    "8 拡張の入口",
    "9 設計判断の索引",
    "10 限界",
)
MLOPS_HEADINGS = (
    "1 MLOps Factoryとは",
    "2 自動で行うことと人が決めること",
    "3 Claude Codeと進める流れ",
    "4 各段階の証拠",
    "5 6つのケース",
    "6 できないこと・確認していないこと",
    "7 次に読むもの",
)
REQUIRED = {ARCH: ARCH_HEADINGS, MLOPS: MLOPS_HEADINGS}

FENCE = re.compile(r"^```.*?^```[ \t]*$", re.S | re.M)
INLINE = re.compile(r"`([^`\n]+)`")


# ----------------------------------------------------------------------------------------- helpers (pure)


def blank_fences(body: str) -> str:
    """The text with every fenced block replaced by blank lines (line numbers are kept)."""
    return FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), body)


def inline_spans(body: str) -> list[tuple[int, str]]:
    """(line, code) of every inline code span outside fenced blocks."""
    out = []
    for no, line in enumerate(blank_fences(body).splitlines(), 1):
        out += [(no, m.group(1).strip()) for m in INLINE.finditer(line)]
    return out


@functools.cache
def repo_basenames() -> frozenset[str]:
    """Every file name of the repository (runtime and tool directories pruned)."""
    skip = {".git", ".venv", ".factory", "node_modules", ".mypy_cache", ".ruff_cache", ".hypothesis"}
    skip |= {".pytest_cache", "__pycache__", "dist"}
    names: set[str] = set()
    for _dirpath, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        names.update(files)
    return frozenset(names)


@functools.cache
def src_text() -> str:
    """The text of every Python file of the package (for the names of `.factory` path components)."""
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(SRC.rglob("*.py")))


@functools.cache
def registry_patterns() -> frozenset[str]:
    """Patterns that code registries name (a pattern may match no file today, e.g. `.claude/commands/**`)."""
    from mlops_factory.harness.parallel import SHARED_PATHS
    from mlops_factory.loops.protected import GIT_CONTROL_DIRS, GIT_CONTROL_FILES, GROUPS
    from mlops_factory.testing import materials

    found = {p for _g, patterns in GROUPS for p in patterns}
    found |= set(SHARED_PATHS)
    found |= {r.path for r in materials.load(ROOT).rules}
    found |= {f".git/{d}/**" for d in GIT_CONTROL_DIRS} | {f".git/{f}" for f in GIT_CONTROL_FILES}
    return frozenset(found)


ROOT_FILES = frozenset(
    {
        "README.md",
        "CLAUDE.md",
        "DEVELOPMENT.md",
        "ARCHITECTURE.md",
        "MLOPS_FACTORY.md",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        "LICENSE",
        ".python-version",
    }
)
BARE_SUFFIXES = (".py", ".ts", ".tsx", ".mjs", ".yaml", ".md")
DOTTED_MODULE = re.compile(r"^mlops_factory(?:\.[A-Za-z_]\w*)+$")


def path_candidate(span: str) -> str | None:
    """The repository path a code span names, or None when the span is not one (a command, a value, a URL, a
    runtime path under `.factory/`, a URL path such as `/v1/jobs`, a digest)."""
    if not span or re.search(r"[\s:=…|｜（）()]", span) or span.startswith(("/", "http", ".factory")):
        return None
    if "/" in span or span in ROOT_FILES or span.endswith(BARE_SUFFIXES):
        return re.sub(r"<[^>]+>", "*", span)
    return None


def path_exists(spec: str, patterns: Iterable[str] = (), basenames: frozenset[str] | None = None) -> bool:
    """True when the path (or glob) names something of the repository, or is a pattern a code registry names."""
    if spec in set(patterns):
        return True
    names = repo_basenames() if basenames is None else basenames
    if "/" not in spec:
        return (spec in ROOT_FILES and (ROOT / spec).exists()) or any(
            fnmatch.fnmatchcase(n, spec) for n in names
        )
    if any(c in spec for c in "*?["):
        return any(True for _ in ROOT.glob(spec.rstrip("/")))
    return (ROOT / spec).exists()


def module_problem(span: str) -> str | None:
    """A dotted `mlops_factory...` name: the longest module prefix exists and the rest is an attribute of it."""
    parts = span.split(".")
    for end in range(len(parts), 0, -1):
        base = SRC.joinpath(*parts[1:end])
        if (base.with_suffix(".py").is_file() and end > 1) or (base / "__init__.py").is_file():
            attrs = parts[end:]
            if not attrs:
                return None
            module = importlib.import_module(".".join(parts[:end]))
            obj: Any = module
            for attr in attrs:
                if not hasattr(obj, attr):
                    return f"{'.'.join(parts[:end])} has no attribute {attr!r}"
                obj = getattr(obj, attr)
            return None
    return f"no module {span}"


def path_problems(
    body: str, name: str, patterns: Iterable[str] = (), basenames: frozenset[str] | None = None
) -> list[str]:
    out = []
    for no, span in inline_spans(body):
        if DOTTED_MODULE.match(span):
            problem = module_problem(span)
            if problem:
                out.append(f"{name}:{no}: `{span}`: {problem}")
            continue
        spec = path_candidate(span)
        if spec is not None and not path_exists(spec, patterns, basenames):
            out.append(f"{name}:{no}: `{span}` names no file of the repository")
    return out


def package_problems(body: str, name: str) -> list[str]:
    """Every `src/mlops_factory/<x>` named anywhere in the text is a package or a module of the package."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for pkg in re.findall(r"src/mlops_factory/([A-Za-z_]\w*)", line):
            if not ((SRC / pkg / "__init__.py").is_file() or (SRC / f"{pkg}.py").is_file()):
                out.append(f"{name}:{no}: src/mlops_factory/{pkg} is not a package or module")
    return out


def screen_problems(body: str, name: str, views: frozenset[str] | None = None) -> list[str]:
    """A console screen named in code (`Name` before 画面, or a `.tsx` under console/src/views) is a view file."""
    names = frozenset(p.stem for p in (ROOT / "console/src/views").glob("*.tsx")) if views is None else views
    out = []
    for no, line in enumerate(blank_fences(body).splitlines(), 1):
        for screen in re.findall(r"`([A-Z][A-Za-z]+)`\s*画面", line):
            if screen not in names:
                out.append(f"{name}:{no}: screen `{screen}` is not a console/src/views/{screen}.tsx")
        for view in re.findall(r"console/src/views/([A-Za-z]+)\.tsx", line):
            if view not in names:
                out.append(f"{name}:{no}: console/src/views/{view}.tsx does not exist")
    return out


def bare_command_problems(body: str, name: str, tree: Any) -> list[str]:
    """A span `<group> <sub>` (no `factory` in front, e.g. `permit actor-add`) whose first word is a command group
    of the app names a subcommand of it."""
    out = []
    for no, span in inline_spans(body):
        for alt in split_alternatives(span.split()):
            if len(alt) < 2 or alt[0] not in tree.children or not tree.children[alt[0]].is_group:
                continue
            sub = alt[1].strip("`,;")
            if not re.fullmatch(r"[a-z][a-z0-9-]*", sub) or is_placeholder(sub):
                continue
            if sub not in tree.children[alt[0]].children:
                out.append(f"{name}:{no}: `{span}`: 'factory {alt[0]}' has no subcommand {sub!r}")
    return out


def factory_component_problems(body: str, name: str, source: str | None = None) -> list[str]:
    """Each component of a `.factory/...` path appears in the source of the package (no invented location)."""
    haystack = src_text() if source is None else source
    out = []
    for no, span in inline_spans(body):
        if not span.startswith(".factory/"):
            continue
        for part in span.split("/")[1:]:
            part = part.strip()
            if not part or "<" in part or "*" in part or "…" in part or " " in part:
                continue
            if part not in haystack:
                out.append(f"{name}:{no}: `{span}`: the component {part!r} is not in the source")
    return out


def heading_problems(body: str, required: Sequence[str], name: str) -> list[str]:
    found = re.findall(r"^## (.+?)\s*$", blank_fences(body), re.M)
    out = [f"{name}: missing heading '## {h}'" for h in required if h not in found]
    positions = [found.index(h) for h in required if h in found]
    if positions != sorted(positions):
        out.append(f"{name}: the required headings are not in order")
    out += [f"{name}: duplicate heading '## {h}'" for h in required if found.count(h) > 1]
    return out


# ---- no counts, no durations, no task status

DURATION = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*(秒|分(?![類割岐析])|時間|ms|msec|sec|seconds?|minutes?|hours?)(?![A-Za-z])"
)
COUNT = re.compile(
    r"(?<![\w.])(\d[\d,]*)\s*(件|個|ファイル|行|画面|パッケージ|コマンド|tests?|tasks?|テスト|passed|failed|skipped|ADR)"
    r"(?![A-Za-z])"
)
RATIO = re.compile(r"(?<![\w/.])\d+/\d+(?![\w/])")
# What may stay, each with the reason (a fixed rule or a design constant, not a measured count). Matches are
# compared without spaces. A whitelisted phrase that no document uses is a failure (the list does not rot).
ALLOWED_QUANTITIES: dict[str, str] = {
    "15分": "the development loop's wall-clock limit (docs/design/08, contracts/policy/budgets.yaml: 900 s)",
    "1時間": "the forecast horizon of the case (the next hour, docs/design/04), not a duration measured here",
    "1件": "one training at a time (CLAUDE.md 3: the Mac resource rule), not a count of results",
}
TASK_STATUS_WORD = re.compile(
    r"\b(?:done|todo|in_progress|waiting_human|blocked)\b|完了|実装済み|未実施|未着手|通過|\bpassed\b|verify\s*済"
)
MILESTONE_STATUS = re.compile(r"\bM\d{1,2}\b[^。\n|]{0,8}(?:実装済み|完了|done|todo|未着手)")


def quantity_hits(body: str) -> list[tuple[int, str]]:
    """(line, matched text) of every duration, count and ratio (heading numbers, fenced blocks excluded)."""
    hits = []
    for no, line in enumerate(blank_fences(body).splitlines(), 1):
        if re.match(r"^#{1,6}\s+\d+(?:\.\d+)?\s", line):
            line = re.sub(r"^#{1,6}\s+\d+(?:\.\d+)?\s", "", line)
        for pattern in (DURATION, COUNT, RATIO):
            hits += [(no, m.group(0)) for m in pattern.finditer(line)]
    return hits


def count_problems(body: str, name: str, allowed: Mapping[str, str] = ALLOWED_QUANTITIES) -> list[str]:
    return [
        f"{name}:{no}: states a count or a duration: {hit!r}"
        for no, hit in quantity_hits(body)
        if re.sub(r"\s+", "", hit) not in allowed
    ]


def used_allowances(bodies: Iterable[str], allowed: Mapping[str, str] = ALLOWED_QUANTITIES) -> set[str]:
    return {re.sub(r"\s+", "", hit) for body in bodies for _no, hit in quantity_hits(body)} & set(allowed)


def task_ids() -> frozenset[str]:
    return frozenset(p.stem for p in (ROOT / "tasks").glob("*.yaml"))


def status_claim_problems(body: str, name: str, known: Iterable[str]) -> list[str]:
    """No sentence (or table row) names a task id and a status word, or a milestone and 実装済み/完了."""
    ids = set(known)
    out = []
    for no, line in enumerate(blank_fences(body).splitlines(), 1):
        for unit in re.split(r"。", line):
            named = {i for i in re.findall(r"(?<![A-Za-z0-9])([A-Z]\d{2})(?!\d)", unit) if i in ids}
            if named and TASK_STATUS_WORD.search(unit):
                out.append(
                    f"{name}:{no}: claims a task status ({', '.join(sorted(named))}): {unit.strip()[:60]}"
                )
            if MILESTONE_STATUS.search(unit):
                out.append(f"{name}:{no}: claims a milestone status: {unit.strip()[:60]}")
    return out


# ---- references to development documents (MLOPS_FACTORY.md is a user document)

DEV_MENTION = re.compile(
    _K08.DEV_MENTION.pattern + r"|ARCHITECTURE\.md|docs/dev|materials\.(?:yaml|md)|status\.md"
)


def dev_ref_problems(body: str, name: str) -> list[str]:
    """A line that names a development document (text or link) says 開発者向け."""
    out = []
    for no, line in enumerate(blank_fences(body).splitlines(), 1):
        if DEV_WORD in line:
            continue
        found = sorted({m.strip() or m for m in DEV_MENTION.findall(line)})
        if found:
            out.append(f"{name}:{no}: names a development document ({', '.join(found)}) without {DEV_WORD}")
    return out


def dev_link_problems(body: str, base: Path, name: str, category_of: Any) -> list[str]:
    """A link whose target the materials map classifies `dev` stands on a line that says 開発者向け."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for target in LINK.findall(line):
            if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                continue
            path = (base / target.split("#", 1)[0]).resolve()
            try:
                relpath = path.relative_to(ROOT).as_posix()
            except ValueError:
                continue
            probe = relpath if path.is_file() else f"{relpath.rstrip('/')}/_"
            if category_of(probe) == "dev" and DEV_WORD not in line:
                out.append(f"{name}:{no}: links to the development document {relpath} without {DEV_WORD}")
    return out


def dev_tag_problems(body: str, name: str) -> list[str]:
    """The reverse: a line that carries the tag names a development document."""
    return [
        f"{name}:{no}: carries {DEV_WORD} but names no development document: {line.strip()[:70]}"
        for no, line in enumerate(blank_fences(body).splitlines(), 1)
        if DEV_WORD in line and not DEV_MENTION.search(line)
    ]


# ---- classification and reachability


def classification_problems(m: Any, expect: Mapping[str, str]) -> list[str]:
    """Each path is decided by a rule of its own (the rule's path is the file) and has the expected category."""
    out = []
    for path, category in expect.items():
        rule = m.classify(path)
        if rule is None:
            out.append(f"{path}: no rule")
        elif rule.path != path:
            out.append(f"{path}: decided by {rule.path!r} (its own rule must come before the generic ones)")
        elif rule.category != category:
            out.append(f"{path}: {rule.category}, expected {category}")
    return out


def table_problems(committed: str, rendered: str) -> list[str]:
    return [] if committed == rendered else ["docs/dev/materials.md differs from the generator's output"]


def links_to(body: str, base: Path, target: Path) -> list[tuple[int, str]]:
    """(line number, line) of every link of the document that resolves to `target`."""
    out = []
    for no, line in enumerate(body.splitlines(), 1):
        for raw in LINK.findall(line):
            if re.match(r"^[a-z]+:", raw) or raw.startswith("#"):
                continue
            if (base / raw.split("#", 1)[0]).resolve() == target.resolve():
                out.append((no, line))
                break
    return out


def reach_problems(
    name: str,
    body: str,
    base: Path,
    target: Path,
    *,
    only_on_tagged_lines: bool = False,
    part: str | None = None,
) -> list[str]:
    """The document links to `target` (in `part` of it, when given); with `only_on_tagged_lines` every such link
    stands on a line that says 開発者向け."""
    scope = body
    if part == "user":
        scope = user_part(body)
    elif part == "dev":
        scope = body.split("## 開発者", 1)[1].split("## 両方", 1)[0] if "## 開発者" in body else ""
    hits = links_to(scope, base, target)
    if not hits:
        return [f"{name}: no link to {target.name}" + (f" in the {part} part" if part else "")]
    if only_on_tagged_lines:
        return [
            f"{name}:{no}: links to {target.name} on a line without {DEV_WORD}"
            for no, line in hits
            if DEV_WORD not in line
        ]
    return []


# ----------------------------------------------------------------------------------------- S1: the scan


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_the_document_exists_and_has_the_required_headings(path: Path) -> None:
    assert path.is_file(), rel(path)
    assert heading_problems(text(path), REQUIRED[path], rel(path)) == []


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_every_relative_link_and_anchor_resolves(path: Path) -> None:
    body = text(path)
    assert link_problems(body, path.parent) == [], rel(path)
    assert anchor_problems(body, path.parent) == [], rel(path)


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_every_named_path_module_and_package_exists(path: Path) -> None:
    body = text(path)
    assert path_problems(body, rel(path), registry_patterns()) == []
    assert package_problems(body, rel(path)) == []


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_every_named_make_target_and_factory_command_exists(path: Path) -> None:
    body = text(path)
    tree = command_tree()
    assert command_problems(body, rel(path), tree, make_targets()) == []
    assert bare_command_problems(body, rel(path), tree) == []


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_every_named_console_screen_exists(path: Path) -> None:
    assert screen_problems(text(path), rel(path)) == []
    assert (ROOT / "console/src/views").is_dir()


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_every_named_factory_runtime_path_component_is_in_the_source(path: Path) -> None:
    assert factory_component_problems(text(path), rel(path)) == []


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_no_count_and_no_duration_is_stated(path: Path) -> None:
    assert count_problems(text(path), rel(path)) == []


def test_every_allowed_quantity_is_still_used() -> None:
    unused = set(ALLOWED_QUANTITIES) - used_allowances(text(p) for p in OVERVIEW)
    assert not unused, f"a whitelisted quantity that no document states (remove it): {sorted(unused)}"
    assert all(ALLOWED_QUANTITIES.values()), "every allowed quantity carries a reason"


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_no_task_or_milestone_status_is_claimed(path: Path) -> None:
    assert len(task_ids()) > 100, "the task ids are read from tasks/*.yaml"
    assert status_claim_problems(text(path), rel(path), task_ids()) == []


def test_the_prompt_examples_of_the_user_document_ask_for_no_human_only_act() -> None:
    body = text(MLOPS)
    assert len(prompt_groups(body.splitlines())) >= 8, "the user document carries prompt examples to check"
    assert prompt_problems(body, rel(MLOPS)) == []
    assert stale_problems(body, rel(MLOPS)) == []
    assert agent_does_problems(body, rel(MLOPS)) == []
    assert token_deploy_problems(body, rel(MLOPS)) == []
    assert fenced_acceptance_problems(body, rel(MLOPS)) == []


# ----------------------------------------------------------------------------------------- S2


def test_materials_yaml_classifies_both_files_by_their_own_rule() -> None:
    from mlops_factory.testing import materials

    m = materials.load(ROOT)
    assert classification_problems(m, {"ARCHITECTURE.md": "dev", "MLOPS_FACTORY.md": "user"}) == []
    index = {r.path: i for i, r in enumerate(m.rules)}
    # both rules sit before the rule of the whole development folders and before `src/**`, `docs/design/**`
    for generic in ("docs/dev/**", "src/**", "docs/design/**"):
        assert index["ARCHITECTURE.md"] < index[generic]
        assert index["MLOPS_FACTORY.md"] < index[generic]


def test_the_materials_table_is_what_the_generator_renders() -> None:
    from mlops_factory.testing import materials

    committed = text(ROOT / materials.TABLE_PATH)
    assert table_problems(committed, materials.render_markdown(materials.load(ROOT))) == []
    for name in ("ARCHITECTURE.md", "MLOPS_FACTORY.md"):
        assert f"| `{name}` |" in committed
    spec = importlib.util.spec_from_file_location(
        "render_materials_k09", ROOT / "scripts/dev/render_materials.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--check"]) == 0


def test_the_user_document_names_development_documents_only_on_tagged_lines() -> None:
    from mlops_factory.testing import materials

    m = materials.load(ROOT)
    body = text(MLOPS)
    assert dev_ref_problems(body, rel(MLOPS)) == []
    assert dev_link_problems(body, ROOT, rel(MLOPS), m.category_of) == []
    assert dev_tag_problems(body, rel(MLOPS)) == []
    # not vacuous: the one reference to a development document is tagged, and the tag is on its line
    tagged = [line for line in body.splitlines() if DEV_WORD in line and "ARCHITECTURE.md" in line]
    assert len(tagged) == 1


def test_both_files_are_reachable_from_the_entrances() -> None:
    problems: list[str] = []
    for path in (README, DEVELOPMENT, CLAUDE, DOCS_MAP):
        body = text(path)
        problems += reach_problems(
            rel(path), body, path.parent, MLOPS, part="user" if path == DOCS_MAP else None
        )
        tagged = path == README
        problems += reach_problems(
            rel(path),
            body,
            path.parent,
            ARCH,
            only_on_tagged_lines=tagged,
            part="dev" if path == DOCS_MAP else None,
        )
    assert problems == []


def test_the_two_documents_point_to_each_other() -> None:
    assert reach_problems("MLOPS_FACTORY.md", text(MLOPS), ROOT, ARCH, only_on_tagged_lines=True) == []
    assert reach_problems("ARCHITECTURE.md", text(ARCH), ROOT, MLOPS) == []


# ----------------------------------------------------------------------------------------- facts against the code


def table_rows(body: str, heading: str) -> list[list[str]]:
    """The cells of the table rows (header and separator dropped) under the first heading that contains `heading`."""
    lines = body.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("#") and heading in line)
    rows: list[list[str]] = []
    for line in lines[start + 1 :]:
        if line.startswith("#") and rows:
            break
        if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows[1:]  # the header row


def spans(cell: str) -> list[str]:
    return [m.group(1) for m in INLINE.finditer(cell)]


def fact_ports() -> list[str]:
    from mlops_factory.console.app import DEFAULT_PORT
    from mlops_factory.orchestration.runtime import DEFAULT_GRPC_PORT, DEFAULT_UI_PORT, TEMPORAL_DEFAULT_PORTS
    from mlops_factory.runtime.supervisor import Ports

    rows = {r[0]: r for r in table_rows(text(ARCH), "プロセスとポート")}
    p = Ports()
    expected = {
        "MLflow": [p.mlflow],
        "review（審査画面と permit の API）": [p.review],
        "router": [p.router],
        "Blue（worker）": [p.worker],
        "Green（worker）": [p.green],
        "Temporal dev server": [DEFAULT_GRPC_PORT, DEFAULT_UI_PORT],
        "管理コンソール": [DEFAULT_PORT],
    }
    out = []
    for name, ports in expected.items():
        if name not in rows:
            out.append(f"no row {name!r} in the ports table")
            continue
        cell = rows[name][2]
        got = [int(n) for n in re.findall(r"\d{4,5}", cell)]
        if got != ports:
            out.append(f"{name}: the document says {got}, the code {ports}")
    temporal = rows["Temporal dev server"][3]
    for port in TEMPORAL_DEFAULT_PORTS:
        if str(port) not in temporal:
            out.append(f"Temporal's own default {port} is not named as refused")
    return out


def fact_supervisor_order() -> list[str]:
    import inspect

    from mlops_factory.runtime.supervisor import Supervisor

    main = inspect.getsource(Supervisor._main)
    order = [main.index(c) for c in ("self._start_mlflow()", "self._start_review()", "self._serve(choice)")]
    out = [] if order == sorted(order) else ["_main does not start MLflow, review, then the release"]
    if "self._wait_for_human(reasons)" not in main:
        out.append("_main does not wait for a human when no release can be served")
    deploy = inspect.getsource(Supervisor._deploy)
    worker, router = re.search(r"_spawn\(\s*\"worker\"", deploy), re.search(r"_spawn\(\s*\"router\"", deploy)
    if not worker or not router or worker.start() > router.start():
        out.append("_deploy does not start the worker before the router")
    return out


def fact_retry() -> list[str]:
    from mlops_factory.orchestration.activities import STAGE_RETRY_POLICY

    return [] if STAGE_RETRY_POLICY.maximum_attempts == 1 else ["a stage activity is retried by Temporal"]


def fact_protected_groups() -> list[str]:
    from mlops_factory.loops.protected import GROUP_NAMES, GROUPS

    code = dict(GROUPS)
    section = text(ARCH).split("## 7 保護 path", 1)[1].split("## 8 ", 1)[0]
    rows = [
        [c.strip() for c in line.strip().strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("| `")
    ]
    out = [] if len(rows) >= 6 else ["the group table has too few rows to check"]
    for row in rows:
        group = row[0].strip("`")
        if group not in GROUP_NAMES:
            out.append(f"the document names the group {group!r}; the code has {GROUP_NAMES}")
        for pattern in spans(row[1]) if group in code else []:
            if pattern not in code[group]:
                out.append(f"group {group!r}: {pattern!r} is not one of its patterns")
    return out


def fact_shared_paths() -> list[str]:
    from mlops_factory.harness.parallel import SHARED_PATHS

    body = text(ARCH)
    line = next(line for line in body.splitlines() if "SHARED_PATHS" in line)
    listed = [s for s in spans(line) if s != "src/mlops_factory/harness/parallel.py" and s != "SHARED_PATHS"]
    return [f"{s!r} is not in SHARED_PATHS" for s in listed if s not in SHARED_PATHS] + (
        [] if len(listed) >= 8 else ["the shared-path sentence lists too few paths to check"]
    )


def fact_protected_list() -> list[str]:
    section = text(ARCH).split("## 7 保護 path", 1)[1]
    line = next(line for line in section.splitlines() if line.startswith("- `tasks/`"))
    claude = text(CLAUDE)
    listed = spans(line)
    protected = "`tasks/`・`contracts/`・`.claude/`・`src/mlops_factory/{evaluation,policy,harness,control}/`"
    out = [] if protected in claude else ["CLAUDE.md no longer states the protected-path list in this form"]
    for pkg in ("evaluation", "policy", "harness", "control"):
        if f"src/mlops_factory/{pkg}/" not in listed:
            out.append(f"{pkg} is missing from the protected list of the document")
    for name in ("tasks/", "contracts/", ".claude/", "assets/audit-exceptions.yaml"):
        if name not in listed:
            out.append(f"{name} is missing from the protected list of the document")
    return out


def fact_package_table() -> list[str]:
    actual = {p.name for p in SRC.iterdir() if (p / "__init__.py").is_file()}
    rows = table_rows(text(ARCH), "src/mlops_factory/` のパッケージ")
    listed = {}
    for r in rows:
        m = re.match(r"^`src/mlops_factory/(\w+)/`$", r[0])
        if m:
            listed[m.group(1)] = r
    out = [f"package {p} is not in the package table" for p in sorted(actual - set(listed))]
    out += [f"the table lists {p}, which is not a package" for p in sorted(set(listed) - actual)]
    modules = {p.name for p in SRC.glob("*.py") if p.name != "__init__.py"}
    paragraph = next(line for line in text(ARCH).splitlines() if line.startswith("トップレベルのモジュール"))
    named = {Path(s).name for s in spans(paragraph) if s.endswith(".py")}
    out += [f"top-level module {m} is not listed" for m in sorted(modules - named)]
    out += [
        f"the document lists the top-level module {m}, which does not exist" for m in sorted(named - modules)
    ]
    return out


def fact_package_classification() -> list[str]:
    from mlops_factory.testing import materials

    m = materials.load(ROOT)
    words = {"共有": "shared", "開発": "dev"}
    out = []
    for r in table_rows(text(ARCH), "src/mlops_factory/` のパッケージ"):
        match = re.match(r"^`src/mlops_factory/(\w+)/`$", r[0])
        if not match:
            continue
        pkg = match.group(1)
        actual = {
            m.category_of(p.relative_to(ROOT).as_posix())
            for p in (SRC / pkg).rglob("*.py")
            if "__pycache__" not in str(p)
        }
        said = {cat for word, cat in words.items() if word in r[2]}
        if actual != said:
            out.append(
                f"{pkg}: the files are {sorted(actual)} (materials.yaml), the document says {sorted(said)}"
            )
    return out


def fact_root_classification() -> list[str]:
    from mlops_factory.testing import materials

    m = materials.load(ROOT)
    words = {"共有": "shared", "開発": "dev", "利用": "user"}
    out = []
    for r in table_rows(text(ARCH), "リポジトリ直下"):
        said = {cat for word, cat in words.items() if word in r[2]}
        actual = set()
        for s in spans(r[0]):
            probe = re.sub(r"<[^>]+>", "x", s).rstrip("/") + "/_"
            actual.add(m.category_of(probe))
        if actual != said:
            out.append(f"{r[0]}: materials.yaml says {sorted(actual)}, the document {sorted(said)}")
    return out


def fact_interfaces() -> list[str]:
    line = next(line for line in text(ARCH).splitlines() if "共有の面は" in line)
    named = set(re.findall(r"(\w+)\.py", line))
    actual = {p.stem for p in (SRC / "interfaces").glob("*.py") if p.name != "__init__.py"}
    return (
        []
        if named == actual
        else [f"interfaces: the document lists {sorted(named)}, the code {sorted(actual)}"]
    )


def fact_boundaries() -> list[str]:
    allowed = _load_sibling("test_architecture_boundaries").ALLOWED
    pairs = {(a, b) for a, b, _reason in allowed}
    wanted = {
        ("mlops_factory.cli", "mlops_factory.harness"),
        ("mlops_factory.cli", "mlops_factory.loops"),
        ("mlops_factory.cli", "mlops_factory.testing"),
        ("mlops_factory.console.e2echeck", "mlops_factory.testing"),
        ("mlops_factory.report.coverage", "mlops_factory.harness"),
    }
    return [f"{a} -> {b} is named as an exception but is not in ALLOWED" for a, b in sorted(wanted - pairs)]


def fact_states() -> list[str]:
    machine = text(ROOT / "docs/dev/plan/state-machines.md")
    names = {n for r in table_rows(text(ARCH), "製品の改善要求") for n in r[0].split("・")}
    mermaid = machine.split("```mermaid", 1)[1].split("```", 1)[0]
    drawn = set(re.findall(r"\b[A-Z][A-Za-z]+\b", mermaid))
    out = [] if len(names) >= 10 else ["the state table has too few rows to check"]
    out += [f"the document's state {n!r} is not drawn in state-machines.md" for n in sorted(names - drawn)]
    out += [f"state-machines.md draws {n!r}, which the document does not list" for n in sorted(drawn - names)]
    return out


def fact_job_and_task_states() -> list[str]:
    from mlops_factory.contracts.tasks import TaskStatus
    from mlops_factory.control.ledger import JOB_STATES

    body = text(ARCH)
    line = next(line for line in body.splitlines() if line.startswith("- **ジョブ**"))
    got = re.findall(r"\b[a-z_]+\b", line.split("：", 1)[1].split("。")[0])
    out = [] if tuple(got) == JOB_STATES else [f"job states: the document {got}, the ledger {JOB_STATES}"]
    task = next(line for line in body.splitlines() if line.startswith("- **タスク**"))
    named = tuple(c for c in spans(task.split("。")[0]) if "/" not in c)
    if set(named) != set(get_args(TaskStatus)):
        out.append(f"task statuses: the document {named}, the contract {get_args(TaskStatus)}")
    return out


def fact_limits() -> list[str]:
    import yaml as _yaml

    from mlops_factory.evaluation.intake import HOLDOUT_CAP, REQUEST_CAP

    out = []
    budgets = _yaml.safe_load(text(ROOT / "contracts/policy/budgets.yaml"))
    per_task = budgets["dev_loop"]["per_task"]
    body = text(ARCH)
    if per_task["wall_seconds"] != 900 or "15 分" not in body:
        out.append("the 15-minute limit of the development loop differs from budgets.yaml")
    if per_task["fixes"] != 3 or "最大 3 回の修正" not in body:
        out.append("the 3-fix limit differs from budgets.yaml")
    if (REQUEST_CAP, HOLDOUT_CAP) != (2, 10):
        out.append(f"acceptance caps: code {(REQUEST_CAP, HOLDOUT_CAP)}, the document says 2 and 10")
    if "最大 2 候補" not in body or "10 候補" not in body:
        out.append("the acceptance caps are not stated as 2 candidates per request and 10 per holdout")
    dev = text(SRC / "loops/dev.py")
    if "same_failure_twice" not in dev or ">= 2" not in dev or "同一の失敗 2 回" not in body:
        out.append("same failure twice")
    from mlops_factory.contracts import contracts

    if "stagnation_limit: PosInt = 3" not in text(Path(contracts.__file__)) or "改善停滞 3 回" not in body:
        out.append("the stagnation limit of the experiment loop is not 3")
    return out


def fact_contracts() -> list[str]:
    kinds = sorted(
        p.name.split(".")[1] for p in (ROOT / "contracts/schemas/v1").glob("contract.*.v1.schema.json")
    )
    out = (
        []
        if kinds == ["autonomy", "business", "data", "deployment", "evaluation", "experiment"]
        else [str(kinds)]
    )
    for version in ("candidate.v1", "candidate.v2"):
        if not (ROOT / f"contracts/schemas/v1/{version}.schema.json").is_file():
            out.append(f"no schema {version}")
    return out


def fact_cli_dev_commands() -> list[str]:
    from mlops_factory.cli.panels import DEV_COMMANDS

    return [f"DEV_COMMANDS lacks {c}" for c in ("task", "verify") if c not in DEV_COMMANDS]


def fact_cases() -> list[str]:
    from mlops_factory.caseids import ACTIVE_CASES
    from mlops_factory.cases import CASES

    docs = tuple(ACTIVE_CASES)
    out = [] if tuple(sorted(CASES)) == tuple(sorted(docs)) else [f"CASES is {sorted(CASES)}"]
    for body in (text(MLOPS), text(ARCH)):
        out += [f"case {c} is not named" for c in docs if c not in body]
    rows = {r[0].strip("`"): r for r in table_rows(text(MLOPS), "5 6つのケース")}
    for case in docs:
        if case not in rows:
            out.append(f"{case}: no row in the case table")
    return out


def fact_experiment_cases() -> list[str]:
    from mlops_factory.loops.experiment.devcompare import SUPPORTED

    rows = {r[0].strip("`"): r for r in table_rows(text(MLOPS), "5 6つのケース")}
    out = []
    for case, row in rows.items():
        has = "あり" in row[-1]
        if has != (case in SUPPORTED):
            out.append(
                f"{case}: the document says loop={has}, the dev comparison supports it={case in SUPPORTED}"
            )
    return out


def fact_case_metrics() -> list[str]:
    words = {
        "anomaly_demo": "Average Precision",
        "fraud_demo": "Average Precision",
        "forecast_demo": "MAE",
        "recommendation_demo": "Recall@10",
        "vision_demo": "macro-F1",
        "nlp_demo": "Average Precision",
    }
    out = []
    rows = {r[0].strip("`"): r for r in table_rows(text(MLOPS), "5 6つのケース")}
    for case, word in words.items():
        evaluation = yaml.safe_load(text(ROOT / f"contracts/cases/{case}/evaluation.yaml"))
        metric = str(evaluation["primary_metric"])
        said = rows[case][4]
        if word not in said:
            out.append(f"{case}: the document's primary metric {said!r} lacks {word}")
        key = {
            "Average Precision": "average_precision",
            "MAE": "mae",
            "Recall@10": "recall",
            "macro-F1": "f1",
        }[word]
        if key not in metric.lower():
            out.append(f"{case}: the contract's primary metric {metric!r} does not match {word}")
    return out


def fact_backends() -> list[str]:
    files = {p.stem for p in (SRC / "backends").glob("*_backend.py")}
    line = next(
        line for line in text(ARCH).splitlines() if line.startswith("| `src/mlops_factory/backends/`")
    )
    named = set(re.findall(r"\b(sklearn|xgboost|lightgbm|numpy|torch|onnx)\b", line))
    out = [f"backend {n} has no {n}_backend.py" for n in sorted(named) if f"{n}_backend" not in files]
    out += ["the backends table row names fewer than six kinds"] if len(named) < 6 else []
    registry = text(SRC / "backends/registry.py")
    out += [f"registry.py does not mention {n}" for n in sorted(named) if n not in registry]
    return out


def fact_console_entry_points() -> list[str]:
    out = []
    if "VIEW_ROUTES" not in text(ROOT / "console/src/routes.tsx"):
        out.append("routes.tsx has no VIEW_ROUTES")
    for name in (
        "console/src/nav.ts",
        "console/scripts/api.mjs",
        "console/src/i18n/scan.ts",
        "console/src/i18n/mixed.ts",
    ):
        if not (ROOT / name).is_file():
            out.append(f"{name} does not exist")
    for lang in ("en", "ja"):
        if not (ROOT / f"console/src/i18n/messages/{lang}").is_dir():
            out.append(f"no messages/{lang}")
    return out


def fact_named_symbols() -> list[str]:
    symbols = {
        "CASES": "src/mlops_factory/cases/__init__.py",
        "DEV_COMMANDS": "src/mlops_factory/cli/panels.py",
        "SHARED_PATHS": "src/mlops_factory/harness/parallel.py",
        "TUNABLES": "src/mlops_factory/loops/experiment/scope.py",
        "InferenceBackend": "src/mlops_factory/backends/registry.py",
        "ALLOWED": "tests/unit/test_architecture_boundaries.py",
        "FactoryPaths": "src/mlops_factory/paths.py",
    }
    body = text(ARCH)
    out = []
    for symbol, where in symbols.items():
        if symbol not in body:
            out.append(f"the document no longer names {symbol} (update the fact list)")
        if symbol not in text(ROOT / where):
            out.append(f"{symbol} is not in {where}")
    return out


def fact_design_and_adr_index() -> list[str]:
    body = text(ARCH)
    actual = {p.name for p in (ROOT / "docs/design").glob("*.md")}
    named = set(re.findall(r"\]\(docs/design/([\w\-]+\.md)\)", body))
    out = [f"docs/design/{n} is not in the index" for n in sorted(actual - named)]
    for number, target in re.findall(r"\[(?:ADR-)?(\d{4})\]\(docs/dev/adr/(\d{4})-[\w\-]+\.md\)", body):
        if number != target:
            out.append(f"the ADR link {number} points to {target}")
    return out


def fact_flowchart_modules() -> list[str]:
    """The first word of each node of the flowchart (joined with ・) names packages of the source."""
    block = text(ARCH).split("```mermaid", 1)[1].split("```", 1)[0]
    labels = re.findall(r"\[([^\]]+)\]", block)
    out = [] if len(labels) >= 10 else ["the flowchart has too few nodes to check"]
    for label in labels:
        for pkg in label.split()[0].split("・"):
            if not (SRC / pkg / "__init__.py").is_file():
                out.append(f"the flowchart names the package {pkg!r}, which does not exist")
    return out


def fact_stale_docstrings() -> list[str]:
    """K10: the four package docstrings were corrected; the limitation now names only the two places that are
    still stale (they are in the stage cache's key set, so they are not edited), and it stays true only while
    those two still mention the retired DVC."""
    body = text(ARCH)
    out = []
    for pkg in ("orchestration", "console", "backends", "pipelines"):
        if "Skeleton only" in text(SRC / pkg / "__init__.py"):
            out.append(f"{pkg}/__init__.py still says 'Skeleton only' (K10 corrected it)")
    if "DVC pipelines" in text(SRC / "pipelines/__init__.py"):
        out.append("pipelines/__init__.py still claims 'DVC pipelines'")
    limitation = next(
        (x for x in body.splitlines() if x.startswith("- **文書と冒頭の説明の食い違い。**")), ""
    )
    if not limitation:
        return [*out, "the limitation about stale docstrings is gone from the document"]
    if "Skeleton only" in body:
        out.append("the document still names the corrected 'Skeleton only' docstrings")
    for name in ("orchestration", "console", "backends"):
        if f"src/mlops_factory/{name}/__init__.py" in limitation:
            out.append(f"the limitation still names the corrected {name}/__init__.py")
    for where in ("src/mlops_factory/pipelines/stage.py", "src/mlops_factory/cases/"):
        if where not in limitation:
            out.append(f"the limitation does not name {where}")
    stage = text(SRC / "pipelines/stage.py")
    cases = "\n".join(text(p) for p in sorted((SRC / "cases").rglob("*.py")))
    for where, body_text in (("pipelines/stage.py", stage), ("cases/", cases)):
        if "DVC" not in body_text:
            out.append(f"{where} no longer mentions DVC (the limitation is out of date)")
    return out


def fact_contract_classes_and_digest() -> list[str]:
    from mlops_factory import contracts
    from mlops_factory.canonical import digest_bytes

    names = ("DataManifest", "TrialSpec", "RunRecord", "CandidateManifest", "EvaluationReport")
    names += ("ReleasePermit", "ReleaseManifest", "PredictionEvent", "FeedbackEvent")
    body = text(ARCH)
    out = [f"{n}: not in the document" for n in names if n not in body]
    manifests = importlib.import_module("mlops_factory.contracts.manifests")
    out += [f"{n} is not a class of contracts.manifests" for n in names if not hasattr(manifests, n)]
    out += [] if contracts is not None else ["no contracts package"]
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(digest_bytes(b"x"))):
        out.append("the digest string is not sha256:<64 lowercase hex>")
    if "`sha256:<64 桁の小文字の 16 進>`" not in body:
        out.append("the document no longer states the digest form")
    return out


def fact_cli_extension_point() -> list[str]:
    main = text(SRC / "cli/main.py")
    out = [f"main.py has no {x}" for x in ("app.command", "app.add_typer") if x not in main]
    registry = text(SRC / "backends/registry.py")
    if "InferenceBackend" not in registry:
        out.append("registry.py does not define or use InferenceBackend")
    return out


# the chapters the document cites (document -> number -> a word that the chapter has, which is why it is cited)
CHAPTER_WORDS: dict[tuple[str, int], str] = {
    ("15-orchestration-and-tuning", 1): "retry",
    ("15-orchestration-and-tuning", 3): "lost",
    ("15-orchestration-and-tuning", 4): "HA",
    ("15-orchestration-and-tuning", 7): "owner_dead",
    ("17-management-console", 4): "policy",
    ("17-management-console", 6): "curl",
    ("17-management-console", 8): "`mlflow` は import しない",
}


def fact_cited_chapters() -> list[str]:
    cited = re.findall(r"\[(1[5-7]-[\w\-]+)\]\(docs/design/[\w\-]+\.md\) の (\d) 章", text(ARCH))
    out = [] if len(cited) >= 6 else ["the document cites fewer chapters than expected"]
    for name, number in cited:
        key = (name, int(number))
        if key not in CHAPTER_WORDS:
            out.append(f"{name} chapter {number}: not in the fact list")
            continue
        body = text(ROOT / f"docs/design/{name}.md")
        chapter = next((c for c in re.split(r"^## ", body, flags=re.M) if re.match(rf"{number}[. ]", c)), "")
        if CHAPTER_WORDS[key] not in chapter:
            out.append(f"{name} chapter {number} has no {CHAPTER_WORDS[key]!r}")
    return out


FACTS = {
    "contract classes and digest": fact_contract_classes_and_digest,
    "cli extension point": fact_cli_extension_point,
    "cited chapters": fact_cited_chapters,
    "ports": fact_ports,
    "supervisor order": fact_supervisor_order,
    "no Temporal retry": fact_retry,
    "protected groups": fact_protected_groups,
    "shared paths": fact_shared_paths,
    "protected path list": fact_protected_list,
    "package table": fact_package_table,
    "package classification": fact_package_classification,
    "root classification": fact_root_classification,
    "interfaces": fact_interfaces,
    "boundary exceptions": fact_boundaries,
    "product states": fact_states,
    "job and task states": fact_job_and_task_states,
    "limits": fact_limits,
    "contracts": fact_contracts,
    "dev commands": fact_cli_dev_commands,
    "cases": fact_cases,
    "experiment cases": fact_experiment_cases,
    "case metrics": fact_case_metrics,
    "backends": fact_backends,
    "console entry points": fact_console_entry_points,
    "named symbols": fact_named_symbols,
    "design and ADR index": fact_design_and_adr_index,
    "flowchart packages": fact_flowchart_modules,
    "stale docstring limitation": fact_stale_docstrings,
}


@pytest.mark.parametrize("fact", sorted(FACTS))
def test_the_statement_about_the_code_is_what_the_code_does(fact: str) -> None:
    assert FACTS[fact]() == []


# ----------------------------------------------------------------------------------------- self-checks
# Every checker must be able to fail: each doctored input below is rejected by the checker named.


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ("[x](docs/design/nope.md)", "does not exist"),
        ("[x](../nowhere/file.md)", "does not exist"),
    ],
)
def test_selfcheck_a_bad_link_is_found(body: str, fragment: str) -> None:
    assert any(fragment in p for p in link_problems(body, ROOT))
    assert link_problems("[x](README.md)", ROOT) == []


def test_selfcheck_a_missing_anchor_is_found() -> None:
    assert anchor_problems("[x](ARCHITECTURE.md#no-such-heading)", ROOT)
    assert anchor_problems("[x](ARCHITECTURE.md#10-限界)", ROOT) == []


@pytest.mark.parametrize(
    "span",
    [
        "src/mlops_factory/nope/x.py",
        "src/mlops_factory/cases/__init__.py.bak",
        "docs/dev/adr/9999-none.md",
        "console/src/views/Nowhere.tsx",
        "src/mlops_factory/nope/*.py",
        "no_such_file_anywhere.py",
        "contracts/policy/nope.yaml",
    ],
)
def test_selfcheck_a_nonexistent_path_is_found(span: str) -> None:
    assert path_problems(f"see `{span}` here", "x", registry_patterns())


@pytest.mark.parametrize(
    "span",
    [
        "src/mlops_factory/cases/__init__.py",
        "src/mlops_factory/loops/*.py",
        "tasks/<ID>.yaml",
        "docs/dev/plan/m<数字>.md",
        "console/src/views/<View>.tsx",
        "registry.py",
        "Makefile",
        ".factory/control.sqlite",
        "/v1/jobs",
        "sha256:<64 桁>",
        "127.0.0.1:8200",
        ".claude/commands/**",
    ],
)
def test_selfcheck_real_paths_values_and_registry_patterns_pass(span: str) -> None:
    assert path_problems(f"see `{span}` here", "x", registry_patterns()) == []


def test_selfcheck_a_pattern_that_matches_no_file_needs_a_registry() -> None:
    assert path_problems("`.claude/commands/**`", "x", registry_patterns()) == []
    assert path_problems("`.claude/commands/**`", "x", ()), "without the registry the glob matches nothing"
    assert path_problems("`.claude/commands/**`", "x", ["src/mlops_factory/loops/**"])


@pytest.mark.parametrize(
    "span",
    [
        "mlops_factory.nope.module",
        "mlops_factory.paths.NoSuchClass",
        "mlops_factory.testing.nosuch",
    ],
)
def test_selfcheck_a_nonexistent_module_or_attribute_is_found(span: str) -> None:
    assert path_problems(f"`{span}`", "x")
    assert path_problems("`mlops_factory.paths.FactoryPaths` `mlops_factory.testing.materials`", "x") == []


def test_selfcheck_a_package_that_does_not_exist_is_found() -> None:
    assert package_problems("see src/mlops_factory/nonexistent/ here", "x")
    assert package_problems("see src/mlops_factory/cases/ and src/mlops_factory/canonical.py", "x") == []


@pytest.mark.parametrize(
    "span",
    [
        "make nosuchtarget",
        "uv run factory nosuchcommand",
        "factory permit nosuchsub",
        "uv run factory pipeline run --nosuchoption",
        "uv run --frozen factory task nosuch",
    ],
)
def test_selfcheck_a_missing_make_target_or_command_is_found(span: str) -> None:
    assert command_problems(f"`{span}`", "x", command_tree(), make_targets())


def test_selfcheck_real_commands_pass_and_a_bare_subcommand_is_checked() -> None:
    ok = "`make demo` `uv run factory pipeline run --case anomaly` `factory permit issue|revoke` `factory resume --reason x`"
    assert command_problems(ok, "x", command_tree(), make_targets()) == []
    assert (
        bare_command_problems("`permit actor-add` `release deploy` `candidate freeze`", "x", command_tree())
        == []
    )
    assert bare_command_problems("`permit actor-nope`", "x", command_tree())
    assert bare_command_problems("`release nosuchsub`", "x", command_tree())


def test_selfcheck_a_missing_console_screen_is_found() -> None:
    assert screen_problems("the `Nowhere` 画面 shows it", "x")
    assert screen_problems("see console/src/views/Missing.tsx", "x")
    assert screen_problems("the `Overview` 画面 and console/src/views/Cases.tsx", "x") == []


def test_selfcheck_an_invented_runtime_path_component_is_found() -> None:
    assert factory_component_problems("`.factory/inventedplace_zz/data.json`", "x")
    assert factory_component_problems("`.factory/control.sqlite` `.factory/work/<case>/`", "x") == []


@pytest.mark.parametrize("path", OVERVIEW, ids=rel)
def test_selfcheck_a_missing_heading_is_found(path: Path) -> None:
    body = text(path)
    required = REQUIRED[path]
    victim = required[2]
    assert heading_problems(body.replace(f"## {victim}", f"## {victim}x"), required, "x")
    assert heading_problems(body.replace("## ", "### ", 1), required, "x")
    first, second = required[0], required[1]
    swapped = (
        body.replace(f"## {first}", "## @@")
        .replace(f"## {second}", f"## {first}")
        .replace("## @@", f"## {second}")
    )
    assert heading_problems(swapped, required, "x"), "headings out of order"
    assert heading_problems(body + f"\n## {first}\n", required, "x"), "a duplicate heading"
    assert heading_problems("", required, "x")


@pytest.mark.parametrize(
    "doctored",
    [
        "42 件のtestが通る",
        "123 tests passed",
        "実行は 30 秒かかる",
        "約 90 秒",
        "16 分で終わる",
        "5 tasks are done",
        "全 17 画面",
        "S1 59/59",
        "3 packages ... 12 パッケージ",
        "最初の 30 分の手順",
        "0.5 seconds",
    ],
)
def test_selfcheck_a_count_or_a_duration_is_found(doctored: str) -> None:
    assert count_problems(doctored, "x")


@pytest.mark.parametrize(
    "fine",
    [
        "開発ループは 15 分で止まります",
        "翌 1 時間の需要",
        "学習は同時に 1 件だけ",
        "gRPC 17233、UI 17234、HTTP 503、RAM 128 GiB、10 分類",
        "## 5 状態機械",
        "最大 3 回の修正、同一の失敗 2 回、最大 2 候補、10 候補まで",
        "`sha256:<64 桁>` と /v1/jobs",
    ],
)
def test_selfcheck_a_policy_limit_a_port_and_a_heading_number_pass(fine: str) -> None:
    assert count_problems(fine, "x") == []


def test_selfcheck_the_allowance_is_exact() -> None:
    assert count_problems("16 分", "x") and count_problems("14 分", "x")
    assert count_problems("2 件", "x") and count_problems("1 時間 30 分", "x")
    assert used_allowances(["15 分と 1 時間と 1 件"]) == set(ALLOWED_QUANTITIES)
    assert used_allowances(["何も無い"]) == set()


@pytest.mark.parametrize(
    "doctored",
    [
        "Y25 は done",
        "| K09 | todo |",
        "K09 は完了した",
        "H12 は実装済み",
        "T10 passed",
        "Y26 waiting_human",
        "M7（実装済み）",
        "M10 は未着手",
    ],
)
def test_selfcheck_a_task_or_milestone_status_is_found(doctored: str) -> None:
    assert status_claim_problems(doctored, "x", task_ids())


@pytest.mark.parametrize(
    "fine",
    [
        "タスクは `todo`、`in_progress`、`waiting_human`、`blocked`、`done` の状態を持つ",
        "`tasks/<ID>.yaml` の `status` が正本",
        "J04 の後に DVC を退役",
        "M5 の候補は変えない",
    ],
)
def test_selfcheck_a_status_word_without_a_task_id_passes(fine: str) -> None:
    assert status_claim_problems(fine, "x", task_ids()) == []


def test_selfcheck_a_known_task_id_set_is_used() -> None:
    assert status_claim_problems("Q99 done", "x", task_ids()) == [], "an unknown id is not a task"
    assert status_claim_problems("Q99 done", "x", ["Q99"])


@pytest.mark.parametrize(
    "doctored",
    [
        "詳しくは docs/dev/plan/m10.md を見る",
        "[CLAUDE.md](CLAUDE.md) を読む",
        "tasks/K09.yaml が正本",
        "tests/unit を実行",
        "ADR-0074 による",
        "src/mlops_factory/paths.py",
        "[構成](ARCHITECTURE.md)",
        "[分類](docs/dev/materials.md)",
        ".claude/agents を見る",
    ],
)
def test_selfcheck_a_development_reference_without_the_tag_is_found(doctored: str) -> None:
    assert dev_ref_problems(doctored, "x")
    assert dev_ref_problems(f"（開発者向け：{doctored}）", "x") == []


def test_selfcheck_a_dev_link_without_the_tag_is_found() -> None:
    from mlops_factory.testing import materials

    category_of = materials.load(ROOT).category_of
    assert dev_link_problems("[a](ARCHITECTURE.md)", ROOT, "x", category_of)
    assert dev_link_problems(
        "[a](docs/dev/adr/0074-claude-code-first-and-console-i18n.md)", ROOT, "x", category_of
    )
    assert dev_link_problems("[a](docs/dev/runbooks/)", ROOT, "x", category_of)
    assert dev_link_problems("（開発者向け）[a](ARCHITECTURE.md)", ROOT, "x", category_of) == []
    assert (
        dev_link_problems(
            "[a](docs/user/guides/console.md) [b](docs/design/01-purpose.md)", ROOT, "x", category_of
        )
        == []
    )


def test_selfcheck_a_tag_without_a_development_reference_is_found() -> None:
    assert dev_tag_problems("これは開発者向けの注意です", "x")
    assert dev_tag_problems("開発者向け：[ARCHITECTURE.md](ARCHITECTURE.md)", "x") == []


@pytest.mark.parametrize(
    ("prompt", "kind"),
    [
        ("型：◎ anomaly を学習して。", "mark"),
        ("型：○ anomaly を学習して。", "mark"),
        ("型：permit issue を実行して。", "permit"),
        ("型：permit を発行して。", "permit"),
        ("型：actor-add を実行して。", "actor-add"),
        ("型：受入評価を実行して。", "acceptance"),
        ("型：token を入力して。", "token"),
        ("型：生のSMSを貼って。", "raw"),
    ],
)
def test_selfcheck_a_bad_prompt_example_is_found(prompt: str, kind: str) -> None:
    labelled = f"{LABEL}\n\n> {prompt}\n"
    assert prompt_problems(labelled, "x"), kind
    assert prompt_problems(f"> {prompt}\n", "x"), "and an unlabelled one"
    assert prompt_problems(f"{LABEL}\n\n> 型：anomaly を学習して、state を報告して。\n", "x") == []


def test_selfcheck_a_mark_on_a_continuation_line_is_found() -> None:
    body = f"{LABEL}\n\n> 型：anomaly を学習して。\n> ◎ 結果を報告して。\n"
    assert prompt_problems(body, "x")


def test_selfcheck_a_human_only_act_delegated_to_claude_code_is_found() -> None:
    assert agent_does_problems("Claude Code が permit を発行します。", "x")
    assert agent_does_problems("Claude Code が token を入力します。", "x")
    assert agent_does_problems("Claude Code は permit を発行しません。", "x") == []


def test_selfcheck_the_classification_checker_finds_a_shadowing_rule_a_missing_rule_and_a_wrong_category() -> (
    None
):
    from mlops_factory.testing import materials

    m = materials.load(ROOT)
    expect = {"ARCHITECTURE.md": "dev", "MLOPS_FACTORY.md": "user"}
    assert classification_problems(m, expect) == []
    shadow = materials.Rule("*.md", "shared", "doctored")
    assert shadow.path != "ARCHITECTURE.md"
    assert any(
        "decided by" in p for p in classification_problems(replace(m, rules=(shadow, *m.rules)), expect)
    )
    no_rule = replace(
        m, rules=tuple(r for r in m.rules if r.path != "MLOPS_FACTORY.md" and r.path != "docs/dev/**")
    )
    assert any(
        "MLOPS_FACTORY.md" in p for p in classification_problems(no_rule, {"MLOPS_FACTORY.md": "user"})
    )
    assert classification_problems(m, {"ARCHITECTURE.md": "user"})
    assert classification_problems(m, {"MLOPS_FACTORY.md": "dev"})
    assert classification_problems(
        replace(m, rules=tuple(r for r in m.rules if r.path != "ARCHITECTURE.md")), expect
    )


def test_selfcheck_a_stale_table_is_found() -> None:
    assert table_problems("a", "b")
    assert table_problems("a", "a") == []


def test_selfcheck_reachability_finds_a_missing_link_an_untagged_architecture_link_and_a_wrong_part() -> None:
    body = "文書へ [ARCH](ARCHITECTURE.md) と [M](MLOPS_FACTORY.md)。\n"
    assert reach_problems("x", body, ROOT, ARCH) == []
    assert reach_problems("x", "リンクなし", ROOT, ARCH)
    assert reach_problems("x", "[a](README.md)", ROOT, MLOPS)
    assert reach_problems("x", body, ROOT, ARCH, only_on_tagged_lines=True), (
        "README: ARCHITECTURE needs the tag"
    )
    assert (
        reach_problems("x", "（開発者向け）[ARCH](ARCHITECTURE.md)", ROOT, ARCH, only_on_tagged_lines=True)
        == []
    )
    mapped = (
        "## 利用者\n\n[M](../MLOPS_FACTORY.md)\n\n## 開発者\n\n[A](../ARCHITECTURE.md)\n\n## 両方が参照する\n"
    )
    base = ROOT / "docs"
    assert reach_problems("x", mapped, base, MLOPS, part="user") == []
    assert reach_problems("x", mapped, base, ARCH, part="dev") == []
    swapped = (
        "## 利用者\n\n[A](../ARCHITECTURE.md)\n\n## 開発者\n\n[M](../MLOPS_FACTORY.md)\n\n## 両方が参照する\n"
    )
    assert reach_problems("x", swapped, base, MLOPS, part="user"), "MLOPS_FACTORY only in the developer part"
    assert reach_problems("x", swapped, base, ARCH, part="dev"), "ARCHITECTURE only in the user part"
    assert links_to("[a](../MLOPS_FACTORY.md)", base, MLOPS) and not links_to(
        "[a](../README.md)", base, MLOPS
    )


def test_selfcheck_the_fact_checks_can_fail() -> None:
    """A doctored ARCHITECTURE.md makes the fact checks report: a wrong port, a wrong group, a missing package."""
    original = text(ARCH)
    doctored = {
        "ports": original.replace("| 5001 |", "| 5002 |"),
        "protected groups": original.replace("| `hooks` |", "| `nosuchgroup` |"),
        "package table": original.replace(
            "| `src/mlops_factory/tuning/` |", "| `src/mlops_factory/tuningx/` |"
        ),
        "interfaces": original.replace("`predictor.py`、", ""),
        "job and task states": original.replace("`lost`", "`vanished`", 1).replace(
            "succeeded / failed", "succeeded / failed / x"
        ),
        "shared paths": original.replace("`assets/assets.lock.json`", "`assets/not-shared.json`"),
        "limits": original.replace("最大 3 回の修正", "最大 4 回の修正"),
    }
    for fact, body in doctored.items():
        assert body != original, fact
        monkey = pytest.MonkeyPatch()
        try:
            monkey.setattr(
                sys.modules[__name__],
                "text",
                lambda p, b=body: b if p == ARCH else Path.read_text(p, encoding="utf-8"),
            )
            assert FACTS[fact](), f"the fact check {fact!r} did not notice the doctored document"
        finally:
            monkey.undo()


def _stale_docstring_fact_with(replacements: dict[Path, str]) -> list[str]:
    """Run fact_stale_docstrings with some files replaced by a doctored text (the others are read as they are)."""
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(
            sys.modules[__name__],
            "text",
            lambda p: replacements[p] if p in replacements else Path.read_text(p, encoding="utf-8"),
        )
        return fact_stale_docstrings()
    finally:
        monkey.undo()


def test_selfcheck_the_stale_docstring_fact_can_fail() -> None:
    """K10: the fact fails on a doctored copy: a corrected docstring that is stale again, a limitation that names the
    wrong files or is gone, and a file that no longer mentions DVC (the limitation would then be out of date)."""
    assert fact_stale_docstrings() == []
    arch = text(ARCH)
    init = SRC / "orchestration/__init__.py"
    assert _stale_docstring_fact_with({init: '"""Skeleton only."""'})
    assert _stale_docstring_fact_with({SRC / "pipelines/__init__.py": '"""DVC pipelines."""'})
    limitation = next(x for x in arch.splitlines() if x.startswith("- **文書と冒頭の説明の食い違い。**"))
    assert _stale_docstring_fact_with({ARCH: arch.replace(limitation, "")})
    assert _stale_docstring_fact_with({ARCH: arch.replace("src/mlops_factory/pipelines/stage.py", "x")})
    no_cases = limitation.replace("`src/mlops_factory/cases/`", "各ケース")
    assert no_cases != limitation and _stale_docstring_fact_with({ARCH: arch.replace(limitation, no_cases)})
    old = limitation.replace(
        "`src/mlops_factory/pipelines/stage.py`", "`src/mlops_factory/console/__init__.py`"
    )
    assert _stale_docstring_fact_with({ARCH: arch.replace(limitation, old)})
    assert _stale_docstring_fact_with({SRC / "pipelines/stage.py": '"""A stage entry point."""'})
