"""K14 (M12 documentation): the documents say what the console of M12 has.

K14-S1  The screens, their routes, the number of navigation entries and the boxes of the Getting Started map in the
        documents are those of the console's source (nav.ts, the message catalogs, routes.tsx, content.ts): the
        screen table and the screen map of the console guide, the list of the advanced guide and the screen table of
        design 17 (section 3) are in navigation order; the guide lists every detail route. The new sections name
        only routes the console serves, API paths of the OpenAPI document, files, commands and `.factory` locations
        that exist, and the numbers they state (the bounds of the time series, the days of the Overview count) and
        the words they list (quick verdicts, evaluator verdicts, kinds of runs) are those of the code. Design 17
        section 8.10 says where the code is and claims no task status and no test result. The user documents name a
        development document only on a line that says 開発者向け, and the pointers of the other documents lead to
        the console guide.

Each checker is a small pure function; the self-checks at the end feed it a doctored input so that no check is
vacuous. Nothing here uses the network or starts a process. The screenshot tour of the guide has no image of the new
screens, and a test requires the guide to say so as long as that is true.
"""

# ruff: noqa: E501  (prose lines and long Japanese literals)

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, get_args

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs"
CONSOLE = ROOT / "console"
SRC = ROOT / "src/mlops_factory"
README = ROOT / "README.md"
MLOPS = ROOT / "MLOPS_FACTORY.md"
ARCH = ROOT / "ARCHITECTURE.md"
DEVELOPMENT = ROOT / "DEVELOPMENT.md"
DOCS_MAP = DOC / "README.md"
GUIDE = DOC / "user/guides/console.md"
ADVANCED = DOC / "user/guides/advanced.md"
QUICK_GUIDE = DOC / "user/guides/quick-modeling.md"
GETTING = DOC / "user/guides/getting-started.md"
DESIGN17 = DOC / "design/17-management-console.md"
DESIGN18 = DOC / "design/18-quick-modeling.md"
IMAGES = DOC / "user/guides/images/console"
EDITED = [
    README,
    MLOPS,
    ARCH,
    DEVELOPMENT,
    DOCS_MAP,
    GUIDE,
    ADVANCED,
    QUICK_GUIDE,
    GETTING,
    DESIGN17,
    DESIGN18,
]
USER_EDITED = [README, GUIDE, ADVANCED, QUICK_GUIDE, GETTING]

# the views M12 added, by the path of the navigation
NEW_PATHS = ("/quick", "/tracking", "/evaluations", "/data", "/activity")
# the screens the guide's section 4.9 explains: the new views and the two that M12 deepened
EXPLAINED_ROUTES = (*NEW_PATHS, "/development/:loop", "/inference")


def _load_sibling(name: str) -> Any:
    """Load a sibling test module by path (the suite runs in importlib mode): their checkers are reused."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "tests/unit" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_K05 = _load_sibling("test_k05_m7_docs")
_K07 = _load_sibling("test_k07_m9_docs")
_K08 = _load_sibling("test_k08_m10_docs")
_K09 = _load_sibling("test_k09_overview_docs")
_K13 = _load_sibling("test_k13_quick_docs")


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


# ----------------------------------------------------------------------------- facts of the console's source


def nav_entries(source: str) -> list[tuple[str, str]]:
    """(path, English label) of the navigation, in order."""
    return re.findall(r'\{ path: "([^"]+)", label: "([^"]+)", task: [^}]*\}', source)


def nav_keys(source: str) -> dict[str, str]:
    return dict(re.findall(r'^\s*"(/[a-z-]*)": "(shell\.nav\.\w+)",$', source, re.M))


def catalog(source: str) -> dict[str, str]:
    return dict(re.findall(r'^\s*"([\w.]+)":\s*"([^"]*)",?$', source, re.M))


def route_paths(source: str) -> list[str]:
    return re.findall(r'\{ path: "([^"]+)", View: \w+ \}', source)


def screen_note_paths(source: str) -> list[str]:
    block = re.search(r"export const SCREEN_NOTES[^=]*= \{(.*?)^\};", source, re.S | re.M)
    assert block is not None, "content.ts has no SCREEN_NOTES"
    return re.findall(r'^\s*"(/[a-z-]*)":', block.group(1), re.M)


def console_facts() -> dict[str, Any]:
    nav_source = text(CONSOLE / "src/nav.ts")
    nav = nav_entries(nav_source)
    keys = nav_keys(nav_source)
    ja = catalog(text(CONSOLE / "src/i18n/messages/ja/shell.ts"))
    en = catalog(text(CONSOLE / "src/i18n/messages/en/shell.ts"))
    routes = route_paths(text(CONSOLE / "src/routes.tsx"))
    return {
        "nav": nav,
        "paths": [p for p, _ in nav],
        "en": [label for _, label in nav],
        "en_catalog": [en[keys[p]] for p, _ in nav],
        "ja": [ja[keys[p]] for p, _ in nav],
        "routes": routes,
        "detail": [r for r in routes if r not in {p for p, _ in nav}],
        "map": screen_note_paths(text(CONSOLE / "src/gettingStarted/content.ts")),
        "api": set(json.loads(text(CONSOLE / "openapi.json"))["paths"]),
    }


FACTS = console_facts()


# ----------------------------------------------------------------------------- reading the documents


def section(body: str, heading_start: str) -> str:
    """The text of the section whose heading line starts with `heading_start` (for example `### 4.9`), up to the next
    heading of the same or a higher level; '' when there is none. Fenced blocks do not end a section."""
    level = len(heading_start) - len(heading_start.lstrip("#"))
    lines = body.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(heading_start)), None)
    if start is None:
        return ""
    fenced = False
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i].lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(rf"^#{{1,{level}}}\s", lines[i]):
            end = i
            break
    return "\n".join(lines[start:end]) + "\n"


def first_table(body: str, header_start: str) -> list[list[str]]:
    """The data rows of the first table whose header line starts with `header_start`."""
    lines = body.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith(header_start)), None)
    if start is None:
        return []
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def cited_routes(body: str) -> list[str]:
    """Every backticked console path (`/x`, `/x/:id`) of a text; API paths are not console routes."""
    found = re.findall(r"`(/[a-z]*(?:[/-][a-z]+)*(?:/:[a-z]+)?)`", body)
    return [p for p in found if not p.startswith(("/api", "/v1"))]


# ----------------------------------------------------------------------------- checkers (pure)


def screen_table_problems(guide: str, facts: Mapping[str, Any]) -> list[str]:
    """The screen table of section 4: one row per navigation entry, in order, that names the entry's English label in
    its first cell (and no other path than the entry's)."""
    rows = first_table(section(guide, "## 4. "), "| 画面 |")
    if len(rows) != len(facts["nav"]):
        return [f"the screen table has {len(rows)} rows, the navigation {len(facts['nav'])} entries"]
    out = []
    for cells, (path, label) in zip(rows, facts["nav"], strict=True):
        if label not in cells[0]:
            out.append(f"row {cells[0]!r} does not name the screen {label!r}")
        wrong = [p for p in cited_routes(cells[0]) if p != path]
        if wrong:
            out.append(f"row {cells[0]!r} names the path {wrong} instead of {path}")
    return out


def screen_map_problems(guide: str, facts: Mapping[str, Any]) -> list[str]:
    rows = first_table(section(guide, "### 4.8"), "| 順 |")
    expected = [
        [str(i), ja, en, f"`{path}`"]
        for i, (path, ja, en) in enumerate(zip(facts["paths"], facts["ja"], facts["en"], strict=True), 1)
    ]
    return [] if rows == expected else [f"the screen map is {rows}, the console's navigation {expected}"]


def count_sentence_problems(guide: str, advanced: str, facts: Mapping[str, Any]) -> list[str]:
    n = len(facts["nav"])
    out = []
    for name, body, pattern in (
        ("console.md (section 4)", guide, r"ナビは\s*(\d+)\s*項目"),
        ("console.md (screen map)", section(guide, "### 4.8"), r"画面の地図も、同じ\s*(\d+)\s*項目"),
        ("advanced.md", advanced, r"の\s*(\d+)\s*画面です"),
    ):
        found = re.findall(pattern, body)
        if found != [str(n)]:
            out.append(f"{name}: states {found}, the console has {n} navigation entries")
    return out


def advanced_list_problems(advanced: str, facts: Mapping[str, Any]) -> list[str]:
    line = next((ln for ln in advanced.splitlines() if ln.startswith("**画面**：")), "")
    if not line:
        return ["advanced.md has no screen list"]
    listed = line.split("画面です", 1)[0]
    positions = [listed.find(f"（{label}）") for label in facts["en"]]
    out = [
        f"the screen list does not name {label!r}"
        for label, p in zip(facts["en"], positions, strict=True)
        if p < 0
    ]
    if not out and positions != sorted(positions):
        out.append("the screen list is not in the order of the navigation")
    return out


def detail_list_problems(guide: str, facts: Mapping[str, Any]) -> list[str]:
    line = next((ln for ln in guide.splitlines() if "詳細画面は、" in ln), "")
    named = cited_routes(line)
    if sorted(named) != sorted(facts["detail"]):
        return [
            f"the guide lists the detail screens {sorted(named)}, routes.tsx has {sorted(facts['detail'])}"
        ]
    return []


def explained_problems(guide: str, facts: Mapping[str, Any]) -> list[str]:
    body = section(guide, "### 4.9")
    if not body:
        return ["the guide has no section 4.9"]
    out = []
    headings = "\n".join(ln for ln in body.splitlines() if ln.startswith("#### "))
    for route in EXPLAINED_ROUTES:
        if f"`{route}`" not in headings:
            out.append(f"no subsection of 4.9 is headed by `{route}`")
    unknown = sorted(p for p in cited_routes(body) if p not in facts["routes"])
    if unknown:
        out.append(f"section 4.9 names paths that are not routes: {unknown}")
    if "どれも読み取りだけです" not in body or not re.search(r"始められません", body):
        out.append("section 4.9 does not say that the screens are read only and start nothing")
    return out


def missing_image_statement_problems(
    guide: str, facts: Mapping[str, Any], images: Sequence[str]
) -> list[str]:
    """No image shows a view M12 added: the tour must say so, naming each of them."""
    out = []
    stems = [p.strip("/") for p in NEW_PATHS]
    pictured = [n for n in images if any(re.search(rf"\d\d-{s}\b", n) for s in stems)]
    if pictured:
        return [f"images of new screens exist ({pictured}): the statement that there are none is stale"]
    tour = section(guide, "## 画面を見ながら使う")
    lines = [ln for ln in tour.splitlines() if "画像が無い画面があります" in ln]
    if len(lines) != 1:
        return ["the tour does not say that some screens have no image"]
    ja = dict(zip(facts["paths"], facts["ja"], strict=True))
    for path in NEW_PATHS:
        if ja[path] not in lines[0]:
            out.append(f"the tour does not name {ja[path]} among the screens without an image")
    if "写っていません" not in lines[0] or "画像はありません" not in lines[0]:
        out.append("the tour does not say that the images do not show them")
    return out


def design_screen_table_problems(design: str, facts: Mapping[str, Any]) -> list[str]:
    """Section 3 of design 17: the navigation's screens in order, then the permit screen; every route appears."""
    rows = first_table(section(design, "## 3. "), "| 画面")
    firsts = [cited_routes(cells[0]) for cells in rows]
    nav_order = [f[0] for f in firsts if f and f[0] in facts["paths"]]
    out = []
    if nav_order != facts["paths"]:
        out.append(f"design 17 section 3 has the screens {nav_order}, the navigation {facts['paths']}")
    named = {p for f in firsts for p in f}
    missing = sorted(set(facts["routes"]) - named)
    if missing:
        out.append(f"design 17 section 3 does not name the routes {missing}")
    unknown = sorted(named - set(facts["routes"]))
    if unknown:
        out.append(f"design 17 section 3 names paths that are not routes: {unknown}")
    return out


def api_path_problems(body: str, facts: Mapping[str, Any]) -> list[str]:
    cited = {p.rstrip("/") for p in re.findall(r"(?<![\w.])(/api/[a-z/{}-]+[a-z}])", body)}
    return [f"{p} is not a path of the OpenAPI document" for p in sorted(cited - facts["api"])]


def status_section_problems(design: str, known_tasks: Sequence[str]) -> list[str]:
    body = section(design, "### 8.10")
    if not body:
        return ["design 17 has no section 8.10"]
    out = []
    if design.index("### 8.10") < design.index("### 8.9"):
        out.append("section 8.10 is not at the end of section 8")
    if "タスクの状態と検査の結果は主張しない" not in body or "tasks/<ID>.yaml" not in body:
        out.append("section 8.10 does not say that tasks/ is the canon and that it claims no result")
    out += _K09.status_claim_problems(body, "design 17 section 8.10", known_tasks)
    out += claim_count_problems(body, "design 17 section 8.10")
    # every module of the M12 read models and every view it adds is named
    for module in (
        "quick",
        "tracking",
        "evaluations",
        "loop_detail",
        "data_reports",
        "inference",
        "activity",
    ):
        if f"`{module}.py`" not in body:
            out.append(f"section 8.10 does not name `{module}.py`")
    for view in ("Quick", "Tracking", "Evaluations", "LoopDetail", "DataReports", "Inference", "Activity"):
        if f"`{view}.tsx`" not in body:
            out.append(f"section 8.10 does not name `{view}.tsx`")
    return out


def claim_count_problems(body: str, name: str) -> list[str]:
    """No count of tests, no duration and no word of a passed check stands for a status of the implementation."""
    pattern = re.compile(
        r"\d+\s*(?:passed|failed|skipped|tests?|テスト|試験|検査|秒|ms)(?![A-Za-z])|全部通|通過した|合格した"
    )
    return [
        f"{name}:{no}: states a result: {m.group(0)!r}"
        for no, ln in enumerate(body.splitlines(), 1)
        for m in pattern.finditer(ln)
    ]


def activity_fact_problems(
    guide: str, source_bound: int, quick_bound: int, days: int, kinds: Sequence[str]
) -> list[str]:
    body = section(guide, "## 4. ")
    out = []
    if f"新しい {source_bound} 件（quick は {quick_bound} 件）" not in body:
        out.append("the bounds of the time series are not those of the code")
    if section(guide, "### 4.9").count(f"直近{days}日") != 1 or f"直近{days}日" not in body:
        out.append("the days of the Overview count are not those of the code")
    words = {
        "quick": "quick の実行",
        "pipeline": "pipeline の workflow",
        "tuning": "tuning（",
        "experiment_loop": "実験 loop",
        "batch": "バッチ job",
        "async_job": "非同期 job",
        "case_run": "ケースの実行の手順",
        "acceptance": "受入評価の受付",
    }
    if set(words) != set(kinds):
        out.append(f"the kinds of runs of the code are {sorted(kinds)}; this check knows {sorted(words)}")
    activity = section(guide, "#### 実行の時系列")
    out += [
        f"the time series section does not name the kind {k!r}"
        for k in kinds
        if words.get(k, "\0") not in activity
    ]
    return out


def verdict_word_problems(
    guide: str, quick_words: Sequence[str], evaluator_words: Sequence[str]
) -> list[str]:
    out = []
    for heading, words in (("#### クイック", quick_words), ("#### 評価", evaluator_words)):
        body = section(guide, heading)
        out += [f"{heading}: does not name the verdict `{w}`" for w in words if f"`{w}`" not in body]
    return out


def quick_pointer_problems(quick: str) -> list[str]:
    body = section(quick, "### 管理コンソールで見る")
    if not body:
        return ["the quick guide has no section about the console"]
    out = [f"the section does not name `{p}`" for p in ("/quick", "/quick/:run") if f"`{p}`" not in body]
    if "読み取りだけです" not in body or "始められず" not in body:
        out.append("the section does not say that the console is read only and starts no run")
    if "factory console serve" not in body or "(console.md)" not in body:
        out.append("the section does not say how to start the console or lead to its guide")
    if quick.index("### 管理コンソールで見る") > quick.index("## 7. "):
        out.append("the section is not in section 6")
    return out


def pointer_problems(bodies: Mapping[Path, str]) -> list[str]:
    """Every other document that describes the console leads to what M12 added."""
    out = []
    needs: dict[Path, tuple[str, ...]] = {
        README: ("quick の実行・MLflow の実験・評価の報告・データと記録・実行の時系列", "手順書の 4.9"),
        MLOPS: ("実行の時系列も読めます", "読み取りだけ", "docs/user/guides/console.md"),
        ARCH: ("console/readmodels/scope.py", "`mlflow` は import せず", "0077-console-visibility.md"),
        DEVELOPMENT: ("| M12 |", "## M12 のコードの地図", "docs/dev/plan/m12.md"),
        DOCS_MAP: ("(user/guides/console.md)", "(dev/plan/m12.md)"),
        GETTING: ("(console.md)", "実行の時系列"),
        ADVANCED: ("console.md#49-開発実験推論の記録を読む",),
    }
    for path, phrases in needs.items():
        out += [f"{rel(path)}: no {p!r}" for p in phrases if p not in bodies[path]]
    if "管理コンソールの画面（将来）" in bodies[DESIGN18]:
        out.append("design 18 still calls the console screens of quick a future thing")
    if "(user/guides/console.md)" not in _K08.user_part(bodies[DOCS_MAP]):
        out.append("docs/README.md: the user part does not link to the console guide")
    return out


def new_sections(bodies: Mapping[Path, str]) -> list[tuple[Path, str]]:
    """The text M12 added, with the document it is in (links are resolved from that document)."""
    return [
        (GUIDE, section(bodies[GUIDE], "### 4.8") + section(bodies[GUIDE], "### 4.9")),
        (QUICK_GUIDE, section(bodies[QUICK_GUIDE], "### 管理コンソールで見る")),
        (DESIGN17, section(bodies[DESIGN17], "### 8.10")),
        (DEVELOPMENT, section(bodies[DEVELOPMENT], "## M12 のコードの地図")),
    ]


def reality_problems(path: Path, body: str, tree: Any) -> list[str]:
    name = rel(path)
    out = _K09.path_problems(body, name, _K09.registry_patterns())
    out += _K09.factory_component_problems(body, name)
    out += _K09.package_problems(body, name)
    out += _K05.command_problems(body, name, tree, _K05.make_targets())
    out += _K09.bare_command_problems(body, name, tree)
    out += _K07.link_problems(body, path.parent)
    return out


def bodies() -> dict[Path, str]:
    return {p: text(p) for p in EDITED}


# ----------------------------------------------------------------------------- S1: facts of the console


def test_the_console_source_agrees_with_itself_about_the_screens() -> None:
    from mlops_factory.console import screens

    declared = [s.path for s in screens.load(screens.disk_reader(ROOT)).screens]
    assert FACTS["paths"][0] == "/getting-started" and FACTS["paths"] == declared, "nav.ts is the declaration"
    assert set(NEW_PATHS) <= set(FACTS["paths"])
    assert FACTS["en_catalog"] == FACTS["en"], "the English catalog and nav.ts name the screens alike"
    assert FACTS["map"] == FACTS["paths"], (
        "the Getting Started map has one box per navigation entry, in order"
    )
    assert set(FACTS["paths"]) <= set(FACTS["routes"]) and FACTS["detail"]


def test_the_screen_table_of_the_guide_is_the_navigation() -> None:
    assert screen_table_problems(text(GUIDE), FACTS) == []


def test_the_screen_map_of_the_guide_is_the_navigation_with_both_names() -> None:
    assert screen_map_problems(text(GUIDE), FACTS) == []


def test_the_documents_state_the_number_of_navigation_entries() -> None:
    assert count_sentence_problems(text(GUIDE), text(ADVANCED), FACTS) == []


def test_the_screen_list_of_the_advanced_guide_is_the_navigation() -> None:
    assert advanced_list_problems(text(ADVANCED), FACTS) == []


def test_the_guide_lists_every_detail_screen() -> None:
    assert detail_list_problems(text(GUIDE), FACTS) == []


def test_the_guide_explains_the_new_screens_as_read_only() -> None:
    assert explained_problems(text(GUIDE), FACTS) == []


def test_the_tour_says_that_the_new_screens_have_no_image() -> None:
    assert missing_image_statement_problems(text(GUIDE), FACTS, [p.name for p in IMAGES.glob("*.png")]) == []


def test_the_screen_table_of_design_17_is_the_navigation_and_names_every_route() -> None:
    assert design_screen_table_problems(text(DESIGN17), FACTS) == []
    assert "ナビは17項目" not in text(DESIGN17)


def test_the_api_paths_the_new_sections_name_are_served() -> None:
    """Section 8 of design 17 (the M12 screens) and the new sections of the user guides."""
    design = section(text(DESIGN17), "## 8 ")
    assert len(re.findall(r"/api/", design)) >= 15, "the design names the paths it is checked on"
    assert api_path_problems(design, FACTS) == []
    for path, body in new_sections(bodies()):
        assert api_path_problems(body, FACTS) == [], rel(path)


def test_the_facts_of_the_time_series_in_the_guide_are_the_code() -> None:
    from mlops_factory.console.readmodels import activity
    from mlops_factory.console.readmodels.activity_models import ActivityKind

    assert (
        activity_fact_problems(
            text(GUIDE),
            activity.SOURCE_BOUND,
            activity.QUICK_BOUND,
            activity.RECENT_DAYS,
            get_args(ActivityKind),
        )
        == []
    )


def test_the_verdict_words_in_the_guide_are_the_code() -> None:
    quick_words = _K13.code_facts()["verdicts"]
    assert len(quick_words) == 4
    schema = json.loads(text(CONSOLE / "openapi.json"))
    assert schema["paths"]["/api/evaluations/{report}"], "the report screen exists"
    assert verdict_word_problems(text(GUIDE), quick_words, ("pass", "fail", "inconclusive")) == []


def test_the_commands_the_guide_says_write_the_data_and_cards_exist() -> None:
    tree = _K05.command_tree()
    for group, sub in (
        ("data", "split"),
        ("data", "eda"),
        ("report", "case"),
        ("report", "replay"),
        ("report", "cards"),
    ):
        assert sub in tree.children[group].children, (group, sub)
    assert "--out" in tree.children["report"].children["cards"].options


def test_the_local_model_card_limit_stated_by_the_design_is_true() -> None:
    """Section 8.10 says that no product path calls the writer of the local Model Card: if one does, the limit is
    stale."""
    callers = [
        p.relative_to(ROOT).as_posix()
        for p in sorted(SRC.rglob("*.py"))
        if re.search(r"(?<!def )\bwrite_model_card\(", p.read_text(encoding="utf-8"))
    ]
    assert callers == [], callers
    assert "write_model_card" in section(text(DESIGN17), "### 8.10")


def imports_of(source: str, package: str) -> bool:
    """True when the module imports `package` (or a part of it), anywhere in it; words in a docstring do not count."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        if any(n == package or n.startswith(f"{package}.") for n in names):
            return True
    return False


def test_the_console_does_not_import_mlflow_as_the_architecture_says() -> None:
    found = [
        p.relative_to(ROOT).as_posix()
        for p in sorted((SRC / "console").rglob("*.py"))
        if imports_of(p.read_text(encoding="utf-8"), "mlflow")
    ]
    assert found == [], found
    assert imports_of("def f():\n    from mlflow.tracking import MlflowClient\n", "mlflow")
    assert not imports_of('"""it does not\nimport mlflow\n"""\n', "mlflow")


def test_design_17_section_8_10_places_the_code_and_claims_no_result() -> None:
    assert status_section_problems(text(DESIGN17), sorted(_K09.task_ids())) == []
    assert "この節は仕様であり、実装済みの状態を主張しない" in text(DESIGN17)


def test_the_quick_guide_says_how_to_see_runs_in_the_console() -> None:
    assert quick_pointer_problems(text(QUICK_GUIDE)) == []


def test_the_other_documents_lead_to_the_new_screens() -> None:
    assert pointer_problems(bodies()) == []


# ----------------------------------------------------------------------------- S1: what is named exists


def test_the_new_sections_name_only_things_that_exist() -> None:
    tree = _K05.command_tree()
    sections = new_sections(bodies())
    for path, body in sections:
        assert body, f"{rel(path)}: the new section is missing"
        assert reality_problems(path, body, tree) == [], rel(path)


@pytest.mark.parametrize("path", EDITED, ids=rel)
def test_the_links_and_anchors_of_the_edited_documents_resolve(path: Path) -> None:
    assert _K07.link_problems(text(path), path.parent) == []
    assert _K07.anchor_problems(text(path), path.parent) == []


def test_the_new_sections_state_no_result_and_no_pass() -> None:
    for path, body in new_sections(bodies()):
        if path in (GUIDE, QUICK_GUIDE):
            assert claim_count_problems(body, rel(path)) == []
            assert _K13.pass_claim_problems(body, rel(path)) == []


# ----------------------------------------------------------------------------- S1: development references


@pytest.mark.parametrize("path", USER_EDITED, ids=rel)
def test_a_user_document_names_a_development_document_only_on_a_tagged_line(path: Path) -> None:
    assert _K08.dev_ref_problems(text(path), rel(path)) == []


def test_the_user_overview_and_the_user_part_of_the_map_keep_the_rule() -> None:
    assert _K09.dev_ref_problems(text(MLOPS), rel(MLOPS)) == []
    assert _K08.dev_ref_problems(_K08.user_part(text(DOCS_MAP)), rel(DOCS_MAP)) == []


# ----------------------------------------------------------------------------- self-checks


def doctored(body: str, old: str, new: str) -> str:
    assert old in body, f"the self-check needs {old!r}"
    return body.replace(old, new, 1)


def test_selfcheck_the_screen_table_map_and_counts_fail_on_doctored_text() -> None:
    guide, advanced = text(GUIDE), text(ADVANCED)
    row = next(ln for ln in guide.splitlines() if ln.startswith("| クイック（Quick）"))
    assert screen_table_problems(doctored(guide, row + "\n", ""), FACTS)
    assert screen_table_problems(doctored(guide, "| クイック（Quick） |", "| クイック（Runs） |"), FACTS)
    tracking = FACTS["paths"].index("/tracking") + 1  # its place in the map, from the navigation
    assert screen_map_problems(
        doctored(guide, f"| {tracking} | トラッキング |", f"| {tracking} | 追跡 |"), FACTS
    )
    assert screen_map_problems(doctored(guide, "`/activity` |\n", "`/activities` |\n"), FACTS)
    n = len(FACTS["nav"])  # the number the documents state, derived from the navigation (I09)
    assert count_sentence_problems(doctored(guide, f"ナビは {n} 項目", "ナビは 13 項目"), advanced, FACTS)
    assert count_sentence_problems(guide, doctored(advanced, f"の {n} 画面です", "の 13 画面です"), FACTS)
    assert count_sentence_problems(
        doctored(guide, f"ナビは {n} 項目", f"ナビは {n + 1} 項目"), advanced, FACTS
    )
    assert advanced_list_problems(doctored(advanced, "評価（Evaluations）、", ""), FACTS)
    swapped = doctored(
        advanced, "クイック（Quick）、トラッキング（Tracking）", "トラッキング（Tracking）、クイック（Quick）"
    )
    assert advanced_list_problems(swapped, FACTS)
    assert detail_list_problems(doctored(guide, "、`/development/:loop` です", " です"), FACTS)


def test_selfcheck_the_explanation_and_image_statements_fail_on_doctored_text() -> None:
    guide = text(GUIDE)
    assert explained_problems(doctored(guide, "どれも読み取りだけです", "読めます"), FACTS)
    assert explained_problems(doctored(guide, "#### 評価（`/evaluations`", "#### 評価（`/reports`"), FACTS)
    assert missing_image_statement_problems(doctored(guide, "画像が無い画面があります", "画像"), FACTS, [])
    assert missing_image_statement_problems(guide, FACTS, ["16-quick.png"])
    assert missing_image_statement_problems(guide, FACTS, ["12-search.png"]) == []


def test_selfcheck_the_design_checks_fail_on_doctored_text() -> None:
    design = text(DESIGN17)
    row = next(ln for ln in design.splitlines() if ln.startswith("| Activity（`/activity`）"))
    assert design_screen_table_problems(doctored(design, row + "\n", ""), FACTS)
    assert api_path_problems("`GET /api/activity/latest`", FACTS)
    assert api_path_problems("`GET /api/activity`", FACTS) == []
    known = sorted(_K09.task_ids())
    claimed = doctored(
        design,
        "### 8.10 実装状況と限界（2026-11-30）\n",
        "### 8.10 実装状況と限界（2026-11-30）\n\nY31は完了した。\n",
    )
    assert status_section_problems(claimed, known)
    counted = doctored(
        design,
        "### 8.10 実装状況と限界（2026-11-30）\n",
        "### 8.10 実装状況と限界（2026-11-30）\n\n45 テストが通る。\n",
    )
    assert status_section_problems(counted, known)
    assert status_section_problems(doctored(design, "`activity.py`・", ""), known)


def test_selfcheck_the_code_fact_checks_fail_on_doctored_text() -> None:
    guide = text(GUIDE)
    from mlops_factory.console.readmodels.activity_models import ActivityKind

    kinds = get_args(ActivityKind)
    assert activity_fact_problems(guide, 1000, 500, 7, kinds)
    assert activity_fact_problems(guide, 2000, 500, 14, kinds)
    assert activity_fact_problems(guide, 2000, 500, 7, (*kinds, "training"))
    assert verdict_word_problems(
        doctored(guide, "`no_detectable_difference`・`inconclusive` の 4 語", "の 4 語"),
        ("no_detectable_difference",),
        (),
    )


def test_selfcheck_the_pointer_and_reality_checks_fail_on_doctored_text() -> None:
    changed = bodies()
    changed[DOCS_MAP] = doctored(changed[DOCS_MAP], "(user/guides/console.md)", "(user/guides/advanced.md)")
    assert pointer_problems(changed)
    quick = text(QUICK_GUIDE)
    assert quick_pointer_problems(doctored(quick, "始められず", "始められて"))
    tree = _K05.command_tree()
    assert reality_problems(GUIDE, "`uv run factory data merge --case anomaly`", tree)
    assert reality_problems(GUIDE, "`src/mlops_factory/console/readmodels/missing.py`", tree)
    assert reality_problems(GUIDE, "[x](no-such-file.md)", tree)
    assert claim_count_problems("12 tests pass", "x") and claim_count_problems("10 の手順", "x") == []
