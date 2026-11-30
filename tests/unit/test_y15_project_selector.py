"""Y15 (M9, ADR-0073 decision 2): the Project and Model selector of the console frontend.

A Project is a case and a Model is one of that case's models. The selection lives in the URL query
(`#/models?project=fraud&model=xgboost`) and nowhere else: nothing is stored on the server, and the
browser's storage is not used (the Y22 guard forbids it, and these tests check the selector sources for it
too).

S1 (the URL carries the selection, and every read follows it): the selector is at the top of every page,
writes the selection to the address (a new history entry: back and forward restore it) and reads it back
from there, so a reload or a shared address gives the same selection; a navigation link keeps it. Every read
the client makes carries `project` (and `model`) on the routes that take them, the TanStack Query keys hold
them (switching never shows the rows of the previous selection), polling goes on, and the routes by id and
the routes that are not data carry none. S2 (global items say so): an answer's `scope` is shown next to it:
`filtered` / `partial` (with the sections that could not be filtered, each in words with a chip) / `global`
(a prominent "not filtered by Project": a global item never looks filtered) / `none`. Checked on eight
screens with a fixture for each value. S3 (an unusable address): an unknown project, a model of another
project, a model without a project and a repeated parameter fall back to All projects / All models AND are
explained on the page (never silently); the unusable value is never sent; the page works with the browser's
storage blocked.

The behaviour is asserted by running the Vitest files BY NAME; the run is repeated on COPIES of the source
broken in the ways that matter (a model of any project accepted, the selection left out of a query key, a
global answer shown as filtered, a selection that replaces the history entry, a read of the browser's
storage ...): the same tests must then FAIL. The vocabulary of the frontend (`scope/vocabulary.json`) is
compared with the backend's `CASE_MODELS`, and the table of how the backend treats `project` on each route
with `ROUTE_CLASSES`.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

from mlops_factory.console.readmodels import models as read_models
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.readmodels.vocab import CASE_MODELS, CASES
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
SCOPE = SRC / "scope"
GENERATED = SRC / "api" / "generated"
GLOSSARY = SRC / "glossary" / "entries"
GLOBAL_WORDS = "Global: not filtered by Project"
Y15_FILES = [
    "src/scope/scope.test.ts",
    "src/scope/ScopeBar.test.tsx",
    "src/scope/ScopeNote.test.tsx",
    "src/scope/projectQueries.test.tsx",
    "src/scope/projectReach.test.tsx",
    "src/chipCoverage.test.tsx",
    "src/api/polling.test.tsx",
]


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y15 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def source(rel: str) -> str:
    return strip_comments((SRC / rel).read_text(encoding="utf-8"))


# Y19 (ADR-0073 decision 8): the ONE file allowed to touch `localStorage`. It keeps the constant "1" under
# one key (the first-visit banner was closed): no token, no value of the API, no selection. The rest of the
# storage ban stays: `sessionStorage`, `indexedDB` and cookies are forbidden there too, and every other file
# may use none of them.
STORAGE_EXCEPTION = "gettingStarted/firstVisit.ts"
_COOKIE = r"document\s*\.\s*cookie"
STORAGE_BAN = rf"\b(?:localStorage|sessionStorage|indexedDB)\b|{_COOKIE}"
STORAGE_BAN_IN_EXCEPTION = rf"\b(?:sessionStorage|indexedDB)\b|{_COOKIE}"


def app_files() -> list[Path]:
    support = {"testing.tsx", "testFixtures.ts", "setup.ts"}
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and GENERATED not in p.parents
        and ".test." not in p.name
        and p.name not in support
    ]


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y22_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The Y15 Vitest files, run once per pytest session (the console's tests use real timers)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y15-vitest-result.json"
    with FileLock(str(shared / "y15-vitest.lock"), timeout=1500):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y15-vitest") / "report.json", Y15_FILES)
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, str]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


# ------------------------------------------------------------------------ the vocabulary and the route table


def test_the_frontend_vocabulary_is_the_backends_closed_vocabulary() -> None:
    frontend = json.loads((SCOPE / "vocabulary.json").read_text(encoding="utf-8"))
    assert frontend == {case: list(models) for case, models in CASE_MODELS.items()}
    assert list(frontend) == list(CASES)  # the order of the selector is the backend's
    doc = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    scope = doc["components"]["schemas"]["Scope"]["properties"]
    assert scope["project"]["anyOf"][0]["enum"] == list(frontend)
    assert scope["model"]["anyOf"][0]["enum"] == list(
        dict.fromkeys(m for ms in frontend.values() for m in ms)
    )


def test_the_route_table_of_the_frontend_tests_is_the_backends() -> None:
    text = (SCOPE / "projectQueries.test.tsx").read_text(encoding="utf-8")
    block = text[text.index("export const ROUTE_CLASSES") :]
    block = block[: block.index("};")]
    table = dict(re.findall(r'"(/api/[a-z0-9/{}\-]+)": "(\w+)"', block))
    assert table == ROUTE_CLASSES


def _client_calls() -> dict[str, str]:
    """Path -> the text of the client's entry for it (from its `getAt("<path>"` to the next entry)."""
    text = source("api/client.ts")
    start = text.index("return {\n    health:")
    body = text[start:]
    parts = re.split(r"(?=\b(?:getAt|get)\(\s*\"/api/|send\(\s*\"get\",\s*\"/api/)", body)
    out: dict[str, str] = {}
    for part in parts:
        match = re.match(r"(?:getAt|get|send)\(\s*(?:\"get\",\s*)?\"(/api/[a-z0-9/{}\-]+)\"", part)
        if match:
            out[match.group(1)] = part
    return out


def test_the_client_sends_the_selection_exactly_on_the_routes_that_take_it() -> None:
    calls = _client_calls()
    assert set(calls) >= {p for p in ROUTE_CLASSES if p != "/api/csrf"}, set(ROUTE_CLASSES) - set(calls)
    for path, kind in ROUTE_CLASSES.items():
        if path not in calls:
            continue
        carries = "scopeParams(" in calls[path]
        # the kill switch is global and is read WITHOUT a selection (one flag, shared by the banner)
        expected = kind in {"scoped", "global"} and path != "/api/kill-switch"
        assert carries == expected, f"{path} ({kind}): carries the selection = {carries}"


def test_every_scoped_query_has_the_selection_in_its_key_and_the_kill_switch_has_none() -> None:
    text = source("api/queries.ts")
    hooks = re.findall(r"export function (use\w+)\(([^)]*)\)[^{]*\{(.*?)\n\}", text, re.DOTALL)
    assert len(hooks) >= 20
    for name, _args, body in hooks:
        if name in {"useKillSwitch", "useCandidate"}:
            assert "scope" not in body.lower(), name
            continue
        assert "useScopeQuery()" in body, f"{name} does not read the selection"
        assert "...scopeKey(scope)" in body, f"{name}: the selection is not in the query key"
        assert re.search(r"api\.\w+\((?:scope|\{ \.\.\.q, \.\.\.scope \})\)", body), (
            f"{name}: the call does not carry the selection"
        )


def navigations_that_drop_the_selection(text: str) -> list[str]:
    """The `navigate(...)` calls that are not `scoped(...)`, a history step or an object with a `search`."""
    calls = re.findall(r"\bnavigate\(((?:[^()]|\([^()]*\))*)\)", text)
    return [c for c in calls if not (c.startswith("scoped(") or c.lstrip("-").isdigit() or "search" in c)]


def test_every_navigation_keeps_the_selection() -> None:
    """Two kinds of way to move: a `navigate(...)` call, and a link (the router's `Link`, built only by
    `ResourceLink`, the breadcrumbs, the list links, the navigation). Both exist; each keeps the selection."""
    assert "<NavLink to={scoped(item.path)}" in source("App.tsx")
    calls: dict[str, int] = {}
    for path in app_files():
        rel = path.relative_to(SRC).as_posix()
        text = source(rel)
        count = len(re.findall(r"\bnavigate\(", text))
        if count:
            calls[rel] = count
        assert navigations_that_drop_the_selection(text) == [], rel
    # the calls that remain: the selector itself (a new history entry with the selection), the page
    # offset (the address's own query, replaced in place) and the language (Y24: the `lang` of the address,
    # replaced in place, every other parameter kept); every other way to move is a link
    assert set(calls) == {"scope/useScope.ts", "components/usePage.ts", "i18n/I18nProvider.tsx"}, calls
    assert "withSelection(location.search, next)" in source("scope/useScope.ts")
    # links: each carries the selection of the address, or sets it for what it opens
    resources = source("links/resources.ts")
    assert "search: carriedSearch(currentSearch)" in resources  # a detail link keeps the Project and Model
    # a model link sets them (and keeps the language of the address, Y24)
    assert "search: selectionSearch({ project: owner, model: id }, parseLang(currentSearch))" in resources
    assert "const scoped = useScoped();" in source("links/Breadcrumbs.tsx")
    assert "<Link to={scoped(crumb.path)}>" in source("links/Breadcrumbs.tsx")
    assert "search: selectionSearch({ project }, parseLang(search))" in source(
        "links/DetailParts.tsx"
    )  # a list link names its Project (and keeps the language of the address, Y24)
    link = source("links/ResourceLink.tsx")
    assert "resourceTarget(" in link and "to={to}" in link  # the address comes from the checked target only
    # and no other file makes a link target: the router's Link is imported by these files and no other
    linkers = {
        path.relative_to(SRC).as_posix()
        for path in app_files()
        if re.search(r"\b(?:Link|NavLink)\b", source(path.relative_to(SRC).as_posix()))
        and 'from "react-router"' in source(path.relative_to(SRC).as_posix())
    }
    assert linkers == {
        "App.tsx",
        "charts/ui.tsx",
        "components/DigestText.tsx",
        "links/Breadcrumbs.tsx",
        "links/DetailParts.tsx",
        "links/ResourceLink.tsx",
    }, linkers


# ----------------------------------------------------------------------------- the address is the only state


def test_the_selection_has_no_state_of_its_own_and_uses_no_storage() -> None:
    for rel in (
        "scope/scope.ts",
        "scope/useScope.ts",
        "scope/ScopeBar.tsx",
        "scope/ScopeNote.tsx",
        "scope/NotProjectScoped.tsx",
        "scope/sent.ts",
    ):
        text = source(rel)
        assert not re.search(
            r"\b(?:useState|useReducer|useEffect|createContext|useSyncExternalStore)\b", text
        ), f"{rel}: a second copy of the selection could differ from the address"
        assert not re.search(
            r"\b(?:localStorage|sessionStorage|indexedDB)\b|document\s*\.\s*cookie|\bwindow\s*\.\s*history\b",
            text,
        ), rel
        assert "useSearchParams" not in text, (
            f"{rel}: the polyfill of useSearchParams is refused by the bundle check"
        )
    hook = source("scope/useScope.ts")
    assert "useLocation()" in hook and "useNavigate()" in hook
    # a change is a NEW history entry, so back and forward restore the previous selection
    change = hook[hook.index("export function useSetSelection") : hook.index("export function useScoped")]
    assert "replace" not in change
    # no server side: the client has no route that stores a selection
    client = source("api/client.ts")
    assert not re.search(r"selection|preference|favou?rite", client, re.IGNORECASE)


# ----------------------------------------------------------------------------- S1


def test_s1_the_selector_is_at_the_top_of_every_page_and_the_address_carries_the_selection(
    vitest: list[dict[str, str]],
) -> None:
    f = "ScopeBar.test.tsx"
    passed(vitest, f, "is at the top of every page: before the view")
    passed(vitest, f, "is made of native selects with real labels and a chip beside each label")
    passed(vitest, f, "offers the models of the chosen project only")
    passed(vitest, f, "writes the selection to the address, and All projects removes it")
    passed(vitest, f, "clears a model that the new project does not have, and keeps one that it has too")
    passed(vitest, f, "drops the page offset of a list when the selection changes")
    passed(vitest, f, "is restored by the back and forward buttons")
    passed(vitest, f, "is the same after a reload or from a shared address")
    passed(vitest, f, "keeps the selection when a navigation link is followed")
    passed(vitest, f, "is also on a detail page, which says it is addressed by its id")
    passed(vitest, "scope.test.ts", "is exactly what the OpenAPI document of the console allows")
    app = source("App.tsx")
    assert app.index("<ScopeBar />") < app.index('<div className="sticky-status">'), (
        "the selector is above the bars"
    )
    box = app[app.index('<div className="sticky-status">') :]
    box = box[: box.index("</div>")]
    assert "<OperationsBar me={me} />" in box and "<KillSwitchBanner />" in box  # the Y22 stack is as it was
    assert "ScopeBar" not in box


def test_s1_every_read_carries_the_selection_and_switching_never_shows_the_rows_of_the_other(
    vitest: list[dict[str, str]],
) -> None:
    f = "projectQueries.test.tsx"
    passed(vitest, f, "sends project and model once to every route that takes them")
    passed(vitest, f, "sends a project alone when there is no model, and neither when nothing is selected")
    passed(vitest, f, "keeps the other parameters of the screen")
    passed(vitest, f, "locks the screen's own Case filter to the Project")
    passed(vitest, f, "never shows the rows of the previous selection while another one loads")
    passed(vitest, f, "separates the answers of two models of one project")
    passed(vitest, f, "keeps polling the selected scope on the interval")
    passed(
        vitest,
        f,
        "shows the console's own error panel, with its reason, when the backend refuses a scope (422)",
    )
    passed(vitest, "polling.test.tsx", "are what the queries really use when nothing overrides them")


def test_s1_the_chips_cover_the_selector_and_the_notes(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        "chipCoverage.test.tsx",
        "Y15: the Project and Model controls and the scope notes",
        at_least=13,
    )
    passed(vitest, "chipCoverage.test.tsx", "the notice of an address that cannot be used has its chip too")
    entries: dict[str, Any] = {}
    for path in sorted(GLOSSARY.glob("*.json")):
        entries.update(json.loads(path.read_text(encoding="utf-8")))
    for term in (
        "control.project",
        "control.model",
        "concept.scope_filtered",
        "concept.scope_partial",
        "concept.scope_global",
        "concept.scope_unapplied",
        "concept.scope_ignored",
        "concept.scope_detail",
    ):
        assert term in entries, term
        assert re.search(
            rf'term="{re.escape(term)}"', source("scope/ScopeBar.tsx") + source("scope/ScopeNote.tsx")
        )


# ----------------------------------------------------------------------------- S2


def test_s2_a_global_item_says_it_is_not_filtered_by_project_and_never_looks_filtered(
    vitest: list[dict[str, str]],
) -> None:
    f = "ScopeNote.test.tsx"
    for title in (
        "filtered: says Filtered to <project> / <model>",
        "filtered by a project only: names the project and no model",
        "partial: says Filtered to ... and lists, in words with a chip each",
        "global with a project selected: says it is not filtered by Project, prominently, and never "
        "Filtered to",
        "global with nothing selected, and none with nothing selected: no note at all",
        "none while a project is selected: warns that the selection did not reach the answer",
    ):
        passed(
            vitest, f, title, at_least=8
        )  # Overview, Cases, Models, Release, Inference, Ledger, Pipelines, Monitoring
    passed(
        vitest,
        f,
        "Ledger: the budget is global, the jobs are filtered, the queue aggregates say they are not",
    )
    passed(vitest, f, "Overview: the kill switch read is shown as global when a project is selected")
    passed(vitest, f, "has a glossary entry for every section the backend can leave unfiltered")
    note = source("scope/ScopeNote.tsx")
    assert '"scope.global"' in (SCOPE / "ScopeNote.tsx").read_text(encoding="utf-8")
    assert GLOBAL_WORDS in (SRC / "i18n" / "messages" / "en" / "scope.ts").read_text(encoding="utf-8")
    # the global branch is its own element (a bordered notice), the filtered one another
    assert (
        'data-scope="global"' in note and 'data-scope="filtered"' in note and 'data-scope="partial"' in note
    )
    assert "notice notice-info scope-note scope-global" in note
    assert "Filtered to" not in note[note.index('scope.applied === "global"') : note.index("const project =")]


def test_s2_every_word_of_a_partial_answer_has_a_chip_and_is_the_backends() -> None:
    schema = read_models.Scope.model_json_schema()["properties"]["unfiltered_sections"]["items"]["enum"]
    assert len(schema) == 24
    note = (SCOPE / "ScopeNote.tsx").read_text(encoding="utf-8")
    table = dict(re.findall(r"^\s+(\w+): \{ term: \"([a-z_]+\.[a-z_]+)\" \},$", note, re.MULTILINE))
    assert list(table) == schema, (
        "the words of the note are the sections the backend can leave unfiltered, in order"
    )
    entries: dict[str, Any] = {}
    for path in sorted(GLOSSARY.glob("*.json")):
        entries.update(json.loads(path.read_text(encoding="utf-8")))
    for section, term in table.items():
        assert term in entries, f"{section}: no glossary entry {term}"


def test_s2_the_new_css_uses_the_light_tokens_only_and_no_inline_style() -> None:
    css = (SRC / "styles.css").read_text(encoding="utf-8")
    block = css[css.index("/* Y15 Project and Model") :]
    rules = re.findall(r"^(\.scope[^{]*)\{([^}]*)\}", block, re.MULTILINE)
    assert len(rules) >= 6
    for selector, declarations in rules:
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", declarations), (
            f"{selector}: a colour that is not a token"
        )
        for use in re.findall(r"var\((--[\w-]+)\)", declarations):
            assert re.search(rf"^\s*{re.escape(use)}:", css, re.MULTILINE), (
                f"{selector}: {use} is not a token"
            )
    for path in (SCOPE / "ScopeBar.tsx", SCOPE / "ScopeNote.tsx"):
        assert "style=" not in path.read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- S3


def test_s3_an_address_that_cannot_be_used_falls_back_says_why_and_sends_nothing_invalid(
    vitest: list[dict[str, str]],
) -> None:
    f = "ScopeBar.test.tsx"
    passed(vitest, f, "falls back, says what was ignored and why, and sends nothing invalid", at_least=5)
    passed(vitest, f, "shows no notice for a good address")
    passed(vitest, f, "is not silent when the address is left alone, and goes when a selection is made")
    passed(vitest, f, "shows a hostile value as text, bounded, and no element is made from it")
    for kind in ("unknown", "repeated", "needs_project", "not_of_project"):
        passed(vitest, "scope.test.ts", kind, at_least=1)
    passed(
        vitest,
        "projectQueries.test.tsx",
        "does not make a request at all when the client is given a selection",
    )
    bar = source("scope/ScopeBar.tsx")
    assert 'role="status"' in bar and "data-scope-ignored" in bar  # announced, and there before the notice is
    assert "Dismiss" not in bar and "onClick" not in bar  # nothing to close the notice with


def test_s3_the_page_works_with_the_browsers_storage_blocked(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "ScopeBar.test.tsx", "is not needed: with localStorage and sessionStorage throwing")
    passed(vitest, "ScopeBar.test.tsx", "is not written to: after a selection both stores are empty")
    for path in app_files():
        rel = path.relative_to(SRC).as_posix()
        ban = STORAGE_BAN_IN_EXCEPTION if rel == STORAGE_EXCEPTION else STORAGE_BAN
        assert not re.search(ban, source(rel)), rel


def test_s2_an_answer_that_contradicts_what_was_sent_is_a_warning_and_never_a_filtered_claim(
    vitest: list[dict[str, str]],
) -> None:
    f = "ScopeNote.test.tsx"
    passed(vitest, f, "a strong warning with asked and answered, no claim of filtering", at_least=11)
    passed(vitest, f, "none after a Project was sent is the 'not applied' warning, not a mismatch")
    passed(vitest, f, "that echoes the selection is not a mismatch", at_least=3)
    passed(vitest, f, "compares with what was SENT, not with the address now")
    passed(vitest, f, "warns when the selection is none and the answer says it filtered")
    passed(vitest, f, "a contradicting answer is a warning on the screen too", at_least=8)
    passed(vitest, f, "asked anomaly / iforest, answered fraud")
    note = source("scope/ScopeNote.tsx")
    assert "const asked = sent ?? selection;" in note  # what was sent, the address only when it is not known
    assert 'role="alert"' in note and 't("scope.note.mismatch"' in note and "concept.scope_mismatch" in note
    # the answers carry what they were sent with: every scoped read is stamped by the query that made it
    queries = source("api/queries.ts")
    # Y31: quick runs; Y32: three Tracking lists; Y33: two Evaluations lists; Y35: manifests, cards, runs
    # Y36: three Inference breakdowns, the job results and the explanation state
    # Y37: the Activity series and the two Overview counts
    assert len(re.findall(r"sent\(scope, api\.", queries)) == 34


def test_s2_what_is_not_limited_by_the_project_says_so_where_it_is_acted_on(
    vitest: list[dict[str, str]],
) -> None:
    f = "projectReach.test.tsx"
    passed(vitest, f, "the kill switch panel says it is factory-wide")
    passed(vitest, f, "the banner on every page carries a compact note while a Project is selected")
    passed(vitest, f, "Stop and Resume say, in the confirmation, that they are factory-wide")
    passed(vitest, f, "Resume says it too")
    passed(vitest, f, "the confirmation says its target is not limited to the Project", at_least=3)
    passed(vitest, f, "the cancel and review groups carry their own note")
    passed(vitest, f, "nothing of the kind is shown on the screen with no Project selected")
    passed(vitest, f, "the writes of an operation carry no project")
    assert "<KillSwitchScope />" in source("components/KillSwitchBanner.tsx")
    ops = source("views/Operations.tsx")
    assert ops.count("<NotProjectScoped") >= 8  # three groups, five confirmations
    # an operation never sends the selection: it is words only
    assert not re.search(r"\b(project|model|scopeParams)\b", source("api/operations.ts"))


def test_s2_the_header_of_a_dashboard_answer_is_labelled_as_the_whole_read(
    vitest: list[dict[str, str]],
) -> None:
    f = "ScopeNote.test.tsx"
    passed(
        vitest, f, "says the ledger and problem lines describe the whole read, not the Project, with a chip"
    )
    passed(vitest, f, "says nothing of the kind with no Project selected")
    passed(vitest, f, "a list that is not a dashboard answer (the candidates) has no such label")
    passed(vitest, f, "the label goes with the Project: selecting one adds it")
    bar = source("components/FreshnessBar.tsx")
    assert "concept.scope_whole_read" in bar and '"components.freshness.whole_read"' in bar


def test_s3_the_address_notices_are_bounded_announced_and_stay_until_the_address_is_corrected(
    vitest: list[dict[str, str]],
) -> None:
    f = "ScopeBar.test.tsx"
    passed(vitest, f, "has its status region on every page, empty when the address is fine")
    passed(
        vitest, f, "stays visible after a navigation link is followed, until the address itself is corrected"
    )
    passed(
        vitest, f, "names a Case filter that the Project overrides, and carries it along so the notice stays"
    )
    passed(vitest, f, "lists at most five values of a repeated parameter and counts the rest")
    passed(vitest, f, "shows control and bidirectional characters of a value as escapes, never as themselves")
    passed(vitest, "scope.test.ts", "writes control, bidirectional and invisible characters as escapes")
    passed(vitest, "scope.test.ts", "lists five values of a repeated parameter and counts the rest")
    passed(
        vitest,
        "scope.test.ts",
        "is dropped when a selection is made that overrides it, so All projects cannot bring it back",
    )
    passed(vitest, "projectQueries.test.tsx", "does not bring it back with All projects")
    bar = (SCOPE / "ScopeBar.tsx").read_text(encoding="utf-8")
    assert (
        'role="status"' in bar and "aria-live" not in bar
    )  # the Y04 guard: only the banner writes aria-live


# ----------------------------------------------------------------------------- the checks are not vacuous


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


ANY_MODEL = (
    "  return modelsOf(project).some((m) => m === text);",
    "  return text !== null && text !== undefined;",
)
KEY_WITHOUT_SELECTION = (
    '["candidates", q.limit, q.offset, q.case ?? "", ...scopeKey(scope)]',
    '["candidates", q.limit, q.offset, q.case ?? ""]',
)
SELECTION_NOT_SENT = (
    "  return { project: q.project, model: q.model };",
    "  return {};",
)
GLOBAL_AS_FILTERED = (
    '  if (scope.applied === "global") {',
    '  if (scope.applied === "global" && selection.project === "") {',
)
HISTORY_REPLACED = (
    "    void navigate({ pathname: location.pathname, search: withSelection(location.search, next) });",
    "    void navigate(\n"
    "      { pathname: location.pathname, search: withSelection(location.search, next) },\n"
    "      { replace: true },\n"
    "    );",
)
NO_NOTICE = (
    "      {problems.length === 0 ? null : (",
    "      {true ? null : (",
)
STORAGE_READ = (
    "  const { search } = useLocation();\n  return useMemo(() => parseSelection(search), [search]);",
    "  const { search } = useLocation();\n"
    '  void window.localStorage.getItem("project");\n'
    "  return useMemo(() => parseSelection(search), [search]);",
)
NOTE_NOT_SHOWN = (
    "      {data.scope === undefined ? null : <ScopeNote scope={data.scope} sent={sent} />}\n",
    "",
)
NO_MISMATCH = (
    "  const mismatch = (scope.project ?? null) !== askedProject || (scope.model ?? null) !== askedModel;",
    "  const mismatch = false;",
)
ADDRESS_NOT_SENT = (
    "  const asked = sent ?? selection;",
    "  const asked = selection;",
)
NOT_PROJECT_SCOPED_SILENT = (
    "  if (project === undefined) return null;",
    "  return null;",
)
BANNER_WITHOUT_NOTE = (
    "      <KillSwitchScope />\n",
    "",
)
CASE_COMES_BACK = (
    '  const keep = params.getAll("case").filter((c) => !overridden(c));',
    '  const keep = params.getAll("case");',
)
ALL_VALUES_LISTED = (
    '  const head = values.slice(0, LISTED).map(shown).join(", ");',
    '  const head = values.map(shown).join(", ");',
)
BIDI_SHOWN_AS_ITSELF = (
    "  if (!INVISIBLE_RANGES.some(([low, high]) => code >= low && code <= high)) return char;",
    "  return char;",
)
NOT_ANNOUNCED = (
    '<div role="status" className="scope-announce"',
    '<div role="group" className="scope-announce"',
)
WHOLE_READ_UNLABELLED = (
    "  const wholeRead = data.ledger !== undefined && (sent ?? selection).project !== undefined;",
    "  const wholeRead = false;",
)
MODEL_KEPT = (
    '  for (const key of [...params.keys()]) if (key.endsWith("offset")) params.delete(key);',
    "",
)


@pytest.mark.parametrize(
    ("rel", "old_new", "test_file", "must_fail"),
    [
        (
            "scope/scope.ts",
            ANY_MODEL,
            "src/scope/ScopeBar.test.tsx",
            "falls back, says what was ignored and why, and sends nothing invalid",
        ),
        (
            "api/queries.ts",
            KEY_WITHOUT_SELECTION,
            "src/scope/projectQueries.test.tsx",
            "never shows the rows of the previous selection while another one loads",
        ),
        (
            "api/client.ts",
            SELECTION_NOT_SENT,
            "src/scope/projectQueries.test.tsx",
            "sends project and model once to every route that takes them",
        ),
        (
            "scope/ScopeNote.tsx",
            GLOBAL_AS_FILTERED,
            "src/scope/ScopeNote.test.tsx",
            "global with a project selected: says it is not filtered by Project",
        ),
        (
            "scope/useScope.ts",
            HISTORY_REPLACED,
            "src/scope/ScopeBar.test.tsx",
            "is restored by the back and forward buttons",
        ),
        (
            "scope/ScopeBar.tsx",
            NO_NOTICE,
            "src/scope/ScopeBar.test.tsx",
            "falls back, says what was ignored and why, and sends nothing invalid",
        ),
        (
            "scope/useScope.ts",
            STORAGE_READ,
            "src/scope/ScopeBar.test.tsx",
            "is not needed: with localStorage and sessionStorage throwing",
        ),
        (
            "components/FreshnessBar.tsx",
            NOTE_NOT_SHOWN,
            "src/scope/ScopeNote.test.tsx",
            "filtered: says Filtered to <project> / <model>",
        ),
        (
            "scope/scope.ts",
            MODEL_KEPT,
            "src/scope/ScopeBar.test.tsx",
            "drops the page offset of a list when the selection changes",
        ),
        (
            "scope/ScopeNote.tsx",
            NO_MISMATCH,
            "src/scope/ScopeNote.test.tsx",
            "a strong warning with asked and answered, no claim of filtering",
        ),
        (
            "scope/ScopeNote.tsx",
            ADDRESS_NOT_SENT,
            "src/scope/ScopeNote.test.tsx",
            "compares with what was SENT, not with the address now",
        ),
        (
            "scope/NotProjectScoped.tsx",
            NOT_PROJECT_SCOPED_SILENT,
            "src/scope/projectReach.test.tsx",
            "the confirmation says its target is not limited to the Project",
        ),
        (
            "components/KillSwitchBanner.tsx",
            BANNER_WITHOUT_NOTE,
            "src/scope/projectReach.test.tsx",
            "the banner on every page carries a compact note",
        ),
        (
            "scope/scope.ts",
            CASE_COMES_BACK,
            "src/scope/projectQueries.test.tsx",
            "does not bring it back with All projects",
        ),
        (
            "scope/scope.ts",
            ALL_VALUES_LISTED,
            "src/scope/ScopeBar.test.tsx",
            "lists at most five values of a repeated parameter",
        ),
        (
            "scope/scope.ts",
            BIDI_SHOWN_AS_ITSELF,
            "src/scope/ScopeBar.test.tsx",
            "shows control and bidirectional characters of a value as escapes",
        ),
        (
            "scope/ScopeBar.tsx",
            NOT_ANNOUNCED,
            "src/scope/ScopeBar.test.tsx",
            "has its status region on every page",
        ),
        (
            "components/FreshnessBar.tsx",
            WHOLE_READ_UNLABELLED,
            "src/scope/ScopeNote.test.tsx",
            "says the ledger and problem lines describe the whole read",
        ),
    ],
    ids=[
        "a-model-of-any-project-is-accepted",
        "the-selection-is-left-out-of-a-query-key",
        "the-selection-is-not-sent",
        "a-global-answer-is-shown-as-filtered",
        "a-selection-replaces-the-history-entry",
        "the-ignored-value-is-not-explained",
        "the-browsers-storage-is-read",
        "the-scope-note-is-not-shown",
        "a-page-offset-survives-a-new-selection",
        "a-contradicting-answer-is-not-warned",
        "the-address-is-compared-instead-of-what-was-sent",
        "a-project-says-nothing-of-the-targets-of-an-operation",
        "the-banner-has-no-global-note",
        "an-overridden-case-comes-back-with-all-projects",
        "every-repeated-value-is-listed",
        "a-bidi-character-is-shown-as-itself",
        "the-notice-is-not-in-a-status-region",
        "the-whole-read-is-not-labelled",
    ],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, rel: str, old_new: tuple[str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    old, new = old_new
    assert old in text, f"the mutation point is gone from {rel}: update this test with the source"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed[:6])


def test_the_static_checks_find_what_they_claim_to_find() -> None:
    """The scans over the sources are not blind: the patterns hit a bad probe and pass the real sources."""
    storage = (
        r"\b(?:localStorage|sessionStorage|indexedDB)\b|document\s*\.\s*cookie|\bwindow\s*\.\s*history\b"
    )
    assert re.search(storage, strip_comments('const a = window.localStorage.getItem("project");'))
    assert re.search(storage, strip_comments("window.history.pushState(null, '', '#/x')"))
    assert not re.search(storage, strip_comments("// localStorage is not used\nconst a = 1;"))
    state = r"\b(?:useState|useReducer|useEffect|createContext|useSyncExternalStore)\b"
    assert re.search(state, strip_comments("const [p, setP] = useState(undefined);"))
    assert navigations_that_drop_the_selection("void navigate(`/models/${x}`);") == ["`/models/${x}`"]
    assert navigations_that_drop_the_selection('void navigate("/models");') == ['"/models"']
    assert navigations_that_drop_the_selection("void navigate(scoped(`/models/${x}`));") == []
    assert navigations_that_drop_the_selection("void navigate(-1);") == []
    probe = "queryString({ limit: q.limit, offset: q.offset })"
    assert "scopeParams(" not in probe
    assert "scopeParams(" in _client_calls()["/api/candidates"]
    assert "scopeParams(" not in _client_calls()["/api/candidates/{digest}"]
