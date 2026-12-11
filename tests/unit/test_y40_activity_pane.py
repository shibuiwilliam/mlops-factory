"""Y40 (ADR-0085 decision 2): the pane under the header of every screen that says what is running now.

The behaviour (running items, latest failure and completion, links, the statement of basis, the hedged
headline, Japanese, the open state) is checked by the Vitest file `ActivityPane.test.tsx`, run here once so a
failure of it fails this file. Without Node or `console/node_modules` that part FAILS (never skips). What is
checked here, from sources the implementation does not share: the pane is mounted in the frame, every word of
the backend's vocabularies has a message, the catalogs agree, nothing is stored in the browser, and the layout
rules exist.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, get_args

import pytest
from filelock import FileLock

from mlops_factory.console.readmodels import activity_models as am
from mlops_factory.console.readmodels import activity_now
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
PANE = SRC / "components" / "ActivityPane.tsx"
APP = SRC / "App.tsx"
RESOURCES = SRC / "links" / "resources.ts"
QUERIES = SRC / "api" / "queries.ts"
PANE_TEST = "src/components/ActivityPane.test.tsx"
PREFIX = "components.activity_now."
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")
KEY = re.compile(r"[\"'](components\.activity_now\.[A-Za-z_.]+)[\"']")


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def catalog(language: str) -> dict[str, str]:
    """key -> text of the activity pane's messages, read from the catalog file by a regex."""
    text = read(SRC / "i18n" / "messages" / language / "components.ts")
    pairs = re.findall(
        r'^\s*"(components\.activity_now\.[\w.]+)":\s*\n?\s*"((?:[^"\\]|\\.)*)",?\s*$',
        text,
        flags=re.MULTILINE,
    )
    keys = re.findall(r'^\s*"(components\.activity_now\.[\w.]+)":', text, flags=re.MULTILINE)
    assert len(pairs) == len(keys), f"{language}: a key whose value was not read"
    assert len(keys) == len(set(keys)), f"{language}: a key is defined twice"
    return {key: json.loads(f'"{value}"') for key, value in pairs}


def table_keys(name: str) -> dict[str, str]:
    """The `Record<..., MessageKey>` table `name` of the pane source: word -> message key."""
    body = re.search(rf"const {name}: Readonly<Record<[^>]*>> = \{{(.*?)\n\}};", read(PANE), flags=re.DOTALL)
    assert body is not None, f"the table {name} is not in the pane source"
    return dict(re.findall(r'^\s*([a-z_]+): "([^"]+)",?$', body.group(1), flags=re.MULTILINE))


def used_keys() -> set[str]:
    """Every message key the pane's source names (written out in a table or in a `t(...)` call)."""
    return set(KEY.findall(read(PANE)))


# ----------------------------------------------------------------------------- S1


def test_s1_the_pane_is_on_every_screen_under_the_header() -> None:
    app = read(APP)
    assert 'import { ActivityPane } from "./components/ActivityPane";' in app
    # in the frame (outside the routes): after the header bar, before the navigation and the view
    header, pane, nav, routes = (app.index(s) for s in ("</header>", "<ActivityPane />", "<nav ", "<Routes>"))
    assert header < pane < nav < routes
    assert app.count("<ActivityPane />") == 1


def test_s1_every_vocabulary_word_of_the_answer_has_a_message() -> None:
    assert set(table_keys("KINDS")) == set(get_args(am.NowKind))
    assert set(table_keys("STATES")) == set(get_args(am.NowState))
    assert set(table_keys("STORES")) == set(get_args(am.ActivityStore))
    assert set(table_keys("PROBLEMS")) == set(get_args(am.ActivityProblem))
    en = catalog("en")
    for table in ("KINDS", "STATES", "STORES", "PROBLEMS"):
        for word, key in table_keys(table).items():
            assert key in en, (table, word, key)
            assert key.endswith("." + word), (table, word, key)


def test_s1_the_list_bound_is_the_backends() -> None:
    match = re.search(r"const RUNNING_SHOWN = (\d+);", read(PANE))
    assert match is not None
    assert int(match.group(1)) == activity_now.RUNNING_SHOWN


def test_s1_long_ids_wrap_and_the_details_scroll() -> None:
    css = read(SRC / "styles.css")
    assert re.search(r"\.activity-pane a[^{]*\{[^}]*overflow-wrap:\s*anywhere", css)
    assert re.search(r"\.activity-pane-details\s*\{[^}]*max-height:[^;]+;[^}]*overflow-y:\s*auto", css)
    # a scrollable region is reachable from the keyboard
    assert "tabIndex={0}" in read(PANE)


# ----------------------------------------------------------------------------- S2


def test_s2_every_message_is_in_english_and_japanese_with_the_same_placeholders() -> None:
    en, ja = catalog("en"), catalog("ja")
    assert len(en) > 60
    assert set(en) == set(ja)
    for key, text in en.items():
        assert sorted(PLACEHOLDER.findall(text)) == sorted(PLACEHOLDER.findall(ja[key])), key
        assert JAPANESE.search(ja[key]), f"{key}: the Japanese message holds no Japanese"
        assert text.strip() and ja[key].strip(), key
    # a message of the area is used by the pane, and the pane uses no message of the area that does not exist
    assert used_keys() <= set(en)
    unused = {k for k in en if k not in used_keys()}
    # the keys reached through a lookup table are written out in the tables above, so none is left over
    assert unused == set(), sorted(unused)


def test_s2_the_open_state_is_not_stored_in_the_browser() -> None:
    source = read(PANE)
    for forbidden in (
        "localStorage",
        "sessionStorage",
        "document.cookie",
        "indexedDB",
        "Storage",
        "history.",
        "setSearchParams",
    ):
        assert forbidden not in source, forbidden
    # it is component state, so it is gone with the page
    assert re.search(r"const \[open, setOpen\] = useState\(true\);", source)
    assert "aria-expanded={open}" in source


# ----------------------------------------------------------------------------- the rendering (Vitest)


def require_toolchain() -> None:
    if shutil.which("node") is None or shutil.which("npx") is None or not (CONSOLE / "node_modules").is_dir():
        pytest.fail(
            "Node.js and console/node_modules are required for the Vitest part of Y40 (run `make setup`)"
        )


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y40-pane-vitest-result.json"
    with FileLock(str(shared / "y40-pane-vitest.lock"), timeout=900):
        if not cache.is_file():
            out = tmp_path_factory.mktemp("y40-pane") / "report.json"
            run = subprocess.run(
                ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", PANE_TEST],
                cwd=CONSOLE,
                env=offline_env(os.environ, sys.executable),
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
            report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
            tests = [
                {"name": t["fullName"], "status": t["status"]}
                for s in report["testResults"]
                for t in s["assertionResults"]
            ]
            assert report["numFailedTests"] == 0, [t for t in tests if t["status"] == "failed"][:5]
            assert run.returncode == 0
            cache.write_text(json.dumps(tests), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return [t for t in loaded if isinstance(t, dict)]


@pytest.mark.parametrize(
    "title",
    [
        "lists the running items, each linking to its resource's screen, and says it is read from records",
        "with nothing running shows the latest failure and the latest completion with their end times",
        "a result that is not found says 'none' only when the read was complete",
        "unknown: says it is not established, never 'nothing'",
        "stale items are listed apart, with their own explanation, and are not counted as running",
        "names a source whose window was cut",
        "idle with one unreadable row (the backend's real combination) does not say that nothing is running",
        "idle with a result that may lie beyond what was read",
        "running with a total that is not measured and a source that could not be read says so",
        "when the running list is cut to what the backend lists",
        "two items that look alike do not collide",
        "does not promise a fixed rate of re-reading",
        "says everything in Japanese with ?lang=ja, in the same places, and the links keep the language",
        "hides and shows the details with a button, keeps the headline and the basis, and writes nothing",
    ],
)
def test_s1_s2_the_rendering_of_each_state_passes(vitest: list[dict[str, str]], title: str) -> None:
    hits = [t for t in vitest if title in t["name"]]
    assert len(hits) == 1, f"expected one test named {title!r}, found {len(hits)}"
    assert hits[0]["status"] == "passed", hits[0]
