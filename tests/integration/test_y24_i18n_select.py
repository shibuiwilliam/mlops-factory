"""Y24-S2 (integration): the language select of the console against the real backend.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`). It is served
by the real console (`create_app`) behind a recorder of every request the backend receives, and:

* the real answers of every read route the client calls are RECORDED under two selections (none, and the
  case of the candidates);
* the Vitest file `src/i18n/selectLive.test.tsx` is run on them and asserted BY NAME to pass: each of the 13
  screens, opened on `?lang=ja` (also with a Project), has `<html lang="ja">` and EVERY internal link on it
  carries `lang=ja` (and the Project); the pulldown changes the `lang` of the address, `<html lang>` and the
  navigation text on a page with real data; no request carries the language; no browser storage is written;
* every request the screens made is REPLAYED against the real backend: accepted (200), and neither the replay
  nor the recording ever put `lang` in a request the backend received (the recorder sees them all);
* the run is not vacuous: the same Vitest run FAILS on copies of the source broken in four ways (a link that
  loses the language, a request that carries it, a select that does not write the address, a page whose
  `<html lang>` does not follow).

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with
that message (never skip).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.readmodels.vocab import CASE_MODELS
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8301
BASE = f"http://127.0.0.1:{PORT}"
PAGE = {"limit": 50, "offset": 0}
LIVE = "src/i18n/selectLive.test.tsx"
# the reads the console makes without a selection (one flag for the whole factory; who the operations run as)
NO_SELECTION_SENT = {"/api/kill-switch", "/api/me", "/api/csrf", "/api/health"}


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y24 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def offline() -> dict[str, str]:
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    for name in (
        "Y04_LIVE_FIXTURES",
        "Y09_LIVE_FIXTURES",
        "Y22_LIVE_FIXTURES",
        "Y15_LIVE_FIXTURES",
        "Y24_LIVE_FIXTURES",
    ):
        env.pop(name, None)
    return env


class Recorder:
    """A pure ASGI middleware: the path and query string of every request the backend receives."""

    seen: list[str] = []

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            query = scope.get("query_string", b"").decode("latin-1")
            Recorder.seen.append(scope["path"] + (f"?{query}" if query else ""))
        await self.app(scope, receive, send)


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y24-world"), template=shared_template(tmp_path_factory), kill_switch=False
    )
    try:
        yield built
    finally:
        built.close()


@pytest.fixture(scope="module")
def client(project: e2e.FixtureProject) -> Iterator[TestClient]:
    app = create_app(project.root, port=PORT, default_static=False)
    app.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    app.add_middleware(Recorder)
    Recorder.seen = []
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


def frontend_get_paths() -> list[str]:
    text = (CONSOLE / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    paths = sorted(
        set(re.findall(r"(?:\bget(?:At)?\(|\bsend\(\s*\"get\",)\s*\"(/api/[a-z0-9/{}\-]+)\"", text))
    )
    assert len(paths) >= 15, paths
    return paths


def takes_page(client: TestClient, path: str) -> bool:
    op = client.app.openapi()["paths"][path]["get"]  # type: ignore[attr-defined]
    return any(p["name"] == "limit" for p in op.get("parameters", []))


def key_of(path: str, project: str | None) -> str:
    return f"GET {path}|{project or ''}|"


def record(client: TestClient, project: e2e.FixtureProject) -> dict[str, Any]:
    items = client.get("/api/candidates", params={"limit": 100}).json()["items"]
    verified = [i for i in items if i["integrity"] == "verified" and i["case"] and i["model_id"]]
    assert verified, "the fixture project has no verified candidate"
    case = verified[0]["case"]
    assert case in CASE_MODELS
    answers: dict[str, Any] = {}
    for path in frontend_get_paths():
        if path == "/api/csrf" or ROUTE_CLASSES[path] == "by_id":
            continue
        for chosen in (None, case):
            if path in NO_SELECTION_SENT and chosen is not None:
                continue
            params: dict[str, Any] = dict(PAGE) if takes_page(client, path) else {}
            if chosen is not None:
                params["project"] = chosen
            answer = client.get(path, params=params)
            assert answer.status_code == 200, (path, chosen, answer.status_code, answer.text[:200])
            answers[key_of(path, chosen)] = {"status": 200, "body": answer.json()}
    secrets = sorted({v for v in project.secrets().values() if len(v) >= 6})
    blob = json.dumps(answers)
    assert not [s for s in secrets if s in blob and not s.startswith(("/Users/", "Traceback"))], (
        "a canary in a recorded answer"
    )
    return {"project": case, "answers": answers}


@pytest.fixture(scope="module")
def recording(client: TestClient, project: e2e.FixtureProject) -> dict[str, Any]:
    return record(client, project)


def run_live(recording: dict[str, Any], tmp: Path, console: Path = CONSOLE) -> tuple[dict[str, Any], Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures = tmp / "recorded.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    requests_out = tmp / "requests.json"
    report_out = tmp / "report.json"
    env = offline()
    env["Y24_LIVE_FIXTURES"] = str(fixtures)
    env["Y24_REQUESTS_OUT"] = str(requests_out)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={report_out}", LIVE],
        cwd=console,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert report_out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(report_out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [t for s in report["testResults"] for t in s["assertionResults"]]
    return report, requests_out


def test_every_screen_in_japanese_keeps_the_language_on_every_link_and_the_backend_never_sees_it(
    client: TestClient, recording: dict[str, Any], tmp_path: Path
) -> None:
    require_toolchain()
    # the recording is not vacuous: real candidates, and the Project filters them
    case = recording["project"]
    assert recording["answers"][key_of("/api/candidates", None)]["body"]["items"], "no candidate recorded"
    assert recording["answers"][key_of("/api/candidates", case)]["body"]["scope"]["project"] == case
    report, requests_out = run_live(recording, tmp_path / "live")
    failed = [
        (t["fullName"], ANSI.sub("", (t["failureMessages"] or [""])[0])[:600])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    names = [t["fullName"] for t in report["tests"]]
    for title in (
        "the select changes the address, <html lang> and the navigation text, on a page with real data",
        "writes the requests of the screens for the backend to replay",
    ):
        assert any(title in n for n in names), title
    # every screen of the navigation, with and without a Project, ran (and none was skipped)
    pages = [n for n in names if "opened in Japanese" in n]
    assert len(pages) == 16 * 2, len(pages)
    assert {t["status"] for t in report["tests"]} == {"passed"}

    sent = json.loads(requests_out.read_text(encoding="utf-8"))
    assert len(sent) > 10
    assert [u for u in sent if "lang" in u] == [], "a request of the screens carried the language"
    assert any("project=" in u for u in sent)
    before = len(Recorder.seen)
    for url in sent:
        answer = client.get(url)
        assert answer.status_code == 200, (url, answer.status_code, answer.text[:300])
        query = parse_qs(urlsplit(url).query)
        assert "lang" not in query
    replayed = Recorder.seen[before:]
    assert sorted(replayed) == sorted(sent)  # the backend received exactly the requests of the screens
    assert [u for u in replayed if "lang" in u] == []


def test_the_backend_does_not_take_a_language_either(client: TestClient) -> None:
    """The console never sends `lang`; the backend has no such parameter, so a request that did would be a
    parameter nobody reads. The recorder above is what proves the console does not."""
    schema = client.app.openapi()  # type: ignore[attr-defined]
    for path, item in schema["paths"].items():
        for operation in item.values():
            names = {p["name"] for p in operation.get("parameters", [])}
            assert "lang" not in names, path


# ----------------------------------------------------------------------------- the tests can fail


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


BREAKS = [
    (
        "a link loses the language (carriedSearch drops it)",
        "scope/scope.ts",
        '  if (lang !== undefined) next.set("lang", lang);\n',
        "",
        "opened in Japanese",
    ),
    (
        "a request carries the language (the scope params gain a lang)",
        "api/client.ts",
        "  return { project: q.project, model: q.model };",
        '  return { project: q.project, model: q.model, lang: "ja" };',
        "opened in Japanese",
    ),
    (
        "the select does not write the address",
        "i18n/I18nProvider.tsx",
        "      void navigate({ pathname, search: withLang(search, next), hash }, { replace: true });",
        "      void navigate({ pathname, search, hash }, { replace: true });",
        "the select changes the address",
    ),
    (
        "<html lang> does not follow the language",
        "i18n/I18nProvider.tsx",
        "    document.documentElement.lang = locale;\n",
        "",
        "opened in Japanese",
    ),
]


@pytest.mark.parametrize(("label", "rel", "old", "new", "failing"), BREAKS, ids=[b[0] for b in BREAKS])
def test_the_live_run_fails_when_the_language_handling_is_broken(
    recording: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: str,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y24-broken") / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report, _out = run_live(recording, copy.parent / "run", console=copy)
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0, f"{label}: the live run still passes on broken source"
    assert any(failing in n for n in failed), f"{label}: expected a failure of {failing!r}, got {failed[:3]}"
