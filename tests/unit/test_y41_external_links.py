"""Y41-S3 (ADR-0085 decision 3, design 17): the console makes an anchor to an address outside itself in ONE
component, `console/src/components/ExternalLink.tsx`. It accepts only this machine's loopback, and its anchor
opens a new tab with `rel="noopener noreferrer"`.

What is checked, and how:

* the sources: no file but that component writes an anchor, an `href`, a `window.open`, a location, a frame or a
  form; no source holds an address of a tool (`http://...`): the base is data the backend reads from the tool's own
  server record. The scanners are run on bad text too, so one that finds nothing is not a blind one;
* the backend model: a `base_url` that is not `http://127.0.0.1:<port>` cannot even be built into an answer, so
  the shape of the field is a second guard behind the component (userinfo tricks, a host that merely starts with
  the loopback, the decimal, hexadecimal and IPv6-mapped spellings, another scheme);
* the behaviour: the Vitest files of the loopback rule, of the component and of the screens are run by name
  and must pass (`links/external.test.ts`, `components/ExternalLink.test.tsx`, `views/mlflowLinks.test.tsx`, and the
  link crawl and the XSS test, which allow this component's anchor and nothing else).

Without Node or `console/node_modules` the Vitest part FAILS with that message (never skips).
"""

# ruff: noqa: E501  (the long lines are quoted patterns and sentences of the description)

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
from pydantic import ValidationError

from mlops_factory.console.readmodels.tracking_models import TrackingServerResponse
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
GENERATED = SRC / "api" / "generated"
SUPPORT = {"testing.tsx", "testFixtures.ts", "setup.ts", "placedFixtures.ts"}
COMPONENT = "components/ExternalLink.tsx"

# what only the dedicated component may write: an anchor and an `href` (or a frame's `srcdoc`)
ANCHOR = re.compile(r"<a[\s>]|\bhref\s*=|\bsrcdoc\b")
# what NO file may write, the dedicated component included: a script-opened window or a location change
SCRIPTED = re.compile(r"window\s*\.\s*open|\blocation\s*\.\s*(?:href|assign|replace)")
# what no source may hold: a frame, an embed, a form, a base element
EMBED = re.compile(r"<(?:iframe|embed|object|form|base)\b", re.IGNORECASE)
# an address of a tool written in a source (an address is data from the backend, never a literal)
ADDRESS = re.compile(r"https?://", re.IGNORECASE)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def app_files() -> list[Path]:
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and GENERATED not in p.parents
        and ".test." not in p.name
        and p.name not in SUPPORT
    ]


def rel(path: Path) -> str:
    return path.relative_to(SRC).as_posix()


# ----------------------------------------------------------------------------- the sources


def test_s3_only_the_dedicated_component_writes_an_anchor_to_the_outside() -> None:
    files = app_files()
    assert len(files) > 100 and SRC / COMPONENT in files
    makers = [rel(p) for p in files if ANCHOR.search(strip_comments(p.read_text(encoding="utf-8")))]
    assert makers == [COMPONENT], makers
    # a script-opened window or a location change is written by no file, the dedicated component included
    scripted = [rel(p) for p in files if SCRIPTED.search(strip_comments(p.read_text(encoding="utf-8")))]
    assert scripted == [], scripted


def test_s3_no_source_holds_a_frame_a_form_or_an_address_of_a_tool() -> None:
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert EMBED.search(text) is None, f"{rel(path)}: a frame, embed, object, form or base"
        # the address of a tool is data; the one place that parses one writes the scheme names apart
        assert ADDRESS.search(text) is None, (
            f"{rel(path)}: an address of another origin is written in the source"
        )


def test_s3_the_scanners_are_not_blind() -> None:
    bad_anchors = [
        '<a href="https://evil.example">x</a>',
        "<a\nhref={url}>",
        "<iframe srcdoc={x} />",
        "const link = <A href={x} />;",
    ]
    for text in bad_anchors:
        assert ANCHOR.search(text), text
    for text in [
        "window.open(url)",
        "window . open(url)",
        "location.href = url",
        "location.assign(url)",
        "location.replace(url)",
    ]:
        assert SCRIPTED.search(text), text
    # the component's own text, with a script-opened window added, is found by the scan that covers every file
    own = strip_comments((SRC / COMPONENT).read_text(encoding="utf-8"))
    assert SCRIPTED.search(own) is None and SCRIPTED.search(own + "\nwindow.open(href);\n")
    for text in ["<iframe src={x} />", "<EMBED />", "<form>", "<object data={x}>", "<base href={x} />"]:
        assert EMBED.search(text), text
    for text in ['const u = "http://127.0.0.1:5001";', "const u = 'HTTPS://x';"]:
        assert ADDRESS.search(text), text
    assert ANCHOR.search(strip_comments("const x = 1; // an <a href=...> in a comment")) is None


def test_s3_the_component_is_the_one_that_checks_and_sets_the_safe_attributes() -> None:
    text = strip_comments((SRC / COMPONENT).read_text(encoding="utf-8"))
    assert 'rel="noopener noreferrer"' in text and 'target="_blank"' in text
    # the address is checked by the loopback rule, from the base and a path of plain segments, before an anchor exists
    assert "hashAddress(base, path)" in text
    assert re.search(r"if \(href === null\) \{\s*return \(", text), (
        "a refused address must not reach the anchor"
    )
    assert len(re.findall(r"<a\b", text)) == 1
    rule = strip_comments((SRC / "links" / "external.ts").read_text(encoding="utf-8"))
    for must in (
        "loopbackOrigin",
        "127\\.0\\.0\\.1",
        "localhost",
        "\\[::1\\]",
        "parsed.toString()",
    ):
        assert must in rule, must
    assert "mlflow/server/js/build" in (SRC / "links" / "external.ts").read_text(encoding="utf-8"), (
        "the comment must say which bundled UI the MLflow route forms were checked in"
    )


# ----------------------------------------------------------------------------- the backend's shape of the base


def answer(base: Any) -> dict[str, Any]:
    return {
        "generated_at": "2026-12-12T00:00:00Z",
        "sources": [],
        "scope": {"project": None, "model": None, "applied": "global", "unfiltered_sections": []},
        "server": "running",
        "base_url": base,
        "note": "the recorded MLflow server process is alive; the server was not called",
    }


def test_s3_the_answer_accepts_only_the_loopback_base_and_null() -> None:
    for good in ("http://127.0.0.1:5001", "http://127.0.0.1:65535", None):
        assert TrackingServerResponse.model_validate(answer(good)).base_url == good


@pytest.mark.parametrize(
    "base",
    [
        "http://127.0.0.1@evil.example:5001",
        "http://127.0.0.1:5001@evil.example",
        "http://user:pw@127.0.0.1:5001",
        "http://127.0.0.1.evil.example:5001",
        "http://evil.example:5001",
        "http://localhost:5001",
        "http://[::1]:5001",
        "http://2130706433:5001",
        "http://0x7f000001:5001",
        "http://[::ffff:127.0.0.1]:5001",
        "https://127.0.0.1:5001",
        "javascript:alert(1)",
        "data:text/html,x",
        "file:///etc/passwd",
        "http://127.0.0.1:5001/",
        "http://127.0.0.1:5001/x",
        "http://127.0.0.1:5001?q=1",
        "http://127.0.0.1:5001#x",
        "http://127.0.0.1",
        "http://127.0.0.1:5",
        "http://127.0.0.1:123456",
        " http://127.0.0.1:5001",
        "http://127.0.0.1:5001\n",
        "",
    ],
)
def test_s3_a_base_that_is_not_the_loopback_with_a_port_cannot_be_an_answer(base: str) -> None:
    with pytest.raises(ValidationError):
        TrackingServerResponse.model_validate(answer(base))


def test_s3_the_answer_holds_no_field_for_a_secret_a_path_or_a_process() -> None:
    fields = set(TrackingServerResponse.model_fields)
    assert fields == {"schema_version", "generated_at", "sources", "scope", "server", "base_url", "note"}


# ----------------------------------------------------------------------------- the behaviour, run by name

VITEST_FILES = (
    "src/links/external.test.ts",
    "src/components/ExternalLink.test.tsx",
    "src/views/mlflowLinks.test.tsx",
)


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y41 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    require_toolchain()
    out = tmp_path_factory.mktemp("y41-vitest") / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *VITEST_FILES],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    tests: list[dict[str, str]] = [
        {"file": Path(str(s["name"])).name, "name": str(t["fullName"]), "status": str(t["status"])}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    assert report["numFailedTests"] == 0, [t for t in tests if t["status"] != "passed"][:5]
    assert run.returncode == 0
    return tests


def passed(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> None:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    assert [t for t in hits if t["status"] != "passed"] == [], f"{file}: {title!r} did not pass"


def test_s3_vitest_the_loopback_rule_rejects_every_other_host_and_spelling(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, "external.test.ts", "rejects", at_least=40)
    passed(vitest, "external.test.ts", "accepts", at_least=6)
    passed(vitest, "external.test.ts", "makes no address from an id that is not of its kind's shape")


def test_s3_vitest_the_component_makes_a_safe_anchor_or_none(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "ExternalLink.test.tsx", "makes one anchor to a loopback address, in a new tab")
    passed(vitest, "ExternalLink.test.tsx", "makes no anchor for", at_least=10)


def test_s3_vitest_the_screens_link_only_through_it(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "mlflowLinks.test.tsx", "is refused by the component: no anchor is made", at_least=8)
    passed(vitest, "mlflowLinks.test.tsx", "gives a reason and no link on any screen", at_least=3)
