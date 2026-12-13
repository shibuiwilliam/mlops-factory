"""Y28-S2: the console's English/Japanese switch is attacked in a real browser and over real HTTP.

The language is a view setting that lives in the address (`#/models?lang=ja`) and nowhere else
(ADR-0074 decision 2).
What this checks, against a real console process over a fixture project that holds canary strings and
hostile strings:

* the language is never written to localStorage, sessionStorage, IndexedDB, a cookie, the Cache Storage
or a service
  worker (the Getting Started banner's mark `"1"` is the one allowed entry), and a browser that blocks
  storage still
  switches (`m10-security.spec.ts` (1));
* a `lang` that is hostile, long, markup, repeated, padded, capitalised or a list neither breaks the
page nor reaches
  `<html lang>`, the title or the DOM as markup, and is sent to nobody; choosing a language from such
  an address
  replaces it with the one value (2);
* no request to the backend (address, body, the headers the page sets) and no answer of it carries a
language (3);
  checked again here from the browser's own record of every answer, and over plain HTTP: a request that
  asks for a
  language (a query value, an `Accept-Language` header) is answered the same way, with no
  `Content-Language` and with
  the value echoed nowhere;
* on every screen, in both languages, no data ran as script or became an element, and the visible text
and the wire
  hold no canary, no secret and no actor token (4);
* the console's code has one use of browser storage, the banner's mark: found in the sources and in the
built bundle;
* the specs can fail: against the real console with a fault put into its bundle (the language written to
  localStorage; `<html lang>` made from the raw address; the language added to every API address) they
  must fail
  the point that watches for it, and pass on the restored bundle.

Limits, stated: chromium on one operating system; the scan looks for the strings planted and for
shapes, not for every
conceivable leak; a fault in the bundle shows that a check can detect that fault, not that no other
exists."""

from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.screens_generated import NAV_PATHS

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
# Under the default distribution (`-n 4`) the tests of a module are spread over workers and each worker
# builds its OWN
# stack, so a test must not rely on traffic made by another test.
pytestmark = pytest.mark.xdist_group("y28-security")

SPEC = "m10-security.spec.ts"
POINTS = (
    "(1) the language is never written to localStorage",
    "(2) a lang that is hostile, long, markup or repeated",
    "(3) no request to the backend and no answer of it carries a language",
    "(4) on every screen, in both languages, no data ran as script",
)
LANG_WORDS = re.compile(r"\blang(uage)?\b|locale|i18n", re.I)


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y28 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@dataclass
class Stack:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    work: Path
    run: e2e.PlaywrightRun

    def forbidden(self) -> dict[str, str]:
        out = dict(self.project.secrets())
        out.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
        out["path:work"] = str(self.work)
        return out


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    from mlops_factory.testing.kits.approval import shared_template

    toolchain_or_fail()
    work = tmp_path_factory.mktemp("y28-sec")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        run = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright",
            specs=(SPEC,),
            timeout_s=400,
            secrets=project.secrets(),
        )
        yield Stack(project, console, work, run)
    finally:
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


def spec_text(name: str) -> str:
    return (CONSOLE / "e2e" / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- the four points, in the
# browser


def test_every_point_passes_in_a_real_chromium_and_cannot_be_skipped(stack: Stack) -> None:
    run = stack.run
    assert run.problems((SPEC,)) == [], run.output[-6000:]
    assert len(run.results) == len(POINTS), [r.title for r in run.results]
    for start in POINTS:
        assert any(r.title.startswith(start) for r in run.results), (start, [r.title for r in run.results])
    assert all(r.status == "expected" and r.annotations == () for r in run.results)
    assert {r.project for r in run.results} == {"chromium"}
    text = spec_text(SPEC)
    assert not re.search(r"\.(skip|fixme|fail|only)\(|test\.slow\(|retries", text)
    titles = re.findall(r'^test\("(\([0-9)(]+\) [^"]*)"', text, flags=re.M)
    assert len(titles) == len(POINTS)
    for start in POINTS:
        assert len([t for t in titles if t.startswith(start)]) == 1, (start, titles)


def test_the_hostile_values_and_the_storage_checks_the_spec_makes_are_the_ones_listed() -> None:
    """The cases are pinned by name, so removing one (or its check) fails here and not silently."""
    text = spec_text(SPEC)
    for name in (
        "markup",
        "image with a handler",
        "script",
        "svg onload",
        "attribute break",
        "javascript url",
        "very long",
        "long run of repeats",
        "repeats that disagree",
        "NUL and control characters",
        "right-to-left override",
        "full-width letters",
        "prototype names",
    ):
        assert f'name: "{name}"' in text, name
    assert "20_000" in text
    everything = text + spec_text("m10checks.ts")
    for must in (
        "localStorage",
        "sessionStorage",
        "databases",
        "caches.keys",
        "getRegistrations",
        "context.cookies",
    ):
        assert must in everything or must.split(".")[-1] in everything, must
    assert "DISMISSED_KEY" in text and '"1"' in spec_text("m10checks.ts")


def test_the_browser_record_of_every_answer_names_no_language(stack: Stack) -> None:
    assert stack.run.problems((SPEC,)) == []
    labels = e2e.net_labels((SPEC,))
    assert labels == tuple(f"m10s-{p}" for p in e2e.M10_SECURITY_POINTS)
    records = {k: json.loads(v) for k, v in e2e.read_network(stack.run.out_dir).items()}
    assert set(records) == {f"net/{label}.json" for label in labels}
    answers = 0
    for name, record in records.items():
        assert record["console_errors"] == [], (name, record["console_errors"])
        assert not [m for m in record["console"] if re.search(r"content security policy|refused to", m, re.I)]
        for r in record["responses"]:
            if "x-e2e-unread" in r["headers"]:
                continue
            assert "content-language" not in r["headers"], r["url"]
            cookies = [c for c in r["headers"].get("set-cookie", "").split("\n") if c]
            assert all(c.startswith("fct_csrf_") for c in cookies), (r["url"], cookies)
            assert not any(LANG_WORDS.search(c) for c in cookies), cookies
            if r["url"].startswith("/api/"):
                answers += 1
                assert not LANG_WORDS.search(r["url"].split("?", 1)[-1] if "?" in r["url"] else ""), r["url"]
                # the KEYS of a JSON answer (a glossary word in a value may say "language")
                if r["body"]:
                    assert not re.search(r'"(lang|locale|language|accept_language)"\s*:', r["body"], re.I), r[
                        "url"
                    ]
            assert r["method"] == "GET" and r["status"] in (200, 304), (name, r["url"], r["status"])
    assert answers >= 100, answers


def test_visible_text_and_wire_of_both_languages_hold_no_raw_data_secret_token_or_hostile_markup(
    stack: Stack,
) -> None:
    assert stack.run.problems((SPEC,)) == []
    out = stack.run.out_dir
    required = e2e.required_i18n(CONSOLE, (SPEC,))
    # the declared screens, 2 Project views and the unknown route (21 with M12's 18 screens)
    per_language = len(NAV_PATHS) + 2 + 1
    assert required == {("m10s", "en"): per_language, ("m10s", "ja"): per_language}, required
    assert e2e.i18n_screen_problems(out, required) == []
    log = stack.console.raw_output()
    texts = {**e2e.read_i18n_dumps(out), **e2e.read_network(out), "console.log": log}
    assert len(texts) == 2 * required[("m10s", "en")] + len(e2e.M10_SECURITY_POINTS) + 1  # two languages
    assert e2e.scan_texts(texts, stack.forbidden()) == []
    assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [] and "Traceback" not in log
    for f in sorted((out / "i18n").glob("m10s-*.json")):
        page = json.loads(f.read_text(encoding="utf-8"))
        assert "Actor token" not in page["text"] and "CANARY-" not in page["text"], page["route"]
        assert page["text"].strip() and page["texts"], page["route"]
        # the same screens in the two languages: the language changes the words, not the data they show
    ja = {
        p["route"]: p
        for p in (json.loads(f.read_text("utf-8")) for f in (out / "i18n").glob("m10s-ja-*.json"))
    }
    en = {
        p["route"]: p
        for p in (json.loads(f.read_text("utf-8")) for f in (out / "i18n").glob("m10s-en-*.json"))
    }
    assert set(ja) == set(en) and len(ja) == per_language
    digests = re.compile(r"sha256:[0-9a-f]{12}")
    assert sorted(digests.findall(ja["/models?project=anomaly_demo"]["text"])) == sorted(
        digests.findall(en["/models?project=anomaly_demo"]["text"])
    ), "the shortened digests of the candidates are the same in both languages"


# ----------------------------------------------------------- over plain HTTP: the backend ignores a
# language


def get(port: int, path: str, headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
    finally:
        conn.close()


READS = (
    "/api/me",
    "/api/overview",
    "/api/cases",
    "/api/candidates?limit=5",
    "/api/releases?limit=5",
    "/api/pipelines?limit=5",
    "/api/ledger/jobs?limit=5",
    "/api/kill-switch",
    "/api/ledger/budget",
)


def test_a_request_that_asks_for_a_language_is_answered_without_one_and_the_value_is_echoed_nowhere(
    stack: Stack,
) -> None:
    port = stack.console.port
    marker = "Y28MARKER9f3a"
    plain = {}
    for path in READS:
        status, headers, body = get(port, path)
        assert status == 200, (path, status)
        plain[path] = status
        assert "content-language" not in headers, path
    for path in READS:
        sep = "&" if "?" in path else "?"
        for query, headers in (
            (f"lang={marker}", {}),
            (f"lang=ja&locale={marker}", {}),
            ("", {"Accept-Language": f"ja-JP,{marker};q=0.8"}),
        ):
            status, resp_headers, body = get(port, f"{path}{sep}{query}" if query else path, headers)
            # a console that refuses an unknown query value (422) or ignores it (200) is fine; one that
            # echoes it is not
            assert status in (200, 400, 422), (path, query, status)
            assert marker not in body and marker not in json.dumps(resp_headers), (path, query)
            assert "content-language" not in resp_headers, (path, query)
            if status == 200:
                assert not re.search(r'"(lang|locale|language|accept_language)"\s*:', body, re.I), path
    # the static page does not carry a language either: the document has no `lang` of its own to trust
    status, headers, body = get(port, "/")
    assert status == 200 and "content-language" not in headers
    assert marker not in body


# ------------------------------- the console's code has one use of browser storage: the banner's mark


STORAGE = re.compile(
    r"\b(localStorage|sessionStorage|indexedDB|document\.cookie|caches\.(open|keys)|serviceWorker)\b"
)


def test_the_sources_use_browser_storage_in_one_file_only_and_not_for_the_language() -> None:
    sources = [
        p
        for p in (CONSOLE / "src").rglob("*")
        if p.suffix in (".ts", ".tsx")
        and ".test." not in p.name
        and "generated" not in p.parts
        and p.relative_to(CONSOLE).as_posix()
        != "src/setup.ts"  # (the vitest setup: it CLEARS the storage between tests)
    ]
    assert len(sources) > 100
    users: dict[str, list[str]] = {}
    for p in sources:
        text = p.read_text(encoding="utf-8")
        # a comment that names the storage (the rule is stated in comments) is not a use
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
        found = sorted({m.group(1) for m in STORAGE.finditer(code)})
        if found:
            users[p.relative_to(CONSOLE).as_posix()] = found
    assert users == {"src/gettingStarted/firstVisit.ts": ["localStorage"]}, users
    first = (CONSOLE / "src" / "gettingStarted" / "firstVisit.ts").read_text(encoding="utf-8")
    assert not re.search(r"lang|locale|language", re.sub(r"/\*.*?\*/|//[^\n]*", "", first, flags=re.S), re.I)
    for p in sources:  # the language code does not touch the network either
        if p.parts[-2:-1] == ("i18n",):
            code = re.sub(r"/\*.*?\*/|//[^\n]*", "", p.read_text(encoding="utf-8"), flags=re.S)
            assert not re.search(r"\bfetch\(|XMLHttpRequest|sendBeacon|WebSocket|EventSource", code), p.name


def test_the_built_bundle_uses_browser_storage_only_for_the_banners_mark(stack: Stack) -> None:
    js = sorted((stack.project.root / "console" / "dist" / "assets").glob("*.js"))
    assert len(js) == 1
    text = js[0].read_text(encoding="utf-8")
    # `localStorage` is read and written by the banner (getItem, setItem) and nowhere else
    assert text.count("localStorage") == 2, text.count("localStorage")
    for name in (
        "sessionStorage",
        "indexedDB",
        "document.cookie",
        "caches.open",
        "caches.keys",
        "serviceWorker",
    ):
        assert name not in text, name
    assert "mlops-factory.getting-started.dismissed" in text


# ---------------------------------- the checks catch a fault on the real console, and pass without it


def bundle(stack: Stack) -> Path:
    files = sorted((stack.project.root / "console" / "dist" / "assets").glob("*.js"))
    assert len(files) == 1, files
    return files[0]


@contextlib.contextmanager
def with_fault(stack: Stack, old: bytes, new: bytes, *, prepend: bool = False) -> Iterator[None]:
    """The bundle with `old` replaced by `new` (or, with `prepend`, `new` put at its start). `old` must
    occur exactly
    once, so a bundle that changed cannot take the fault silently. The original is put back at the end."""
    file = bundle(stack)
    original = file.read_bytes()
    if not prepend:
        assert original.count(old) == 1, (
            f"the fault cannot be placed: {old!r} occurs {original.count(old)} times"
        )
    try:
        file.write_bytes(new + original if prepend else original.replace(old, new))
        yield
    finally:
        file.write_bytes(original)


def run_one(stack: Stack, tmp: Path, title: str, label: str) -> e2e.PlaywrightRun:
    return e2e.run_playwright(
        CONSOLE,
        base_url=stack.console.base_url,
        tokens=stack.project.tokens,
        out_dir=tmp / label,
        specs=(SPEC, "--grep", re.escape(title)),
        timeout_s=300,
        secrets=stack.project.secrets(),
    )


def assert_caught(run: e2e.PlaywrightRun, title: str, *needles: str) -> None:
    assert run.returncode != 0, run.output[-2000:]
    failed = [r.title for r in run.results if r.status != "expected"]
    assert len(failed) == 1 and failed[0].startswith(title), (failed, run.output[-1500:])
    for needle in needles:
        assert needle in run.output, (needle, run.output[-3000:])


def test_a_language_written_to_local_storage_fails_point_1_and_the_restored_bundle_passes(
    stack: Stack, tmp_path: Path
) -> None:
    assert stack.run.problems((SPEC,)) == []
    title = POINTS[0]
    with with_fault(
        stack,
        b"document.documentElement.lang=c,",
        b"window.localStorage.setItem(`lang`,c),document.documentElement.lang=c,",
    ):
        broken = run_one(stack, tmp_path, title, "storage")
        assert_caught(broken, title, "localStorage holds")
    restored = run_one(stack, tmp_path, title, "storage-restored")
    assert restored.problems((SPEC,)) == [] and len(restored.results) == 1


def test_an_html_lang_made_from_the_raw_address_fails_point_2_and_the_restored_bundle_passes(
    stack: Stack, tmp_path: Path
) -> None:
    assert stack.run.problems((SPEC,)) == []
    title = POINTS[1]
    with with_fault(
        stack, b"document.documentElement.lang=c,", b"document.documentElement.lang=location.hash.slice(1),"
    ):
        broken = run_one(stack, tmp_path, title, "reflect")
        assert_caught(broken, title, "<html lang> is")
    restored = run_one(stack, tmp_path, title, "reflect-restored")
    assert restored.problems((SPEC,)) == [] and len(restored.results) == 1


def test_a_language_added_to_every_api_address_fails_point_3_and_the_restored_bundle_passes(
    stack: Stack, tmp_path: Path
) -> None:
    assert stack.run.problems((SPEC,)) == []
    title = POINTS[2]
    patch = (
        b"{const f=window.fetch.bind(window);"
        b"window.fetch=(u,o)=>f(typeof u===`string`&&u.startsWith(`/api/`)"
        b"?u+(u.includes(`?`)?`&`:`?`)+`lang=ja`:u,o)}\n"
    )
    with with_fault(stack, b"", patch, prepend=True):
        broken = run_one(stack, tmp_path, title, "wire")
        assert_caught(broken, title, "what of the requests to the backend names a language")
    restored = run_one(stack, tmp_path, title, "wire-restored")
    assert restored.problems((SPEC,)) == [] and len(restored.results) == 1


def test_the_scan_of_this_module_can_fail() -> None:
    forbidden = {"canary:sms": "CANARY-SMS-win-a-free-prize-7f3a9c", "generic:canary": "CANARY-"}
    assert e2e.scan_texts({"i18n/x.json": '{"text": "a clean screen"}'}, forbidden) == []
    dirty = {"i18n/x.json": '{"text": "CANARY-SMS-win-a-free-prize-7f3a9c"}'}
    found: Any = e2e.scan_texts(dirty, forbidden)
    assert found and all(w.startswith("i18n/x.json contains") for w in found)
    assert LANG_WORDS.search("a language key") and LANG_WORDS.search("locale")
    assert not LANG_WORDS.search("plain")
