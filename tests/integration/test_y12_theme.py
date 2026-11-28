"""Y12-S3 (screens and bundle): no screen prints a raw long decimal or ISO time; the build is light only.

The Vitest file `console/src/format/screens.test.tsx` renders EVERY screen of the console (each entry of
`nav.ts` and the candidate detail) from fixtures whose measured numbers have long fractions and whose times
are ISO texts with microseconds, waits until nothing is loading, and scans the text of the page: four or more
fraction digits or an ISO `T` time anywhere is a failure. Here that file is run and asserted BY NAME to have
passed for every screen. It is then run on COPIES of the source broken in the ways that matter (the number
display returns the raw value; the time component shows the raw text; a measure of the unit `time` skips the
formatter): the screen tests must FAIL, so a clean scan cannot be a scan that sees nothing.

The production bundle is built on a copy (no registry reachable) and checked: it passes the same static
validation the console serves with (`console.static.validate_dist`: no inline script or style, no outside
origin), its CSS says `color-scheme: light` and has no `prefers-color-scheme` rule and no `url()`, and its
HTML carries the light `color-scheme` meta.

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

from mlops_factory.console.static import validate_dist
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
SCREENS_FILE = "src/format/screens.test.tsx"
DIGEST_A = "sha256:" + "a1b2c3d4" * 8


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y12 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def no_registry_env() -> dict[str, str]:
    env = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y09_LIVE_FIXTURES", None)
    return env


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=no_registry_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def screens_in_nav() -> list[tuple[str, str]]:
    nav = (SRC / "nav.ts").read_text(encoding="utf-8")
    return re.findall(r'\{ path: "([^"]+)", label: "([^"]+)"', nav)


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y12-screens-vitest-result.json"
    with FileLock(str(shared / "y12-screens-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(
                CONSOLE, tmp_path_factory.mktemp("y12-screens") / "report.json", [SCREENS_FILE]
            )
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


# ----------------------------------------------------------------------------- every screen, scanned


def test_every_screen_of_the_nav_is_scanned_and_clean(vitest: list[dict[str, str]]) -> None:
    screens = screens_in_nav()
    assert len(screens) >= 12
    names = {t["name"]: t["status"] for t in vitest}
    for path, label in screens:
        title = f"no screen shows a raw long decimal or a raw ISO time {label} ({path})"
        hits = [status for name, status in names.items() if name.endswith(title)]
        assert hits == ["passed"], f"{label} ({path}): {hits}"
    detail = f"Candidate detail (/models/{DIGEST_A})"
    assert [s for n, s in names.items() if n.endswith(detail)] == ["passed"]


def test_the_scan_is_not_blind_and_the_fixtures_reach_the_screens(vitest: list[dict[str, str]]) -> None:
    by_name = {t["name"]: t["status"] for t in vitest}
    scan = [n for n in by_name if "the scan itself" in n]
    reach = [n for n in by_name if "the fixtures do reach the screens" in n]
    assert len(scan) == 1 and by_name[scan[0]] == "passed"
    assert len(reach) == 1 and by_name[reach[0]] == "passed"
    assert all(status == "passed" for status in by_name.values())


def test_the_fixtures_really_have_long_decimals_and_raw_times() -> None:
    """The scan input is hostile: were the fixture not long, a clean page would mean nothing."""
    text = (SRC / "format" / "screens.test.tsx").read_text(encoding="utf-8")
    assert "0.123456" in text  # every measured number gets this fraction
    assert ".123456+00:00" in text  # every ISO time gets microseconds and an offset
    assert re.search(r"RAW_LONG_DECIMAL = /\\d\\\.\\d\{4,\}\(\?!\[\\de\]\)/", text)
    assert "TIME_DIMENSION_VALUES" in text  # every Row also carries all the time-valued dimensions
    assert re.search(r"RAW_ISO_TIME = /\\d\{4\}-\\d\{2\}-\\d\{2\}T", text)


@pytest.mark.parametrize(
    ("label", "rel", "old", "new"),
    [
        (
            "the number display returns the raw value",
            "format/number.ts",
            'const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;',
            "const text = raw;",
        ),
        (
            "the time component shows the raw text",
            "format/Time.tsx",
            "  const shown = describeDateTime(value, { t });",
            "  const shown = { ...describeDateTime(value, { t }), text: String(value) };",
        ),
        (
            "a measure of the unit time skips the formatter",
            "components/measure.ts",
            'export const TIME_UNIT = "time";',
            'export const TIME_UNIT = "no-such-unit";',
        ),
        (
            "a row dimension is printed raw (the time-valued ones included)",
            "components/RowsTable.tsx",
            "isTimeDimension(name, value) ? (",
            "false ? (",
        ),
        (
            "the search screen rounds tiny parameters to <0.001 again",
            "format/number.ts",
            "if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {",
            "if (false) {",
        ),
        (
            "the freshness bar shows the raw ISO text of the answer",
            "components/FreshnessBar.tsx",
            '{t("components.freshness.generated")} <Time value={data.generated_at} />',
            '{t("components.freshness.generated")} {data.generated_at}',
        ),
    ],
)
def test_the_screen_scan_fails_when_a_screen_shows_the_raw_value(
    tmp_path_factory: pytest.TempPathFactory, label: str, rel: str, old: str, new: str
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y12-broken") / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, copy.parent / "report.json", [SCREENS_FILE])
    failed = [t for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0 and failed, f"{label}: the screen scan still passes on broken source"


# ----------------------------------------------------------------------------- the bundle


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y12-build") / "console")
    run = subprocess.run(
        ["npx", "--no-install", "vite", "build"],
        cwd=copy,
        env=no_registry_env(),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, (run.stdout[-800:], run.stderr[-800:])
    return copy / "dist"


def test_the_bundle_is_acceptable_to_the_console_server(bundle: Path) -> None:
    assert validate_dist(bundle) == []


def test_the_built_css_is_light_only_and_loads_nothing(bundle: Path) -> None:
    sheets = sorted(bundle.rglob("*.css"))
    assert sheets, "the build emitted no stylesheet"
    css = "\n".join(p.read_text(encoding="utf-8") for p in sheets)
    compact = re.sub(r"\s+", "", css)
    assert "color-scheme:light" in compact
    assert "color-scheme:light dark" not in css and "color-schemedark" not in compact
    assert "prefers-color-scheme" not in css
    assert "url(" not in css and "@import" not in css and "@font-face" not in css
    assert "var(--bg-page)" in compact or "--bg-page" in compact  # the tokens are in the shipped sheet
    index = (bundle / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<meta name="color-scheme" content="light"\s*/?>', index)
