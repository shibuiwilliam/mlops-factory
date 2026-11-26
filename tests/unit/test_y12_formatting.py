"""Y12-S1 / Y12-S2: how the console shows a number and a time (ADR-0073 decisions 4 and 5).

S1 (numbers): a value with four or more fraction digits is shown rounded to three decimals, half away from
zero, on its decimal text; trailing zeros are dropped; integers, ids, digests, versions and counts are not
touched; a non-zero value that rounds to 0 is `<0.001` (`>-0.001`); the exact original stays in the title.
S2 (times): `yyyy-mm-dd hh:mm:ss (zone)` in the browser's zone, for epoch seconds and ISO 8601; a date
stays a date; an unreadable value is `invalid date` with the original; a duration is not a time. The zone
is tested as Asia/Tokyo, UTC, America/New_York and around both daylight-saving changes.

How it is checked, with three sources that do not share code with the implementation:
* the Vitest files `console/src/format/*.test.ts(x)` are run and asserted BY NAME (the ADR's own cases too);
* `console/src/format/oracle.json` (the expected text of 400+ numbers) is regenerated here with Python's
  `decimal` module and must be equal to the committed file, so the oracle the TypeScript test reads is itself
  checked by an independent implementation;
* the examples of the task (0.16569, 1.0005, 0.0004, -0.1255) are recomputed here with `decimal`.
The Vitest run is repeated on COPIES of the source broken in three ways that matter (a rounding tie, a zone
label, a date shown with a made-up time): the tests must then FAIL, so they cannot pass vacuously.
The source is also scanned: nothing outside `console/src/format/` may format a number or a time by itself.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

from mlops_factory.console.readmodels import vocab
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
FORMAT = SRC / "format"
GENERATED = SRC / "api" / "generated"
FILES = [
    "src/format/number.test.ts",
    "src/format/datetime.test.ts",
    "src/format/components.test.tsx",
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
        "Y12 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)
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
    report = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The format tests of the console, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y12-format-vitest-result.json"
    with FileLock(str(shared / "y12-format-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y12-format") / "report.json", FILES)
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


# ----------------------------------------------------------------------------- an independent oracle


def expected_text(text: str) -> str:
    """The text ADR-0073 decision 4 shows for a decimal string, computed with `decimal` (not the TS code)."""
    d = Decimal(text)
    fraction_digits = -int(d.as_tuple().exponent)  # type: ignore[arg-type]
    if fraction_digits < 4:
        return text
    rounded = abs(d).quantize(
        Decimal("0.001"), rounding=ROUND_HALF_UP
    )  # half up on the magnitude = away from 0
    if rounded == 0:
        return "0" if d == 0 else ("<0.001" if d > 0 else ">-0.001")
    return ("-" if d < 0 else "") + format(rounded.normalize(), "f")


def oracle_inputs() -> list[str]:
    rng = random.Random(20261123)
    inputs = [
        "0.16569", "1.0005", "-0.1255", "0.0004", "-0.0004", "0.0005", "0.00049999", "0.0004999999",
        "0.99949", "0.9995", "9.9995", "99.9995", "0.1000", "1.5000", "-2.0004", "-2.0005", "100.0004",
        "0.00000001", "123456789.12345", "0.9999", "7.0000", "0.0000", "-0.0000", "12.34", "12.345", "1.2",
        "0.001", "-0.001",
    ]  # fmt: skip
    for _ in range(420):
        whole = rng.choice([0, 0, 0, 1, 7, 12, 99, 100, 999, 12345, 987654321])
        n = rng.randint(0, 9)
        frac = "".join(rng.choice("0123456789") for _ in range(n))
        if rng.random() < 0.25 and n >= 4:
            frac = frac[:3] + "5" + frac[4:]  # a tie at the fourth digit
        if rng.random() < 0.15 and n >= 5:
            frac = "000" + frac[3:]  # small values
        text = f"{whole}.{frac}" if frac else str(whole)
        inputs.append("-" + text if rng.random() < 0.4 else text)
    return list(dict.fromkeys(inputs))


def test_the_oracle_file_is_what_python_decimal_computes() -> None:
    committed = json.loads((FORMAT / "oracle.json").read_text(encoding="utf-8"))
    regenerated = [{"input": t, "expected": expected_text(t)} for t in oracle_inputs()]
    assert committed["cases"] == regenerated
    assert len(regenerated) >= 400
    expected = {c["expected"] for c in regenerated}
    assert "<0.001" in expected and ">-0.001" in expected
    # every kind of case is present: untouched, rounded up, rounded down, carried (9.9995 -> 10), zeroed
    assert any(c["input"] == c["expected"] for c in regenerated)
    assert any(c["expected"] == "10" and c["input"] == "9.9995" for c in regenerated)


def test_the_examples_of_the_task_with_decimal() -> None:
    assert expected_text("0.16569") == "0.166"
    assert expected_text("1.0005") == "1.001"
    assert expected_text("0.0004") == "<0.001"
    assert expected_text("-0.1255") == "-0.126"
    assert expected_text("0.100") == "0.100"  # three fraction digits as written: not touched
    assert expected_text("0.1000") == "0.1"  # four digits: rounded, then the trailing zero dropped
    # the binary toFixed would say 1.000 for 1.0005 (the decimal text is what is rounded)
    assert f"{1.0005:.3f}" == "1.000"


# ----------------------------------------------------------------------------- S1


def test_s1_rounding_to_three_decimals_by_the_decimal_text(vitest: list[dict[str, str]]) -> None:
    for title in (
        "0.16569 is shown as 0.166",
        "1.0005 is shown as 1.001",
        "-0.1255 is shown as -0.126",
        "0.0004 is shown as <0.001",
        "-0.0004 is shown as >-0.001",
        "0.0005 is shown as 0.001",
        "drops the trailing zeros of a rounded value",
        "a value of at most three fraction digits is unchanged",
        "every case",
    ):
        passed(vitest, "number.test.ts", title)


def test_s1_integers_ids_digests_and_versions_are_not_touched(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "number.test.ts", "an integer is unchanged", at_least=8)
    passed(vitest, "number.test.ts", "a string that is not a decimal is returned as it is")
    passed(
        vitest,
        "components.test.tsx",
        "does not touch a count, a version, a generation, a pid or a byte count",
    )


def test_s1_the_exact_value_stays_reachable_and_the_api_value_is_unchanged(
    vitest: list[dict[str, str]],
) -> None:
    passed(
        vitest, "components.test.tsx", "a rounded value keeps the exact value in the title and in data-raw"
    )
    passed(vitest, "components.test.tsx", "<0.001 also keeps the exact value")
    passed(vitest, "components.test.tsx", "the API value is not changed by the display")
    passed(vitest, "number.test.ts", "never touches the argument")


def test_s1_properties_hold(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "number.test.ts", "the shown value is within half a unit of the third decimal")
    passed(vitest, "number.test.ts", "is stable: showing a shown value again changes nothing")
    passed(vitest, "number.test.ts", "has enough cases to mean something")


# ----------------------------------------------------------------------------- S2


def test_s2_the_zone_is_the_browsers_and_three_regions_are_right(vitest: list[dict[str, str]]) -> None:
    for title in (
        "Asia/Tokyo: 2026-11-23 16:02:04 (JST)",
        "UTC: the zone is the word UTC",
        "America/New_York: standard time in November",
        "the date changes with the zone",
        "a zone with no letter abbreviation is UTC+hh:mm",
        "an explicit zone overrides the browser's",
        "an unknown zone name is invalid",
    ):
        passed(vitest, "datetime.test.ts", title)


def test_s2_daylight_saving_boundaries(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "datetime.test.ts", "New York spring forward 2026-03-08")
    passed(vitest, "datetime.test.ts", "New York fall back 2026-11-01")


def test_s2_inputs_and_unreadable_values(vitest: list[dict[str, str]]) -> None:
    for title in (
        "reads an offset in the text",
        "cuts fractions of a second",
        "a time with no zone is read as UTC",
        "epoch seconds as a number or as digits",
        "a date alone stays a date in every zone",
        "a leap day is a day",
        "an empty string, NaN, a negative or an impossible epoch is invalid",
        "always has the shape yyyy-mm-dd hh:mm:ss (zone)",
    ):
        passed(vitest, "datetime.test.ts", title)
    passed(vitest, "datetime.test.ts", "formatDateTime: a value that cannot be read is said", at_least=10)
    passed(vitest, "components.test.tsx", "an unreadable value says invalid date with the original")
    passed(vitest, "components.test.tsx", "a date stays a date and is not a <time> instant")


def test_s2_an_epoch_below_a_billion_seconds_is_not_a_time(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "datetime.test.ts", "an epoch below a billion seconds (0, a small counter) is not a time")
    passed(vitest, "components.test.tsx", "a numeric 0 is not a time: invalid date, never 1970")


def test_s1_a_string_is_rounded_only_when_it_is_a_plain_decimal(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "number.test.ts", "a STRING is rounded only when it is a plain decimal")


def test_s1_a_tuning_parameter_keeps_tiny_values_apart_and_exact(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "number.test.ts", "a tiny non-zero value is its exact scientific text")
    passed(vitest, "number.test.ts", "everything else is the ordinary display")
    passed(
        vitest, "components.test.tsx", "a tiny value is exact and distinct, with the original in the title"
    )


def test_s2_time_valued_dimensions_of_a_row_are_shown_as_times(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "components.test.tsx", "every time-valued dimension of the backend is shown as a time")
    passed(vitest, "components.test.tsx", "a time-shaped value is a time under any name")


def ts_time_dimensions() -> list[str]:
    text = (FORMAT / "timeDimensions.ts").read_text(encoding="utf-8")
    block = re.search(r"TIME_DIMENSIONS: readonly string\[\] = \[(.*?)\];", text, flags=re.S)
    assert block is not None
    return re.findall(r'"([a-z_]+)"', block.group(1))


def test_the_time_dimension_list_is_the_backends() -> None:
    """The frontend names the dimensions the backend writes as times (`vocab._TIMES`); they cannot drift."""
    assert ts_time_dimensions() == list(vocab._TIMES)
    # the value shape is the backend's too: what `vocab.TIME` accepts, the frontend's shape accepts
    samples = ["2026-11-21T07:30:00Z", "2026-11-21T07:30:00.123456+00:00", "2026-11-21T07:30:00.5-05:30"]
    assert all(vocab.TIME.fullmatch(t) for t in samples)
    shape = re.search(r"ISO_TIME_SHAPE = /(.*)/;", (FORMAT / "timeDimensions.ts").read_text(encoding="utf-8"))
    assert shape is not None
    python_form = re.compile(shape.group(1).replace("\\d", "[0-9]"))
    assert all(python_form.fullmatch(t) for t in samples)
    assert not python_form.fullmatch("2026-11-21")
    # the fixtures give every one of them a value, so the screen scan sees each name
    fixtures = (SRC / "testFixtures.ts").read_text(encoding="utf-8")
    assert "TIME_DIMENSIONS.map" in fixtures and "TIME_DIMENSION_VALUES" in fixtures


def test_s2_a_duration_is_not_a_time(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "components.test.tsx", "a duration is a number of seconds, not a time")
    passed(vitest, "components.test.tsx", "a value of the unit time is a formatted time")


def test_every_vitest_test_of_the_format_files_passed(vitest: list[dict[str, str]]) -> None:
    assert len(vitest) >= 85
    assert {t["file"] for t in vitest} == {"number.test.ts", "datetime.test.ts", "components.test.tsx"}
    assert [t for t in vitest if t["status"] != "passed"] == []


# ----------------------------------------------------------------------------- the tests can fail


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def break_source(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / "format" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


@pytest.mark.parametrize(
    ("label", "rel", "old", "new", "failing"),
    [
        (
            "a tie rounds down (half down instead of half away from zero)",
            "number.ts",
            'if (next !== "" && next >= "5")',
            'if (next !== "" && next > "5")',
            ("number.test.ts",),
        ),
        (
            "a tiny value shows as 0 (the non-zero value is hidden)",
            "number.ts",
            'const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;',
            "const text = result.rounded;",
            ("number.test.ts", "components.test.tsx"),
        ),
        (
            "a string with an exponent (an id such as 12e5) is rounded like a number",
            "number.ts",
            'if (typeof value === "string" && !PLAIN_DECIMAL.test(value))',
            "if (false)",
            ("number.test.ts",),
        ),
        (
            "tiny parameters collapse to <0.001 again",
            "number.ts",
            "if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {",
            "if (false) {",
            ("number.test.ts", "components.test.tsx"),
        ),
        (
            "a numeric 0 is shown as 1970",
            "datetime.ts",
            "const MIN_EPOCH = 1_000_000_000;",
            "const MIN_EPOCH = 0;",
            ("datetime.test.ts", "components.test.tsx"),
        ),
        (
            "the zone is always an offset (no JST/EST)",
            "datetime.ts",
            "return abbreviation(seconds, timeZone) ?? offsetLabel(offsetMinutes);",
            "return offsetLabel(offsetMinutes);",
            ("datetime.test.ts",),
        ),
        (
            "a date gets a made-up midnight",
            "datetime.ts",
            'return { text: parsed.date, raw, kind: "date", iso: null };',
            'return { text: `${parsed.date} 00:00:00 (UTC)`, raw, kind: "date", iso: null };',
            ("datetime.test.ts", "components.test.tsx"),
        ),
        (
            "an unreadable value is shown as nothing",
            "datetime.ts",
            'text: `invalid date: ${raw.trim() === "" ? "(empty)" : raw}`',
            'text: ""',
            ("datetime.test.ts", "components.test.tsx"),
        ),
    ],
)
def test_the_tests_fail_when_the_formatting_is_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: tuple[str, ...],
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y12-broken") / "console")
    break_source(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json", FILES)
    failed = {t["file"] for t in report["tests"] if t["status"] == "failed"}
    assert report["exit_code"] != 0, f"{label}: the tests still pass on broken source"
    assert failed & set(failing), f"{label}: expected a failure in {failing}, got {sorted(failed)}"


# ----------------------------------------------------------------------------- nothing formats by itself


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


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


def test_no_screen_formats_a_number_or_a_time_by_itself() -> None:
    forbidden = {
        r"\.toFixed\(": "rounding by the binary toFixed",
        r"\.toPrecision\(": "rounding by toPrecision",
        r"toLocale(?:Date|Time)?String\(": "a locale format of a number or a time",
        r"toISOString\(": "an ISO text shown to a person",
        r"Intl\.(?:NumberFormat|DateTimeFormat)": "an Intl format outside src/format",
        r"Math\.round\(": "a hand-made rounding",
    }
    for path in app_files():
        if FORMAT in path.parents:
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        for pattern, why in forbidden.items():
            assert not re.search(pattern, text), f"{path.relative_to(SRC)}: {why}"
        # `new Date(` is not a format, but nothing but the format module should build a shown time
        assert not re.search(r"new Date\(", text), f"{path.relative_to(SRC)}: builds a Date"


def test_a_time_field_is_never_rendered_raw() -> None:
    """A field the API names `*_at` / `since` is rendered through `Time` or `formatDateTime`, not as text."""
    raw_time = re.compile(r"(?<!=)\{\s*[\w.?]*(?:_at|\bsince)\s*\}")
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert not raw_time.search(text), f"{path.relative_to(SRC)}: a time field is rendered as text"
    # the views that show a time do use the component
    for rel in (
        "views/AsyncJobs.tsx",
        "components/RowsTable.tsx",
        "views/Pipelines.tsx",
        "views/Development.tsx",
        "components/CandidateFacts.tsx",
        "components/FreshnessBar.tsx",
        "components/ActionPanel.tsx",
    ):
        assert "<Time " in (SRC / rel).read_text(encoding="utf-8"), rel
    assert "isTimeDimension(name, value)" in (SRC / "components" / "RowsTable.tsx").read_text(
        encoding="utf-8"
    )
    assert "formatDateTime" in (SRC / "components" / "KillSwitchBanner.tsx").read_text(encoding="utf-8")
    assert "measure.unit === TIME_UNIT" in (SRC / "components" / "measure.ts").read_text(encoding="utf-8")
    assert "<Time value={text} />" in (SRC / "components" / "MeasureValue.tsx").read_text(encoding="utf-8")


def test_a_measured_number_is_rendered_through_the_number_display() -> None:
    mv = (SRC / "components" / "MeasureValue.tsx").read_text(encoding="utf-8")
    assert "<Num value={shown.number} />" in mv
    measure_ts = (SRC / "components" / "measure.ts").read_text(encoding="utf-8")
    assert "formatNumber(measure.value)" in measure_ts
    # the helpers that look at `value` for a decision still read the raw number
    assert 'typeof measure.value === "number" ? measure.value : null' in measure_ts
