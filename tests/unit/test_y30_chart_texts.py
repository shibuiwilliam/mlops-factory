"""Y30-S1: the texts of the charts are in the catalog, in English and in Japanese (ADR-0074 decision 2).

`console/src/charts/**` (the seven chart components, `ChartFrame`, `ui`, the adapters, `placement`, and
the charts placed on the screens in `placed/`) held about 280 texts written into the source: titles,
legends, accessible descriptions (`<desc>`, `<title>`, `aria-label`), the chart/table toggle, the "no
data", "not drawn" and "not measured" notes, the column names and captions of the tables the charts
offer instead of the picture. They are now messages of the `charts` area of the catalog, in English and
in Japanese, with the same keys.

How it is checked, with sources that do not share code with the implementation:
* the Vitest file `console/src/charts/charts.i18n.test.ts` is run and asserted BY NAME: the scanner of
  Y24 finds no text in the chart sources, the charts use no `i18n-allow` directive, the catalog has the
  same keys and the same `{placeholders}` in both languages, the Japanese is Japanese, and every key a
  source asks for exists (and each one is asked for);
* the catalog files are read here with a regex (not by the code under test): the same keys in both, all
  under `charts.`, the same placeholders, Japanese in the Japanese, the ledger's own state words the
  same in both;
* about forty English fragments that the charts used to write into their sources are found in the
  English catalog and in NO chart source (the texts moved, they were not copied);
* a message is never a ledger value: the chart sources still print `state`, `reason` and `status` values
  as given;
* the English fragments below prove only that the old sentences left the sources and are in the
  catalog: they cannot catch a changed wording. The defence of "English unchanged" is the
  hand-written English goldens of the S2 render test (`charts.i18n.render.test.tsx`, run by
  `tests/integration/test_y30_chart_texts.py`) and the chart tests that existed before;
* the Vitest run is repeated on COPIES of the source broken in the ways that matter (an English text put
  back into a chart, a key missing from the Japanese catalog, a placeholder dropped from a Japanese
  message): it must FAIL, and the type check fails for the missing key, so none of the checks passes
  vacuously.

Without Node or `console/node_modules` these tests FAIL with that message (never skip)."""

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

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
CHARTS = SRC / "charts"
MESSAGES = SRC / "i18n" / "messages"
FILE = "src/charts/charts.i18n.test.ts"
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y30 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y24_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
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
    """The i18n tests of the charts, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y30-s1-vitest-result.json"
    with FileLock(str(shared / "y30-s1-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y30-s1") / "report.json", [FILE])
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], title: str, *, at_least: int = 1) -> None:
    hits = [t for t in tests if t["file"] == "charts.i18n.test.ts" and title in t["name"]]
    assert len(hits) >= at_least, f"expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{title!r} did not pass: {bad}"


def chart_sources() -> list[Path]:
    return sorted(
        p
        for p in CHARTS.rglob("*.ts*")
        if ".test." not in p.name and p.name not in {"placedFixtures.ts", "testT.ts"}
    )


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)^\s*//.*$", "", text)


def catalog(language: str) -> dict[str, str]:
    """`key -> text` of the `charts` area, read with a regex from the source (not by the code under test)."""
    text = (MESSAGES / language / "charts.ts").read_text(encoding="utf-8")
    pairs = re.findall(r'^\s*("[^"\n]+"):\s*("(?:[^"\\\n]|\\.)*"),?$', text, flags=re.MULTILINE)
    return {json.loads(k): json.loads(v) for k, v in pairs}


# ----------------------------------------------------------------------------- the vitest file, by name


def test_the_scan_of_the_chart_sources_is_empty_and_the_scan_can_find_a_text(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, "the scan of the chart sources is empty")
    passed(vitest, "the charts use no i18n-allow directive")
    passed(vitest, "an English text put back into a chart is found")


def test_the_catalog_agrees_at_run_time(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "English and Japanese have exactly the same keys, all under charts.")
    passed(vitest, "every message is a non-empty string with the same placeholders in both languages")
    passed(vitest, "Japanese is Japanese: a message that has English words differs from English")
    passed(
        vitest,
        "every key a chart source asks for is in the catalog, and every key of the catalog is asked for",
    )
    passed(vitest, "a message keeps the ledger's values out")


# ----------------------------------------------------------------------------- the catalog files, read here


def test_the_catalogs_have_the_same_keys_under_charts_and_the_same_placeholders() -> None:
    en, ja = catalog("en"), catalog("ja")
    assert len(en) >= 300, len(en)
    assert sorted(en) == sorted(ja)
    assert all(key.startswith("charts.") for key in en)
    text = (MESSAGES / "en" / "charts.ts").read_text(encoding="utf-8")
    assert len(re.findall(r'^\s*"charts\.', text, flags=re.MULTILINE)) == len(en), "a key is written twice"
    for key, message in en.items():
        assert message.strip() and ja[key].strip(), key
        assert sorted(PLACEHOLDER.findall(message)) == sorted(PLACEHOLDER.findall(ja[key])), key
    # the stub's empty-object marker is gone: the area is filled
    assert "no-generated-empty-object-type" not in (MESSAGES / "ja" / "charts.ts").read_text(encoding="utf-8")


def test_the_japanese_is_japanese_and_the_ledgers_state_words_are_not_translated() -> None:
    en, ja = catalog("en"), catalog("ja")
    shared = {
        "charts.gap.text",
        "charts.timeline.desc_item",
        "charts.stage.col.stage",
        "charts.lineage.kind.permit",
        "charts.lineage.kind.release",
        "charts.lineage.node.permit",
        "charts.lineage.node.release",
        "charts.bg.col.digest",
    }
    for key, message in en.items():
        if re.search(r"[A-Za-z]{3,}", PLACEHOLDER.sub("", message)):
            if key in shared or key.startswith("charts.stage.word."):
                continue
            if key == "charts.identifier.style":
                assert (message, ja[key]) == ("words", "raw")  # a switch: words in English, raw in Japanese
                continue
            if key == "charts.dimension.release_id":
                assert ja[key] == "release の ID"
                continue
            assert ja[key] != message and JAPANESE.search(ja[key]), f"{key}: {ja[key]!r}"
    # the ledger's own state names read the same in both languages; only the console's words are translated
    for state in ("succeeded", "ran", "failed", "running", "pending", "cancelled"):
        assert en[f"charts.stage.word.{state}"] == ja[f"charts.stage.word.{state}"] == state
    assert en["charts.stage.word.cache_hit"] == "cache hit" and JAPANESE.search(
        ja["charts.stage.word.cache_hit"]
    )
    assert en["charts.word.not_measured"] == "not measured" and ja["charts.word.not_measured"] == "未測定"
    assert ja["charts.reason.none"] != "" and "0" not in ja["charts.word.not_measured"]


def test_a_value_that_was_not_measured_is_never_a_message_that_reads_as_zero_or_blank() -> None:
    ja = catalog("ja")
    for key in (
        "charts.word.not_measured",
        "charts.word.refused",
        "charts.word.not_numeric",
        "charts.reason.none",
        "charts.reason.not_recorded",
    ):
        assert ja[key].strip() not in {"", "0", "-", "—", "なし"}, key
    for key, message in ja.items():
        if "not_measured" in key or key.startswith("charts.gap."):
            assert message.strip(), key


# ----------------------------------------------------------------------------- the texts moved


OLD_ENGLISH = [
    "Show as table",
    "Show as chart",
    "Nothing is recorded to draw.",
    "Higher is better.",
    "Lower is better.",
    "(drawn as a hatched marker, never as 0)",
    "Nothing to draw as bars",
    "Nothing to draw as a line",
    "no value, no interval",
    "interval not valid, not drawn",
    "no interval recorded",
    "within the limit",
    "near the limit",
    "over the limit",
    "no share of the limit",
    "a value is missing",
    "Share of the limit",
    "time not recorded",
    "(shown as words, never 0)",
    "route generation not recorded",
    "traffic not known",
    "A/B experiment (separate from Blue-Green)",
    "no arms recorded",
    "status not recorded",
    "no reference",
    "The recorded edges contain a cycle",
    "Open a node",
    "Hatched column: no value.",
    "Shaded band: 95% interval.",
    "Latency is of the requests that were answered",
    "The job store cannot be read",
    "Window rows behind each drift signal",
    "Candidates per case",
    "Dev value of the trials",
    "Operations that name this release",
    "The workflow recorded no stage.",
    "No chart here:",
    "This chart covers this page only:",
    "unmeasured total",
    "different units (",
]


def test_the_english_texts_moved_from_the_sources_to_the_english_catalog() -> None:
    en = " \n".join(catalog("en").values())
    code = "\n".join(strip_comments(p.read_text(encoding="utf-8")) for p in chart_sources())
    # the chart sources and the inventory are read without the catalog's own file
    for fragment in OLD_ENGLISH:
        assert fragment in en, f"the English catalog lost: {fragment!r}"
        assert fragment not in code, f"a chart source still writes: {fragment!r}"


def test_the_pure_helpers_take_t_and_the_components_use_it() -> None:
    adapters = (CHARTS / "adapters.ts").read_text(encoding="utf-8")
    for fn in (
        "unitCheck",
        "barItemsOf",
        "meterItemOfRow",
        "trendPointsOfTrials",
        "barItemsOfRow",
        "evidenceItemsOfRow",
        "budgetMeterItemsOf",
        "operationEventsOf",
        "loopEventsOf",
    ):
        assert re.search(rf"export function {fn}\(\s*t: Translate", adapters), fn
    types = (CHARTS / "types.ts").read_text(encoding="utf-8")
    assert "export function plot(datum: Datum, t: Translate)" in types
    assert 'gapText(gap: Extract<Plotted, { kind: "gap" }>, t: Translate)' in types
    for name in (
        "ChartFrame",
        "BarCompare",
        "Meter",
        "StageFlow",
        "StateTimeline",
        "LineageGraph",
        "TrendLine",
        "BlueGreenDiagram",
    ):
        assert "useT()" in (CHARTS / f"{name}.tsx").read_text(encoding="utf-8"), name
    placement = strip_comments((CHARTS / "placement.ts").read_text(encoding="utf-8"))
    block = placement[placement.index("export const NO_CHART_FOR") :]
    assert not re.search(r'^\s*[A-Za-z]+: "[a-z][^"]* [^"]*",?$', block, flags=re.MULTILINE), (
        "a sentence is still written in placement.ts"
    )
    assert 'Cases: "charts.no_chart_for.cases"' in block


def test_the_chart_components_keep_their_exported_signatures() -> None:
    """The views call these; Y30 adds no required prop to a component (only the pure helpers take `t`)."""
    for name, props in {
        "ChartFrame": "ChartFrameProps",
        "BarCompare": "BarCompareProps",
        "Meter": "MeterProps",
        "StageFlow": "StageFlowProps",
        "StateTimeline": "StateTimelineProps",
        "LineageGraph": "LineageGraphProps",
        "TrendLine": "TrendLineProps",
        "BlueGreenDiagram": "BlueGreenProps",
    }.items():
        text = (CHARTS / f"{name}.tsx").read_text(encoding="utf-8")
        assert re.search(rf"export function {name}\(props: {props}\)", text), name
    placed = {
        "Budget.tsx": "export function BudgetMeter({ rows, level = 4, where }",
        "CasesChart.tsx": "export function CasesChart({ items, level = 3 }",
        "Drift.tsx": "export function DriftEvidence({ rows, total, level = 4 }",
        "Inference.tsx": "export function InferenceLatency({ rows, total, level = 3 }",
        "JobStates.tsx": "export function JobStateBars({ rows, level = 4 }",
        "Lineage.tsx": "export function CandidateLineage({ data }",
        "Loops.tsx": "export function LoopCounters({ loops, total }",
        "Routes.tsx": "export function RouteDiagrams({ rows, level = 4, scope }",
        "Search.tsx": "export function TrialsTrend({ search }",
        "Stages.tsx": "export function StageFlowOf({ workflow, title, level = 4 }",
        "common.tsx": "export function NotChartedNote({ of, children }",
    }
    for file, signature in placed.items():
        assert signature in (CHARTS / "placed" / file).read_text(encoding="utf-8"), file


# ----------------------------------------------------------------------------- the checks are not vacuous


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def failed_names(copy: Path, out: Path) -> list[str]:
    report = run_vitest(copy, out, [FILE])
    assert report["numFailedTests"] > 0 and report["exit_code"] != 0, "the broken copy still passes"
    return [t["name"] for t in report["tests"] if t["status"] == "failed"]


def test_an_english_text_put_back_into_a_chart_fails_the_scan(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y30-s1-restored") / "console")
    edit(
        copy,
        "charts/ChartFrame.tsx",
        '{asTable ? t("charts.frame.show_chart") : t("charts.frame.show_table")}',
        '{asTable ? "Show as chart" : "Show as table"}',
    )
    failed = failed_names(copy, tmp_path_factory.mktemp("y30-s1-restored-out") / "report.json")
    assert any("the scan of the chart sources is empty" in name for name in failed), failed

    placed = copy_console(tmp_path_factory.mktemp("y30-s1-restored-placed") / "console")
    edit(
        placed,
        "charts/placed/Budget.tsx",
        'title={t("charts.budget.title")}',
        'title="Budget: committed and held against its limit"',
    )
    failed = failed_names(placed, tmp_path_factory.mktemp("y30-s1-restored-placed-out") / "report.json")
    assert any("the scan of the chart sources is empty" in name for name in failed), failed


def test_a_key_missing_from_the_japanese_catalog_or_a_dropped_placeholder_is_caught(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    missing = copy_console(tmp_path_factory.mktemp("y30-s1-missing") / "console")
    line = '  "charts.frame.show_table": "表で表示",\n'
    edit(missing, "i18n/messages/ja/charts.ts", line, "")
    failed = failed_names(missing, tmp_path_factory.mktemp("y30-s1-missing-out") / "report.json")
    assert any("exactly the same keys" in name for name in failed), failed
    env = offline_env(os.environ, sys.executable)
    compiled = subprocess.run(
        ["npx", "--no-install", "tsc", "--noEmit"],
        cwd=missing,
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
        check=False,
    )
    assert compiled.returncode != 0 and "charts.frame.show_table" in compiled.stdout, compiled.stdout[-800:]

    dropped = copy_console(tmp_path_factory.mktemp("y30-s1-placeholder") / "console")
    edit(dropped, "i18n/messages/ja/charts.ts", "{n}項目", "項目")
    failed = failed_names(dropped, tmp_path_factory.mktemp("y30-s1-placeholder-out") / "report.json")
    assert any("same placeholders" in name for name in failed), failed

    english = copy_console(tmp_path_factory.mktemp("y30-s1-english") / "console")
    edit(
        english,
        "i18n/messages/ja/charts.ts",
        '"charts.frame.show_chart": "図で表示"',
        '"charts.frame.show_chart": "Show as chart"',
    )
    failed = failed_names(english, tmp_path_factory.mktemp("y30-s1-english-out") / "report.json")
    assert any("Japanese is Japanese" in name for name in failed), failed
