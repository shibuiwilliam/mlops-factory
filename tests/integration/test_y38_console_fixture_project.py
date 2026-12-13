"""Y38-S1 and Y38-S2: the fixture project that fills every M12 screen, and those screens in a REAL browser
(Playwright, chromium) against a real console process (ADR-0077, design 17 section 8).

The project is the browser check's fixture (`e2echeck.build_fixture_project`) with the M12 records
(`e2echeck.plant_m12`): synthetic only, canaries planted where values could come from. Chromium runs
`console/e2e/m12.spec.ts`: every M12 screen opens with its records, numbers and times in the console's formats; the
links lead to their screens; no screen offers to start, permit or accept anything and the browser sends only reads; and
a check of the control check on a broken page. Then, here: the records every screen shows are in the console's
answers (compared with what was planted); every M12 screen was rendered; and what the browser rendered, saw on the
wire and the console process printed hold no canary, token, path or hostile markup.

What this does not show: other engines, another operating system, performance on real data. Without Node,
`console/node_modules` or the chromium Playwright pins, these tests FAIL with the reason (never skip).
`Y07_CONSOLE_DIR` points them at another copy of `console/`.
"""

# ruff: noqa: E501  (the long lines are sentences of the description and fixtures)

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pytest

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console import e2efixture
from mlops_factory.console.readmodels.build import marker

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
pytestmark = pytest.mark.xdist_group("y38-e2e")

SPECS = e2e.M12_SPECS
POINTS = (
    "(1) every M12 screen opens with its records",
    "(2) the links of the M12 screens lead to their screens",
    "(3) no M12 screen offers to start, permit or accept anything",
    "(self) the control check fails on a start button",
    "(self) the row check passes only on a row of the named table",
)
KINDS = {"quick", "pipeline", "tuning", "experiment_loop", "batch", "async_job", "case_run", "acceptance"}
SEARCH_LOOP = "exploop-req-y07-forecast-1"  # the parameter search of the base fixture
CARDS = (  # the cards `e2efixture` plants, all naming the released candidate
    "docs/user/cards/data/anomaly_demo.md",
    "docs/dev/report/cards/anomaly_demo/data-card.md",
    "docs/dev/report/cards/anomaly_demo/model-card.md",
)


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y38 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@dataclass
class Visit:
    project: e2e.FixtureProject
    data: e2efixture.M12Data
    console: e2e.ConsoleProcess
    toolchain: e2e.Toolchain
    run: e2e.PlaywrightRun


@pytest.fixture(scope="module")
def visit(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Visit]:
    from mlops_factory.testing.kits.approval import shared_template

    tool = toolchain_or_fail()
    work = tmp_path_factory.mktemp("y38-e2e")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        console.stop()  # the M12 records are added to the project, then a fresh console reads it
        data = e2e.plant_m12(project)
        console = e2e.start_console(project, work, name="console-m12")
        run = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright",
            specs=SPECS,
            timeout_s=500,
            secrets=project.secrets(),
        )
        yield Visit(project, data, console, tool, run)
    finally:
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


def read(visit: Visit, route: str) -> dict[str, Any]:
    status, text = e2e.http_get(visit.console.base_url + route, timeout=60)
    assert status == 200, (route, status, text[:300])
    body: dict[str, Any] = json.loads(text)
    return body


# ----------------------------------------------------------------------------- S1: the fixture fills every screen


def test_quick_and_tracking_hold_the_planted_runs(visit: Visit) -> None:
    runs = {i["run_id"]: i for i in read(visit, "/api/quick")["items"]}
    assert set(runs) == {visit.project.quick_run, visit.data.quick_failed, visit.data.quick_hostile}
    assert runs[visit.data.quick_failed]["run_state"] == "failed"
    assert (
        runs[visit.project.quick_run]["test_value"]["value"]
        == e2e.quick_facts(visit.project.quick_run)["test_value"]
    )
    experiments = read(visit, "/api/tracking")["items"]
    kinds = {e["experiment_id"]: (e["kind"], e["case"], e["quick_run"]) for e in experiments}
    assert kinds == {
        "0": ("default", None, None),
        "1": ("case", "anomaly_demo", None),
        "2": ("quick", None, visit.project.quick_run),
        "3": ("other", None, None),
    }
    models = read(visit, "/api/tracking/models")["items"]
    versions = {
        m["model_name"]: [v["version"] for v in m["versions"]] for m in models if m["case"] == "anomaly_demo"
    }
    assert versions == {"anomaly_demo-iforest": [1], "anomaly_demo-robust-distance": [1]}
    recent = read(visit, "/api/activity/recent")
    assert recent["recent_quick"]["value"] == 1  # the one run made yesterday; the others are older
    assert recent["tracking_experiments"]["value"] == len(experiments)


def test_evaluations_hold_an_inconclusive_a_refused_report_and_a_refused_intake(visit: Visit) -> None:
    reports = {i["report"]: i for i in read(visit, "/api/evaluations?limit=100")["items"]}
    assert reports[visit.data.inconclusive_report]["verdict"] == "inconclusive"
    assert reports[visit.data.inconclusive_report]["integrity"] == "verified"
    refused = reports[visit.data.refused_report]
    assert refused["integrity"] == "refused" and refused["verdict"] is None
    assert set(visit.project.reports) <= set(reports)
    intakes = read(visit, "/api/evaluations/intakes?limit=100")["items"]
    planted = [i for i in intakes if i["candidate"] in visit.data.candidates]
    assert sorted((i["candidate"], i["intake_state"], i["refusal"]) for i in planted) == sorted(
        [
            (visit.data.candidates[0], "completed", None),
            (visit.data.candidates[1], "refused", "candidate_unverified"),
        ]
    )


def test_development_search_data_and_inference_hold_records(visit: Visit) -> None:
    released = visit.project.release_candidate
    loops = {i["loop_id"]: i["case"] for i in read(visit, "/api/development")["items"]}
    assert loops == {visit.data.loop: "anomaly_demo", SEARCH_LOOP: "forecast_demo"}
    [search] = read(visit, "/api/tuning")["items"]
    assert (search["loop_id"], search["searched"], search["trial_count"]["value"]) == (SEARCH_LOOP, True, 2)
    manifests = {
        i["file_asset_id"]: (i["manifest_state"], i["problem"])
        for i in read(visit, "/api/data/manifests")["items"]
    }
    # the one planted as JSON is read, the one planted as broken is refused; the case's own two are read
    assert manifests == {
        "ai4i2020": ("read", None),
        "anomaly_demo-labels-review": ("read", None),
        "anomaly_demo-split": ("read", None),
        "sms-spam": ("refused", "invalid_json"),
    }
    cards = {
        (c["card_path"], c["card_state"], c["candidate"])
        for c in read(visit, "/api/data/cards")["slots"]
        if c["card_state"] != "not_generated"
    }
    assert cards == {(path, "present", released) for path in CARDS}
    case_runs = read(visit, "/api/data/runs")
    assert case_runs["record_count"]["value"] == 3  # two attempts and the one wait of a person
    steps = {
        (run["run_kind"], run["profile"], step["step"]): step["step_state"]
        for run in case_runs["items"]
        if run["case"] == "anomaly_demo"
        for step in run["steps"]
    }
    assert steps[("case_run", "lite", "setup")] == "done"
    assert steps[("case_run", "lite", "doctor")] == "waiting_human"
    assert steps[("offline_replay", "lite", "smoke")] == "failed"
    assert steps[("case_run", "lite", "fetch")] == "not_run"
    # the base fixture's four answered requests of the released candidate, one of them an error
    [group] = read(visit, "/api/inference/by-candidate")["items"]
    assert (group["candidate"], group["attempts"]["value"], group["inference_errors"]["value"]) == (
        released,
        4,
        1,
    )
    summary = read(visit, "/api/inference/job-summary")
    assert (summary["batch_store"], summary["async_store"]) == ("present", "present")
    jobs = {(i["kind"], i["status"]): i["jobs"]["value"] for i in summary["items"]}
    assert jobs == {
        ("batch", "completed"): 1,
        ("async", "queued"): 1,
        ("async", "succeeded"): 1,
        ("async", "failed"): 1,
    }
    explained = {
        i["candidate"]: i["explanation"]["value"]
        for i in read(visit, "/api/inference/explanations?limit=100")["items"]
    }
    assert explained[released] == "unfaithful"
    assert [c for c, status in explained.items() if status is not None] == [released]
    assert read(visit, "/api/async-jobs")["total"]["value"] == 3
    assert read(visit, "/api/batch-jobs")["total"]["value"] == 1


def test_the_activity_time_series_holds_every_kind_of_run(visit: Visit) -> None:
    items = read(visit, "/api/activity?limit=100")["items"]
    assert {i["kind"] for i in items} == KINDS


# ----------------------------------------------------------------------------- S2: the real browser


def test_every_point_passes_in_a_real_chromium(visit: Visit) -> None:
    run = visit.run
    assert run.problems(SPECS) == [], run.output[-6000:]
    for start in POINTS:
        assert any(r.title.startswith(start) for r in run.results), (start, [r.title for r in run.results])
    assert len(run.results) == len(POINTS)
    assert {r.project for r in run.results} == {"chromium"}
    assert visit.toolchain.chromium == e2e._browser_revisions(CONSOLE)["chromium"]


def test_every_m12_screen_was_rendered(visit: Visit) -> None:
    assert visit.run.problems(SPECS) == []
    out = visit.run.out_dir
    assert e2e.dump_problems(out, required=e2e.required_dumps(CONSOLE, SPECS)) == []
    assert (
        e2e.network_problems(out, minimum_files=len(e2e.net_labels(SPECS)), labels=e2e.net_labels(SPECS))
        == []
    )
    rendered = {json.loads(t)["route"] for t in e2e.read_dumps(out).values()}
    assert rendered >= {*e2e.M12_SCREENS, *e2e.M12_DETAILS}
    # the screens of the navigation that M12 added are all among them
    assert {"/quick", "/tracking", "/evaluations", "/data", "/activity"} <= set(
        e2e.nav_routes(CONSOLE)
    ) & rendered


def test_the_spec_names_the_screens_the_check_requires_and_hides_no_check() -> None:
    text = (CONSOLE / "e2e" / "m12.spec.ts").read_text(encoding="utf-8")
    [listed] = re.findall(r"const SCREENS = \[([^\]]*)\];", text)
    assert tuple(re.findall(r'"([^"]+)"', listed)) == e2e.M12_SCREENS
    assert tuple(re.findall(r'\{ route: "([^"]+)"', text)) == e2e.M12_DETAILS
    # every list screen but the Overview (it has no list) names rows of planted records, by the fixture's ids
    [rows] = re.findall(r"const ROWS: Record<string, readonly Row\[\]> = \{(.*?)\n\};", text, re.S)
    assert tuple(re.findall(r'^  "(/[^"]*)":', rows, re.M)) == tuple(r for r in e2e.M12_SCREENS if r != "/")
    [planted] = re.findall(r"const PLANTED = \{(.*?)\n\};", text, re.S)
    assert dict(re.findall(r'(\w+): "([^"]+)"', planted)) == {
        "failedRun": e2efixture.QUICK_FAILED_RUN,
        "loop": f"exploop-{e2efixture.LOOP_REQUEST}-1",
        "batchJob": e2efixture.BATCH_KEY[:19],
    }
    assert 'refusedReport: `sha256:${"f".repeat(64)}`' in planted
    [kinds] = re.findall(r"const KINDS = \[([^\]]*)\];", text)
    assert set(re.findall(r'"([^"]+)"', kinds)) == KINDS
    assert not re.search(r"\.(skip|fixme|fail|only)\(|test\.slow\(|retries", text)
    assert set(SPECS) <= set(e2e.SPECS), "factory console-e2e does not run the M12 spec"


# ----------------------------------------------------------------------------- S1: nothing leaves


def test_nothing_the_browser_rendered_or_saw_and_no_process_output_holds_a_canary(visit: Visit) -> None:
    assert visit.run.problems(SPECS) == []
    out = visit.run.out_dir
    dumps, network = e2e.read_dumps(out), e2e.read_network(out)
    assert dumps and network
    texts = {**dumps, **network, "console.log": visit.console.raw_output()}
    forbidden = visit.project.secrets()
    assert set(e2efixture.secrets().values()) <= set(forbidden.values())
    forbidden.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    assert e2e.scan_texts(texts, forbidden) == []
    # the scan read the screens that show the planted records: each of these ids is on a dump of its screen
    shown: dict[str, str] = {}
    for text in dumps.values():
        dump = json.loads(text)
        shown[dump["route"]] = shown.get(dump["route"], "") + text
    for route, record in (
        ("/quick", visit.data.quick_hostile),
        ("/evaluations", visit.data.inconclusive_report[:19]),
        ("/development", visit.data.loop),
        ("/data", "anomaly_demo-labels-review"),
        ("/inference", visit.project.release_candidate[:19]),
        ("/async-jobs", visit.data.async_job),
        ("/activity", visit.data.loop),
    ):
        assert record in shown[route], (route, record)
    # a name the hostile run holds is shown on that run's screen as its marker, never as itself
    column = marker(e2efixture.M12_CANARIES["quick_column"])
    assert column in shown["/quick/:run"], column
