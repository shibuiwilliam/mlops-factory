"""V17-S1: the user's surfaces take and show the `<case>_demo` names; records of the old names are one case.

ADR-0086: V16 renamed the six cases to `<case>_demo`. This file checks the surfaces V17 owns (the CLI's
`--case`, the Makefile default, the sample-request helper, the console's read models), on temporary projects
only (no network, never the real `.factory/`, no data):

* the CLI accepts the new names (and `all`) and refuses an old name with a hint that names the new id; the
  default of every `--case` is a new id; the Makefile default is a new id;
* the sample-request helper takes a new name and refuses an old one with the same hint;
* the console reads a record written before the rename (a candidate, a ledger job, a workflow, a MLflow
  experiment, a registry model) under the SAME case as one written after it: the case is listed once, the
  count covers both, a filter by the new name finds both, and no old name is shown as a case;
* the console's strict names (registry model, request and loop ids) accept a case id with its underscore and
  nothing else with an underscore, a dot, a slash or a space.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import typer
from pydantic import TypeAdapter, ValidationError
from typer.main import get_command

from mlops_factory.caseids import active_case_ids, legacy_names
from mlops_factory.cli.main import _case_option, app
from mlops_factory.console.readmodels import api, vocab
from mlops_factory.console.readmodels.build import dim_value, value_text
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.models import CaseFilterQuery, JobQuery, ModelName
from mlops_factory.console.readmodels.scope import Selector, sql_where
from mlops_factory.console.readmodels.wf_models import PipelineQuery
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
OLD = legacy_names()
NEW = active_case_ids()
PAIRS = list(zip(OLD, NEW, strict=True))


# ----------------------------------------------------------------------------- the CLI


@pytest.mark.parametrize(("old", "new"), PAIRS)
def test_cli_case_option_refuses_the_old_name_with_a_hint_naming_the_new_id(
    old: str, new: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert new.endswith("_demo") and new == f"{old}_demo"
    assert _case_option(new) == new
    with pytest.raises(typer.Exit) as exc:
        _case_option(old)
    assert exc.value.exit_code == 64
    err = capsys.readouterr().err
    assert repr(new) in err and "old name" in err  # the hint names the id to use
    assert capsys.readouterr().out == ""


def test_cli_case_option_takes_all_and_refuses_unknown_names(capsys: pytest.CaptureFixture[str]) -> None:
    assert _case_option("all") == "all"
    for bad in (
        "",
        "Anomaly_demo",
        "anomaly_demo ",
        "../anomaly_demo",
        "anomaly_demo/x",
        "other_demo",
        "ALL",
    ):
        with pytest.raises(typer.Exit) as exc:
            _case_option(bad)
        assert exc.value.exit_code == 64, bad
    capsys.readouterr()


def test_cli_subprocess_refuses_an_old_name_before_doing_any_work() -> None:
    """The real entry point: exit 64 and the hint on stderr, nothing on stdout, for a cheap command."""
    proc = subprocess.run(
        ["uv", "run", "--frozen", "factory", "smoke", "--case", "anomaly"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 64, (proc.returncode, proc.stderr[-400:])
    assert "'anomaly_demo'" in proc.stderr and proc.stdout == ""


def test_every_cli_case_default_is_a_new_id() -> None:
    seen: list[str] = []

    def walk(command: Any, path: str) -> None:
        for name, sub in getattr(command, "commands", {}).items():
            walk(sub, f"{path} {name}".strip())
        for param in getattr(command, "params", []):
            if param.name == "case":
                seen.append(path)
                assert param.default in (*NEW, "all", None), (path, param.default)  # (None: required)

    walk(get_command(app), "")
    assert {"smoke", "demo", "fetch"} <= set(seen) and len(seen) >= 6, seen


# every other command line that takes a case (ADR-0086): one shared helper, an old name refused with the hint
_D = "sha256:" + "a" * 64
REFUSED_CLIS: list[list[str]] = [
    ["abtest", "template", "--case", "anomaly", "--experiment-id", "e1", "--salt", "s1"],
    ["release", "status", "--case", "anomaly"],
    ["bench", "load", "--case", "anomaly"],
    ["feedback", "cohorts", "--case", "anomaly"],
    ["review", "status", "--case", "anomaly"],
    ["review", "estimate", "--case", "anomaly"],
    ["batch", "run", "--case", "anomaly", "--candidate", _D, "--input", "x.parquet"],
    ["report", "cards", "--case", "anomaly", "--candidate", _D],
    ["permit", "settings", "--case", "anomaly"],
    ["drift", "init", "--case", "anomaly"],
    ["ops", "status", "--case", "anomaly"],
    ["temporal", "run", "anomaly"],
    ["tune", "run", "anomaly", "--request", "r1"],
    ["experiment", "run", "anomaly", "--request", "r1"],
]


@pytest.mark.parametrize("argv", REFUSED_CLIS, ids=[" ".join(a[:2]) for a in REFUSED_CLIS])
def test_every_command_line_that_takes_a_case_refuses_the_old_name_with_the_hint(argv: list[str]) -> None:
    from typer.testing import CliRunner

    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 64, (argv, result.exit_code, result.output[-300:])
    assert "'anomaly_demo'" in result.stderr and "old name" in result.stderr
    assert result.stdout == ""  # nothing was done, nothing printed


def test_the_helper_takes_the_new_names_and_all_only_where_it_is_allowed() -> None:
    from mlops_factory.cli.case_args import case_callback, case_type, parse_case

    assert case_callback()(None) is None  # (an optional option that was not given)
    for new in NEW:
        assert case_callback()(new) == new and case_type()(new) == new
    assert case_callback(allow_all=True)("all") == "all" and parse_case("all", allow_all=True) == "all"
    with pytest.raises(typer.Exit):
        case_callback()("all")
    # a command that also takes the case of a test or a plugin refuses only the old names of built-in cases
    assert case_callback(lenient=True)("fixture") == "fixture" and parse_case("x", lenient=True) == "x"
    with pytest.raises(typer.Exit):
        case_callback(lenient=True)("anomaly")
    with pytest.raises(typer.Exit):
        case_callback()("fixture")
    with pytest.raises(argparse.ArgumentTypeError):
        case_type()("all")
    with pytest.raises(argparse.ArgumentTypeError, match="'fraud_demo'"):
        case_type()("fraud")


def test_every_case_option_of_the_cli_has_the_check_except_the_two_that_read_history() -> None:
    """A `--case` that reads old records (`experiment search`, `evaluation refreeze`) may take an old name."""
    seen: dict[str, bool] = {}

    def walk(command: Any, path: str) -> None:
        for name, sub in getattr(command, "commands", {}).items():
            walk(sub, f"{path} {name}".strip())
        for param in getattr(command, "params", []):
            if param.name == "case":
                seen[path] = param.callback is not None

    walk(get_command(app), "")
    assert len(seen) >= 45
    assert sorted(path for path, checked in seen.items() if not checked) == [
        "evaluation refreeze",
        "experiment search",
    ]


def test_the_runtime_processes_refuse_an_old_name_with_the_hint(capsys: pytest.CaptureFixture[str]) -> None:
    from mlops_factory.runtime import router, supervisor

    assert router._parser().parse_args(["--case", "vision_demo", "--port", "8000"]).case == "vision_demo"
    assert supervisor._parser().parse_args(["start", "--case", "nlp_demo"]).case == "nlp_demo"
    for parser, argv in (
        (router._parser(), ["--case", "vision", "--port", "8000"]),
        (supervisor._parser(), ["start", "--case", "nlp"]),
        (supervisor._parser(), ["restart", "--case", "nlp"]),
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(argv)
        assert exc.value.code == 2  # (argparse's own usage error)
        err = capsys.readouterr().err
        assert "old name of this case" in err and ("'vision_demo'" in err or "'nlp_demo'" in err)


# ----------------------------------------------------------------------------- the Makefile


def test_makefile_default_case_is_a_new_id_and_reaches_the_commands() -> None:
    text = (ROOT / "Makefile").read_text()
    assert re.search(r"^CASE \?= anomaly_demo$", text, re.M)
    for target in ("fetch", "smoke", "demo"):
        out = subprocess.run(
            ["make", "-n", target], cwd=ROOT, capture_output=True, text=True, timeout=60, check=False
        )
        assert out.returncode == 0, out.stderr
        assert "--case anomaly_demo" in out.stdout, (target, out.stdout)
    chosen = subprocess.run(
        ["make", "-n", "smoke", "CASE=fraud_demo"], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert "--case fraud_demo" in chosen.stdout


# ----------------------------------------------------------------------------- the sample request


def _sample(case: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "user" / "case_sample_request.py"), case],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.mark.parametrize(("old", "new"), PAIRS)
def test_sample_request_takes_the_new_name_and_refuses_the_old_one(old: str, new: str) -> None:
    ok = _sample(new)
    assert ok.returncode == 0, ok.stderr
    body = json.loads(ok.stdout)
    assert list(body) == ["records"] and len(body["records"]) == 1
    # the same input whichever way it is reached: the shape belongs to the case
    refused = _sample(old)
    assert refused.returncode == 64 and refused.stdout == ""
    assert f"'{new}'" in refused.stderr


def test_sample_request_needs_none_of_the_projects_packages() -> None:
    """`python3 -S` has no site-packages (no psutil, no pydantic): the helper reads
    the case ids from `caseids.py` by its path, and says the same things."""
    script = str(ROOT / "scripts" / "user" / "case_sample_request.py")

    def bare(case: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-S", script, case], capture_output=True, text=True, timeout=60, check=False
        )

    ok = bare("nlp_demo")
    assert ok.returncode == 0 and "text" in json.loads(ok.stdout)["records"][0], ok.stderr
    old = bare("nlp")
    assert old.returncode == 64 and "'nlp_demo'" in old.stderr and old.stdout == ""


def test_sample_request_refuses_unknown_names() -> None:
    for bad in ("bogus", "", "anomaly_demo/../x"):
        proc = _sample(bad)
        assert proc.returncode == 64 and proc.stdout == "", bad


# ------------------------------------------------------------------------ the console: one case, two names


def _project(tmp_path: Path) -> FactoryPaths:
    from mlops_factory.testing.kits.feedback import bare_project

    paths = bare_project(tmp_path)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


def _candidate(paths: FactoryPaths, case: str, n: int) -> str:
    import hashlib

    from mlops_factory.canonical import canonical_bytes

    doc: dict[str, Any] = {
        "schema_version": "factory.candidate/v1",
        "case": case,
        "model_id": "iforest",
        "created_at": f"2026-11-{n:02d}T09:00:00Z",
        "run": {"mlflow_model_name": f"{case}-iforest", "mlflow_model_version": n},
    }
    data = canonical_bytes(doc)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    target = paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return digest


def test_the_two_names_of_a_case_are_one_word_for_the_console() -> None:
    for old, new in PAIRS:
        assert vocab.case_word(old) == new and vocab.case_word(new) == new
        assert vocab.case_names(new) == vocab.case_names(old) == (old, new)
        assert dim_value("case", old) == new and dim_value("case", new) == new
    for other in ("", "Anomaly", "anomaly ", "anomaly_demo/x", "plugin_case", None, 3):
        assert vocab.case_word(other) is None
    assert str(dim_value("case", "plugin_case")).startswith("text-sha256:")  # (never shown as a case)


def test_a_candidate_of_the_old_name_is_listed_under_the_new_case_once(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    old = _candidate(paths, "anomaly", 1)  # frozen before the rename
    new = _candidate(paths, "anomaly_demo", 2)
    other = _candidate(paths, "fraud", 3)
    rm = ReadModels(paths)

    listed = api.candidates(rm, CaseFilterQuery(limit=100))
    by_digest = {i.candidate: i for i in listed.items}
    assert set(by_digest) == {old, new, other}
    assert by_digest[old].case == "anomaly_demo" and by_digest[new].case == "anomaly_demo"
    assert by_digest[other].case == "fraud_demo"
    assert not {i.case for i in listed.items} & set(OLD)  # no old name is shown as a case

    scoped = api.candidates(rm, CaseFilterQuery(project="anomaly_demo", limit=100))
    assert {i.candidate for i in scoped.items} == {old, new}  # the filter by the new name finds both

    cases = api.cases(rm)
    names = [c.case for c in cases.items]
    assert names == list(NEW) and len(set(names)) == 6  # one entry per case, never a second for the old name
    anomaly = next(c for c in cases.items if c.case == "anomaly_demo")
    assert anomaly.candidate_count.value == 2  # the old and the new one, counted once each


def test_jobs_of_the_old_name_are_one_case_in_the_list_and_the_filter(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    with Ledger(paths.control_db) as led:
        led.submit_job("train", "k-old", {"i": 1}, actor="t", case_id="fraud")  # written before the rename
        led.submit_job("train", "k-new", {"i": 2}, actor="t", case_id="fraud_demo")
        led.submit_job("train", "k-vision", {"i": 3}, actor="t", case_id="vision_demo")
    rm = ReadModels(paths)

    every = api.jobs(rm, JobQuery(limit=100))
    assert every.items is not None and len(every.items) == 3
    shown = sorted(r.dimensions["case"] or "" for r in every.items)
    assert shown == ["fraud_demo", "fraud_demo", "vision_demo"]  # the old name is shown as the new one

    fraud = api.jobs(rm, JobQuery(case="fraud_demo", limit=100))
    assert fraud.total.value == 2 and fraud.items is not None
    assert {r.dimensions["case"] for r in fraud.items} == {"fraud_demo"}
    assert api.jobs(rm, JobQuery(case="vision_demo", limit=100)).total.value == 1


def test_workflows_of_the_old_name_are_listed_under_the_new_case(tmp_path: Path) -> None:
    from mlops_factory.console.readmodels import pipelines

    paths = _project(tmp_path)
    old_id = "pipeline-anomaly-0000000001-0000000001-000000001"
    new_id = "pipeline-anomaly_demo-0000000002-0000000002-000000002"
    other = "pipeline-fraud_demo-0000000003-0000000003-000000003"
    with Ledger(paths.control_db) as led:
        led.record("pipeline_workflow", old_id, "workflow_started", "t", run_id="r1", case="anomaly")
        led.record("pipeline_workflow", new_id, "workflow_started", "t", run_id="r2", case="anomaly_demo")
        led.record("pipeline_workflow", other, "workflow_started", "t", run_id="r3", case="fraud_demo")
    rm = ReadModels(paths)

    everything = pipelines.pipelines(rm, PipelineQuery(limit=100))
    assert everything.items is not None
    cases = {w.workflow_id: w.case for w in everything.items}
    assert cases == {old_id: "anomaly_demo", new_id: "anomaly_demo", other: "fraud_demo"}

    mine = pipelines.pipelines(rm, PipelineQuery(project="anomaly_demo", limit=100))
    assert mine.items is not None and {w.workflow_id for w in mine.items} == {old_id, new_id}
    assert {w.case for w in mine.items} == {"anomaly_demo"}
    # a LIKE wildcard is not a name: `_` of the new name matches itself only
    ledger_like = pipelines._like("anomaly_demo")
    assert ledger_like == "anomaly\\_demo"
    assert pipelines.WORKFLOW_RX.fullmatch(old_id) and pipelines.WORKFLOW_RX.fullmatch(new_id)
    assert not pipelines.WORKFLOW_RX.fullmatch("pipeline-anomalyXdemo-0000000002-0000000002-000000002")


def test_mlflow_experiments_and_registry_models_of_the_old_name_belong_to_the_same_case() -> None:
    from mlops_factory.console.readmodels import tracking_vocab as tv

    for old, new in PAIRS:
        assert tv.shown_experiment(old) == (old, "case", new, None)  # (the store's own name, the one case)
        assert tv.shown_experiment(new) == (new, "case", new, None)
    models = {
        "anomaly-iforest": "anomaly_demo",
        "anomaly_demo-iforest": "anomaly_demo",
        "fraud-xgboost": "fraud_demo",
    }
    for name, case in models.items():
        assert tv.shown_model(name) == (name, case), name
    assert tv.shown_model("anomaly_demo-nothing")[1] is None  # (not a model of the case: a marker)
    assert tv.shown_experiment("plugin_case")[1] == "other"


def test_cards_written_before_the_rename_are_the_cards_of_the_same_case(tmp_path: Path) -> None:
    from mlops_factory.console.readmodels import data_reports as dr
    from mlops_factory.console.readmodels.models import ScopeOnlyQuery

    paths = _project(tmp_path)
    digest = "sha256:" + "ab" * 32
    table = f"| item | value |\n|---|---|\n| candidate | `{digest}` |\n"
    body = f"# Model Card: anomaly / `iforest`\n\n## Identity\n\n{table}"
    for rel in (
        "docs/dev/report/cards/anomaly/model-card.md",  # the directory of the old name
        "docs/user/cards/data/anomaly.md",  # the file of the old name
        "docs/dev/report/cards/fraud_demo/model-card.md",  # a case already under its new name
    ):
        target = paths.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    answer = dr.cards(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")

    slots = answer["slots"]
    assert not {s["case"] for s in slots} & set(OLD)  # (the old name is never a case of its own)
    assert (
        len([s for s in slots if s["case"] == "anomaly_demo"]) == 3
    )  # data split, data report, model card: once
    model = next(s for s in slots if s["case"] == "anomaly_demo" and s["card_kind"] == "model_card")
    assert (
        model["card_state"] == "present"
        and model["card_path"] == "docs/dev/report/cards/anomaly/model-card.md"
    )
    split = next(s for s in slots if s["case"] == "anomaly_demo" and s["place"] == "split_card")
    assert split["card_state"] == "present" and split["card_path"] == "docs/user/cards/data/anomaly.md"
    fresh = next(s for s in slots if s["case"] == "fraud_demo" and s["card_kind"] == "model_card")
    assert (
        fresh["card_state"] == "present"
        and fresh["card_path"] == "docs/dev/report/cards/fraud_demo/model-card.md"
    )
    other = next(s for s in slots if s["case"] == "vision_demo" and s["card_kind"] == "model_card")
    assert other["card_state"] != "present"  # no directory of either name: a card that is not there


def test_the_overview_counts_the_requests_of_both_names_as_one_row(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    with Ledger(paths.control_db) as led:
        led.create_request("req-old-1", "anomaly", actor="t")  # written before the rename
        led.create_request("req-new-1", "anomaly_demo", actor="t")
        led.create_request("req-fraud", "fraud_demo", actor="t")
    answer = api.overview(ReadModels(paths))
    rows = {(r.dimensions["case"], r.dimensions["state"]): r for r in answer.requests}
    assert set(rows) == {
        ("anomaly_demo", "Contracted"),
        ("fraud_demo", "Contracted"),
    }  # (no row of "anomaly")
    anomaly = rows[("anomaly_demo", "Contracted")].values[0]
    assert (anomaly.state, anomaly.value) == ("measured", 2)  # the old and the new one, once each
    assert rows[("fraud_demo", "Contracted")].values[0].value == 1


def test_cards_of_both_directories_are_merged_and_none_is_hidden(tmp_path: Path) -> None:
    from mlops_factory.console.readmodels import data_reports as dr
    from mlops_factory.console.readmodels.models import ScopeOnlyQuery

    paths = _project(tmp_path)
    digest = "sha256:" + "cd" * 32
    table = f"| item | value |\n|---|---|\n| candidate | `{digest}` |\n"
    card = f"# Model Card: anomaly_demo / `iforest`\n\n## Identity\n\n{table}"
    local = paths.reports / "model-cards"
    for rel in (
        "anomaly/iforest-0123456789abcdef.md",  # the old name's directory: two cards
        "anomaly/robust-distance-0123456789abcdef.md",
        "anomaly_demo/iforest-fedcba9876543210.md",  # the new name's directory: one card
        "anomaly/small-cnn-1111111111111111.md",  # the same name in both: counted once
        "anomaly_demo/small-cnn-1111111111111111.md",
    ):
        (local / rel).parent.mkdir(parents=True, exist_ok=True)
        (local / rel).write_text(card, encoding="utf-8")
    # report cards: one file under each name's directory (neither directory has both)
    (paths.root / "docs/dev/report/cards/anomaly").mkdir(parents=True)
    (paths.root / "docs/dev/report/cards/anomaly/data-card.md").write_text("# Data card\n", encoding="utf-8")
    (paths.root / "docs/dev/report/cards/anomaly_demo").mkdir(parents=True)
    (paths.root / "docs/dev/report/cards/anomaly_demo/model-card.md").write_text(card, encoding="utf-8")
    # the data card of the split: only the old name's file
    (paths.root / "docs/user/cards/data").mkdir(parents=True)
    (paths.root / "docs/user/cards/data/anomaly.md").write_text("# Data card: anomaly\n", encoding="utf-8")

    answer = dr.cards(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")
    [store] = [s for s in answer["local_stores"] if s["case"] == "anomaly_demo"]
    assert (store["store"], store["card_count"]) == ("present", 4)  # 2 + 1 + the one in both, once
    shown = {c["card_path"] for c in answer["local_cards"] if c["case"] == "anomaly_demo"}
    assert shown == {
        ".factory/reports/model-cards/anomaly/iforest-0123456789abcdef.md",
        ".factory/reports/model-cards/anomaly/robust-distance-0123456789abcdef.md",
        ".factory/reports/model-cards/anomaly_demo/iforest-fedcba9876543210.md",
        ".factory/reports/model-cards/anomaly_demo/small-cnn-1111111111111111.md",  # (the new name's)
    }
    slots = {(s["card_kind"], s["place"]): s for s in answer["slots"] if s["case"] == "anomaly_demo"}
    assert slots[("data_card", "report_card")]["card_state"] == "present"
    assert slots[("data_card", "report_card")]["card_path"] == "docs/dev/report/cards/anomaly/data-card.md"
    assert (
        slots[("model_card", "report_card")]["card_path"]
        == "docs/dev/report/cards/anomaly_demo/model-card.md"
    )
    assert slots[("model_card", "report_card")]["card_state"] == "present"
    assert slots[("data_card", "split_card")]["card_path"] == "docs/user/cards/data/anomaly.md"
    # a directory of either name that cannot be read is said, not left out
    (local / "anomaly").chmod(0)
    try:
        refused = dr.cards(ReadModels(paths), ScopeOnlyQuery()).model_dump(mode="json")
    finally:
        (local / "anomaly").chmod(0o700)
    [broken] = [s for s in refused["local_stores"] if s["case"] == "anomaly_demo"]
    assert broken["store"] != "present" and broken["card_count"] is None


def test_jobs_with_no_candidate_of_the_old_name_are_counted_under_the_case(tmp_path: Path) -> None:
    import sqlite3

    from mlops_factory.console.readmodels import asyncjobs
    from mlops_factory.serving.jobs import JobLimits, JobStore

    paths = _project(tmp_path)
    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    made = store.create(owner="alice", case="anomaly_demo", records=[{"n": 1}], client_key="v17-old")
    db = paths.factory / "inference-jobs" / "jobs.sqlite"
    conn = sqlite3.connect(db)
    try:  # the job was written before the rename: it holds the old name, and no candidate yet
        conn.execute("UPDATE inference_jobs SET case_id = 'anomaly' WHERE job_id = ?", (made.record.job_id,))
        conn.commit()
    finally:
        conn.close()
    from mlops_factory.console.readmodels.wf_models import AsyncJobQuery

    rm = ReadModels(paths)
    answer = asyncjobs.async_jobs(rm, AsyncJobQuery(project="anomaly_demo", model="iforest"))
    assert answer.items is not None and [i.case for i in answer.items] == ["anomaly_demo"]
    assert answer.scope.unfiltered_sections == ["model"]  # the job has no candidate: no model to name
    other = asyncjobs.async_jobs(rm, AsyncJobQuery(project="fraud_demo", model="xgboost"))
    assert other.items == [] and other.scope.unfiltered_sections == []


def test_running_stage_jobs_of_the_old_name_are_found_for_the_case(tmp_path: Path) -> None:
    import sqlite3

    from mlops_factory.console.readmodels import activity_now

    paths = _project(tmp_path)
    with Ledger(paths.control_db) as led:
        for key, case in (("k-old", "anomaly"), ("k-new", "anomaly_demo"), ("k-other", "fraud_demo")):
            job, _ = led.submit_job("pipeline.stage", key, {"i": 1}, actor="t", case_id=case)
            job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
            led.transition(job.job_id, "running", expected_version=job.version, actor="t")
    conn = sqlite3.connect(f"file:{paths.control_db}?mode=ro", uri=True)
    try:
        rows = activity_now._Rows()
        found = activity_now._orphans(conn, "anomaly_demo", rows)
        assert len(found) == 2 and {c.case for c in found} == {"anomaly_demo"}
        assert len(activity_now._orphans(conn, "fraud_demo", activity_now._Rows())) == 1
    finally:
        conn.close()


def test_the_case_filter_selects_both_names_and_nothing_else() -> None:
    where, args = sql_where(Selector("nlp_demo"), "case_id", None)
    assert where == ["case_id IN (?,?)"] and args == ["nlp", "nlp_demo"]
    assert sql_where(Selector(None), "case_id", None) == ([], [])


# ----------------------------------------------------------------------------- the console: strict names


def test_strict_names_accept_a_case_id_and_nothing_wider() -> None:
    ok = ("anomaly_demo-iforest", "fraud_demo-reg", "iforest", "vision_demo-small-cnn", "anomaly-iforest")
    for name in ok:
        assert vocab.is_name(name), name
    model_name = TypeAdapter(ModelName)  # the response type takes the same names
    for name in ok:
        assert model_name.validate_python(name) == name
    for bad in (
        "anomaly_demo.iforest",
        "anomaly_demo/iforest",
        "anomaly_demo iforest",
        "anomaly_demo_x",
        "anomaly_dem",
        "anomaly_",
        "my_model",
        "Anomaly_demo-x",
        "anomaly_demo--x",
        "a_demo-b",
        "x" * 65,
    ):
        assert not vocab.is_name(bad), bad
    assert value_text("registry_model", "fraud_demo-reg") == "fraud_demo-reg"
    assert value_text("registry_model", "fraud-reg") == "fraud-reg"  # a name written before the rename
    assert value_text("registry_model", "my_model").startswith("text-sha256:")
    for bad in ("anomaly_demo.iforest", "my_model", "anomaly_demo iforest"):
        with pytest.raises(ValidationError):
            model_name.validate_python(bad)


def test_request_and_loop_ids_with_a_case_id_are_accepted_by_the_response_types() -> None:
    from mlops_factory.console.readmodels.detail_models import LoopId, RequestId

    request, loop = TypeAdapter(RequestId), TypeAdapter(LoopId)
    assert request.validate_python("req-anomaly_demo-1") == "req-anomaly_demo-1"
    assert loop.validate_python("exploop-req-anomaly_demo-1-3") == "exploop-req-anomaly_demo-1-3"
    for bad in ("req_anomaly", "req-anomaly_demo.1", "req-anomaly_demo/1", "req anomaly_demo"):
        with pytest.raises(ValidationError):
            request.validate_python(bad)
    for bad in ("exploop-req_x-1", "exploop-req-anomaly_demo-1/2", "exploop-req-anomaly_demo-"):
        with pytest.raises(ValidationError):
            loop.validate_python(bad)
