"""A10-S1 (M22, ADR-0088 stages 5 to 7): a decided tabular option is scaffolded, evaluated by the quick
pipeline and reported, and none of it touches acceptance, a permit or a deployment.

A10-S1  `factory discover scaffold|evaluate|report` run on a small synthetic table in a real temporary project
        (real approval audit, real decision by a registered human actor with an operator token, real quick
        run with a real MLflow store, no network):

        - `scaffold` refuses without a decision, with a stale decision (the options or the profile changed
          after it), and for an option that is not an ML option or does not fit the template (do-nothing,
          non-ML, collect-data, search idea, recommendation); it refuses a table that is not the profiled
          one, a column that is not in the table, a target the profile calls an identifier, a task the
          target cannot have; it writes `project.json` with the digests of the goal, profile, options and
          decision;
        - `evaluate` runs the quick pipeline, the quick run exists under `.factory/quick/<run id>/`, and
          `project.json` points at it; one succeeded evaluation per project; no job row, no budget
          reservation, nothing about a holdout, acceptance, a permit, serving or the Registry;
        - `report` states the dev values (the search value as optimistic), the limits, the chain of
          assumptions from the option up to the KPI with every link unverified, the plan for what must be
          checked online and the decision that stays with a person; the numbers are quick's own; the
          sentences the tool wrote pass the wording rules and use no pass, deploy or cause word;
        - a canary in a data column, a column name, the path of the data and a word of the goal appear in no
          standard output or error line; the canary in a cell and the column names in no report, event or
          discovery file but `project.json` (which holds the column names by design).

The pytest process never imports xgboost or lightgbm (`FACTORY_QUICK_DISABLE_BOOSTERS=1`; the booster run
belongs to a child process in the quick tests). No network is used.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.contracts.base import Role
from mlops_factory.control.ledger import Ledger
from mlops_factory.discovery import gate
from mlops_factory.discovery.cli import discover_app
from mlops_factory.discovery.wording import assertive_rule
from mlops_factory.loops.refusals import ENV_REFUSALS
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline

REPO = Path(__file__).resolve().parents[2]
ROOT_ENV = "FACTORY_PROJECT_ROOT"
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"
CELL_CANARY = "ZQXCELL"  # a value in a data column
COLUMN_CANARY = "ZQXCOL"  # in the name of a column
PATH_CANARY = "ZQXPATH"  # in the name of the data file
KPI_CANARY = "ZQXKPI"  # a word of the goal
TARGET = f"outcome_{COLUMN_CANARY}"
N_ROWS = 160

app = typer.Typer()
app.add_typer(discover_app, name="discover")


class Result:
    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.out, self.err = code, out, err

    @property
    def json(self) -> dict[str, Any]:
        lines = self.out.splitlines()
        assert len(lines) == 1, self.out  # ONE line on stdout
        payload = json.loads(lines[0])
        assert isinstance(payload, dict)
        assert lines[0] == json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return payload


@pytest.fixture(autouse=True)
def _a_persons_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """No agent session marker and no token, whatever shell runs the tests (this one may be Claude Code)."""
    for var, _ in ENV_REFUSALS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv(TOKEN_ENV, raising=False)


SEEN: list[Result] = []  # every command result of the module: what was printed


def invoke(root: Path, *args: str, token: str | None = None) -> Result:
    variables: dict[str, str | None] = {
        "FACTORY_NO_NETWORK": "1",
        "FACTORY_QUICK_DISABLE_BOOSTERS": "1",
        ROOT_ENV: str(root),
        TOKEN_ENV: token,
    }
    run = CliRunner().invoke(app, ["discover", *args], env=variables, catch_exceptions=False)
    result = Result(run.exit_code, run.stdout, run.stderr)
    SEEN.append(result)
    return result


def table() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    age = rng.integers(18, 70, size=N_ROWS)
    spend = rng.normal(100, 30, size=N_ROWS).round(2)
    visits = rng.integers(0, 7, size=N_ROWS)
    segment = rng.choice([f"{CELL_CANARY}-a", f"{CELL_CANARY}-b", f"{CELL_CANARY}-c"], size=N_ROWS)
    signal = (spend - 100) / 30 + 0.4 * (visits - 3) + rng.normal(0, 0.7, size=N_ROWS)
    return pd.DataFrame(
        {
            "row_id": np.arange(N_ROWS),
            "week": np.arange(N_ROWS) // 8,
            "age": age,
            "spend": spend,
            "visits": visits,
            "segment": segment,
            "store": np.arange(N_ROWS) % 25,  # 25 groups: enough for a group split
            TARGET: (signal > 0).astype(int),
        }
    )


def option(kind: str, n: int) -> dict[str, Any]:
    return {
        "kind": kind,
        "title": f"Option {kind} {n}",
        "lever": f"Action {n} {kind}",
        "assumption_chain": [
            {"claim": f"Customers who get action {n} read it", "status": "unverified"},
            {"claim": f"Reading it may change what customers do, option {n}", "status": "unverified"},
        ],
        "offline_proxy": {"metric": "AUC on a held-out month", "bar": "0.05 over the baseline"},
        "data_sufficiency": {"level": "partial", "note": "one year of orders"},
        "risk": "The proxy may not move the KPI",
        "cost": "two engineer-days",
        "falsification": "No difference to a comparison group after four weeks",
        "online_only": "Whether customers come back within thirty days",
    }


# the position of each kind in the file is its option number
OPTIONS_A = [
    option("do_nothing", 1),
    option("non_ml", 2),
    option("ml_tabular", 3),
    option("ml_recommendation", 4),
    option("ml_search", 5),
]
OPTIONS_B = [option("do_nothing", 1), option("collect_data_first", 2), option("ml_tabular", 3)]


class World:
    """A temporary project with a discovery that has a goal, a profile and options, and a human actor."""

    def __init__(self, root: Path, options: list[dict[str, Any]]) -> None:
        self.root = root
        self.paths = FactoryPaths(root).ensure()
        self.person = register_actor(self.paths, "alice", Role.business_owner)
        self.csv = root / f"table_{PATH_CANARY}.csv"
        table().to_csv(self.csv, index=False)
        r = invoke(
            root,
            "init",
            "--kpi-name",
            f"repeat rate {KPI_CANARY}",
            "--direction",
            "increase",
            "--lever",
            "reminder mail",
        )
        assert r.code == 0, r.err
        self.id: str = r.json["discovery_id"]
        assert invoke(root, "profile", "--id", self.id, "--data", str(self.csv)).code == 0
        self.propose(options)

    @property
    def directory(self) -> Path:
        return self.root / ".factory" / "discovery" / self.id

    def propose(self, options: list[dict[str, Any]]) -> Result:
        path = self.root / "in.json"
        path.write_text(json.dumps({"options": options}), encoding="utf-8")
        r = invoke(self.root, "propose", "--id", self.id, "--file", str(path))
        assert r.code == 0, r.err
        return r

    def decide(self, number: int) -> Result:
        digest = json.loads((self.directory / "options.json").read_text(encoding="utf-8"))["digest"]
        r = invoke(
            self.root,
            "decide",
            "--id",
            self.id,
            "--option",
            str(number),
            "--options-digest",
            digest,
            token=self.person,
        )
        assert r.code == 0, r.err
        return r

    def scaffold(self, *extra: str, target: str | None = TARGET, data: Path | None = None) -> Result:
        args = ["scaffold", "--id", self.id, "--data", str(data or self.csv)]
        if target is not None:
            args += ["--target", target]
        return invoke(self.root, *args, *extra)

    def events(self) -> list[dict[str, Any]]:
        with Ledger(self.paths.control_db) as led:
            return [e for e in led.events(self.id) if e["entity"] == "discovery"]

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.events()]

    def project(self) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
        return loaded

    def counts(self) -> dict[str, int]:
        tables = ("jobs", "trials", "requests", "reservations", "reservation_scopes", "charges", "outbox")
        with Ledger(self.paths.control_db) as led:
            return {t: int(led.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def world_with(tmp_path: Path, options: list[dict[str, Any]], decided: int | None) -> World:
    root = tmp_path / "proj"
    (root / "contracts" / "policy").mkdir(parents=True)
    (root / "tasks").mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    shutil.copy(REPO / "contracts/policy/operations.yaml", root / "contracts/policy/operations.yaml")
    w = World(root, options)
    if decided is not None:
        w.decide(decided)
    return w


def assert_clean(*results: Result, root: Path | None = None) -> None:
    """What a command printed names no column, cell, path or goal word of the table."""
    for r in results:
        text = r.out + r.err
        assert len(r.out.splitlines()) == 1 and len(r.err.splitlines()) <= 1, text
        for secret in (CELL_CANARY, COLUMN_CANARY, PATH_CANARY, KPI_CANARY, "no_such_column"):
            assert secret not in text, secret
        if root is not None:
            assert str(root) not in text


def refused(r: Result, reason: str, code: int = 1) -> None:
    assert r.code == code, (r.code, r.out, r.err)
    assert r.json["reason"] == reason and r.json["exit_code"] == code
    assert r.err == f"discover: {reason}\n"  # ONE short line on stderr


# ============================================================================== the gate and the options


def test_scaffold_needs_the_decision_of_a_person(tmp_path: Path) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=None)
    refused(w.scaffold(), "decision_missing")
    assert not (w.directory / "project.json").exists()
    assert "scaffolded" not in w.kinds()
    for command in ("evaluate", "report"):
        refused(invoke(w.root, command, "--id", w.id), "decision_missing")


def test_scaffold_refuses_a_decision_made_on_other_options_or_another_profile(tmp_path: Path) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    changed = [dict(o) for o in OPTIONS_A]
    changed[2] = {**changed[2], "title": "Option ml_tabular 3, reworded"}
    w.propose(changed)  # new options.json: the decision was about the old digest
    refused(w.scaffold(), "decision_stale")
    assert not (w.directory / "project.json").exists()

    other = world_with(tmp_path / "other", OPTIONS_A, decided=3)
    assert invoke(other.root, "profile", "--id", other.id, "--data", str(other.csv)).code == 0
    refused(other.scaffold(), "digest_changed")  # the options were made on the previous profile
    assert not (other.directory / "project.json").exists()


@pytest.mark.parametrize(
    ("options", "number", "reason"),
    [
        (OPTIONS_A, 1, "option_not_ml"),  # do nothing
        (OPTIONS_A, 2, "option_not_ml"),  # a non-ML action
        (OPTIONS_B, 2, "option_not_ml"),  # collect data first
        (OPTIONS_A, 5, "option_not_supported"),  # a search idea
        (OPTIONS_A, 4, "template_mismatch"),  # a recommendation does not fit the tabular template
    ],
)
def test_scaffold_refuses_an_option_that_is_not_a_tabular_ml_option(
    tmp_path: Path, options: list[dict[str, Any]], number: int, reason: str
) -> None:
    w = world_with(tmp_path, options, decided=number)
    refused(w.scaffold(), reason)
    assert not (w.directory / "project.json").exists()
    assert "scaffolded" not in w.kinds()
    assert w.counts() == dict.fromkeys(w.counts(), 0)


def test_scaffold_refuses_a_hand_written_decision(tmp_path: Path) -> None:
    """A `decision.json` that no `decide` of a person made has no authorization in the approval audit."""
    w = world_with(tmp_path, OPTIONS_A, decided=2)  # the person chose a non-ML option
    forged = json.loads((w.directory / "decision.json").read_text(encoding="utf-8"))
    forged["option"] = {"id": "opt-3", "index": 3, "kind": "ml_tabular"}
    body = {k: v for k, v in forged.items() if k != "digest"}
    from mlops_factory.canonical import digest_json

    (w.directory / "decision.json").write_text(
        json.dumps({**body, "digest": digest_json(body)}), encoding="utf-8"
    )
    refused(w.scaffold(), "decision_invalid")
    assert not (w.directory / "project.json").exists()


# ============================================================================== the table and the columns


def test_scaffold_checks_the_table_and_the_columns_against_the_profile(tmp_path: Path) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    other = tmp_path / "another.csv"
    table().head(120).to_csv(other, index=False)
    attempts = [
        (w.scaffold(data=other), "data_not_profiled", 1),
        (w.scaffold(target="no_such_column"), "column_not_found", 64),
        (w.scaffold("--exclude", "no_such_column"), "column_not_found", 64),
        (w.scaffold(target="row_id"), "column_unsuitable", 1),  # an identifier
        (w.scaffold("--task", "regression", target="segment"), "column_unsuitable", 1),
        (w.scaffold("--task", "multiclass"), "column_unsuitable", 1),  # two values: not multiclass
        (w.scaffold("--task", "ranking"), "invalid_argument", 64),
        (w.scaffold("--template", "ranking"), "invalid_argument", 64),
        (w.scaffold("--metric", "mae", "--task", "binary"), "metric_not_allowed", 64),
        # evaluate would always refuse this metric: the profile says the target is a two-class column
        (w.scaffold("--metric", "mae"), "metric_not_allowed", 64),
        # three groups cannot be split 70/15/15: evaluate would always refuse (group_split_unbalanced)
        (w.scaffold("--group-column", "segment"), "column_unsuitable", 1),
        (w.scaffold("--time-column", "week", "--group-column", "store"), "time_group_conflict", 64),
        (w.scaffold("--time-column", "segment"), "column_unsuitable", 1),
        (w.scaffold(target=None), "invalid_argument", 64),
    ]
    for r, reason, code in attempts:
        refused(r, reason, code)
    # no refusal wrote a file or an event, and none names a column or the data
    assert not (w.directory / "project.json").exists()
    assert "scaffolded" not in w.kinds()
    assert_clean(*[r for r, _, _ in attempts])


# ============================================================================== the whole path


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """init -> profile -> propose -> decide (a person) -> scaffold -> evaluate -> report, once."""
    with pytest.MonkeyPatch.context() as mp:
        for var, _ in ENV_REFUSALS:
            mp.delenv(var, raising=False)
        mp.delenv(TOKEN_ENV, raising=False)
        start = len(SEEN)
        w = world_with(tmp_path_factory.mktemp("a10"), OPTIONS_A, decided=3)
        scaffold = w.scaffold("--exclude", "row_id", "--task", "binary")
        events_after_scaffold = w.kinds()
        before = w.counts()
        evaluate = invoke(w.root, "evaluate", "--id", w.id, "--trials", "4", "--minutes", "2", "--seed", "5")
        again = invoke(w.root, "evaluate", "--id", w.id, "--trials", "4", "--minutes", "2")
        rescaffold = w.scaffold("--exclude", "row_id")
        report = invoke(w.root, "report", "--id", w.id)
        return {
            "world": w,
            "scaffold": scaffold,
            "evaluate": evaluate,
            "again": again,
            "rescaffold": rescaffold,
            "report": report,
            "events_after_scaffold": events_after_scaffold,
            "counts_before": before,
            "printed": SEEN[start:],
        }


def test_scaffold_writes_the_project_of_the_decided_option(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    r: Result = flow["scaffold"]
    assert r.code == 0 and r.err == "", r.err
    out = r.json
    assert out["template"] == "tabular" and out["option_id"] == "opt-3" and out["option_kind"] == "ml_tabular"
    assert out["project"] == f".factory/discovery/{w.id}/project.json"
    project = w.project()
    docs, decision = gate.require_decision_for(w.paths, w.id)
    assert project["decision_digest"] == decision.digest == out["decision_digest"]
    assert project["goal_digest"] == docs.goal.digest
    assert project["profile_digest"] == docs.profile_digest
    assert project["options_digest"] == docs.options.digest
    assert project["design_digest"] == out["design_digest"]  # the digest of the file moves with `evaluate`
    assert project["template"] == "tabular" and project["task"] == "binary"
    assert project["columns"]["target"] == TARGET and project["columns"]["exclude"] == ["row_id"]
    assert project["split"]["planned_strategy"] == "stratified" and project["baseline"]["source"] == "quick"
    assert project["metric"]["name"] == "average_precision"
    assert project["untrusted_data"] is True
    assert project["data"]["sha256"].startswith("sha256:")
    assert (w.directory / "project.json").stat().st_mode & 0o077 == 0  # private
    assert flow["events_after_scaffold"][-1] == "scaffolded"


def test_a_stale_project_is_refused_by_the_later_stages(tmp_path: Path) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold().code == 0
    changed = [dict(o) for o in OPTIONS_A]
    changed[0] = {**changed[0], "title": "Option do_nothing 1, reworded"}
    w.propose(changed)
    refused(invoke(w.root, "evaluate", "--id", w.id), "decision_stale")
    refused(invoke(w.root, "report", "--id", w.id), "decision_stale")
    # a project without a succeeded evaluation has no report either
    w2 = world_with(tmp_path / "second", OPTIONS_A, decided=3)
    refused(invoke(w2.root, "evaluate", "--id", w2.id), "project_missing")
    assert w2.scaffold().code == 0
    refused(invoke(w2.root, "report", "--id", w2.id), "not_evaluated")
    # the table changed after the scaffold
    table().head(1).to_csv(w2.csv, mode="a", header=False, index=False)
    r = invoke(w2.root, "evaluate", "--id", w2.id)
    refused(r, "data_changed")
    assert_clean(r, root=w2.root)
    assert w2.project()["evaluations"] == []


def test_scaffold_keeps_a_time_or_group_column_and_the_exclusions(tmp_path: Path) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    r = w.scaffold(
        "--time-column", "week", "--exclude", "row_id", "--exclude", "segment", "--metric", "roc_auc"
    )
    assert r.code == 0, r.err
    project = w.project()
    assert project["columns"]["time"] == "week" and project["columns"]["exclude"] == ["row_id", "segment"]
    assert project["split"]["planned_strategy"] == "time" and project["metric"]["name"] == "roc_auc"
    assert project["task"] == "auto" and project["evaluations"] == []
    # a second scaffold replaces a project that has no evaluation
    again = w.scaffold("--group-column", "store")
    assert again.code == 0 and w.project()["split"]["planned_strategy"] == "group"
    assert w.kinds().count("scaffolded") == 2


def test_evaluate_runs_the_quick_pipeline_and_the_project_points_at_the_run(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    r: Result = flow["evaluate"]
    assert r.code == 0 and r.err == "", (r.out, r.err)
    out = r.json
    run_id = out["quick_run_id"]
    assert out["state"] == "succeeded" and out["quick_run"] == f".factory/quick/{run_id}"
    quick_dir = w.root / ".factory" / "quick" / run_id
    assert quick_dir.is_dir() and (quick_dir / "manifest.json").is_file()
    shown = pipeline.show_run(w.paths, run_id)  # quick's own view of its run
    assert shown["state"] == "succeeded" and shown["task"] == "binary"
    assert out["test_value"] == shown["test_value"] and out["primary_metric"] == shown["primary_metric"]
    project = w.project()
    assert [e["run_id"] for e in project["evaluations"]] == [run_id]
    entry = project["evaluations"][0]
    assert entry["state"] == "succeeded" and entry["location"] == out["quick_run"]
    assert entry["settings"] == {"trials": 4, "minutes": 2, "seed": 5, "profile": "lite"}
    assert entry["report"] == shown["report"] and (w.root / entry["report"]).is_file()
    assert project["design_digest"] == flow["scaffold"].json["design_digest"]  # the design did not move
    assert project["digest"] == out["project_digest"] != flow["scaffold"].json["project_digest"]
    events = [e for e in w.events() if e["kind"] == "evaluated"]
    assert len(events) == 1 and events[0]["detail"]["quick_run_id"] == run_id
    assert events[0]["detail"]["quick_state"] == "succeeded"


def test_evaluation_connects_to_no_acceptance_permit_or_deployment(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    assert w.counts() == dict.fromkeys(w.counts(), 0)  # no job row, no budget reservation, no charge
    assert flow["counts_before"] == w.counts()
    names = [p.relative_to(w.root).as_posix().lower() for p in (w.root / ".factory").rglob("*")]
    for word in ("holdout", "acceptance", "permit", "registry", "deploy", "candidate"):
        assert not [n for n in names if word in n], word
    with Ledger(w.paths.control_db) as led:
        entities = {row[0] for row in led.conn.execute("SELECT DISTINCT entity FROM events").fetchall()}
    assert entities <= {"discovery", "quick_run", "exclusive"}  # the training lease of quick, as `quick run`


def test_one_succeeded_evaluation_per_project(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    refused(flow["again"], "already_evaluated")
    refused(flow["rescaffold"], "project_evaluated")
    assert len(w.project()["evaluations"]) == 1
    assert len([p for p in (w.root / ".factory" / "quick").iterdir() if p.is_dir()]) == 1


def test_the_report_states_values_limits_the_unverified_chain_and_the_online_plan(
    flow: dict[str, Any],
) -> None:
    w: World = flow["world"]
    r: Result = flow["report"]
    assert r.code == 0 and r.err == "", (r.out, r.err)
    out = r.json
    assert out["report"] == f".factory/discovery/{w.id}/report.json" and out["dev_values_optimistic"] is True
    report = json.loads((w.directory / "report.json").read_text(encoding="utf-8"))
    md = (w.directory / "report.md").read_text(encoding="utf-8")
    assert report["digest"] == out["report_digest"] and out["report_digest"] in md
    run_id = flow["evaluate"].json["quick_run_id"]
    shown = pipeline.show_run(w.paths, run_id)
    ev = report["evaluation"]
    # the numbers are quick's own
    assert ev["quick_run_id"] == run_id and ev["test"]["value"] == pytest.approx(
        shown["test_value"], abs=1e-4
    )
    assert ev["baselines"]["dummy"] == pytest.approx(shown["dummy_value"], abs=1e-4)
    assert ev["baselines"]["linear"] == pytest.approx(shown["linear_value"], abs=1e-4)
    assert ev["verdict_vs_dummy"] == shown["verdict_vs_dummy"] and ev["task"] == "binary"
    assert ev["search"]["optimistic"] is True and ev["task_as_planned"] is True
    assert ev["small_test_split"] is True  # 160 rows: a test split of about 24
    search_lines = [x for x in md.splitlines() if x.startswith("- Value of the search")]
    assert len(search_lines) == 1 and "(optimistic)" in search_lines[0]
    assert f"{ev['search']['valid_value']:.4f}" in search_lines[0] and "Dev values" in md
    # limits
    limits = " ".join(report["limits"])
    assert "not connected to acceptance" in limits and "held-out evaluation" in limits
    assert "optimistic" in limits and "fewer than 200" in limits and "only be learned online" in limits
    # the unverified chain, from the option up to the KPI
    docs, decision = gate.require_decision_for(w.paths, w.id)
    chosen = docs.options.option(decision.option.id)
    assert chosen is not None
    chain = report["unverified_chain"]
    assert [link["claim"] for link in chain["links"]] == [c.claim for c in chosen.assumption_chain]
    assert {link["status"] for link in chain["links"]} == {"unverified"} and len(chain["links"]) == 2
    assert chain["kpi_name"] == f"repeat rate {KPI_CANARY}" and chain["lever"] == chosen.lever
    assert "all unverified" in md and md.count("[unverified]") == 2
    # what must be checked online, and what would show that it does not work
    plan = report["online_plan"]
    assert plan["falsification"] == chosen.falsification and plan["online_only"] == chosen.online_only
    assert any("online" in step for step in plan["steps"]) and "To be checked online" in md
    assert any("comparison group" in step for step in plan["steps"])
    # the decision that stays with a person
    assert "Next decision (a person's)" in md and "This tool decides none of these" in md
    assert report["decided_by"]["actor"] == "alice"
    assert report["digests"]["decision"] == decision.digest
    assert report["untrusted_data"] is True


def test_the_report_says_nothing_about_the_kpi_improving_or_a_pass_or_a_cause(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    md = (w.directory / "report.md").read_text(encoding="utf-8")
    report = json.loads((w.directory / "report.json").read_text(encoding="utf-8"))
    own = [line for line in md.splitlines() if line and not line.startswith(">")]
    assert own
    for line in own:  # every line the tool wrote passes the wording rules of the options
        assert assertive_rule(line) is None, line
    text = "\n".join(own).lower()
    for word in (
        r"\bpass",
        r"\bfail",
        "deploy",
        "caus",
        "guarantee",
        r"\bwill\b",
        "uplift",
        "ready",
        "proves",
    ):
        assert not re.search(word, text), word
    for section in ("limits", "dev_summary", "next_human_decision"):
        for line in report[section]:
            assert assertive_rule(line) is None
    assert not re.search(r"(?i)\bpass|deploy|caus", " ".join(report["online_plan"]["steps"]))


def test_nothing_of_the_data_leaves(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    printed = "".join(r.out + r.err for r in flow["printed"])
    for secret in (CELL_CANARY, COLUMN_CANARY, PATH_CANARY, KPI_CANARY, str(w.root), "no_such_column"):
        assert secret not in printed, secret
    for r in flow["printed"]:
        assert len(r.out.splitlines()) == 1 and len(r.err.splitlines()) <= 1
    run_id = flow["evaluate"].json["quick_run_id"]
    sealed = list(w.directory.glob("*.json")) + list(w.directory.glob("*.md"))
    sealed += list((w.root / ".factory" / "reports" / "quick" / run_id).rglob("*"))
    for path in sealed:
        if not path.is_file() or path.name == "project.json":  # the project names the columns by design
            continue
        assert CELL_CANARY.encode() not in path.read_bytes(), path.name
        if path.name.startswith("report."):  # quick's report and the profile show safe column names
            assert COLUMN_CANARY.encode() not in path.read_bytes() or path.parent.name == run_id, path.name
        assert PATH_CANARY.encode() not in path.read_bytes(), path.name
    with Ledger(w.paths.control_db) as led:
        events = repr([tuple(row) for row in led.conn.execute("SELECT * FROM events").fetchall()])
    for secret in (CELL_CANARY, COLUMN_CANARY, PATH_CANARY, KPI_CANARY):
        assert secret not in events, secret
    project = (w.directory / "project.json").read_text(encoding="utf-8")
    assert CELL_CANARY not in project  # the column names, not the cells


# ============================================================================== failures and tampering


class Stopping:
    """Make the next quick run stop (as the kill switch does) before a named step."""

    def __init__(self, mp: pytest.MonkeyPatch) -> None:
        self.mp, self.real = mp, pipeline.run_quick

    def __call__(self, step: str) -> None:
        from mlops_factory.quick.errors import QuickError, Reason

        def hook(name: str) -> None:
            if name == step:
                raise QuickError(Reason.kill_switch_set)

        def run(*args: Any, **kwargs: Any) -> Any:
            return self.real(*args, before_step=hook, **kwargs)

        self.mp.setattr(pipeline, "run_quick", run)

    def restore(self) -> None:
        self.mp.setattr(pipeline, "run_quick", self.real)


@pytest.fixture
def stopping(monkeypatch: pytest.MonkeyPatch) -> Stopping:
    return Stopping(monkeypatch)


def test_a_run_that_stopped_before_the_test_split_leaves_the_design_open(
    tmp_path: Path, stopping: Stopping
) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold("--exclude", "row_id").code == 0
    stopping("tune")
    r = invoke(w.root, "evaluate", "--id", w.id, "--trials", "2", "--minutes", "1")
    refused(r, "evaluation_not_succeeded")
    assert r.json["state"] == "stopped" and r.json["detail"]["quick_state"] == "stopped"
    entry = w.project()["evaluations"][0]
    assert (
        entry["state"] == "stopped"
        and entry["test_spent"] is False
        and entry["run_id"] == r.json["quick_run_id"]
    )
    assert [e["detail"]["test_spent"] for e in w.events() if e["kind"] == "evaluated"] == [False]
    assert_clean(r, root=w.root)
    # a stopped run does not spend the design: the same project is scaffolded again with another metric ...
    again = w.scaffold("--exclude", "row_id", "--metric", "roc_auc")
    assert again.code == 0, again.out
    assert w.project()["evaluations"] == [] and w.project()["metric"]["name"] == "roc_auc"
    events = w.kinds()
    assert events.count("scaffolded") == 2 and events.count("evaluated") == 1  # the history stays
    assert [e["detail"]["earlier_unspent_evaluations"] for e in w.events() if e["kind"] == "scaffolded"][
        -1
    ] == 1
    # ... and evaluated for real
    stopping.restore()
    done = invoke(w.root, "evaluate", "--id", w.id, "--trials", "2", "--minutes", "1")
    assert done.code == 0, (done.out, done.err)
    assert w.project()["evaluations"][0]["state"] == "succeeded"
    assert w.project()["evaluations"][0]["run_id"] != r.json["quick_run_id"]


def test_a_run_that_claimed_the_test_split_spends_the_design(tmp_path: Path, stopping: Stopping) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold("--exclude", "row_id").code == 0
    stopping("record")  # after the final step: the test split was used
    r = invoke(w.root, "evaluate", "--id", w.id, "--trials", "2", "--minutes", "1")
    refused(r, "evaluation_not_succeeded")
    assert w.project()["evaluations"][0]["test_spent"] is True
    stopping.restore()
    refused(invoke(w.root, "evaluate", "--id", w.id), "already_evaluated")
    scaffold = w.scaffold("--exclude", "row_id", "--metric", "roc_auc")
    refused(scaffold, "project_evaluated")
    assert len(w.project()["evaluations"]) == 1
    assert_clean(r, scaffold, root=w.root)


def test_a_table_swapped_while_the_run_reads_it_is_a_void_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold("--exclude", "row_id").code == 0
    real = pipeline.run_quick

    def swapping(*args: Any, **kwargs: Any) -> Any:
        table().sample(frac=1.0, random_state=3).to_csv(w.csv, index=False)  # same shape, other bytes
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline, "run_quick", swapping)
    r = invoke(w.root, "evaluate", "--id", w.id, "--trials", "2", "--minutes", "1")
    refused(r, "evaluation_not_succeeded")
    assert r.json["detail"]["quick_reason"] == "data_changed" and r.json["state"] == "failed"
    for key in ("test_value", "dummy_value", "linear_value", "primary_metric", "task", "quick_report"):
        assert r.json[key] is None, key  # no value of the other bytes is printed
    entry = w.project()["evaluations"][0]
    assert entry["state"] == "failed" and entry["reason"] == "data_changed" and entry["report"] is None
    assert entry["test_spent"] is False and entry["task_found"] is None
    assert pipeline.show_run(w.paths, entry["run_id"])["test_value"] is not None  # quick did finish
    assert_clean(r, root=w.root)
    refused(invoke(w.root, "report", "--id", w.id), "not_evaluated")


def test_a_damaged_project_file_does_not_free_a_spent_design(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    path = w.directory / "project.json"
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-5])  # truncated
        r = w.scaffold("--exclude", "row_id")
        refused(r, "project_evaluated")
        assert r.json["detail"]["why"] == "ledger"
        assert path.read_bytes() == original[:-5]  # nothing was replaced
        broken = invoke(w.root, "evaluate", "--id", w.id)
        refused(broken, "project_invalid")
        refused(invoke(w.root, "report", "--id", w.id), "project_invalid")
        path.unlink()  # removed
        refused(w.scaffold("--exclude", "row_id"), "project_evaluated")
        assert not path.exists()
        assert_clean(r, broken, root=w.root)
    finally:
        path.write_bytes(original)


def test_a_damaged_project_without_a_spent_evaluation_is_replaced(tmp_path: Path) -> None:
    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold().code == 0
    path = w.directory / "project.json"
    path.write_bytes(path.read_bytes()[:-5])
    refused(invoke(w.root, "evaluate", "--id", w.id), "project_invalid")
    assert w.scaffold().code == 0 and w.project()["evaluations"] == []


def test_a_project_edited_with_recomputed_digests_is_refused(tmp_path: Path, flow: dict[str, Any]) -> None:
    from mlops_factory.discovery import project as project_mod

    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold("--exclude", "row_id").code == 0

    def edit(world: World) -> bytes:
        path = world.directory / "project.json"
        original = path.read_bytes()
        body = json.loads(original)
        for key in ("digest", "design_digest"):
            body.pop(key)
        body["columns"]["target"] = "store"  # another target and task than the ones scaffold checked
        body["columns"]["exclude"] = []
        body["task"] = "multiclass"
        path.write_text(project_mod._seal(body).to_json(), encoding="utf-8")
        return original

    edit(w)
    r = invoke(w.root, "evaluate", "--id", w.id)
    refused(r, "project_invalid")
    assert r.json["detail"]["why"] in {"no_audit_event", "no_scaffold_event"}
    assert not (w.root / ".factory" / "quick").exists()  # no run was started on the unvalidated target
    assert_clean(r, root=w.root)
    # the same for `report`, on the world that has a succeeded evaluation
    done: World = flow["world"]
    report_before = (done.directory / "report.json").read_bytes()
    original = edit(done)
    try:
        refused(invoke(done.root, "report", "--id", done.id), "project_invalid")
        assert (done.directory / "report.json").read_bytes() == report_before
    finally:
        (done.directory / "project.json").write_bytes(original)


def test_a_second_scaffold_or_evaluate_at_the_same_time_is_busy(tmp_path: Path) -> None:
    from mlops_factory.discovery import project as project_mod
    from mlops_factory.discovery.ids import DiscoveryPaths

    w = world_with(tmp_path, OPTIONS_A, decided=3)
    assert w.scaffold().code == 0
    before = (w.project(), w.kinds())
    with project_mod.project_lock(DiscoveryPaths(w.paths, w.id)):
        busy_evaluate = invoke(w.root, "evaluate", "--id", w.id)
        busy_scaffold = w.scaffold("--metric", "roc_auc")
    refused(busy_evaluate, "project_busy")
    refused(busy_scaffold, "project_busy")
    assert (w.project(), w.kinds()) == before and not (w.root / ".factory" / "quick").exists()
    assert_clean(busy_evaluate, busy_scaffold, root=w.root)
    assert w.scaffold("--metric", "roc_auc").code == 0  # the lock is released with the holder


def test_the_report_refuses_a_run_that_is_not_the_projects_table(
    flow: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    import mlops_factory.quick.report as quick_report

    w: World = flow["world"]
    before = (w.directory / "report.json").read_bytes()
    real = quick_report.load_report_inputs

    def other_bytes(store: Any) -> Any:
        inputs = real(store)
        swapped = inputs.intake.model_copy(update={"data_sha256": "sha256:" + "0" * 64})
        return dataclasses.replace(inputs, intake=swapped)

    monkeypatch.setattr(quick_report, "load_report_inputs", other_bytes)
    r = invoke(w.root, "report", "--id", w.id)
    refused(r, "project_stale")
    assert r.json["detail"]["which"] == "run_data"
    monkeypatch.setattr(quick_report, "load_report_inputs", real)
    run_dir = w.root / ".factory" / "quick" / flow["evaluate"].json["quick_run_id"]
    moved = run_dir.with_name("moved-away")
    run_dir.rename(moved)
    try:
        gone = invoke(w.root, "report", "--id", w.id)
        refused(gone, "project_stale")
        assert gone.json["detail"]["which"] == "run"
    finally:
        moved.rename(run_dir)
    assert (w.directory / "report.json").read_bytes() == before  # no report was written
    assert_clean(r, gone, root=w.root)


def test_the_pytest_process_loaded_no_booster_library() -> None:
    assert "xgboost" not in sys.modules and "lightgbm" not in sys.modules
