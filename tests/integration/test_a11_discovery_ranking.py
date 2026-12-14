"""A11-S1, A11-S2 (M22, ADR-0088 decision 5): the ranking template of `factory discover`, dev evaluation only.

A11-S1  A decided recommendation option is scaffolded on the user's interaction table (user, item, time),
        split
        BY TIME, and the popularity baseline is compared with item cosine and SVD. Recall@10, NDCG@10 and
        catalog coverage come from the repository's metric library (`evaluation.metrics`, read only; a spy on
        its entry point and a hand-computed example check that), `evaluation/` is not changed by the run, and
        the test window is used once. The table has a planted structure (three clusters of items), so a
        personalised method must beat popularity and the test says so. A leakage test shows that items and
        users that exist only in the future are handled (counted, not crashing) and that nothing of the test
        window reaches the models of the validation window. Canaries (a user id, an item id, the column names,
        the path) appear in no output, event, result or report.

A11-S2  A search idea (`ml_search`) is shown as `not_supported` by `propose`, and `scaffold` refuses it with
        `option_not_supported`, writes nothing and records nothing; the other refusals of the gate hold for
        the
        ranking template as they do for the tabular one.

Everything runs in a real temporary project (real approval audit, a real decision by a registered human actor
with an operator token), with no network. The pytest process never imports xgboost or lightgbm.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from mlops_factory.approval.tokens import register_actor
from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Role
from mlops_factory.control.ledger import Ledger
from mlops_factory.discovery import project as project_mod
from mlops_factory.discovery import ranking, ranking_core
from mlops_factory.discovery.cli import discover_app
from mlops_factory.discovery.wording import assertive_rule
from mlops_factory.evaluation import metrics as eval_metrics
from mlops_factory.loops.refusals import ENV_REFUSALS

REPO = Path(__file__).resolve().parents[2]
ROOT_ENV = "FACTORY_PROJECT_ROOT"
TOKEN_ENV = "FACTORY_OPERATOR_TOKEN"
USER_CANARY = "ZQXUSER"  # in every user id
ITEM_CANARY = "ZQXITEM"  # in every item id
COLUMN_CANARY = "ZQXCOL"  # in the name of a column
PATH_CANARY = "ZQXPATH"  # in the name of the data file
KPI_CANARY = "ZQXKPI"  # a word of the goal
USER, ITEM, TIME = f"member_{COLUMN_CANARY}", f"product_{COLUMN_CANARY}", f"viewed_at_{COLUMN_CANARY}"
N_CLUSTERS, USERS_PER_CLUSTER, ITEMS_PER_CLUSTER, EVENTS_PER_USER = 3, 40, 15, 30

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


# ----------------------------------------------------------------------------- the synthetic table


def interactions(seed: int = 11) -> pd.DataFrame:
    """Users of three groups look at items of their own group 90 % of the time (30 events each, over 90
    days, minute resolution). Popularity cannot know the group; a personalised method can."""
    rng = np.random.default_rng(seed)
    rows: list[tuple[str, str, int]] = []
    for group in range(N_CLUSTERS):
        for k in range(USERS_PER_CLUSTER):
            user = f"{USER_CANARY}-{group}{k:02d}"
            for _ in range(EVENTS_PER_USER):
                cluster = group if rng.random() < 0.9 else int(rng.integers(0, N_CLUSTERS))
                item = f"{ITEM_CANARY}-{cluster}{int(rng.integers(0, ITEMS_PER_CLUSTER)):02d}"
                rows.append((user, item, int(rng.integers(0, 90 * 24 * 60))))
    base = pd.Timestamp("2024-01-01")
    frame = pd.DataFrame(rows, columns=[USER, ITEM, "minute"])
    frame[TIME] = [
        (base + pd.Timedelta(minutes=int(m))).strftime("%Y-%m-%d %H:%M:%S") for m in frame["minute"]
    ]
    return frame.drop(columns="minute").sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_masks(times: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The documented split, written independently of the implementation: a cutoff is the time value at 70 %
    (85 %) of the events in time order; an event at the cutoff goes to the earlier split."""
    t = pd.to_datetime(times).to_numpy()
    ordered = np.sort(t)
    n = len(t)
    c_train, c_valid = ordered[int(n * 0.70) - 1], ordered[int(n * 0.85) - 1]
    return t <= c_train, (t > c_train) & (t <= c_valid), t > c_valid


def option(kind: str, n: int) -> dict[str, Any]:
    return {
        "kind": kind,
        "title": f"Option {kind} {n}",
        "lever": f"Action {n} {kind}",
        "assumption_chain": [
            {"claim": f"Members who get action {n} see it", "status": "unverified"},
            {"claim": f"Seeing it may change what members do, option {n}", "status": "unverified"},
        ],
        "offline_proxy": {"metric": "NDCG@10 on a later month", "bar": "0.02 over the popular items"},
        "data_sufficiency": {"level": "partial", "note": "three months of views"},
        "risk": "The proxy may not move the KPI",
        "cost": "three engineer-days",
        "falsification": "No difference to a comparison group after four weeks",
        "online_only": "Whether members come back within thirty days",
    }


# the position of each kind in the file is its option number
OPTIONS = [
    option("do_nothing", 1),
    option("non_ml", 2),
    option("ml_tabular", 3),
    option("ml_recommendation", 4),
    option("ml_search", 5),
]
RECOMMENDATION, SEARCH = 4, 5


class World:
    """A temporary project with a discovery that has a goal, a profile and options, and a human actor."""

    def __init__(
        self, root: Path, options: list[dict[str, Any]], frame: pd.DataFrame, name: str | None = None
    ):
        self.root = root
        self.paths = _paths(root)
        self.person = register_actor(self.paths, "alice", Role.business_owner)
        self.csv = root / (name or f"views_{PATH_CANARY}.csv")
        if self.csv.suffix == ".parquet":
            frame.to_parquet(self.csv, index=False)
        else:
            frame.to_csv(self.csv, index=False)
        r = invoke(
            root,
            "init",
            "--kpi-name",
            f"repeat rate {KPI_CANARY}",
            "--direction",
            "increase",
            "--lever",
            "recommendation block",
        )
        assert r.code == 0, r.err
        self.id: str = r.json["discovery_id"]
        assert invoke(root, "profile", "--id", self.id, "--data", str(self.csv)).code == 0
        self.propose_result = self.propose(options)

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

    def scaffold(self, *extra: str, columns: bool = True, data: Path | None = None) -> Result:
        args = ["scaffold", "--id", self.id, "--data", str(data or self.csv), "--template", "ranking"]
        if columns:
            args += ["--user-column", USER, "--item-column", ITEM, "--time-column", TIME]
        return invoke(self.root, *args, *extra)

    def evaluate(self, *extra: str) -> Result:
        return invoke(self.root, "evaluate", "--id", self.id, *extra)

    def events(self) -> list[dict[str, Any]]:
        with Ledger(self.paths.control_db) as led:
            return [e for e in led.events(self.id) if e["entity"] == "discovery"]

    def kinds(self) -> list[str]:
        return [e["kind"] for e in self.events()]

    def project(self) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads((self.directory / "project.json").read_text(encoding="utf-8"))
        return loaded

    def result(self, run_id: str) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads(
            (self.directory / "ranking" / f"{run_id}.json").read_text(encoding="utf-8")
        )
        return loaded

    def counts(self) -> dict[str, int]:
        tables = ("jobs", "trials", "requests", "reservations", "reservation_scopes", "charges", "outbox")
        with Ledger(self.paths.control_db) as led:
            return {t: int(led.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def _paths(root: Path) -> Any:
    from mlops_factory.paths import FactoryPaths

    return FactoryPaths(root).ensure()


def world_with(
    tmp_path: Path,
    decided: int | None,
    *,
    frame: pd.DataFrame | None = None,
    options: list[dict[str, Any]] | None = None,
    name: str | None = None,
) -> World:
    root = tmp_path / "proj"
    (root / "contracts" / "policy").mkdir(parents=True)
    (root / "tasks").mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    shutil.copy(REPO / "contracts/policy/operations.yaml", root / "contracts/policy/operations.yaml")
    w = World(root, options or OPTIONS, interactions() if frame is None else frame, name)
    if decided is not None:
        w.decide(decided)
    return w


def assert_clean(*results: Result, root: Path | None = None) -> None:
    """What a command printed names no id, column, path or goal word of the table."""
    for r in results:
        text = r.out + r.err
        assert len(r.out.splitlines()) == 1 and len(r.err.splitlines()) <= 1, text
        for secret in (USER_CANARY, ITEM_CANARY, COLUMN_CANARY, PATH_CANARY, KPI_CANARY, "no_such_column"):
            assert secret not in text, secret
        if root is not None:
            assert str(root) not in text


def refused(r: Result, reason: str, code: int = 1) -> None:
    assert r.code == code, (r.code, r.out, r.err)
    assert r.json["reason"] == reason and r.json["exit_code"] == code
    assert r.err == f"discover: {reason}\n"  # ONE short line on stderr


def tree_digest(directory: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(directory.rglob("*.py")):
        h.update(path.relative_to(directory).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()


# ======================== A11-S2: search is not supported


def test_a_search_option_is_not_supported_and_scaffold_refuses_it(tmp_path: Path) -> None:
    w = world_with(tmp_path, SEARCH)
    support = {s["id"]: s["support"] for s in w.propose_result.json["option_support"]}
    assert support == {
        "opt-1": "none",  # do nothing
        "opt-2": "none",  # a non-ML action
        "opt-3": "tabular",
        "opt-4": "ranking",
        "opt-5": "not_supported",  # a search idea
    }
    assert w.propose_result.json["option_kinds"][SEARCH - 1] == "ml_search"
    for extra in ((), ("--metric", "recall_at_10"), ("--weight-column", "qty")):
        r = w.scaffold(*extra)
        refused(r, "option_not_supported")
        assert r.json["detail"] == {"kind": "ml_search"}
        assert_clean(r, root=w.root)
    # the tabular template refuses it the same way
    tabular = invoke(w.root, "scaffold", "--id", w.id, "--data", str(w.csv), "--target", ITEM)
    refused(tabular, "option_not_supported")
    assert not (w.directory / "project.json").exists()
    assert not (w.directory / "ranking").exists()
    assert "scaffolded" not in w.kinds()
    assert w.counts() == dict.fromkeys(w.counts(), 0)
    # evaluate and report have no project to run on
    refused(w.evaluate(), "project_missing")
    refused(invoke(w.root, "report", "--id", w.id), "project_missing")


@pytest.mark.parametrize(
    ("number", "reason"),
    [
        (1, "option_not_ml"),  # do nothing
        (2, "option_not_ml"),  # a non-ML action
        (3, "template_mismatch"),  # a tabular option does not fit the ranking template
    ],
)
def test_scaffold_refuses_an_option_that_is_not_a_recommendation(
    tmp_path: Path, number: int, reason: str
) -> None:
    w = world_with(tmp_path, number)
    refused(w.scaffold(), reason)
    assert not (w.directory / "project.json").exists() and "scaffolded" not in w.kinds()
    assert w.counts() == dict.fromkeys(w.counts(), 0)


def test_the_recommendation_option_does_not_fit_the_tabular_template(tmp_path: Path) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    r = invoke(w.root, "scaffold", "--id", w.id, "--data", str(w.csv), "--target", ITEM)
    refused(r, "template_mismatch")
    assert not (w.directory / "project.json").exists()


def test_scaffold_needs_the_persons_decision_and_a_fresh_one(tmp_path: Path) -> None:
    undecided = world_with(tmp_path, None)
    refused(undecided.scaffold(), "decision_missing")
    assert not (undecided.directory / "project.json").exists()
    w = world_with(tmp_path / "second", RECOMMENDATION)
    changed = [dict(o) for o in OPTIONS]
    changed[3] = {**changed[3], "title": "Option ml_recommendation 4, reworded"}
    w.propose(changed)  # a new options.json: the decision was about the old digest
    refused(w.scaffold(), "decision_stale")
    assert not (w.directory / "project.json").exists()


def test_scaffold_refuses_a_hand_written_decision(tmp_path: Path) -> None:
    """A `decision.json` that no `decide` of a person made has no authorization in the approval audit."""
    w = world_with(tmp_path, 2)  # the person chose a non-ML option
    forged = json.loads((w.directory / "decision.json").read_text(encoding="utf-8"))
    forged["option"] = {"id": "opt-4", "index": 4, "kind": "ml_recommendation"}
    body = {k: v for k, v in forged.items() if k != "digest"}
    (w.directory / "decision.json").write_text(
        json.dumps({**body, "digest": digest_json(body)}), encoding="utf-8"
    )
    refused(w.scaffold(), "decision_invalid")
    assert not (w.directory / "project.json").exists()


# ======================== scaffold: arguments and columns


def test_scaffold_checks_its_arguments_columns_and_table(tmp_path: Path) -> None:
    extra = interactions()
    extra["qty"] = np.arange(len(extra)) % 5 + 1  # a whole-number weight
    extra["price"] = np.linspace(0.5, 9.5, len(extra))  # a float: not an identifier
    extra["flag"] = 1  # constant
    extra["note"] = "free text"  # constant
    w = world_with(tmp_path, RECOMMENDATION, frame=extra)
    attempts = [
        # the arguments of the template (exit 64, before anything is read)
        (w.scaffold(columns=False), "invalid_argument", 64),
        (
            invoke(w.root, "scaffold", "--id", w.id, "--data", str(w.csv), "--template", "ranking"),
            "invalid_argument",
            64,
        ),
        (w.scaffold("--target", ITEM), "invalid_argument", 64),
        (w.scaffold("--task", "binary"), "invalid_argument", 64),
        (w.scaffold("--group-column", USER), "invalid_argument", 64),
        (w.scaffold("--exclude", "qty"), "invalid_argument", 64),
        (w.scaffold("--metric", "roc_auc"), "invalid_argument", 64),
        (w.scaffold("--metric", "catalog_coverage"), "invalid_argument", 64),
        (
            invoke(w.root, "scaffold", "--id", w.id, "--data", str(w.csv), "--user-column", USER),
            "invalid_argument",
            64,
        ),
        (
            invoke(
                w.root,
                "scaffold",
                "--id",
                w.id,
                "--data",
                str(w.csv),
                "--template",
                "ranking",
                "--user-column",
                USER,
                "--item-column",
                USER,
                "--time-column",
                TIME,
            ),
            "invalid_argument",
            64,
        ),
        # a column that is not in the table
        (w.scaffold("--weight-column", "no_such_column"), "column_not_found", 64),
        # a column the profile says cannot play its role
        (w.scaffold("--weight-column", "flag"), "column_unsuitable", 1),
        (w.scaffold("--weight-column", "note"), "column_unsuitable", 1),
        # the table is not the one that was profiled
        (w.scaffold(data=_other_table(tmp_path)), "data_not_profiled", 1),
    ]
    for r, reason, code in attempts:
        refused(r, reason, code)
    assert [a[0].json["detail"].get("why") for a in attempts[10:13]] == [None, "constant", "not_numeric"]
    for user_column, item_column, time_column, why, option in (
        ("price", ITEM, TIME, "not_an_identifier", "user_column"),  # a float
        ("flag", ITEM, TIME, "constant", "user_column"),
        (USER, "note", TIME, "constant", "item_column"),
        (USER, TIME, TIME, None, None),  # the same column twice is a usage error
        (USER, ITEM, "note", "not_time_like", "time_column"),
    ):
        r = invoke(
            w.root, "scaffold", "--id", w.id, "--data", str(w.csv), "--template", "ranking",
            "--user-column", user_column, "--item-column", item_column, "--time-column", time_column,
        )  # fmt: skip
        if why is None:
            refused(r, "invalid_argument", 64)
        else:
            refused(r, "column_unsuitable")
            assert r.json["detail"] == {"option": option, "why": why}
        attempts.append((r, "", 0))
    # no refusal wrote a file or an event, and none names a column, an id or the data
    assert not (w.directory / "project.json").exists() and "scaffolded" not in w.kinds()
    assert w.counts() == dict.fromkeys(w.counts(), 0)
    assert_clean(*[r for r, _, _ in attempts])


def _other_table(tmp_path: Path) -> Path:
    path = tmp_path / "other.csv"
    interactions(seed=5).to_csv(path, index=False)
    return path


def test_scaffold_writes_the_project_of_the_decided_recommendation(tmp_path: Path) -> None:
    from mlops_factory.discovery import gate

    frame = interactions()
    frame["qty"] = np.arange(len(frame)) % 4 + 1
    w = world_with(tmp_path, RECOMMENDATION, frame=frame)
    r = w.scaffold("--weight-column", "qty", "--metric", "recall_at_10")
    assert r.code == 0 and r.err == "", r.err
    out = r.json
    assert (
        out["template"] == "ranking"
        and out["option_id"] == "opt-4"
        and out["option_kind"] == "ml_recommendation"
    )
    assert (
        out["task"] == "ranking"
        and out["planned_strategy"] == "time_cutoff"
        and out["metric"] == "recall_at_10"
    )
    assert out["project"] == f".factory/discovery/{w.id}/project.json"
    assert_clean(r, root=w.root)
    project = w.project()
    docs, decision = gate.require_decision_for(w.paths, w.id)
    assert project["decision_digest"] == decision.digest == out["decision_digest"]
    assert project["goal_digest"] == docs.goal.digest and project["profile_digest"] == docs.profile_digest
    assert project["options_digest"] == docs.options.digest
    assert project["template"] == "ranking" and project["untrusted_data"] is True
    assert project["columns"] == {"target": None, "time": TIME, "group": None, "exclude": []}
    plan = project["ranking"]
    assert (plan["user_column"], plan["item_column"], plan["weight_column"]) == (USER, ITEM, "qty")
    # the design is stated in the file: a global time cutoff, popularity as the baseline, two methods, one
    # window for the test, relevance = new items, the sum of the weights
    assert (
        plan["split_rule"] == "global_time_cutoff"
        and plan["top_k"] == 10
        and plan["selection"] == "validation"
    )
    assert (
        plan["methods"] == ["popularity", "item_cosine", "svd"]
        and plan["relevance"] == "new_items_after_history"
    )
    assert plan["interaction_value"] == "log1p_sum_weight"
    assert project["split"] == {"planned_strategy": "time_cutoff", "target_ratios": [0.7, 0.15, 0.15]}
    assert project["baseline"] == {"kinds": ["popularity"], "source": "discovery"}
    assert project["metric"] == {"name": "recall_at_10", "direction": "maximize"}
    assert project["data"]["sha256"].startswith("sha256:") and project["evaluations"] == []
    assert (w.directory / "project.json").stat().st_mode & 0o077 == 0  # private
    assert w.kinds()[-1] == "scaffolded"
    # a second scaffold replaces a project that has no evaluation (the default metric and no weight)
    again = w.scaffold()
    assert again.code == 0 and w.project()["metric"]["name"] == "ndcg_at_10"
    assert w.project()["ranking"]["interaction_value"] == "log1p_count"
    assert w.kinds().count("scaffolded") == 2


# ======================== A11-S1: the whole path


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """init -> profile -> propose -> decide (a person) -> scaffold -> evaluate -> report, once."""
    with pytest.MonkeyPatch.context() as mp:
        for var, _ in ENV_REFUSALS:
            mp.delenv(var, raising=False)
        mp.delenv(TOKEN_ENV, raising=False)
        start = len(SEEN)
        w = world_with(tmp_path_factory.mktemp("a11"), RECOMMENDATION)
        scaffold = w.scaffold()
        before = w.counts()
        evaluation_digest = tree_digest(REPO / "src" / "mlops_factory" / "evaluation")
        calls: list[tuple[str, int]] = []
        real = eval_metrics.compute

        def spy(name: str, y_true: Any, y_pred: Any, /, **params: float) -> float | None:
            value = real(name, y_true, y_pred, **params)
            calls.append((name, len(y_true)))
            seen_values.append((name, value))
            return value

        seen_values: list[tuple[str, float | None]] = []
        mp.setattr(eval_metrics, "compute", spy)
        evaluate = w.evaluate("--seed", "5")
        mp.setattr(eval_metrics, "compute", real)
        again = w.evaluate()
        rescaffold = w.scaffold()
        report = invoke(w.root, "report", "--id", w.id)
        run_id = evaluate.json["run_id"]
        return {
            "world": w,
            "scaffold": scaffold,
            "evaluate": evaluate,
            "again": again,
            "rescaffold": rescaffold,
            "report": report,
            "counts_before": before,
            "printed": SEEN[start:],
            "result": w.result(run_id),
            "metric_calls": calls,
            "metric_values": seen_values,
            "evaluation_digest_before": evaluation_digest,
        }


def test_evaluate_splits_by_time_and_records_the_run(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    r: Result = flow["evaluate"]
    assert r.code == 0 and r.err == "", (r.out, r.err)
    out = r.json
    run_id = out["run_id"]
    assert out["template"] == "ranking" and out["state"] == "succeeded"
    assert out["result"] == f".factory/discovery/{w.id}/ranking/{run_id}.json"
    result = flow["result"]
    frame = interactions()
    train, valid, test = split_masks(frame[TIME])
    split = result["split"]
    assert split["rule"] == "global_time_cutoff"
    assert (split["n_train_events"], split["n_valid_events"], split["n_test_events"]) == (
        int(train.sum()),
        int(valid.sum()),
        int(test.sum()),
    )
    assert int(train.sum()) + int(valid.sum()) + int(test.sum()) == len(frame) == result["data"]["n_events"]
    # the three windows follow each other in time and share no event
    t = pd.to_datetime(frame[TIME])
    assert t[train].max() < t[valid].min() and t[valid].max() < t[test].min()
    assert not (train & valid).any() and not (valid & test).any() and not (train & test).any()
    project = w.project()
    assert [e["run_id"] for e in project["evaluations"]] == [run_id]
    entry = project["evaluations"][0]
    assert (
        entry["state"] == "succeeded" and entry["test_spent"] is True and entry["location"] == out["result"]
    )
    assert entry["report"] is None and entry["task_found"] is None
    assert entry["settings"] == {"trials": 0, "minutes": 5, "seed": 5, "profile": "lite"}
    assert entry["result_digest"] == result["digest"]
    assert project["design_digest"] == flow["scaffold"].json["design_digest"]  # the design did not move
    assert project["digest"] == out["project_digest"] != flow["scaffold"].json["project_digest"]
    kinds = w.kinds()
    assert kinds.index("test_claimed") < kinds.index(
        "evaluated"
    )  # the test window is claimed before it is scored
    claimed = [e for e in w.events() if e["kind"] == "test_claimed"]
    assert len(claimed) == 1 and claimed[0]["detail"]["design_digest"] == project["design_digest"]
    evaluated = [e for e in w.events() if e["kind"] == "evaluated"]
    assert len(evaluated) == 1 and evaluated[0]["detail"]["test_spent"] is True
    # no job, budget, quick run or MLflow store: dev evaluation only
    assert w.counts() == flow["counts_before"] == dict.fromkeys(w.counts(), 0)
    assert not (w.root / ".factory" / "quick").exists()
    assert not list(w.root.rglob("mlruns")) and not list(w.root.rglob("*.db-mlflow"))
    text = (w.directory / "ranking" / f"{run_id}.json").read_text(encoding="utf-8")
    for word in ("acceptance", "holdout", "permit", "registry", "deploy"):
        assert word not in text.lower()


def test_the_baseline_and_both_methods_are_compared_and_the_planted_structure_is_found(
    flow: dict[str, Any],
) -> None:
    result = flow["result"]
    metric = result["metric"]
    assert metric == "ndcg_at_10"
    validation, test = result["validation"], result["test"]
    assert set(validation["values"]) == {"popularity", "item_cosine", "svd"}
    assert validation["optimistic"] is True and validation["chosen_on"] == metric
    pop = validation["values"]["popularity"]
    for method in ("item_cosine", "svd"):
        values = validation["values"][method]
        assert values["recall_at_10"] > pop["recall_at_10"] + 0.1, method
        assert values[metric] > pop[metric] + 0.1, method
    chosen = validation["chosen_method"]
    assert chosen in {"item_cosine", "svd"} and chosen == test["chosen_method"]
    other = ({"item_cosine", "svd"} - {chosen}).pop()
    assert validation["values"][chosen][metric] >= validation["values"][other][metric]  # chosen on validation
    # the test window: only popularity and the chosen method are scored there
    assert set(test["values"]) == {"popularity", "chosen"}
    chosen_values, pop_values = test["values"]["chosen"], test["values"]["popularity"]
    assert chosen_values["recall_at_10"] > pop_values["recall_at_10"] + 0.1
    assert chosen_values[metric] > pop_values[metric] + 0.1
    diff = test["difference"]
    assert diff["metric"] == metric and diff["value"] == pytest.approx(
        chosen_values[metric] - pop_values[metric], abs=2e-6
    )
    assert 0 < diff["lo"] <= diff["value"] <= diff["hi"] and diff["method"] == "paired_bootstrap"
    assert test["verdict_vs_popularity"] == "higher"
    # coverage: popularity shows the same few items to everyone, a personalised list shows more of the catalog
    assert (
        pop_values["catalog_coverage"] is not None
        and chosen_values["catalog_coverage"] > pop_values["catalog_coverage"]
    )
    assert 0 < chosen_values["catalog_coverage"] <= 1
    printed = flow["evaluate"].json
    assert (
        printed["test_value"] == chosen_values[metric] and printed["popularity_value"] == pop_values[metric]
    )
    assert printed["difference"] == diff["value"] and printed["chosen_method"] == chosen
    assert printed["verdict_vs_popularity"] == "higher" and printed["primary_metric"] == metric


def test_the_metrics_are_the_repositorys_own_metric_library(flow: dict[str, Any]) -> None:
    """The values come from `evaluation.metrics.compute` (spied while `evaluate` ran) and nothing here
    re-implements them."""
    calls = flow["metric_calls"]
    names = {name for name, _ in calls}
    assert {"recall_at_10", "ndcg_at_10", "catalog_coverage"} <= names
    result = flow["result"]
    called = {(name, None if v is None else round(v, 6)) for name, v in flow["metric_values"]}
    for block in (result["test"]["values"]["popularity"], result["test"]["values"]["chosen"]):
        for name, value in block.items():
            assert (name, value) in called, name  # every reported value was returned by the library
    for method, block in result["validation"]["values"].items():
        for name, value in block.items():
            assert (name, value) in called, (method, name)
    # the source of the template defines no metric of its own
    for module in (ranking, ranking_core):
        source = Path(module.__file__ or "").read_text(encoding="utf-8")
        assert not re.search(r"def\s+\w*(ndcg|recall|coverage)\w*\s*\(", source, flags=re.IGNORECASE), (
            module.__name__
        )
        assert "log2" not in source


def test_the_popularity_baseline_equals_an_independent_computation(flow: dict[str, Any]) -> None:
    """Popularity, the split, the evaluable users and Recall@10 recomputed with pandas from the CSV alone."""
    frame = interactions()
    train, valid, test = split_masks(frame[TIME])
    history = frame[train | valid]
    window = frame[test]
    by_item = history.groupby(ITEM)[USER].nunique()
    order = sorted(by_item.index, key=lambda item: (-int(by_item[item]), item))  # popularity, then the id
    seen = history.groupby(USER)[ITEM].agg(set)
    recalls, shown = [], set()
    for user, items in window.groupby(USER)[ITEM].agg(set).items():
        if user not in seen.index:
            continue
        new = items - seen[user]
        if not new:
            continue
        top = [item for item in order if item not in seen[user]][:10]
        shown.update(top)
        recalls.append(len(new & set(top)) / len(new))
    result = flow["result"]["test"]
    assert result["n_users_evaluated"] == len(recalls)
    assert result["values"]["popularity"]["recall_at_10"] == pytest.approx(float(np.mean(recalls)), abs=2e-6)
    assert result["values"]["popularity"]["catalog_coverage"] == pytest.approx(
        len(shown) / len(by_item), abs=2e-6
    )
    assert result["catalog_size"] == len(by_item)


def test_the_measure_function_equals_a_hand_computed_example() -> None:
    # one user who has items 1 and 2 relevant; the list is [1, 3, 2]; the catalog has 5 items
    got = ranking.measure([[1, 2]], [[1, 3, 2]], 5)
    dcg = 1 / np.log2(2) + 1 / np.log2(4)  # hits at ranks 1 and 3
    ideal = 1 / np.log2(2) + 1 / np.log2(3)
    assert got["recall_at_10"] == pytest.approx(1.0)
    assert got["ndcg_at_10"] == pytest.approx(dcg / ideal)
    assert got["catalog_coverage"] == pytest.approx(3 / 5)
    # two users: [1 of 2 relevant found at rank 2] and [no hit]
    two = ranking.measure([[7, 8], [9]], [[0, 7], [1, 2]], 10)
    assert two["recall_at_10"] == pytest.approx((0.5 + 0.0) / 2)
    assert two["ndcg_at_10"] == pytest.approx(((1 / np.log2(3)) / (1 + 1 / np.log2(3)) + 0.0) / 2)
    assert two["catalog_coverage"] == pytest.approx(4 / 10)  # items 0, 7, 1, 2
    # the same numbers from the library directly
    y, p = eval_metrics.as_ranking_array([[7, 8], [9]]), eval_metrics.as_ranking_array([[0, 7], [1, 2]])
    assert two["recall_at_10"] == eval_metrics.compute("recall_at_10", y, p)
    assert two["ndcg_at_10"] == eval_metrics.compute("ndcg_at_10", y, p)
    assert two["catalog_coverage"] == eval_metrics.compute("catalog_coverage", y, p, catalog_size=10.0)


def test_evaluation_is_not_changed_by_the_run(flow: dict[str, Any]) -> None:
    after = tree_digest(REPO / "src" / "mlops_factory" / "evaluation")
    assert after == flow["evaluation_digest_before"]
    diff = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "src/mlops_factory/evaluation"],
        cwd=REPO,
        check=False,
    )
    assert diff.returncode == 0  # the library the template reads is what the repository holds


def test_one_evaluation_per_project_and_the_design_is_spent(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    refused(flow["again"], "already_evaluated")
    refused(flow["rescaffold"], "project_evaluated")
    assert len(w.project()["evaluations"]) == 1
    assert w.kinds().count("test_claimed") == 1 and w.kinds().count("evaluated") == 1
    assert_clean(flow["again"], flow["rescaffold"], root=w.root)


def test_the_report_states_dev_values_limits_the_chain_and_the_online_plan(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    r: Result = flow["report"]
    assert r.code == 0 and r.err == "", (r.out, r.err)
    assert r.json["dev_values_optimistic"] is True and r.json["run_id"] == flow["evaluate"].json["run_id"]
    report = json.loads((w.directory / "report.json").read_text(encoding="utf-8"))
    assert (w.directory / "report.md").is_file() and report["digest"] == r.json["report_digest"]
    ev = report["evaluation"]
    assert ev["template"] == "ranking" and ev["metric"] == "ndcg_at_10"
    assert ev["test"]["values"] == flow["result"]["test"]["values"]  # the numbers are the stored result's
    text = "\n".join(report["dev_summary"])
    assert "optimistic" in text and "popularity" in text and "item_cosine" in text and "svd" in text
    assert "Recall@10" in text and "NDCG@10" in text and "catalog coverage" in text
    limits = " ".join(report["limits"])
    assert "not_supported" in limits  # a search idea is shown as not supported
    assert "proxy" in limits and "optimistic" in limits and "once" in limits
    assert "KPI moves" in limits and "online" in limits
    chain = report["unverified_chain"]
    assert {link["status"] for link in chain["links"]} == {"unverified"} and len(chain["links"]) == 2
    assert report["online_plan"]["steps"] and report["online_plan"]["falsification"]
    assert report["next_human_decision"]
    for section in ("limits", "dev_summary", "next_human_decision"):
        for line in report[section]:
            assert assertive_rule(line) is None
    steps = " ".join(report["online_plan"]["steps"] + report["next_human_decision"])
    assert not re.search(r"(?i)\bpass|deploy|caus", steps)
    markdown = (w.directory / "report.md").read_text(encoding="utf-8")
    for word in (r"\bpassed\b", r"\bfailed\b", r"\bapproved\b", r"\bproves?\b", r"\bgo live\b"):
        assert not re.search(word, markdown + text, flags=re.IGNORECASE), word
    assert re.search(r"(?i)improves? the kpi|kpi (will )?(improve|increase)", markdown) is None


def test_nothing_of_the_data_leaves(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    printed = "".join(r.out + r.err for r in flow["printed"])
    for secret in (
        USER_CANARY,
        ITEM_CANARY,
        COLUMN_CANARY,
        PATH_CANARY,
        KPI_CANARY,
        str(w.root),
        "no_such_column",
    ):
        assert secret not in printed, secret
    for r in flow["printed"]:
        assert len(r.out.splitlines()) == 1 and len(r.err.splitlines()) <= 1
    sealed = [*w.directory.glob("*.json"), *w.directory.glob("*.md"), *(w.directory / "ranking").glob("*")]
    for path in sealed:
        if path.name in {"project.json", "profile.json"}:  # these name the columns by design
            continue
        data = path.read_bytes()
        for secret in (USER_CANARY, ITEM_CANARY, COLUMN_CANARY, PATH_CANARY):
            assert secret.encode() not in data, (path.name, secret)
    for name in ("project.json", "profile.json"):
        data = (w.directory / name).read_bytes()
        assert USER_CANARY.encode() not in data and ITEM_CANARY.encode() not in data, name
    with Ledger(w.paths.control_db) as led:
        events = repr([tuple(row) for row in led.conn.execute("SELECT * FROM events").fetchall()])
    for secret in (USER_CANARY, ITEM_CANARY, COLUMN_CANARY, PATH_CANARY, KPI_CANARY):
        assert secret not in events, secret


def test_the_result_is_deterministic_for_a_seed(flow: dict[str, Any], tmp_path: Path) -> None:
    other = world_with(tmp_path, RECOMMENDATION)
    assert other.scaffold().code == 0
    r = other.evaluate("--seed", "5")
    assert r.code == 0, r.out
    first, second = flow["result"], other.result(r.json["run_id"])
    for key in ("split", "data", "validation", "test", "metric"):
        assert first[key] == second[key], key
    third = world_with(tmp_path / "third", RECOMMENDATION)
    assert third.scaffold().code == 0
    r3 = third.evaluate("--seed", "6")
    assert r3.code == 0
    assert third.result(r3.json["run_id"])["settings"]["seed"] == 6


# ======================== leakage and the edges of time


def _with_future(frame: pd.DataFrame) -> pd.DataFrame:
    """The table plus a user and an item that exist only in the last days (so only in the test window)."""
    late = [
        (f"{USER_CANARY}-late", f"{ITEM_CANARY}-0{k:02d}", f"2024-04-{20 + k:02d} 10:00:00") for k in range(6)
    ]
    # existing users meet an item nobody has seen before: it is outside the catalog of the test window
    future = [
        (f"{USER_CANARY}-{g}{k:02d}", f"{ITEM_CANARY}-new", "2024-04-25 12:00:00")
        for g in range(3)
        for k in range(6)
    ]
    extra = pd.DataFrame(late + future, columns=[USER, ITEM, TIME])
    return pd.concat([frame, extra], ignore_index=True)


def test_users_and_items_that_exist_only_in_the_future_are_handled(tmp_path: Path) -> None:
    w = world_with(tmp_path, RECOMMENDATION, frame=_with_future(interactions()))
    assert w.scaffold().code == 0
    r = w.evaluate()
    assert r.code == 0, (r.out, r.err)
    result = w.result(r.json["run_id"])
    test = result["test"]
    assert test["n_users_without_earlier_event"] >= 1  # the user who first appears in the test window
    assert test["n_relevant_items_outside_catalog"] >= 18  # the new item, once per user who met it
    assert test["n_users_evaluated"] >= ranking.MIN_EVAL_USERS
    # the new user is not evaluated, and the new item is never recommended (it is not in the catalog)
    assert test["n_users_in_window"] > test["n_users_evaluated"]
    assert test["catalog_size"] == ITEMS_PER_CLUSTER * N_CLUSTERS  # exactly the items seen before the window
    assert result["validation"]["catalog_size"] <= test["catalog_size"]
    report = invoke(w.root, "report", "--id", w.id)
    assert report.code == 0
    limits = " ".join(json.loads((w.directory / "report.json").read_text(encoding="utf-8"))["limits"])
    assert "had no earlier event" in limits and "not in the catalog" in limits
    assert_clean(r, report, root=w.root)


def test_nothing_of_the_test_window_reaches_the_models_of_the_validation_window(tmp_path: Path) -> None:
    """Change every item of the test window to ids that exist nowhere else: the split, the validation values
    and the chosen method must not move (a model that read the test window would change)."""
    frame = interactions()
    _, _, test = split_masks(frame[TIME])
    changed = frame.copy()
    changed.loc[test, ITEM] = [f"{ITEM_CANARY}-swap{i:04d}" for i in range(int(test.sum()))]
    first = world_with(tmp_path / "a", RECOMMENDATION, frame=frame)
    second = world_with(tmp_path / "b", RECOMMENDATION, frame=changed)
    results = []
    for w in (first, second):
        assert w.scaffold().code == 0
        r = w.evaluate()
        assert r.code == 0, (r.out, r.err)
        results.append(w.result(r.json["run_id"]))
    a, b = results
    assert a["split"] == b["split"]
    assert a["validation"] == b["validation"]  # the same values, the same chosen method
    # the test window itself differs: every relevant item of the changed table is outside the catalog
    assert a["test"] != b["test"]
    assert b["test"]["n_relevant_items_outside_catalog"] == b["test"]["n_relevant_items"] > 0
    assert b["test"]["values"]["chosen"]["recall_at_10"] == 0.0


def test_nothing_of_the_validation_window_reaches_the_models_that_are_scored_on_it(tmp_path: Path) -> None:
    """Change every item of the validation window to ids that exist nowhere else: no model of the validation
    window can know them, so every relevant item is outside the catalog and every method scores 0."""
    frame = interactions()
    _, valid, _ = split_masks(frame[TIME])
    changed = frame.copy()
    changed.loc[valid, ITEM] = [f"{ITEM_CANARY}-swap{i:04d}" for i in range(int(valid.sum()))]
    w = world_with(tmp_path, RECOMMENDATION, frame=changed)
    assert w.scaffold().code == 0
    r = w.evaluate()
    assert r.code == 0, (r.out, r.err)
    validation = w.result(r.json["run_id"])["validation"]
    assert validation["n_relevant_items"] > 0
    assert validation["n_relevant_items_outside_catalog"] == validation["n_relevant_items"]
    assert validation["catalog_size"] == ITEMS_PER_CLUSTER * N_CLUSTERS
    for method, values in validation["values"].items():
        assert values["recall_at_10"] == 0.0 and values["ndcg_at_10"] == 0.0, method


def test_a_table_swapped_while_the_run_reads_it_is_a_void_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick import intake

    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    real = intake.load_frame

    def swapping(*args: Any, **kwargs: Any) -> Any:
        interactions(seed=3).to_csv(w.csv, index=False)  # the check before the run has passed
        return real(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(intake, "load_frame", swapping)
        r = w.evaluate()
    refused(r, "data_changed")
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    assert not (w.directory / "ranking").exists()
    assert_clean(r, root=w.root)


def test_a_sentence_that_asserts_an_improvement_is_not_written_into_a_report(
    flow: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    w: World = flow["world"]
    before = (w.directory / "report.json").read_bytes()
    with monkeypatch.context() as mp:
        mp.setattr(ranking, "FIXED_LIMITS", (*ranking.FIXED_LIMITS, "The KPI will improve."))
        r = invoke(w.root, "report", "--id", w.id)
    assert (
        r.code == 1
        and r.json["reason"] == "internal_error"
        and r.json["detail"]["exception"] == "ReportWording"
    )
    assert (w.directory / "report.json").read_bytes() == before


def test_the_core_split_and_relevance_follow_the_documented_rules() -> None:
    t = np.array([1.0, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    split = ranking_core.time_split(t)
    # 70 % of 12 events is index 7 (time 6), 85 % is index 9 (time 8): a time value is never in two splits
    assert t[split.train].max() == 6 and t[split.valid].min() == 7 and t[split.valid].max() == 8
    assert t[split.test].min() == 9
    tied = ranking_core.time_split(np.full(10, 3.0))
    assert tied.counts() == (10, 0, 0)  # all at one time: the caller refuses a split with an empty window
    users = np.array([0, 0, 1, 1, 2])
    items = np.array([0, 1, 1, 2, 0])
    history = ranking_core.Events(users, items, np.arange(5.0), None)
    window = ranking_core.Events(np.array([0, 0, 1, 3]), np.array([1, 3, 1, 0]), np.arange(4.0), None)
    hist = ranking_core.build_history(history)
    tg = ranking_core.targets(history, window, hist.catalog, hist.users)
    # user 0: item 1 is old, item 3 is new (and outside the catalog); user 1: nothing new; user 3: cold
    assert list(tg.users) == [0] and tg.relevant == [[3]]
    assert (tg.n_users_in_split, tg.n_cold_users, tg.n_no_new_item) == (3, 1, 1)
    assert (tg.n_relevant, tg.n_relevant_out_of_catalog) == (1, 1)


def test_item_cosine_and_svd_match_hand_examples() -> None:
    # users 0 and 1 share item 0; user 0 also has item 1, user 1 also has item 2: every entry is log(2)
    events = ranking_core.Events(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 2]), np.arange(4.0), None)
    hist = ranking_core.build_history(events)
    sim = ranking_core.fit_item_cosine(hist)
    assert sim.shape == (3, 3) and np.allclose(np.diag(sim), 0.0)
    assert sim[0, 1] == pytest.approx(1 / np.sqrt(2), abs=1e-6) and sim[1, 0] == pytest.approx(sim[0, 1])
    assert sim[1, 2] == 0.0  # no user has both
    pruned = ranking_core.fit_item_cosine(hist, neighbors=1)
    assert (pruned != 0).sum(axis=1).max() <= 1
    # two blocks of users and items, and a user who has only part of the first block
    users = [u for u in range(10) for _ in range(4)] + [10, 10]
    items = [i for u in range(10) for i in (range(4) if u < 5 else range(4, 8))] + [0, 1]
    ev = ranking_core.Events(np.array(users), np.array(items), np.arange(len(users), dtype=float), None)
    big = ranking_core.build_history(ev)
    for method in ("item_cosine", "svd"):
        model = ranking_core.fit(method, big, seed=0)
        (top,) = ranking_core.recommend(model, [10])
        assert set(top[:2]) == {2, 3}, (
            method
        )  # the rest of the user's block, before anything of the other block
    one = ranking_core.fit("svd", big, seed=0)
    again = ranking_core.fit("svd", big, seed=0)
    assert one.vt is not None and again.vt is not None and np.array_equal(one.vt, again.vt)  # deterministic


def test_a_list_never_holds_an_item_the_user_already_has() -> None:
    rng = np.random.default_rng(3)
    users = rng.integers(0, 30, size=600)
    items = rng.integers(0, 20, size=600)
    events = ranking_core.Events(users, items, np.arange(600.0), None)
    hist = ranking_core.build_history(events)
    have = {(int(u), int(i)) for u, i in zip(users, items, strict=True)}
    for method in ranking_core.METHODS:
        model = ranking_core.fit(method, hist, seed=1)
        lists = ranking_core.recommend(model, hist.users)
        for user, items_ in zip(hist.users, lists, strict=True):
            assert len(items_) == len(set(items_)) <= ranking_core.TOP_K
            assert not any((int(user), i) in have for i in items_), method
    # a user without history is refused, not guessed
    with pytest.raises(ranking_core.RankingError):
        ranking_core.recommend(ranking_core.fit("popularity", hist, seed=1), [999])


# ======================== caps and unusable tables


def test_a_table_over_a_cap_is_refused_not_sampled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    for limit, caps in (
        ("rows", (1000, 20_000, 3_000)),
        ("users", (200_000, 100, 3_000)),
        ("items", (200_000, 20_000, 30)),
    ):
        with monkeypatch.context() as mp:
            mp.setitem(ranking.CAPS, "lite", caps)
            r = w.evaluate()
        refused(r, "ranking_limit_exceeded")
        assert r.json["detail"] == {"limit": limit, "profile": "lite"}
        assert_clean(r, root=w.root)
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    assert not (w.directory / "ranking").exists()
    assert w.evaluate().code == 0  # the design stayed open: nothing was claimed


def test_unusable_tables_are_refused_before_the_test_window_is_claimed(tmp_path: Path) -> None:
    same_time = interactions()
    same_time[TIME] = "2024-02-01 00:00:00"  # one time value: a window of the split is empty
    mostly_unreadable = interactions()
    mostly_unreadable.loc[mostly_unreadable.sample(frac=0.55, random_state=1).index, TIME] = None
    cases = [
        (same_time, "ranking_data_unusable", "split_too_small"),
        (mostly_unreadable, "ranking_data_unusable", "unusable_rows"),
        (interactions().head(60), "too_few_rows", None),  # quick's own intake limit, with its own code
    ]
    for i, (frame, reason, why) in enumerate(cases):
        w = world_with(tmp_path / f"case{i}", RECOMMENDATION, frame=frame)
        assert w.scaffold().code == 0
        r = w.evaluate()
        assert r.json["reason"] == reason and r.code in (1, 64), (r.out, r.err)
        if why is not None:
            assert r.json["detail"]["why"] == why
        assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
        assert not (w.directory / "ranking").exists()
        assert_clean(r, root=w.root)


def test_a_table_with_too_few_users_to_evaluate_is_refused(tmp_path: Path) -> None:
    # 8 users with many events each: enough events, too few users to profile as users
    rng = np.random.default_rng(2)
    rows = []
    for u in range(8):
        for _ in range(60):
            day, minute = int(rng.integers(1, 28)), int(rng.integers(0, 60))
            item = f"{ITEM_CANARY}-{int(rng.integers(0, 20))}"
            rows.append((f"{USER_CANARY}-{u}", item, f"2024-03-{day:02d} 10:{minute:02d}:00"))
    frame = pd.DataFrame(rows, columns=[USER, ITEM, TIME])
    w = world_with(tmp_path, RECOMMENDATION, frame=frame)
    r = w.scaffold()
    refused(r, "column_unsuitable")
    assert r.json["detail"] == {"option": "user_column", "why": "too_few_users"}
    assert_clean(r, root=w.root)


def test_the_time_limit_before_the_test_window_is_a_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    ticks = iter(range(0, 10**6, 10_000))
    with monkeypatch.context() as mp:
        mp.setattr(ranking.time, "monotonic", lambda: float(next(ticks)))
        r = w.evaluate()
    refused(r, "ranking_time_limit")
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    assert w.evaluate().code == 0  # the design was still open


def test_a_table_swapped_after_the_scaffold_is_refused(tmp_path: Path) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    interactions(seed=12).to_csv(w.csv, index=False)
    r = w.evaluate()
    refused(r, "data_changed")
    assert_clean(r, root=w.root)
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()


def test_the_kill_switch_and_the_training_lease_stop_it_before_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick import guard
    from mlops_factory.runtime import exclusive

    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    with monkeypatch.context() as mp:
        mp.setattr(guard, "kill_switch_state", lambda root: True)
        stopped = w.evaluate()
    refused(stopped, "kill_switch_set")
    with exclusive.hold(w.paths, "training", detail="another"):
        busy = w.evaluate()
    refused(busy, "lease_busy")
    for r in (stopped, busy):
        assert_clean(r, root=w.root)
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    assert w.evaluate().code == 0  # nothing was spent
    assert w.counts() == dict.fromkeys(w.counts(), 0)


# ======================== after the claim


def test_a_failure_after_the_claim_is_recorded_and_spends_the_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"cannot score {USER_CANARY}")

    with monkeypatch.context() as mp:
        mp.setattr(ranking, "_paired_difference", broken)
        r = w.evaluate()
    refused(r, "evaluation_not_succeeded")
    assert r.json["state"] == "failed" and r.json["detail"]["quick_state"] == "failed"
    entry = w.project()["evaluations"][0]
    assert (
        entry["state"] == "failed" and entry["test_spent"] is True and entry["reason"] == "evaluation_error"
    )
    assert [e["detail"]["test_spent"] for e in w.events() if e["kind"] == "evaluated"] == [True]
    assert_clean(r, root=w.root)
    refused(w.evaluate(), "already_evaluated")
    refused(w.scaffold(), "project_evaluated")
    refused(invoke(w.root, "report", "--id", w.id), "not_evaluated")  # a failed run has no report
    stored = (w.directory / "ranking" / f"{entry['run_id']}.json").read_text(encoding="utf-8")
    assert USER_CANARY not in stored and "cannot score" not in stored


def test_a_crash_between_the_claim_and_the_record_still_spends_the_design(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    real = project_mod.write_project

    def dies(*args: Any, **kwargs: Any) -> None:
        if args[3] == "evaluated":
            raise OSError("disk went away")
        real(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(project_mod, "write_project", dies)
        r = w.evaluate()
    assert r.code == 1 and r.json["reason"] == "internal_error"
    assert w.project()["evaluations"] == [] and w.kinds().count("test_claimed") == 1
    again = w.evaluate()
    refused(again, "already_evaluated")  # the ledger remembers the claim
    rescaffold = w.scaffold()
    refused(rescaffold, "project_evaluated")
    assert rescaffold.json["detail"]["why"] == "ledger"
    assert_clean(r, again, rescaffold, root=w.root)


def test_a_damaged_project_file_does_not_free_a_spent_design(flow: dict[str, Any]) -> None:
    w: World = flow["world"]
    path = w.directory / "project.json"
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-5])
        refused(w.scaffold(), "project_evaluated")
        refused(w.evaluate(), "project_invalid")
        refused(invoke(w.root, "report", "--id", w.id), "project_invalid")
        path.unlink()
        refused(w.scaffold(), "project_evaluated")
        assert not path.exists()
    finally:
        path.write_bytes(original)


def test_a_project_edited_with_recomputed_digests_is_refused(tmp_path: Path) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    path = w.directory / "project.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    for key in ("digest", "design_digest"):
        body.pop(key)
    body["ranking"]["item_column"] = body["ranking"]["user_column"]  # another design than scaffold checked
    path.write_text(project_mod._seal(body).to_json(), encoding="utf-8")
    r = w.evaluate()
    refused(r, "project_invalid")
    assert r.json["detail"]["why"] in {"no_audit_event", "no_scaffold_event"}
    assert not (w.directory / "ranking").exists() and "test_claimed" not in w.kinds()


def test_a_result_that_was_changed_is_not_reported(flow: dict[str, Any], tmp_path: Path) -> None:
    w: World = flow["world"]
    run_id = flow["evaluate"].json["run_id"]
    path = w.directory / "ranking" / f"{run_id}.json"
    original = path.read_bytes()
    before = (w.directory / "report.json").read_bytes()
    try:
        doc = json.loads(original)
        doc["test"]["values"]["chosen"]["ndcg_at_10"] = 0.99  # a better number, same digest field
        path.write_text(json.dumps(doc), encoding="utf-8")
        r = invoke(w.root, "report", "--id", w.id)
        refused(r, "project_stale")
        assert r.json["detail"]["which"] == "run"
        path.unlink()
        refused(invoke(w.root, "report", "--id", w.id), "project_stale")
        assert_clean(r, root=w.root)
    finally:
        path.write_bytes(original)
    assert (w.directory / "report.json").read_bytes() == before
    assert invoke(w.root, "report", "--id", w.id).code == 0  # the restored result is accepted again


def test_a_weighted_parquet_table_with_numeric_time_is_evaluated(tmp_path: Path) -> None:
    frame = interactions()
    frame[TIME] = (
        (pd.to_datetime(frame[TIME]) - pd.Timestamp("1970-01-01")).dt.total_seconds().astype("int64")
    )
    frame["qty"] = np.arange(len(frame)) % 3 + 1
    w = world_with(tmp_path, RECOMMENDATION, frame=frame, name=f"views_{PATH_CANARY}.parquet")
    done = w.scaffold("--weight-column", "qty")
    assert done.code == 0, (done.out, done.err)
    r = w.evaluate()
    assert r.code == 0, (r.out, r.err)
    result = w.result(r.json["run_id"])
    assert result["test"]["verdict_vs_popularity"] == "higher"
    assert w.project()["ranking"]["interaction_value"] == "log1p_sum_weight"
    assert result["data"]["n_events"] == len(frame) and result["data"]["n_rows_dropped"] == 0
    assert_clean(done, r, root=w.root)


# ======================== before and after the claim of the test window


def _counting(
    monkeypatch_ctx: pytest.MonkeyPatch, name: str, *, fail_on: int | None = None
) -> dict[str, int]:
    """Count the calls of `ranking_core.<name>`; the call number `fail_on` raises a RuntimeError."""
    state = {"n": 0}
    real = getattr(ranking_core, name)

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        state["n"] += 1
        if state["n"] == fail_on:
            raise RuntimeError(f"broken {name} {USER_CANARY}")
        return real(*args, **kwargs)

    monkeypatch_ctx.setattr(ranking_core, name, wrapper)
    return state


@pytest.mark.parametrize(
    "fail_on", [1, 3, 4, 5]
)  # a validation fit; the test-stage popularity fit; the chosen one
def test_a_fit_that_fails_before_the_claim_leaves_the_design_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_on: int
) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    with monkeypatch.context() as mp:
        _counting(mp, "fit", fail_on=fail_on)
        r = w.evaluate()
    refused(r, "evaluation_not_succeeded")
    assert r.json["state"] == "failed" and r.json["detail"]["quick_reason"] == "evaluation_error"
    entry = w.project()["evaluations"][0]
    assert entry["state"] == "failed" and entry["test_spent"] is False
    assert "test_claimed" not in w.kinds()  # the test window was never claimed
    assert [e["detail"]["test_spent"] for e in w.events() if e["kind"] == "evaluated"] == [False]
    stored = (w.directory / "ranking" / f"{entry['run_id']}.json").read_text(encoding="utf-8")
    assert USER_CANARY not in stored and "broken" not in stored
    assert_clean(r, root=w.root)
    refused(invoke(w.root, "report", "--id", w.id), "not_evaluated")
    again = w.evaluate()  # the design is open: the same project may be evaluated again
    assert again.code == 0, (again.out, again.err)
    assert w.kinds().count("test_claimed") == 1 and len(w.project()["evaluations"]) == 2
    assert w.project()["evaluations"][-1]["state"] == "succeeded"


def test_the_test_window_is_claimed_before_any_model_is_scored_on_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    claimed_when_scoring: list[bool] = []
    real = ranking_core.recommend
    calls = {"n": 0}

    def recommend(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] > 3:  # the first three calls score the validation window
            claimed_when_scoring.append("test_claimed" in w.kinds())
            raise RuntimeError(f"cannot score {ITEM_CANARY}")
        return real(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ranking_core, "recommend", recommend)
        r = w.evaluate()
    assert claimed_when_scoring == [True]  # the claim is in the ledger when the first test list is made
    refused(r, "evaluation_not_succeeded")
    entry = w.project()["evaluations"][0]
    assert entry["state"] == "failed" and entry["test_spent"] is True
    kinds = w.kinds()
    assert kinds.index("test_claimed") < kinds.index("evaluated")
    refused(w.evaluate(), "already_evaluated")


def test_the_kill_switch_set_during_the_run_stops_it_before_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.quick import guard

    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    with monkeypatch.context() as mp:
        fits = _counting(mp, "fit")
        mp.setattr(guard, "kill_switch_state", lambda root: fits["n"] == 1)  # set after the first fit
        r = w.evaluate()
    refused(r, "evaluation_not_succeeded")
    assert (
        fits["n"] == 1
        and r.json["state"] == "stopped"
        and r.json["detail"]["quick_reason"] == "kill_switch_set"
    )
    entry = w.project()["evaluations"][0]
    assert entry["state"] == "stopped" and entry["test_spent"] is False and "test_claimed" not in w.kinds()
    assert_clean(r, root=w.root)
    assert w.evaluate().code == 0  # the design is open


def test_the_time_limit_between_the_fits_stops_it_before_the_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.discovery.errors import DiscoveryError, Reason

    w = world_with(tmp_path, RECOMMENDATION)
    assert w.scaffold().code == 0
    checks = {"n": 0}

    def check(self: Any) -> None:
        checks["n"] += 1
        if checks["n"] == 2:  # the first check after the data was read, in front of the first fit
            raise DiscoveryError(Reason.ranking_time_limit)

    with monkeypatch.context() as mp:
        fits = _counting(mp, "fit")
        mp.setattr(ranking._Clock, "check", check)
        r = w.evaluate()
    refused(r, "evaluation_not_succeeded")
    assert fits["n"] == 0  # not a single model was fitted
    assert r.json["state"] == "stopped" and r.json["detail"]["quick_reason"] == "ranking_time_limit"
    assert w.project()["evaluations"][0]["test_spent"] is False and "test_claimed" not in w.kinds()
    assert w.evaluate().code == 0


def test_a_test_window_with_too_few_users_is_refused_before_the_claim(tmp_path: Path) -> None:
    """Five users alone make the last 15 % of the events: the validation window is fine, the test is not."""
    rng = np.random.default_rng(4)
    base = pd.Timestamp("2024-01-01")
    rows = []
    for u in range(115):  # their events end in the first 80 % of the time range
        for _ in range(25):
            group = u % N_CLUSTERS
            item = f"{ITEM_CANARY}-{group}{int(rng.integers(0, ITEMS_PER_CLUSTER)):02d}"
            rows.append((f"{USER_CANARY}-a{u:03d}", item, int(rng.integers(0, 72 * 24 * 60))))
    for u in range(5):  # five users with all the late events
        for _ in range(130):
            item = f"{ITEM_CANARY}-{u % N_CLUSTERS}{int(rng.integers(0, ITEMS_PER_CLUSTER)):02d}"
            rows.append((f"{USER_CANARY}-b{u:03d}", item, int(rng.integers(75 * 24 * 60, 90 * 24 * 60))))
    frame = pd.DataFrame(rows, columns=[USER, ITEM, "minute"])
    frame[TIME] = [
        (base + pd.Timedelta(minutes=int(m))).strftime("%Y-%m-%d %H:%M:%S") for m in frame["minute"]
    ]
    w = world_with(
        tmp_path, RECOMMENDATION, frame=frame.drop(columns="minute").sample(frac=1.0, random_state=1)
    )
    assert w.scaffold().code == 0
    r = w.evaluate()
    refused(r, "ranking_data_unusable")
    assert r.json["detail"] == {"why": "too_few_eval_users", "stage": "test"}
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    assert_clean(r, root=w.root)


def test_the_number_of_singular_vectors_follows_the_documented_rule() -> None:
    # a quarter of the smaller side, at least 2, at most 32, and below the smaller side
    assert ranking_core.svd_rank((11, 8)) == 2
    assert ranking_core.svd_rank((40, 45)) == 10
    assert ranking_core.svd_rank((200, 300)) == 32
    assert ranking_core.svd_rank((3, 3)) == 2 and ranking_core.svd_rank((2, 5)) == 1
    users = [u for u in range(10) for _ in range(4)] + [10, 10]
    items = [i for u in range(10) for i in (range(4) if u < 5 else range(4, 8))] + [0, 1]
    ev = ranking_core.Events(np.array(users), np.array(items), np.arange(len(users), dtype=float), None)
    hist = ranking_core.build_history(ev)
    assert ranking_core.fit_svd(hist, seed=0).shape == (2, 8)  # 11 users x 8 items: k = 2
    # with two vectors the two blocks are separated: a user of the first block is not sent to the second
    (top,) = ranking_core.recommend(ranking_core.fit("svd", hist, seed=0), [10])
    assert set(top[:2]) == {2, 3}
    assert ranking_core.fit_svd(hist, seed=0, components=1).shape == (1, 8)  # `components` caps the rank


def test_a_time_text_that_is_not_iso_8601_is_refused_not_guessed() -> None:
    day_first = pd.Series(["05/01/2024", "13/01/2024", "20/01/2024", "02/02/2024"])
    with pytest.raises(ranking.DiscoveryError) as caught:
        ranking._time_values(day_first)
    assert caught.value.reason == "ranking_data_unusable" and caught.value.detail == {
        "why": "time_format_not_iso"
    }
    iso = ranking._time_values(pd.Series(["2024-01-05 10:00:00", "2024-01-05T10:00:00Z", "2024-01-05"]))
    assert list(iso) == [1704448800.0, 1704448800.0, 1704412800.0]
    zone = ranking._time_values(pd.Series(["2024-01-05T19:00:00+09:00"]))
    assert list(zone) == [1704448800.0]  # a time zone is honoured
    assert list(ranking._time_values(pd.Series([3, 1, 2]))) == [3.0, 1.0, 2.0]  # a number is its own time
    mostly = ranking._time_values(pd.Series(["2024-01-05", "2024-01-06", "2024-01-07", "05/01/2024"]))
    assert np.isnan(mostly[3]) and np.isfinite(mostly[:3]).all()  # a stray cell is dropped (and counted)


def test_a_day_first_date_column_does_not_reach_the_models(tmp_path: Path) -> None:
    frame = interactions()
    frame[TIME] = pd.to_datetime(frame[TIME]).dt.strftime("%d/%m/%Y")
    w = world_with(tmp_path, RECOMMENDATION, frame=frame)
    assert w.scaffold().code == 0  # the profile reads the dates permissively; `evaluate` is strict
    r = w.evaluate()
    refused(r, "ranking_data_unusable")
    assert r.json["detail"] == {"why": "time_format_not_iso"}
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    assert_clean(r, root=w.root)


def test_weights_that_add_up_past_the_float_range_are_refused(tmp_path: Path) -> None:
    frame = interactions()
    frame["qty"] = np.where(np.arange(len(frame)) % 2 == 0, 1e308, 9e307)  # a repeated pair sums to infinity
    w = world_with(tmp_path, RECOMMENDATION, frame=frame)
    assert w.scaffold("--weight-column", "qty").code == 0
    r = w.evaluate()
    refused(r, "ranking_data_unusable")
    assert r.json["detail"] == {"why": "non_finite_values"}
    assert w.project()["evaluations"] == [] and "test_claimed" not in w.kinds()
    with pytest.raises(ranking_core.RankingError):
        ev = ranking_core.Events(
            np.array([0, 0]), np.array([1, 1]), np.array([1.0, 2.0]), np.array([1e308, 1e308])
        )
        ranking_core.build_history(ev)


def test_the_pytest_process_loaded_no_booster_library() -> None:
    assert "xgboost" not in sys.modules and "lightgbm" not in sys.modules
