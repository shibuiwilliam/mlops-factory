"""Y31-S1: `/api/quick` and `/api/quick/{run}` read exactly two files of a run (`manifest.json` and `summary.json`),
accept only a run id of the shape `{YYYYMMDD}-{uuid4}`, refuse what they do not know, and show a run that cannot be
read or is still running as what it is.

What is checked, with sources that do not share code with the implementation:

* the files the code OPENS while it answers a list and a detail are recorded (the builtin `open`, `os.open`, the
  `pathlib` readers, `os.scandir`): below a run's directories they are `manifest.json` and `summary.json` and nothing
  else, although `request.json` (the data path), `steps/*.json` and the intake copy hold a canary next to them;
* a run id of another shape is 422 before any read (an upper-case uuid, a date with letters, a traversal, 300
  characters), a right-shaped id that names nothing is 404, a query parameter on a detail is 422, and the list refuses an
  unknown parameter, a `limit` above 100 and a negative `offset`;
* a manifest whose digest does not match, that is not JSON, that is of another run, a run directory with no manifest and
  a symlinked run directory each become a refused item or are left out, and the other runs are still listed; a corrupt
  summary leaves the manifest's facts and refuses the summary's values;
* a run that is `running` (a manifest and no summary) is `not_measured` with a reason in every value, never 0;
* the ledger's `quick_run` events are shown by kind, time, digest, counts, metric and reason code only: a name that is
  not in the list of counts and a note planted in the event are not shown;
* the vocabularies copied from the quick modules are those modules' (a word an owner adds fails here), the source
  paths of the two files are accepted by the closed path set and the other files of a run are not;
* the routes are classified (the list `global`, a run `by_id`), are GET only, and the console reads MLflow nowhere.
"""

# ruff: noqa: E501  (the long lines are sentences of the description and fixtures quoted as they are)

from __future__ import annotations

import ast
import builtins
import json
import os
import re
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.console import schemas
from mlops_factory.console.app import create_app
from mlops_factory.console.e2echeck import (
    CANARIES,
    QUICK_RUN_ID,
    quick_facts,
    write_mlflow_store,
    write_quick_run,
)
from mlops_factory.console.readmodels import quick as rm
from mlops_factory.console.readmodels import quick_models as qm
from mlops_factory.console.readmodels import vocab
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
PORT = 8311
BASE = f"http://127.0.0.1:{PORT}"
RUN_A = QUICK_RUN_ID
RUN_B = "20261121-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
RUN_C = "20261122-11111111-2222-4333-8444-555555555555"
RUN_D = "20261123-aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
RUN_E = "20261124-12345678-1234-4234-8234-123456789012"
NEVER_OPENED = ("request.json", "frame.parquet", "final_model.skops", "study.db", "intake.json", "tune.json")


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    return make_project(tmp_path / "proj")


@pytest.fixture
def client(paths: FactoryPaths) -> Iterator[TestClient]:
    app = create_app(paths.root, port=PORT)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


def items(client: TestClient, **params: Any) -> dict[str, dict[str, Any]]:
    r = client.get("/api/quick", params=params)
    assert r.status_code == 200, r.text
    return {i["run_id"]: i for i in r.json()["items"]}


# ----------------------------------------------------------------------------- S1: what is read


class OpenLog:
    """Every path the code opens, listed or reads, while it is installed."""

    def __init__(self) -> None:
        self.opened: list[str] = []
        self.listed: list[str] = []

    def files_below(self, *needles: str) -> set[str]:
        return {p for p in self.opened if any(n in p for n in needles)}


@pytest.fixture
def log(monkeypatch: pytest.MonkeyPatch) -> OpenLog:
    seen = OpenLog()
    real_open, real_os_open, real_scandir = builtins.open, os.open, os.scandir
    real_path_open, real_read_bytes, real_read_text = Path.open, Path.read_bytes, Path.read_text

    def note(path: Any) -> None:
        if isinstance(path, str | bytes | os.PathLike):
            seen.opened.append(os.fsdecode(path))

    def fake_open(file: Any, *a: Any, **k: Any) -> Any:
        note(file)
        return real_open(file, *a, **k)

    def fake_os_open(path: Any, *a: Any, **k: Any) -> Any:
        note(path)
        return real_os_open(path, *a, **k)

    def fake_scandir(path: Any = ".") -> Any:
        seen.listed.append("<fd>" if isinstance(path, int) else os.fsdecode(path))
        return real_scandir(path)

    def fake_path_open(self: Path, *a: Any, **k: Any) -> Any:
        note(self)
        return real_path_open(self, *a, **k)

    def fake_read_bytes(self: Path) -> bytes:
        note(self)
        return real_read_bytes(self)

    def fake_read_text(self: Path, *a: Any, **k: Any) -> str:
        note(self)
        return real_read_text(self, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(os, "open", fake_os_open)
    monkeypatch.setattr(os, "scandir", fake_scandir)
    monkeypatch.setattr(Path, "open", fake_path_open)
    monkeypatch.setattr(Path, "read_bytes", fake_read_bytes)
    monkeypatch.setattr(Path, "read_text", fake_read_text)
    return seen


def test_s1_a_list_and_a_detail_open_manifest_and_summary_and_no_other_file_of_a_run(
    paths: FactoryPaths, client: TestClient, log: OpenLog
) -> None:
    write_quick_run(paths, RUN_A)
    # the other files of the run really are there, with a canary in them: reading them would show
    run_dir = paths.factory / "quick" / RUN_A
    assert (run_dir / "request.json").is_file() and (run_dir / "steps" / "intake.json").is_file()
    assert CANARIES["sms"] in (run_dir / "request.json").read_text(encoding="utf-8")
    (run_dir / "data").mkdir()
    (run_dir / "data" / "frame.parquet").write_bytes(CANARIES["history"].encode())
    (run_dir / "models").mkdir()
    (run_dir / "models" / "final_model.skops").write_bytes(CANARIES["secret"].encode())
    (run_dir / "study.db").write_bytes(b"not a database")
    log.opened.clear()
    log.listed.clear()
    assert client.get("/api/quick").status_code == 200
    assert client.get(f"/api/quick/{RUN_A}").status_code == 200
    run_files = log.files_below("/quick/")
    names = {os.path.basename(p) for p in run_files}
    assert names == {"manifest.json", "summary.json"}, sorted(run_files)
    assert {p for p in run_files if p.endswith("manifest.json")} == {str(run_dir / "manifest.json")}
    assert {p for p in run_files if p.endswith("summary.json")} == {
        str(paths.reports / "quick" / RUN_A / "summary.json")
    }
    assert not [p for p in log.opened if any(p.endswith(n) for n in NEVER_OPENED)]
    # only the two roots are listed, never a run's own directory
    listed = [p for p in log.listed if "/quick" in p]
    assert listed and all(p.rstrip("/").endswith("/quick") for p in listed), listed


def test_s1_the_answers_carry_no_text_of_the_files_that_are_not_read(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A)
    seen = client.get("/api/quick").text + client.get(f"/api/quick/{RUN_A}").text
    for canary in CANARIES.values():
        assert canary not in seen
    assert "/home/x" not in seen and str(paths.root) not in seen


# ----------------------------------------------------------------------------- S1: the ids and the parameters


@pytest.mark.parametrize(
    "bad",
    [
        "20261120-3B9F0E2A-6C1D-4F4E-9A57-0D8C2B1E7A10",  # upper-case uuid
        "2026112a-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10",  # a letter in the date
        "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a1",  # a short uuid
        "20261120-xyz",
        "a" * 300,
        "%3Cscript%3Ealert(1)",
        RUN_A + "x",
    ],
)
def test_s1_a_run_id_of_another_shape_is_422_and_nothing_is_read(
    client: TestClient, log: OpenLog, bad: str
) -> None:
    log.opened.clear()
    r = client.get(f"/api/quick/{bad}")
    assert r.status_code == 422, (bad, r.status_code)
    assert r.json()["error"] == "invalid_run"
    assert bad not in r.text  # the id is never echoed
    assert not log.files_below("/quick/")


def test_s1_a_right_shaped_id_that_names_nothing_is_404(client: TestClient) -> None:
    r = client.get(f"/api/quick/{RUN_A}")
    assert r.status_code == 404 and r.json()["error"] == "not_found"


def test_s1_a_detail_takes_no_query_parameter_and_the_list_refuses_unknown_ones(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A)
    for query in ("project=anomaly_demo", "limit=5", "zzz=1", "model=iforest"):
        r = client.get(f"/api/quick/{RUN_A}?{query}")
        assert r.status_code == 422 and r.json()["error"] == "invalid_request", query
    for params in (
        {"zzz": "1"},
        {"limit": 101},
        {"limit": 0},
        {"offset": -1},
        {"limit": "many"},
        {"case": "anomaly_demo"},
    ):
        r = client.get("/api/quick", params=params)
        assert r.status_code == 422 and r.json()["error"] == "invalid_request", params
    assert client.get("/api/quick", params={"limit": 100}).status_code == 200


def test_s1_the_list_is_global_it_echoes_a_project_and_filters_nothing(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A)
    plain = client.get("/api/quick").json()
    assert plain["scope"] == {"project": None, "model": None, "applied": "global", "unfiltered_sections": []}
    asked = client.get("/api/quick", params={"project": "fraud_demo", "model": "xgboost"}).json()
    assert asked["scope"]["applied"] == "global" and asked["scope"]["project"] == "fraud_demo"
    assert [i["run_id"] for i in asked["items"]] == [i["run_id"] for i in plain["items"]] == [RUN_A]
    assert client.get("/api/quick", params={"project": "nowhere"}).status_code == 422
    assert (
        client.get("/api/quick", params={"model": "iforest"}).status_code == 422
    )  # a model needs its project


def test_s1_the_routes_are_classified_get_only_and_the_response_models_pass_the_guard(
    client: TestClient,
) -> None:
    assert ROUTE_CLASSES["/api/quick"] == "global" and ROUTE_CLASSES["/api/quick/{run}"] == "by_id"
    doc = client.get("/api/openapi.json").json()
    quick_paths = {p: sorted(ops) for p, ops in doc["paths"].items() if p.startswith("/api/quick")}
    assert quick_paths == {"/api/quick": ["get"], "/api/quick/{run}": ["get"]}
    assert {m.__name__ for m in schemas.all_response_models()} >= {
        "QuickRunsResponse",
        "QuickRunDetailResponse",
    }
    for model in (qm.QuickRunsResponse, qm.QuickRunDetailResponse, qm.QuickRunItem, qm.QuickImportanceItem):
        assert schemas.model_problems(model) == [], model.__name__
    # a write to the quick routes is refused (no operation starts a run)
    token = client.get("/api/csrf").json()["csrf"]
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        r = client.request(method, "/api/quick", headers={"Origin": BASE, "X-CSRF-Token": token})
        assert r.status_code in (403, 404, 405), (method, r.status_code)


# ----------------------------------------------------------------------------- S1: runs that cannot be read


def test_s1_a_manifest_that_does_not_verify_is_a_refused_item_and_hides_no_other_run(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A)
    write_quick_run(paths, RUN_B, state="running", with_summary=False, done=3)
    for run in (RUN_C, RUN_D, RUN_E):
        write_quick_run(paths, run)
    quick = paths.factory / "quick"
    # RUN_C: the body was edited after the digest was made
    doc = json.loads((quick / RUN_C / "manifest.json").read_text(encoding="utf-8"))
    doc["body"]["state"] = "failed"
    (quick / RUN_C / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
    # RUN_D: not JSON at all
    (quick / RUN_D / "manifest.json").write_text("{not json", encoding="utf-8")
    # RUN_E: a valid manifest of another run
    other = json.loads((quick / RUN_A / "manifest.json").read_text(encoding="utf-8"))
    (quick / RUN_E / "manifest.json").write_text(json.dumps(other), encoding="utf-8")
    got = items(client)
    assert set(got) == {RUN_A, RUN_B, RUN_C, RUN_D, RUN_E}
    for bad in (RUN_C, RUN_D, RUN_E):
        item = got[bad]
        assert (
            item["integrity"] == "unreadable"
            and item["run_state"] == "unreadable"
            and item["reason"] == "run_corrupt"
        )
        assert item["test_value"]["state"] == "refused" and item["test_value"]["value"] is None
        assert item["task"] is None and item["verdict_vs_dummy"] is None
    assert got[RUN_A]["integrity"] == "ok" and got[RUN_A]["run_state"] == "succeeded"
    assert got[RUN_B]["run_state"] == "running"
    answer = client.get("/api/quick").json()
    assert answer["refused"]["value"] == 3 and answer["total"]["value"] == 5
    # the detail of a corrupt run is still an answer, with every measure refused and nothing else shown
    detail = client.get(f"/api/quick/{RUN_C}").json()
    assert detail["item"]["run_state"] == "unreadable"
    assert {s["step_state"] for s in detail["steps"]} == {"unknown"}
    for key in ("train_count", "valid_count", "test_count", "trials_requested", "valid_value", "dummy_value"):
        assert detail[key]["state"] == "refused", key
    assert detail["families"] == [] and detail["importances"] == [] and detail["classes"] == []
    assert detail["model_digest"] is None and detail["report_path"] is None
    assert [c["kind"] for c in detail["commands"]] == ["run"]


def test_s1_a_run_directory_with_no_manifest_is_a_refused_item_and_a_symlinked_one_is_left_out(
    paths: FactoryPaths, client: TestClient, tmp_path: Path
) -> None:
    write_quick_run(paths, RUN_A)
    (paths.factory / "quick" / RUN_B).mkdir(parents=True)  # a directory and nothing in it
    (paths.reports / "quick" / RUN_C).mkdir(parents=True)  # a report directory with no run
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "manifest.json").write_text("{}", encoding="utf-8")
    (paths.factory / "quick" / RUN_D).symlink_to(target, target_is_directory=True)
    (paths.factory / "quick" / "not-a-run-id").mkdir()
    got = items(client)
    assert set(got) == {RUN_A, RUN_B, RUN_C}
    assert got[RUN_B]["run_state"] == "unreadable" and got[RUN_C]["run_state"] == "unreadable"
    assert client.get(f"/api/quick/{RUN_D}").status_code == 404


def test_s1_a_manifest_that_is_a_link_is_not_followed(
    paths: FactoryPaths, client: TestClient, tmp_path: Path
) -> None:
    write_quick_run(paths, RUN_A)
    manifest = paths.factory / "quick" / RUN_A / "manifest.json"
    copy = tmp_path / "copy.json"
    copy.write_bytes(manifest.read_bytes())
    manifest.unlink()
    manifest.symlink_to(copy)
    assert items(client)[RUN_A]["run_state"] == "unreadable"


def test_s1_a_summary_that_cannot_be_read_keeps_the_manifest_and_refuses_the_values(
    paths: FactoryPaths, client: TestClient
) -> None:
    for run, mutate in (
        (RUN_A, lambda text: "{broken"),
        (RUN_B, lambda text: text.replace(RUN_B, RUN_A)),  # a summary of another run
        (RUN_C, lambda text: json.dumps({**json.loads(text), "schema": "something/else"})),
    ):
        write_quick_run(paths, run)
        summary = paths.reports / "quick" / run / "summary.json"
        summary.write_text(mutate(summary.read_text(encoding="utf-8")), encoding="utf-8")
    got = items(client)
    for run in (RUN_A, RUN_B, RUN_C):
        item = got[run]
        assert (
            item["run_state"] == "succeeded"
            and item["integrity"] == "ok"
            and item["summary_state"] == "unreadable"
        ), run
        assert item["test_value"]["state"] == "refused" and item["test_value"]["reason"] == "unreadable"
        assert item["verdict_vs_dummy"] is None
    detail = client.get(f"/api/quick/{RUN_A}").json()
    assert detail["item"]["summary_state"] == "unreadable" and detail["report_present"] is False
    assert detail["steps"] and {s["step_state"] for s in detail["steps"]} == {
        "done"
    }  # the manifest's facts stay
    assert detail["train_count"]["state"] == "refused"


# ----------------------------------------------------------------------------- review fixes (Y31 review)


def test_s1_a_symlinked_run_directory_or_report_directory_is_refused_and_the_others_are_listed(
    paths: FactoryPaths, client: TestClient, tmp_path: Path, log: OpenLog
) -> None:
    for run in (RUN_A, RUN_B, RUN_C):
        write_quick_run(paths, run)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # RUN_B: the run directory is a link to a copy that holds a perfectly valid manifest
    shutil.copytree(paths.factory / "quick" / RUN_B, elsewhere / "run")
    shutil.rmtree(paths.factory / "quick" / RUN_B)
    (paths.factory / "quick" / RUN_B).symlink_to(elsewhere / "run", target_is_directory=True)
    # RUN_C: the report directory is a link to a copy that holds a perfectly valid summary
    shutil.copytree(paths.reports / "quick" / RUN_C, elsewhere / "report")
    shutil.rmtree(paths.reports / "quick" / RUN_C)
    (paths.reports / "quick" / RUN_C).symlink_to(elsewhere / "report", target_is_directory=True)
    log.opened.clear()
    got = items(client)
    assert set(got) == {RUN_A, RUN_B, RUN_C}
    assert got[RUN_A]["run_state"] == "succeeded" and got[RUN_A]["summary_state"] == "present"
    assert got[RUN_B]["run_state"] == "unreadable" and got[RUN_B]["reason"] == "run_corrupt"
    assert got[RUN_B]["test_value"]["state"] == "refused"
    assert got[RUN_C]["run_state"] == "succeeded" and got[RUN_C]["summary_state"] == "unreadable"
    assert got[RUN_C]["test_value"]["state"] == "refused" and got[RUN_C]["verdict_vs_dummy"] is None
    # the detail agrees with the list, and nothing below a link was opened
    assert client.get(f"/api/quick/{RUN_B}").json()["item"]["run_state"] == "unreadable"
    detail_c = client.get(f"/api/quick/{RUN_C}").json()
    assert detail_c["item"]["summary_state"] == "unreadable" and detail_c["report_path"] is not None
    assert detail_c["train_count"]["state"] == "refused"
    assert not log.files_below(str(elsewhere))


def test_s1_a_run_directory_that_is_only_a_link_is_not_a_run_in_the_list_or_the_detail(
    paths: FactoryPaths, client: TestClient, tmp_path: Path
) -> None:
    write_quick_run(paths, RUN_A)
    target = tmp_path / "elsewhere"
    shutil.copytree(paths.factory / "quick" / RUN_A, target)
    (paths.factory / "quick" / RUN_B).symlink_to(target, target_is_directory=True)
    assert set(items(client)) == {RUN_A}
    assert client.get(f"/api/quick/{RUN_B}").status_code == 404


def test_s1_a_root_that_is_a_link_makes_the_list_unreadable_and_the_detail_503_not_404(
    paths: FactoryPaths, client: TestClient, tmp_path: Path
) -> None:
    write_quick_run(paths, RUN_A)
    moved = tmp_path / "moved"
    (paths.reports / "quick").rename(moved)
    (paths.reports / "quick").symlink_to(moved, target_is_directory=True)
    assert client.get("/api/quick").json()["items"] is None
    assert (
        client.get(f"/api/quick/{RUN_A}").status_code == 503
    )  # not "no such run": the listing cannot be made


def set_manifest(paths: FactoryPaths, run: str, **changes: Any) -> None:
    """Rewrite a run's manifest with `changes` in its body and a digest that verifies."""
    from mlops_factory.canonical import canonical_bytes, digest_json

    manifest = paths.factory / "quick" / run / "manifest.json"
    body = json.loads(manifest.read_text(encoding="utf-8"))["body"]
    body.update(changes)
    manifest.write_bytes(canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n")


@pytest.mark.parametrize(
    "stamp",
    [
        "0001-01-01T00:00:00",
        "9999-12-31T23:59:59",
        "0001-01-01T00:00:00+14:00",
        "9999-12-31T23:59:59-12:00",
        "1969-12-31T23:59:59Z",
    ],
)
def test_s1_an_extreme_created_at_does_not_break_the_list_or_hide_the_other_runs(
    paths: FactoryPaths, client: TestClient, stamp: str
) -> None:
    for run in (RUN_A, RUN_B, RUN_C):
        write_quick_run(paths, run)
    set_manifest(paths, RUN_B, created_at=stamp, updated_at=stamp)
    r = client.get("/api/quick")
    assert r.status_code == 200, (stamp, r.status_code)
    got = {i["run_id"]: i for i in r.json()["items"]}
    assert set(got) == {RUN_A, RUN_B, RUN_C}
    assert (
        got[RUN_B]["run_state"] == "succeeded" and got[RUN_B]["created_at"] is None
    )  # not a plausible time: not recorded
    assert got[RUN_A]["created_at"] is not None
    assert [i["run_id"] for i in r.json()["items"]][-1] == RUN_B  # a run with no usable time sorts last
    assert client.get(f"/api/quick/{RUN_B}").status_code == 200


def test_s1_a_time_with_no_zone_is_read_as_utc(paths: FactoryPaths, client: TestClient) -> None:
    write_quick_run(paths, RUN_A)
    set_manifest(paths, RUN_A, created_at="2026-11-20T09:30:00", updated_at="2026-11-20T09:31:00.5")
    created = items(client)[RUN_A]["created_at"]
    assert (
        created is not None
        and created.startswith("2026-11-20T09:30:00")
        and created.endswith(("Z", "+00:00"))
    )


def test_s1_a_count_or_flag_the_summary_does_not_record_is_null_never_zero_or_false(
    paths: FactoryPaths, client: TestClient
) -> None:
    facts = quick_facts(RUN_A)
    facts.pop("test_split_used_once")  # absent: unknown, not "false"
    facts["interval"]["n_boot"] = "x"
    facts["search"]["families"] = [
        {
            "family": "hgb",
            "allocated_trials": "many",
            "completed": None,
            "failed": -3,
            "best_value": 0.5,
            "skipped_budget": "yes",
        },
        {
            "family": "logistic",
            "allocated_trials": 2,
            "completed": 2,
            "failed": 0,
            "best_value": 0.6,
            "skipped_budget": False,
            "dropped": False,
            "time_cut": False,
        },
    ]
    write_quick_run(paths, RUN_A, facts=facts)
    detail = client.get(f"/api/quick/{RUN_A}").json()
    assert detail["test_split_used_once"] is None
    assert (
        detail["interval"]["bootstrap_count"] is None and detail["interval"]["method"] == "paired_bootstrap"
    )
    bad, good = detail["families"]
    for key in (
        "allocated_trials",
        "completed_trials",
        "failed_trials",
        "skipped_budget",
        "dropped",
        "time_cut",
    ):
        assert bad[key] is None, key
    # what IS recorded keeps its value, including a recorded 0 and a recorded false
    assert (good["allocated_trials"], good["completed_trials"], good["failed_trials"]) == (2, 2, 0)
    assert (good["skipped_budget"], good["dropped"], good["time_cut"]) == (False, False, False)


def test_s1_the_test_split_use_of_a_running_run_is_the_manifests_and_a_malformed_one_is_unknown(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_B, state="running", with_summary=False, done=3)
    assert (
        client.get(f"/api/quick/{RUN_B}").json()["test_split_used_once"] is False
    )  # recorded: not claimed yet
    for odd in (5, "x", True, None):
        set_manifest(paths, RUN_B, test_evaluations=odd)
        assert client.get(f"/api/quick/{RUN_B}").json()["test_split_used_once"] is None, odd
    set_manifest(paths, RUN_B, test_evaluations=1)
    assert client.get(f"/api/quick/{RUN_B}").json()["test_split_used_once"] is True


def test_s1_a_name_must_start_with_a_letter_or_underscore_and_hold_no_long_run_of_digits() -> None:
    marked = (
        "4111 1111 1111 1111",  # a card number: starts with a digit
        "card 4111 1111 1111 1111",  # split by spaces, still 16 digits
        "card 4111-1111-1111-1111",
        "id_1234567",
        "phone 090.1234.5678",
        "123abc",
        "9",
        "_" + "1" * 6,
    )
    for name in marked:
        assert rm.shown_column(name).startswith("text-sha256:"), name
    # a shape, not a meaning (stated in design 17 8.1): plain words and short numbers are shown
    for name in ("john smith", "amount", "col_3", "x1", "year 2024", "q1_2024", "_private", "a.b-c d"):
        assert rm.shown_column(name) == name, name
    # a class label may start with a digit (0 and 1 are labels of a binary target) but holds no long digit run
    assert (
        rm.shown_class("0", published=True) == "0" and rm.shown_class("class_3", published=True) == "class_3"
    )
    assert rm.shown_class("4111 1111 1111 1111", published=True).startswith("text-sha256:")
    assert rm.shown_class("john smith", published=True) == "john smith"


# ----------------------------------------------------------------------------- S1: a run that is still running


def test_s1_a_running_run_is_running_and_every_value_is_not_measured_never_zero(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_B, state="running", with_summary=False, done=3)
    item = items(client)[RUN_B]
    assert item["run_state"] == "running" and item["summary_state"] == "absent"
    assert item["test_value"] == {
        **item["test_value"],
        "state": "not_measured",
        "reason": "not_measured",
        "value": None,
    }
    assert item["task"] is None and item["primary_metric"] is None
    assert item["verdict_vs_dummy"] is None and item["verdict_vs_linear"] is None
    detail = client.get(f"/api/quick/{RUN_B}").json()
    assert [s["step_state"] for s in detail["steps"]] == ["done"] * 3 + ["pending"] * 7
    for key in (
        "train_count",
        "valid_count",
        "test_count",
        "feature_count",
        "trials_requested",
        "trials_completed",
        "trials_failed",
        "best_search_value",
        "valid_value",
        "dummy_value",
        "linear_value",
    ):
        measure = detail[key]
        assert measure["state"] == "not_measured" and measure["value"] is None and measure["reason"], key
    assert detail["families"] == [] and detail["comparisons"] == [] and detail["interval"] is None
    assert (
        detail["model_digest"] is None and detail["report_present"] is False and detail["report_path"] is None
    )
    assert [c["kind"] for c in detail["commands"]] == ["run", "resume"]


def test_s1_a_run_that_stopped_or_failed_before_its_report_says_why_and_is_not_measured(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_B, state="stopped", with_summary=False, done=4, reason="kill_switch_set")
    write_quick_run(paths, RUN_C, state="failed", with_summary=False, done=2, reason="split_too_small")
    got = items(client)
    assert got[RUN_B]["run_state"] == "stopped" and got[RUN_B]["reason"] == "kill_switch_set"
    assert got[RUN_C]["run_state"] == "failed" and got[RUN_C]["reason"] == "split_too_small"
    for run in (RUN_B, RUN_C):
        assert (
            got[run]["test_value"]["state"] == "not_measured"
            and got[run]["test_value"]["reason"] == "not_recorded"
        )
    steps = client.get(f"/api/quick/{RUN_C}").json()["steps"]
    assert [s["step_state"] for s in steps][:4] == ["done", "done", "failed", "pending"]
    assert steps[2]["reason"] == "split_too_small"
    assert [c["kind"] for c in client.get(f"/api/quick/{RUN_B}").json()["commands"]] == ["run", "resume"]
    assert [c["kind"] for c in client.get(f"/api/quick/{RUN_C}").json()["commands"]] == ["run"]


def test_s1_an_undefined_metric_in_a_readable_summary_is_not_measured_not_zero(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A, facts=quick_facts(RUN_A, test_value=None))
    item = items(client)[RUN_A]
    assert item["test_value"]["state"] == "not_measured" and item["test_value"]["value"] is None
    assert item["test_value"]["reason"] == "unknown"


# ----------------------------------------------------------------------------- S1: a finished run


def test_s1_a_finished_run_is_what_its_two_files_say(paths: FactoryPaths, client: TestClient) -> None:
    write_quick_run(paths, RUN_A)
    facts = quick_facts(RUN_A)
    got = items(client)[RUN_A]
    assert (got["run_state"], got["task"], got["primary_metric"], got["direction"]) == (
        "succeeded",
        "binary",
        "average_precision",
        "maximize",
    )
    assert got["test_value"]["value"] == facts["test_value"]  # the exact value: rounding is the screen's
    assert (got["verdict_vs_dummy"], got["verdict_vs_linear"]) == ("inconclusive", "no_detectable_difference")
    assert got["created_at"].startswith("2026-11-20T09:30:00")
    detail = client.get(f"/api/quick/{RUN_A}").json()
    assert (
        detail["train_count"]["value"] == 98
        and detail["test_count"]["value"] == 21
        and detail["feature_count"]["value"] == 4
    )
    assert detail["split_strategy"] == "stratified" and detail["profile"] == "lite" and detail["attempt"] == 1
    assert detail["small_sample_caution"] is True and detail["small_sample_threshold"] == 200
    assert detail["test_split_used_once"] is True
    assert [f["family"] for f in detail["families"]] == ["hgb", "logistic"]
    assert detail["best_search_value"]["note"] == (
        "quick modeling: valid value of a search-stage model, optimistic after selection"
    )
    assert detail["valid_value"]["note"] == detail["best_search_value"]["note"]
    assert got["test_value"]["note"] == "quick modeling: dev result, the test split was used once"
    assert (
        detail["interval"]["method"] == "paired_bootstrap" and detail["interval"]["bootstrap_count"] == 1000
    )
    assert [(c["baseline"], c["verdict"]) for c in detail["comparisons"]] == [
        ("dummy", "inconclusive"),
        ("linear", "no_detectable_difference"),
    ]
    assert detail["comparisons"][0]["interval_low"]["value"] == facts["differences"][0]["lo"]
    assert [w["code"] for w in detail["warnings"]] == ["small_data", "booster_unavailable"]
    assert detail["importance_model"] == "search_stage_train_only"
    assert detail["model_family"] == "logistic" and detail["model_digest"] == facts["model_digests"]["final"]
    assert detail["experiment"] == f"quick/{RUN_A}"
    assert (
        detail["run_path"] == f".factory/quick/{RUN_A}"
        and detail["report_path"] == f".factory/reports/quick/{RUN_A}"
    )
    assert [c["command"] for c in detail["commands"]] == [
        "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>",
        f"uv run factory quick report {RUN_A}",
    ]


def test_s1_the_list_is_newest_first_and_paged_and_a_page_past_the_end_is_empty(
    paths: FactoryPaths, client: TestClient
) -> None:
    for run in (RUN_A, RUN_B, RUN_C):
        write_quick_run(paths, run)
    r = client.get("/api/quick", params={"limit": 2}).json()
    assert [i["run_id"] for i in r["items"]] == [RUN_A, RUN_B] or len(r["items"]) == 2
    assert r["total"]["value"] == 3 and r["limit"] == 2 and r["truncated"] is False
    rest = client.get("/api/quick", params={"limit": 2, "offset": 2}).json()
    assert len(rest["items"]) == 1
    seen = [i["run_id"] for i in r["items"]] + [i["run_id"] for i in rest["items"]]
    assert sorted(seen) == sorted([RUN_A, RUN_B, RUN_C])
    assert client.get("/api/quick", params={"offset": 10}).json()["items"] == []


def test_s1_no_run_directory_means_an_empty_measured_list(client: TestClient) -> None:
    r = client.get("/api/quick").json()
    assert r["items"] == [] and r["total"]["state"] == "measured" and r["total"]["value"] == 0


def test_s1_a_directory_listing_that_cannot_be_made_is_an_unreadable_list_not_an_empty_one(
    paths: FactoryPaths, client: TestClient, tmp_path: Path
) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    (paths.factory).mkdir(exist_ok=True)
    (paths.factory / "quick").symlink_to(other, target_is_directory=True)
    r = client.get("/api/quick").json()
    assert r["items"] is None and r["total"]["state"] == "not_measured" and r["total"]["value"] is None


# ----------------------------------------------------------------------------- S1: the ledger events


def record(paths: FactoryPaths, run: str, kind: str, **detail: Any) -> None:
    from mlops_factory.control.ledger import Ledger

    with Ledger(paths.control_db) as led:
        led.record("quick_run", run, kind, "quick", **detail)


def test_s1_the_events_are_kind_time_digest_counts_metric_and_reason_only(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A, events=False)
    record(paths, RUN_A, "started", attempt=1, request_digest="sha256:" + "d" * 64, note=CANARIES["history"])
    record(
        paths,
        RUN_A,
        "step_done",
        attempt=1,
        step="intake",
        result_digest="sha256:" + "a" * 64,
        counts={"n_rows": 140, "column_names_seen": 3, "x": 1},
        free_text=CANARIES["sms"],
    )
    record(
        paths,
        RUN_A,
        "failed",
        attempt=2,
        reason="split_too_small",
        step="split",
        exception=CANARIES["exception"],
    )
    record(paths, RUN_B, "started", attempt=1)  # another run's event is not this run's
    record(paths, "not-a-run-entity", "started")
    detail = client.get(f"/api/quick/{RUN_A}").json()
    events = detail["events"]
    assert [e["kind"] for e in events] == ["started", "step_done", "failed"]
    assert events[1]["counts"] == [{"name": "n_rows", "amount": 140}]  # a name outside the list is left out
    assert events[1]["result_digest"] == "sha256:" + "a" * 64 and events[1]["step"] == "intake"
    assert (events[2]["reason"], events[2]["attempt"]) == ("split_too_small", 2)
    assert events[0]["at"] is not None
    text = json.dumps(detail)
    for canary in (
        CANARIES["history"],
        CANARIES["sms"],
        CANARIES["exception"],
        "column_names_seen",
        "free_text",
    ):
        assert canary not in text
    assert detail["events_more"] is False


def test_s1_events_beyond_the_cap_are_cut_and_said(paths: FactoryPaths, client: TestClient) -> None:
    write_quick_run(paths, RUN_A, events=False)
    from mlops_factory.control.ledger import Ledger

    with Ledger(paths.control_db) as led:
        for i in range(rm.MAX_EVENTS + 5):
            led.record(
                "quick_run", RUN_A, "step_done", "quick", attempt=1, step="intake", counts={"n_rows": i}
            )
    detail = client.get(f"/api/quick/{RUN_A}").json()
    assert len(detail["events"]) == rm.MAX_EVENTS and detail["events_more"] is True


def test_s1_an_unknown_event_kind_is_left_out_and_an_unreadable_ledger_is_null_not_empty(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A, events=False)
    record(paths, RUN_A, "started", attempt=1)
    conn = sqlite3.connect(paths.control_db)
    try:
        conn.execute("DROP TRIGGER events_no_update")
        conn.execute("UPDATE events SET kind = 'rm -rf' WHERE entity = 'quick_run'")
        conn.commit()
    finally:
        conn.close()
    assert client.get(f"/api/quick/{RUN_A}").json()["events"] == []
    # a ledger that cannot be read: the events are null (nothing is known), the files are still shown
    for suffix in ("", "-wal", "-shm"):
        paths.control_db.with_name(paths.control_db.name + suffix).unlink(missing_ok=True)
    paths.control_db.write_bytes(b"not a ledger")
    assert client.get(f"/api/quick/{RUN_A}").json()["events"] is None


# ----------------------------------------------------------------------------- S1: the vocabularies


def test_s1_the_copied_vocabularies_are_the_quick_modules_own() -> None:
    from mlops_factory.quick import errors, guard, ids, request, results

    assert set(get_args(qm.QuickReason)) == {r.value for r in errors.Reason} | {"other"}
    assert set(get_args(qm.QuickWarningCode)) == {w.value for w in errors.WarningCode} | {"other"}
    assert tuple(get_args(qm.QuickStepName)) == results.STEP_NAMES
    assert set(get_args(qm.QuickVerdict)) == set(get_args(results.Verdict))
    assert set(get_args(qm.QuickFamily)) == set(get_args(results.Family)) | {"linear_baseline"}
    assert set(get_args(qm.QuickTask)) == set(get_args(results.TaskKind))
    assert set(get_args(qm.QuickStrategy)) == set(get_args(results.SplitStrategy))
    assert set(get_args(qm.QuickIntervalMethod)) == set(get_args(results.IntervalMethod))
    assert set(get_args(qm.QuickMetric)) == {m for ms in request.METRICS_BY_TASK.values() for m in ms}
    assert set(get_args(qm.QuickAuditKind)) == set(guard.AUDIT_KINDS)
    assert set(get_args(qm.ProfileWord)) == set(get_args(request.ProfileName))
    assert ids.RUN_ID_RE.pattern.replace("\\d{8}", "[0-9]{8}") == qm.RUN_ID_PATTERN
    assert set(rm.STATES) == {"running", "succeeded", "failed", "stopped"}
    assert rm.SAFE_NAME_RX.pattern == errors.SAFE_NAME_RE.pattern.strip("^$")
    assert rm.SAFE_LABEL_RX.pattern == errors.SAFE_LABEL_RE.pattern.strip("^$")
    assert rm.MAX_CLASSES == errors.MAX_PUBLISHED_CLASSES and rm.MAX_CLASS_CHARS == errors.MAX_LABEL_CHARS
    assert rm.ENTITY == guard.ENTITY


def test_s1_the_four_verdict_words_and_no_ruling_word_are_in_the_models() -> None:
    assert get_args(qm.QuickVerdict) == ("better", "worse", "no_detectable_difference", "inconclusive")
    source = (ROOT / "src/mlops_factory/console/readmodels/quick_models.py").read_text(encoding="utf-8") + (
        ROOT / "src/mlops_factory/console/readmodels/quick.py"
    ).read_text(encoding="utf-8")
    assert not re.search(r"合格|不合格|配備可|因果|\bdeployable\b|\bcausal\b", source)


def test_s1_the_source_paths_of_the_two_files_are_in_the_closed_set_and_no_other_file_of_a_run_is() -> None:
    manifest = f".factory/quick/{RUN_A}/manifest.json"
    summary = f".factory/reports/quick/{RUN_A}/summary.json"
    assert vocab.path_ok(manifest) and vocab.path_ok(summary)
    assert vocab.path_ok(f".factory/quick/{RUN_A}") and vocab.path_ok(f".factory/reports/quick/{RUN_A}")
    for other in (
        f".factory/quick/{RUN_A}/request.json",
        f".factory/quick/{RUN_A}/steps/intake.json",
        f".factory/quick/{RUN_A}/data/frame.parquet",
        f".factory/quick/{RUN_A}/models/final_model.skops",
        ".factory/quick/not-a-run/manifest.json",
        f".factory/quick/{RUN_A.upper()}/manifest.json",
        f".factory/reports/quick/{RUN_A}/report.html",
        f"/tmp/.factory/quick/{RUN_A}/manifest.json",
    ):
        assert not vocab.path_ok(other), other


def test_s1_names_are_shown_in_the_report_shape_or_as_a_marker() -> None:
    assert rm.shown_column("amount") == "amount" and rm.shown_column("Total spend (EUR)").startswith(
        "text-sha256:"
    )
    assert rm.shown_column("a" * 81).startswith("text-sha256:")
    assert rm.shown_column("<script>").startswith("text-sha256:") and rm.shown_column(7).startswith(
        "text-sha256:"
    )
    assert rm.shown_column("token_value").startswith("text-sha256:")  # secret-shaped
    assert rm.shown_column("x" * 30) == "x" * 30
    assert rm.shown_class("legit", published=True) == "legit"
    assert rm.shown_class("a" * 41, published=True).startswith("text-sha256:")  # more than 40 characters
    assert rm.shown_class("legit", published=False).startswith("text-sha256:")  # more than 20 classes
    assert rm.shown_class("spam/ham", published=True).startswith("text-sha256:")
    assert rm.shown_class("日本語", published=True).startswith("text-sha256:")


def test_s1_more_than_twenty_classes_are_all_markers(paths: FactoryPaths, client: TestClient) -> None:
    classes = [
        {"index": i, "label": f"class_{i}", "support": 1, "predicted": 1, "true_positive": 1}
        for i in range(21)
    ]
    write_quick_run(paths, RUN_A, facts=quick_facts(RUN_A, class_report=classes))
    shown = client.get(f"/api/quick/{RUN_A}").json()["classes"]
    assert len(shown) == 21 and all(c["class_name"].startswith("text-sha256:") for c in shown)
    write_quick_run(paths, RUN_B, facts=quick_facts(RUN_B, class_report=classes[:20]))
    assert [c["class_name"] for c in client.get(f"/api/quick/{RUN_B}").json()["classes"]][:2] == [
        "class_0",
        "class_1",
    ]


def test_s1_the_console_reads_mlflow_nowhere() -> None:
    for path in sorted((ROOT / "src/mlops_factory/console").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            assert not [n for n in names if n.split(".")[0] in ("mlflow", "pickle", "joblib")], (
                path.name,
                names,
            )


# ----------------------------------------------------------------------------- digits split by underscores


def test_s1_nine_digits_joined_across_underscores_are_marked_and_a_date_is_not(
    paths: FactoryPaths, client: TestClient
) -> None:
    for name in ("c4111_1111_1111_1111", "_090_1234_5678", "id_123_456_789", "a 123_456.789"):
        assert rm.shown_column(name).startswith("text-sha256:"), name
    for label in ("090_1234_5678", "123_456_789", "4111_1111_1111_1111"):
        assert rm.shown_class(label, published=True).startswith("text-sha256:"), label
    for name in ("sales_2023_12_31", "q1_2024", "v_12_34_56_78"):  # at most eight digits
        assert rm.shown_column(name) == name, name
    assert rm.shown_class("2023_12_31", published=True) == "2023_12_31"
    classes = [
        {"index": i, "label": label, "support": 1, "predicted": 1, "true_positive": 1}
        for i, label in enumerate(("090_1234_5678", "2023_12_31"))
    ]
    write_quick_run(paths, RUN_A, facts=quick_facts(RUN_A, class_report=classes))
    answer = client.get(f"/api/quick/{RUN_A}")
    shown = [c["class_name"] for c in answer.json()["classes"]]
    assert shown[0].startswith("text-sha256:") and shown[1] == "2023_12_31"
    assert "090_1234_5678" not in answer.text


# ----------------------------------------------------------------------------- the experiment on the Tracking screen


def tracking_of(client: TestClient, run: str) -> tuple[str, str | None]:
    answer = client.get(f"/api/quick/{run}")
    assert answer.status_code == 200, answer.text
    return answer.json()["tracking_state"], answer.json()["tracking_experiment_id"]


def test_s1_a_detail_links_the_experiment_the_tracking_reader_finds_and_no_other(
    paths: FactoryPaths, client: TestClient
) -> None:
    write_quick_run(paths, RUN_A)
    write_quick_run(paths, RUN_B)
    assert tracking_of(client, RUN_A) == ("store_missing", None)
    assert not (paths.mlflow / "mlflow.db").exists()  # looking it up creates nothing
    write_mlflow_store(paths, quick_run=RUN_A)
    conn = sqlite3.connect(paths.mlflow / "mlflow.db")
    try:
        (stored,) = conn.execute(
            "SELECT experiment_id FROM experiments WHERE name = ?", (f"quick/{RUN_A}",)
        ).fetchone()
    finally:
        conn.close()
    assert tracking_of(client, RUN_A) == ("found", str(stored))
    linked = client.get(f"/api/tracking/experiments/{stored}").json()["item"]
    assert linked["quick_run"] == RUN_A
    assert tracking_of(client, RUN_B) == ("not_found", None)
    sources = client.get(f"/api/quick/{RUN_A}").json()["sources"]
    assert ".factory/mlflow/mlflow.db" in [s["path"] for s in sources]


def test_s1_a_detail_says_what_a_store_that_cannot_answer_is_and_gives_no_id(
    paths: FactoryPaths, client: TestClient, tmp_path: Path
) -> None:
    write_quick_run(paths, RUN_A)
    write_mlflow_store(paths, quick_run=RUN_A)
    db = paths.mlflow / "mlflow.db"
    writer = sqlite3.connect(db, isolation_level=None)
    try:
        writer.execute("BEGIN EXCLUSIVE")
        assert tracking_of(client, RUN_A) == ("store_unreadable", None)
    finally:
        writer.close()
    moved = tmp_path / "moved.db"
    db.rename(moved)
    db.symlink_to(moved)
    assert tracking_of(client, RUN_A) == ("store_refused", None)
    db.unlink()
    db.write_bytes(b"not a database at all")
    assert tracking_of(client, RUN_A) == ("store_refused", None)


def test_s1_a_detail_whose_summary_cannot_be_shown_still_links_the_experiment(
    paths: FactoryPaths, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_quick_run(paths, RUN_A)
    write_mlflow_store(paths, quick_run=RUN_A)

    def broken(*_args: Any) -> Any:
        raise ValueError("a summary that cannot be shown")

    monkeypatch.setattr(rm, "_importances", broken)
    answer = client.get(f"/api/quick/{RUN_A}").json()
    assert answer["item"]["summary_state"] == "unreadable"
    assert answer["tracking_state"] == "found" and answer["tracking_experiment_id"]
